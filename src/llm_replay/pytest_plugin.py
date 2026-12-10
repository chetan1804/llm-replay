"""pytest plugin: the ``llm_replay`` fixture, command-line options and marker.

Installed automatically with the package (``pytest11`` entry point)::

    def test_summary(llm_replay):           # cassette named after the test
        assert "cat" in summarise("The cat sat on the mat.")

    @pytest.mark.llm_replay(name="shared", mode="replay")
    def test_other():                        # the marker alone also works
        ...

Options: ``--llm-replay-mode``, ``--llm-replay-dir``, ``--llm-replay-usage-log``;
ini keys ``llm_replay_mode``, ``llm_replay_dir`` and ``llm_replay_passthrough_hosts``.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Any

import pytest

from .api import current_defaults, replay
from .cassette import Cassette
from .config import ENV_DIR, ENV_MODE, ENV_PASSTHROUGH_HOSTS, Mode, parse_mode
from .errors import CassetteMissError
from .stats import USAGE_LOG_NAME

MARKER = "llm_replay"
_CASSETTE_KEY = pytest.StashKey[Cassette]()
_UNSAFE = re.compile(r"[^A-Za-z0-9_.,=+@\[\]-]")
_MAX_PART = 120


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("llm-replay", "record and replay LLM API calls")
    group.addoption(
        "--llm-replay-mode",
        choices=[mode.value for mode in Mode],
        default=None,
        help="record, replay, auto or off. Overrides markers and LLM_REPLAY_MODE. "
        "Use 'replay' in CI so tests never reach a real API.",
    )
    group.addoption(
        "--llm-replay-dir",
        default=None,
        help="cassette directory, relative to the rootdir (default: tests/cassettes).",
    )
    group.addoption(
        "--llm-replay-usage-log",
        default=None,
        help="file listing the cassettes used in this run, for 'llm-replay prune' "
        f"(default: <cassette dir>/{USAGE_LOG_NAME}).",
    )
    parser.addini("llm_replay_mode", "default llm-replay mode (default: auto)", default="")
    parser.addini("llm_replay_dir", "cassette directory (default: tests/cassettes)", default="")
    parser.addini(
        "llm_replay_passthrough_hosts",
        "hosts (fnmatch globs, optionally host:port) never recorded or replayed",
        type="linelist",
        default=[],
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        f"{MARKER}(name=None, mode=None, **options): record/replay the LLM calls made by this "
        "test. Options are those of llm_replay.replay().",
    )
    # Start a fresh usage log once per run (on the xdist controller, not on workers).
    if not hasattr(config, "workerinput"):
        log = usage_log_path(config)
        if log.exists():
            log.unlink()


def cassette_dir(config: pytest.Config) -> Path:
    """``--llm-replay-dir``, then ``LLM_REPLAY_DIR``, then the ini key, then ``tests/cassettes``."""
    value = (
        config.getoption("--llm-replay-dir")
        or os.environ.get(ENV_DIR)
        or str(config.getini("llm_replay_dir") or "")
        or "tests/cassettes"
    )
    path = Path(value)
    return path if path.is_absolute() else config.rootpath / path


def usage_log_path(config: pytest.Config) -> Path:
    value = config.getoption("--llm-replay-usage-log")
    if value:
        path = Path(value)
        return path if path.is_absolute() else config.rootpath / path
    return cassette_dir(config) / USAGE_LOG_NAME


def resolve_mode(config: pytest.Config, marker_mode: Mode | str | None) -> Mode:
    """``--llm-replay-mode`` > marker > ``LLM_REPLAY_MODE`` > ini > ``auto``."""
    for value in (
        config.getoption("--llm-replay-mode"),
        marker_mode,
        os.environ.get(ENV_MODE, "").strip() or None,
        str(config.getini("llm_replay_mode") or "").strip() or None,
    ):
        if value:
            return parse_mode(value)
    return Mode.AUTO


def ini_passthrough_hosts(config: pytest.Config, options: dict[str, Any]) -> list[str] | None:
    """The ini key's hosts, unless a marker, ``set_defaults`` or the env var sets them."""
    if (
        "passthrough_hosts" in options
        or "passthrough_hosts" in current_defaults()
        or os.environ.get(ENV_PASSTHROUGH_HOSTS, "").strip()
    ):
        return None
    hosts = [str(h).strip() for h in config.getini("llm_replay_passthrough_hosts") or ()]
    return [h for h in hosts if h] or None


def _safe(part: str) -> str:
    cleaned = _UNSAFE.sub("_", part).strip(".") or "_"
    if len(cleaned) > _MAX_PART:
        digest = hashlib.sha1(cleaned.encode(), usedforsecurity=False).hexdigest()[:10]
        cleaned = f"{cleaned[: _MAX_PART - 11]}-{digest}"
    return cleaned


def cassette_name_for(nodeid: str) -> str:
    """The default cassette name for a test node id.

    ``tests/unit/test_chat.py::TestChat::test_hello[gpt-4o]`` becomes
    ``unit/test_chat/TestChat.test_hello[gpt-4o]``: the file path (without a
    leading ``tests/`` and the ``.py``), then the test name.
    """
    file_part, _, test_part = nodeid.partition("::")
    file_path = file_part[:-3] if file_part.endswith(".py") else file_part
    dirs = [p for p in file_path.replace("\\", "/").split("/") if p]
    if len(dirs) > 1 and dirs[0] in ("tests", "test"):
        dirs = dirs[1:]
    test_name = ".".join(p for p in test_part.split("::") if p) or "test"
    return "/".join([*(_safe(d) for d in dirs), _safe(test_name)])


def _marker_options(item: pytest.Item) -> dict[str, Any]:
    """Marker kwargs merged from module/class down to the test (closest wins)."""
    options: dict[str, Any] = {}
    for marker in reversed(list(item.iter_markers(MARKER))):
        if marker.args:
            options["name"] = marker.args[0]
        options.update(marker.kwargs)
    return options


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """A test with only the marker still gets the fixture."""
    for item in items:
        fixturenames = getattr(item, "fixturenames", None)
        if (
            fixturenames is not None
            and item.get_closest_marker(MARKER) is not None
            and "llm_replay" not in fixturenames
        ):
            fixturenames.append("llm_replay")


@pytest.fixture
def llm_replay(request: pytest.FixtureRequest) -> Iterator[Cassette]:
    """Record/replay every LLM (httpx) call this test makes.

    The cassette is ``<cassette dir>/<test file>/<test name>.yaml`` unless the
    ``llm_replay`` marker gives a ``name``. Yields the :class:`Cassette`.
    """
    config = request.config
    options = _marker_options(request.node)
    name = options.pop("name", None) or cassette_name_for(request.node.nodeid)
    mode = resolve_mode(config, options.pop("mode", None))
    directory = options.pop("cassette_dir", None) or cassette_dir(config)
    ini_hosts = ini_passthrough_hosts(config, options)
    if ini_hosts is not None:
        options["passthrough_hosts"] = ini_hosts
    with replay(
        name,
        mode=mode,
        cassette_dir=directory,
        usage_log=usage_log_path(config),
        **options,
    ) as cassette:
        request.node.stash[_CASSETTE_KEY] = cassette
        yield cassette


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, Any, None]:
    """When a test fails after a cassette miss that an SDK wrapped, show the miss."""
    outcome = yield
    report = outcome.get_result()
    if report.when != "call" or not report.failed:
        return
    cassette = item.stash.get(_CASSETTE_KEY, None)
    if cassette is None or not cassette.misses:
        return
    if call.excinfo is not None and isinstance(call.excinfo.value, CassetteMissError):
        return
    report.sections.append(("llm-replay cassette miss", str(cassette.misses[0])))

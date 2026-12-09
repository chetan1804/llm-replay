"""The pytest plugin, exercised with pytester (an inner pytest run per test)."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_replay import Cassette
from llm_replay.pytest_plugin import cassette_name_for

TEST_FILE = """
import httpx
import pytest

CALLS = []

def handler(request):
    CALLS.append(request)
    return httpx.Response(200, json={"answer": len(CALLS)})

client = httpx.Client(transport=httpx.MockTransport(handler))

def ask(prompt="hi"):
    return client.post("https://api.openai.com/v1/chat/completions", json={"p": prompt}).json()

def test_fixture(llm_replay):
    assert ask() == {"answer": 1}
    assert llm_replay.path.name == "test_fixture.yaml"

@pytest.mark.parametrize("model", ["gpt-4o", "claude/haiku"])
def test_param(llm_replay, model):
    ask(model)

@pytest.mark.llm_replay(name="shared/custom")
def test_marker_only():
    ask("marker")

class TestGroup:
    def test_method(self, llm_replay):
        ask("method")
"""


INI = "[pytest]\nasyncio_default_fixture_loop_scope = function\n"


@pytest.fixture(autouse=True)
def _ini(pytester: pytest.Pytester) -> None:
    pytester.makeini(INI)


@pytest.fixture
def cassettes(pytester: pytest.Pytester) -> Path:
    return pytester.path / "tests" / "cassettes"


def _write(pytester: pytest.Pytester, source: str = TEST_FILE) -> None:
    (pytester.path / "tests").mkdir(exist_ok=True)
    (pytester.path / "tests" / "test_llm.py").write_text(source)


def test_auto_then_replay(pytester: pytest.Pytester, cassettes: Path) -> None:
    _write(pytester)
    result = pytester.runpytest("-q")
    result.assert_outcomes(passed=5)
    names = sorted(p.relative_to(cassettes).as_posix() for p in cassettes.rglob("*.yaml"))
    assert names == [
        "shared/custom.yaml",
        "test_llm/TestGroup.test_method.yaml",
        "test_llm/test_fixture.yaml",
        "test_llm/test_param[claude_haiku].yaml",
        "test_llm/test_param[gpt-4o].yaml",
    ]
    result = pytester.runpytest("-q", "--llm-replay-mode=replay")
    result.assert_outcomes(passed=5)


def test_replay_mode_fails_with_a_clear_miss(pytester: pytest.Pytester) -> None:
    _write(pytester)
    result = pytester.runpytest("-q", "--llm-replay-mode", "replay", "-k", "test_fixture")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*CassetteMissError*", "*does not exist yet*"])


def test_cli_mode_overrides_marker(pytester: pytest.Pytester) -> None:
    _write(
        pytester,
        TEST_FILE
        + """
@pytest.mark.llm_replay(mode="record")
def test_marked_record():
    ask("record me")
""",
    )
    result = pytester.runpytest("-q", "--llm-replay-mode=replay", "-k", "marked_record")
    result.assert_outcomes(failed=1)


def test_marker_mode_and_kwargs(pytester: pytest.Pytester, cassettes: Path) -> None:
    _write(
        pytester,
        TEST_FILE
        + """
pytestmark = pytest.mark.llm_replay(chunk_delay=0)

@pytest.mark.llm_replay("positional", mode="off")
def test_off(llm_replay):
    ask("off")
    assert llm_replay.path.name == "positional.yaml"

@pytest.mark.llm_replay(cassette_dir="elsewhere", name="moved")
def test_dir():
    ask("dir")
""",
    )
    result = pytester.runpytest("-q", "-k", "off or dir")
    result.assert_outcomes(passed=2)
    assert not (cassettes / "positional.yaml").exists()
    assert (pytester.path / "elsewhere" / "moved.yaml").exists()


def test_dir_option_ini_and_env(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(pytester)
    pytester.runpytest("-q", "--llm-replay-dir", "cli_dir", "-k", "test_fixture")
    assert (pytester.path / "cli_dir" / "test_llm" / "test_fixture.yaml").exists()

    pytester.makeini(INI + "llm_replay_dir = ini_dir\nllm_replay_mode = replay\n")
    result = pytester.runpytest("-q", "-k", "test_fixture")
    result.assert_outcomes(failed=1)  # ini mode replay, nothing recorded in ini_dir yet

    monkeypatch.setenv("LLM_REPLAY_MODE", "auto")  # env beats the ini key
    monkeypatch.setenv("LLM_REPLAY_DIR", str(pytester.path / "env_dir"))
    result = pytester.runpytest("-q", "-k", "test_fixture")
    result.assert_outcomes(passed=1)
    assert (pytester.path / "env_dir" / "test_llm" / "test_fixture.yaml").exists()


def test_usage_log(pytester: pytest.Pytester, cassettes: Path) -> None:
    _write(pytester)
    pytester.runpytest("-q")
    log = cassettes / ".llm-replay-used.txt"
    used = set(log.read_text().splitlines())
    assert len(used) == 5
    assert str((cassettes / "shared" / "custom.yaml").resolve()) in used

    # A new run starts a new log.
    pytester.runpytest("-q", "-k", "test_fixture")
    assert len(log.read_text().splitlines()) == 1

    pytester.runpytest("-q", "-k", "test_fixture", "--llm-replay-usage-log", "custom.log")
    assert (pytester.path / "custom.log").read_text().strip().endswith("test_fixture.yaml")


def test_wrapped_miss_is_reported(pytester: pytest.Pytester) -> None:
    _write(
        pytester,
        """
import httpx

client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200)))

def test_sdk_style(llm_replay):
    try:
        client.get("https://api.example.com/v1/models")
    except Exception as exc:
        raise ConnectionError("Connection error.") from exc
""",
    )
    result = pytester.runpytest("-q", "--llm-replay-mode=replay")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*llm-replay cassette miss*", "*GET https://api.example.com*"])


def test_marker_is_registered(pytester: pytest.Pytester) -> None:
    result = pytester.runpytest("--markers")
    result.stdout.fnmatch_lines(["@pytest.mark.llm_replay(name=None, mode=None, **options)*"])
    result = pytester.runpytest("--help")
    result.stdout.fnmatch_lines(["*--llm-replay-mode*", "*--llm-replay-dir*"])


def test_plugin_cassettes_are_normal_cassettes(pytester: pytest.Pytester, cassettes: Path) -> None:
    _write(pytester)
    pytester.runpytest("-q", "-k", "test_fixture")
    cassette = Cassette.load(cassettes / "test_llm" / "test_fixture.yaml")
    assert cassette.interactions[0].response.json() == {"answer": 1}


@pytest.mark.parametrize(
    ("nodeid", "expected"),
    [
        ("tests/test_a.py::test_b", "test_a/test_b"),
        ("tests/unit/test_a.py::TestX::test_b[gpt-4o]", "unit/test_a/TestX.test_b[gpt-4o]"),
        ("test_a.py::test_b[a/b c:d]", "test_a/test_b[a_b_c_d]"),
        ("pkg\\test_a.py::test_b", "pkg/test_a/test_b"),
        ("test_a.py", "test_a/test"),
    ],
)
def test_cassette_names(nodeid: str, expected: str) -> None:
    assert cassette_name_for(nodeid) == expected


def test_long_names_are_shortened() -> None:
    name = cassette_name_for("test_a.py::test_b[" + "x" * 300 + "]")
    leaf = name.split("/")[-1]
    assert len(leaf) == 120
    assert cassette_name_for("test_a.py::test_b[" + "x" * 300 + "]") == name

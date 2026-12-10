"""Configuration: modes, defaults and environment variables."""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

from .errors import LLMReplayError

if TYPE_CHECKING:
    from .cassette import RecordedRequest
    from .scrub import PatternSpec, Scrubber

ENV_MODE = "LLM_REPLAY_MODE"
ENV_DIR = "LLM_REPLAY_DIR"
ENV_USAGE_LOG = "LLM_REPLAY_USAGE_LOG"
ENV_PASSTHROUGH_HOSTS = "LLM_REPLAY_PASSTHROUGH_HOSTS"

DEFAULT_CASSETTE_DIR = "tests/cassettes"

#: Request attributes compared by default. ``host`` includes the port.
DEFAULT_MATCH_ON: tuple[str, ...] = ("method", "host", "path", "body")

#: Every attribute ``match_on`` accepts.
MATCHABLE_FIELDS: frozenset[str] = frozenset(
    {"method", "scheme", "host", "path", "query", "body", "headers"}
)

#: JSON body fields ignored when matching. A ``name=null`` entry ignores the
#: field only when its value is null. Dotted paths reach into nested objects.
DEFAULT_IGNORE_FIELDS: tuple[str, ...] = (
    "user",
    "metadata",
    "request_id",
    "idempotency_key",
    "stream_options",
    "seed=null",
)

#: Headers that are never written to disk (case-insensitive).
DEFAULT_SCRUB_HEADERS: tuple[str, ...] = (
    "authorization",
    "proxy-authorization",
    "x-api-key",
    "api-key",
    "x-goog-api-key",
    "openai-organization",
    "openai-project",
    "anthropic-organization-id",
    "cookie",
    "set-cookie",
    "x-amz-security-token",
)

#: Query parameters whose values are replaced before writing.
DEFAULT_SCRUB_QUERY_PARAMS: tuple[str, ...] = ("key", "api_key", "api-key", "token")

Matcher = Callable[["RecordedRequest", "RecordedRequest"], bool]
"""A custom matcher: ``(live_request, recorded_request) -> bool``."""


class Mode(str, Enum):
    """How a cassette treats requests."""

    RECORD = "record"
    """Always call upstream and overwrite the cassette."""
    REPLAY = "replay"
    """Never call upstream; raise :class:`CassetteMissError` on a miss."""
    AUTO = "auto"
    """Replay a match when there is one, otherwise call upstream and record."""
    OFF = "off"
    """Pass every request straight through; read and write nothing."""

    def __str__(self) -> str:
        return self.value


def parse_mode(value: Mode | str) -> Mode:
    """Turn ``"replay"`` (any case) or a :class:`Mode` into a :class:`Mode`."""
    if isinstance(value, Mode):
        return value
    try:
        return Mode(value.strip().lower())
    except ValueError:
        choices = ", ".join(m.value for m in Mode)
        message = f"invalid llm-replay mode {value!r}; choose one of: {choices}"
        raise LLMReplayError(message) from None


def resolve_mode(explicit: Mode | str | None = None) -> Mode:
    """An explicit mode wins, then ``LLM_REPLAY_MODE``, then ``auto``."""
    if explicit is not None:
        return parse_mode(explicit)
    env = os.environ.get(ENV_MODE, "").strip()
    return parse_mode(env) if env else Mode.AUTO


def resolve_cassette_dir(explicit: str | os.PathLike[str] | None = None) -> Path:
    """An explicit directory wins, then ``LLM_REPLAY_DIR``, then ``tests/cassettes``."""
    if explicit is not None:
        return Path(explicit)
    return Path(os.environ.get(ENV_DIR) or DEFAULT_CASSETTE_DIR)


def resolve_usage_log(explicit: str | os.PathLike[str] | None = None) -> Path | None:
    """Where to log which cassettes were used, for ``llm-replay prune``."""
    if explicit is not None:
        return Path(explicit)
    env = os.environ.get(ENV_USAGE_LOG)
    return Path(env) if env else None


def resolve_passthrough_hosts(explicit: Sequence[str] | None = None) -> tuple[str, ...]:
    """Explicit host patterns win, then ``LLM_REPLAY_PASSTHROUGH_HOSTS`` (comma-separated)."""
    if explicit is None:
        env = os.environ.get(ENV_PASSTHROUGH_HOSTS, "")
        return tuple(part.strip().lower() for part in env.split(",") if part.strip())
    if isinstance(explicit, str):
        raise LLMReplayError(
            f"passthrough_hosts must be a list of host patterns, not the string {explicit!r}"
        )
    hosts = []
    for host in explicit:
        if not isinstance(host, str) or not host.strip():
            raise LLMReplayError(f"invalid passthrough host {host!r}: expected a non-empty string")
        hosts.append(host.strip().lower())
    return tuple(hosts)


def compile_normalizers(
    normalizers: Sequence[str | re.Pattern[str]] | None,
) -> tuple[re.Pattern[str], ...]:
    """Compile ``normalizers`` regexes, raising :class:`LLMReplayError` for bad ones."""
    if normalizers is None:
        return ()
    if isinstance(normalizers, (str, re.Pattern)):
        raise LLMReplayError("normalizers must be a list of regexes, not a single regex")
    compiled = []
    for spec in normalizers:
        if isinstance(spec, re.Pattern):
            compiled.append(spec)
            continue
        if not isinstance(spec, str) or not spec:
            raise LLMReplayError(f"invalid normalizer {spec!r}: expected a non-empty regex")
        try:
            compiled.append(re.compile(spec))
        except re.error as exc:
            raise LLMReplayError(f"invalid normalizer {spec!r}: {exc}") from None
    return tuple(compiled)


def _default_scrubber() -> Scrubber:
    from .scrub import Scrubber

    return Scrubber()


@dataclass(frozen=True)
class ReplayConfig:
    """Everything a :class:`~llm_replay.ReplayTransport` needs besides the cassette."""

    mode: Mode = Mode.AUTO
    match_on: tuple[str, ...] = DEFAULT_MATCH_ON
    ignore_fields: tuple[str, ...] = DEFAULT_IGNORE_FIELDS
    matcher: Matcher | None = None
    scrubber: Scrubber = field(default_factory=_default_scrubber)
    chunk_delay: float = 0.0
    allow_playback_repeats: bool = False
    passthrough_hosts: tuple[str, ...] = ()
    """Host patterns (lower-cased ``fnmatch`` globs) sent straight upstream, never recorded."""
    normalizers: tuple[re.Pattern[str], ...] = ()
    """Regexes whose matches become ``<norm:N>`` placeholders when comparing bodies."""

    def __post_init__(self) -> None:
        unknown = set(self.match_on) - MATCHABLE_FIELDS
        if unknown:
            allowed = ", ".join(sorted(MATCHABLE_FIELDS))
            raise LLMReplayError(
                f"unknown match_on field(s): {', '.join(sorted(unknown))}; allowed: {allowed}"
            )
        if self.chunk_delay < 0:
            raise LLMReplayError("chunk_delay must be >= 0")

    @classmethod
    def build(
        cls,
        *,
        mode: Mode | str | None = None,
        match_on: Sequence[str] | None = None,
        ignore_fields: Sequence[str] | None = None,
        matcher: Matcher | None = None,
        scrub_headers: Sequence[str] | None = None,
        scrubbers: Sequence[PatternSpec] | None = None,
        scrub_api_keys: bool = True,
        chunk_delay: float = 0.0,
        allow_playback_repeats: bool = False,
        passthrough_hosts: Sequence[str] | None = None,
        normalizers: Sequence[str | re.Pattern[str]] | None = None,
    ) -> ReplayConfig:
        """Build a config from user-facing keyword arguments, applying defaults."""
        from .scrub import Scrubber

        scrubber = Scrubber(
            headers=DEFAULT_SCRUB_HEADERS if scrub_headers is None else tuple(scrub_headers),
            patterns=tuple(scrubbers or ()),
            scrub_api_keys=scrub_api_keys,
        )
        return cls(
            mode=resolve_mode(mode),
            match_on=DEFAULT_MATCH_ON if match_on is None else tuple(match_on),
            ignore_fields=DEFAULT_IGNORE_FIELDS if ignore_fields is None else tuple(ignore_fields),
            matcher=matcher,
            scrubber=scrubber,
            chunk_delay=chunk_delay,
            allow_playback_repeats=allow_playback_repeats,
            passthrough_hosts=resolve_passthrough_hosts(passthrough_hosts),
            normalizers=compile_normalizers(normalizers),
        )

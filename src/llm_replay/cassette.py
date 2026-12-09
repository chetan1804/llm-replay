"""The cassette format: recorded requests and responses stored as one YAML file.

A cassette looks like this::

    version: 1
    interactions:
      - request:
          method: POST
          url: https://api.openai.com/v1/chat/completions
          headers: {content-type: application/json}
          body: |-
            {
              "messages": [...],
              "model": "gpt-4o-mini"
            }
        response:
          status: 200
          headers: {content-type: application/json}
          body: |-
            { ... }
        usage: {model: gpt-4o-mini, input_tokens: 12, output_tokens: 3, total_tokens: 15}
        recorded_at: '2026-01-01T00:00:00+00:00'

Streaming responses store ``stream`` (one entry per Server-Sent Event or NDJSON
line) and ``stream_format`` instead of ``body``.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import tempfile
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

from .errors import CassetteFormatError, CassetteMissError

CASSETTE_VERSION = 1

#: Response headers that describe the wire encoding of the original body. The
#: stored body is already decoded, so these would be wrong on replay.
_HOP_HEADERS = frozenset({"content-encoding", "content-length", "transfer-encoding", "connection"})


class _NotJSON:
    """Sentinel for a body that is not JSON."""

    def __repr__(self) -> str:
        return "NOT_JSON"


NOT_JSON: Any = _NotJSON()


# --------------------------------------------------------------------------- bodies


def encode_body(raw: bytes, *, sort_keys: bool) -> tuple[str | None, str]:
    """Turn raw bytes into ``(text, encoding)`` for the cassette.

    JSON is pretty-printed (with sorted keys for requests, so equal requests look
    equal), other UTF-8 text is kept as is, and anything else becomes base64.
    """
    if not raw:
        return None, "text"
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return base64.b64encode(raw).decode("ascii"), "base64"
    stripped = text.lstrip()
    if stripped[:1] in ("{", "["):
        try:
            parsed = json.loads(text)
        except ValueError:
            return text, "text"
        return json.dumps(parsed, indent=2, sort_keys=sort_keys, ensure_ascii=False), "text"
    return text, "text"


def decode_body(body: str | None, encoding: str) -> bytes:
    """Inverse of :func:`encode_body` (pretty JSON stays pretty: still valid JSON)."""
    if body is None:
        return b""
    if encoding == "base64":
        return base64.b64decode(body)
    return body.encode("utf-8")


def parse_json(body: str | None) -> Any:
    """Parse a stored body as JSON, or return :data:`NOT_JSON`."""
    if body is None:
        return NOT_JSON
    try:
        return json.loads(body)
    except ValueError:
        return NOT_JSON


def normalize_headers(headers: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Lower-case header names; join repeated headers with ``", "``."""
    out: dict[str, str] = {}
    for name, value in headers:
        key = name.lower()
        out[key] = f"{out[key]}, {value}" if key in out else value
    return out


# --------------------------------------------------------------------------- records


@dataclass
class RecordedRequest:
    """A request as stored in (or compared against) a cassette."""

    method: str
    url: str
    headers: dict[str, str] = field(default_factory=dict)
    body: str | None = None
    body_encoding: str = "text"

    @classmethod
    def from_httpx(cls, request: httpx.Request) -> RecordedRequest:
        """Capture an httpx request. Its body must already be read."""
        body, encoding = encode_body(request.content, sort_keys=True)
        return cls(
            method=request.method.upper(),
            url=str(request.url),
            headers=normalize_headers(request.headers.multi_items()),
            body=body,
            body_encoding=encoding,
        )

    @property
    def parsed_url(self) -> httpx.URL:
        return httpx.URL(self.url)

    @property
    def scheme(self) -> str:
        return self.parsed_url.scheme

    @property
    def host(self) -> str:
        """Host and port, lower-cased, e.g. ``localhost:11434``."""
        url = self.parsed_url
        return f"{url.host}:{url.port}" if url.port is not None else url.host

    @property
    def path(self) -> str:
        return self.parsed_url.path

    @property
    def query(self) -> list[tuple[str, str]]:
        return sorted(self.parsed_url.params.multi_items())

    def json(self) -> Any:
        """The body parsed as JSON, or :data:`NOT_JSON`."""
        return parse_json(self.body) if self.body_encoding == "text" else NOT_JSON

    def summary(self) -> str:
        return f"{self.method} {self.url}"

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"method": self.method, "url": self.url, "headers": self.headers}
        if self.body is not None:
            data["body"] = self.body
            if self.body_encoding != "text":
                data["body_encoding"] = self.body_encoding
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RecordedRequest:
        return cls(
            method=str(data["method"]).upper(),
            url=str(data["url"]),
            headers={str(k).lower(): str(v) for k, v in (data.get("headers") or {}).items()},
            body=data.get("body"),
            body_encoding=str(data.get("body_encoding", "text")),
        )


@dataclass
class RecordedResponse:
    """A response as stored in a cassette: either a whole body or a list of stream events."""

    status: int
    headers: dict[str, str] = field(default_factory=dict)
    body: str | None = None
    body_encoding: str = "text"
    stream: list[str] | None = None
    stream_format: str | None = None

    @property
    def is_stream(self) -> bool:
        return self.stream is not None

    def content(self) -> bytes:
        """The full body bytes (for a stream: every event joined)."""
        if self.stream is not None:
            from .streaming import join_events

            return b"".join(join_events(self.stream, self.stream_format or "sse"))
        return decode_body(self.body, self.body_encoding)

    def json(self) -> Any:
        return parse_json(self.body) if self.body_encoding == "text" else NOT_JSON

    def replay_headers(self) -> dict[str, str]:
        """Headers for a replayed response: wire-encoding headers dropped, marker added."""
        headers = {k: v for k, v in self.headers.items() if k not in _HOP_HEADERS}
        headers["x-llm-replay"] = "replayed"
        return headers

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"status": self.status, "headers": self.headers}
        if self.stream is not None:
            data["stream_format"] = self.stream_format or "sse"
            data["stream"] = list(self.stream)
        elif self.body is not None:
            data["body"] = self.body
            if self.body_encoding != "text":
                data["body_encoding"] = self.body_encoding
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RecordedResponse:
        stream = data.get("stream")
        return cls(
            status=int(data["status"]),
            headers={str(k).lower(): str(v) for k, v in (data.get("headers") or {}).items()},
            body=data.get("body"),
            body_encoding=str(data.get("body_encoding", "text")),
            stream=[str(e) for e in stream] if stream is not None else None,
            stream_format=data.get("stream_format") if stream is not None else None,
        )


def strip_hop_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Drop headers that describe the wire encoding of a body we store decoded."""
    return {k: v for k, v in headers.items() if k not in _HOP_HEADERS}


@dataclass
class Usage:
    """Token usage reported by the provider, normalised across APIs."""

    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        if self.model:
            data["model"] = self.model
        data.update(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            total_tokens=self.total_tokens,
        )
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Usage:
        return cls(
            model=data.get("model"),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
        )


def _usage_fields(obj: Mapping[str, Any]) -> tuple[int, int, int] | None:
    """Read (input, output, total) from one usage-like mapping, if it is one."""
    keys_in = ("prompt_tokens", "input_tokens", "prompt_eval_count")
    keys_out = ("completion_tokens", "output_tokens", "eval_count")
    if not any(k in obj for k in (*keys_in, *keys_out, "total_tokens")):
        return None

    def first_int(keys: tuple[str, ...]) -> int:
        for key in keys:
            value = obj.get(key)
            if isinstance(value, int):
                return value
        return 0

    tokens_in, tokens_out = first_int(keys_in), first_int(keys_out)
    total = obj.get("total_tokens")
    return tokens_in, tokens_out, total if isinstance(total, int) else tokens_in + tokens_out


def extract_usage(objects: Iterable[Any], fallback_model: str | None = None) -> Usage | None:
    """Find token usage in response JSON objects (a body, or every stream event).

    Understands OpenAI chat/completions/embeddings/responses, Anthropic messages
    (including ``message_start`` / ``message_delta`` stream events) and Ollama's
    native API. Across stream events, the largest value of each counter wins.
    """
    usage: Usage | None = None
    model: str | None = None
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        holders: list[Mapping[str, Any]] = [obj]
        for nested_key in ("message", "response"):
            nested = obj.get(nested_key)
            if isinstance(nested, dict):
                holders.append(nested)
        for holder in holders:
            if model is None and isinstance(holder.get("model"), str):
                model = holder["model"]
            candidates: list[Mapping[str, Any]] = []
            if isinstance(holder.get("usage"), dict):
                candidates.append(holder["usage"])
            if "eval_count" in holder or "prompt_eval_count" in holder:
                candidates.append(holder)
            for candidate in candidates:
                found = _usage_fields(candidate)
                if found is None:
                    continue
                usage = usage or Usage()
                usage.input_tokens = max(usage.input_tokens, found[0])
                usage.output_tokens = max(usage.output_tokens, found[1])
                usage.total_tokens = max(
                    usage.total_tokens, found[2], usage.input_tokens + usage.output_tokens
                )
    if usage is not None:
        usage.model = model or fallback_model
    return usage


@dataclass
class Interaction:
    """One request and the response that was recorded for it."""

    request: RecordedRequest
    response: RecordedResponse
    usage: Usage | None = None
    recorded_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "request": self.request.to_dict(),
            "response": self.response.to_dict(),
        }
        if self.usage is not None:
            data["usage"] = self.usage.to_dict()
        data["recorded_at"] = self.recorded_at
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Interaction:
        usage = data.get("usage")
        return cls(
            request=RecordedRequest.from_dict(data["request"]),
            response=RecordedResponse.from_dict(data["response"]),
            usage=Usage.from_dict(usage) if isinstance(usage, dict) else None,
            recorded_at=str(data.get("recorded_at", "")),
        )


# --------------------------------------------------------------------------- YAML


class _Dumper(yaml.SafeDumper):
    """Readable YAML: block literals for multi-line strings, indented lists."""

    def increase_indent(self, flow: bool = False, indentless: bool = False) -> None:
        super().increase_indent(flow, False)


def _represent_str(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
    if "\n" in value:
        return dumper.represent_scalar("tag:yaml.org,2002:str", value, style="|")
    return dumper.represent_scalar("tag:yaml.org,2002:str", value)


_Dumper.add_representer(str, _represent_str)

_Loader: type[yaml.SafeLoader] = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


# --------------------------------------------------------------------------- cassette

_PATH_LOCKS: dict[str, threading.RLock] = {}
_PATH_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.RLock:
    key = os.path.normcase(str(path.resolve()))
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = _PATH_LOCKS[key] = threading.RLock()
        return lock


class Cassette:
    """A cassette file plus the playback state of the session using it.

    All methods are safe to call from several threads and from several asyncio
    tasks: state changes happen under a lock and never await while holding it.
    Writes go to a temporary file that atomically replaces the cassette.
    """

    def __init__(self, path: str | os.PathLike[str], interactions: list[Interaction] | None = None):
        self.path = Path(path)
        self.interactions: list[Interaction] = list(interactions or [])
        self._lock = _lock_for(self.path)
        self._played: set[int] = set()
        self._discard_on_write = False
        self.recorded = 0
        self.replayed = 0
        #: Errors raised for requests with no recorded match during this session.
        self.misses: list[CassetteMissError] = []

    # -- loading and saving ------------------------------------------------

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Cassette:
        """Load a cassette, or return an empty one if the file does not exist."""
        path = Path(path)
        if not path.exists():
            return cls(path)
        try:
            data = yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader)
        except yaml.YAMLError as exc:
            raise CassetteFormatError(f"{path}: not valid YAML: {exc}") from exc
        return cls.from_dict(data, path)

    @classmethod
    def from_dict(cls, data: Any, path: str | os.PathLike[str]) -> Cassette:
        if data is None:
            return cls(path)
        if not isinstance(data, dict) or "interactions" not in data:
            raise CassetteFormatError(f"{path}: not a llm-replay cassette")
        version = data.get("version")
        if version != CASSETTE_VERSION:
            raise CassetteFormatError(
                f"{path}: cassette version {version!r} is not supported "
                f"(this llm-replay reads version {CASSETTE_VERSION})"
            )
        try:
            interactions = [Interaction.from_dict(i) for i in data["interactions"] or []]
        except (KeyError, TypeError, ValueError) as exc:
            raise CassetteFormatError(f"{path}: malformed interaction: {exc!r}") from exc
        return cls(path, interactions)

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "version": CASSETTE_VERSION,
                "interactions": [i.to_dict() for i in self.interactions],
            }

    def dumps(self) -> str:
        """The cassette as YAML text."""
        return yaml.dump(
            self.to_dict(),
            Dumper=_Dumper,
            sort_keys=False,
            allow_unicode=True,
            width=100_000,
            default_flow_style=False,
        )

    def save(self) -> None:
        """Write the cassette atomically (temp file + rename)."""
        with self._lock:
            text = self.dumps()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(
                prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                    handle.write(text)
                Path(tmp).replace(self.path)
            except BaseException:
                with contextlib.suppress(OSError):
                    Path(tmp).unlink()
                raise

    # -- session state -----------------------------------------------------

    def discard_on_write(self) -> None:
        """Record mode: the first recorded interaction replaces the whole file."""
        with self._lock:
            self._discard_on_write = True

    def find(
        self, predicate: Callable[[Interaction], bool], *, allow_repeats: bool = False
    ) -> Interaction | None:
        """Return the first unplayed interaction matching ``predicate`` and mark it played.

        Identical requests therefore replay in recorded order. With
        ``allow_repeats``, once every match has played the last one is reused.
        """
        with self._lock:
            if self._discard_on_write:
                return None
            last_played: Interaction | None = None
            for index, interaction in enumerate(self.interactions):
                if not predicate(interaction):
                    continue
                if index not in self._played:
                    self._played.add(index)
                    self.replayed += 1
                    return interaction
                last_played = interaction
            if allow_repeats and last_played is not None:
                self.replayed += 1
                return last_played
            return None

    def has_unplayed_match(self, predicate: Callable[[Interaction], bool]) -> bool:
        with self._lock:
            return any(
                predicate(i) for n, i in enumerate(self.interactions) if n not in self._played
            )

    def add(self, interaction: Interaction) -> None:
        """Append a newly recorded interaction (counted as played) and save."""
        with self._lock:
            if self._discard_on_write:
                self.interactions.clear()
                self._played.clear()
                self._discard_on_write = False
            self.interactions.append(interaction)
            self._played.add(len(self.interactions) - 1)
            self.recorded += 1
            self.save()

    @property
    def play_count(self) -> int:
        """How many interactions this session has replayed."""
        return self.replayed

    @property
    def all_played(self) -> bool:
        with self._lock:
            return len(self._played) >= len(self.interactions)

    def __len__(self) -> int:
        return len(self.interactions)

    def __repr__(self) -> str:
        return f"Cassette({str(self.path)!r}, interactions={len(self.interactions)})"

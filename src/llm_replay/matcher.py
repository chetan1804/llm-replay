"""Decide whether a live request matches a recorded one, and explain why not."""

from __future__ import annotations

import copy
import difflib
import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .cassette import NOT_JSON, Interaction, RecordedRequest
from .config import DEFAULT_IGNORE_FIELDS, DEFAULT_MATCH_ON, Matcher

#: Headers that change between runs or machines: not stored, not matched.
VOLATILE_HEADERS = frozenset(
    {
        "user-agent",
        "content-length",
        "accept-encoding",
        "connection",
        "host",
        "idempotency-key",
        "x-request-id",
        "traceparent",
        "tracestate",
    }
)
_VOLATILE_HEADER_PREFIXES = ("x-stainless-",)

_MAX_DIFF_LINES = 80

#: Strings longer than this are shortened in miss diffs (display only).
_MAX_RENDERED_STRING = 512
_RENDERED_PREFIX = 64

#: A UUID in its usual 8-4-4-4-12 hex form, any case.
UUID_PATTERN = r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"

#: An ISO 8601 date and time, with optional seconds, fraction and UTC offset.
ISO_DATETIME_PATTERN = (
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?"
)

#: A generated tool call id such as LiteLLM's ``call_<uuid4>``.
TOOL_CALL_ID_PATTERN = r"call_[A-Za-z0-9_\-]{8,}"


@dataclass(frozen=True)
class _IgnoreRule:
    path: tuple[str, ...]
    only_null: bool

    @classmethod
    def parse(cls, spec: str) -> _IgnoreRule:
        only_null = False
        name = spec.strip()
        if name.endswith("=null"):
            name, only_null = name[: -len("=null")], True
        return cls(tuple(part for part in name.split(".") if part), only_null)

    def apply(self, obj: Any) -> None:
        if not self.path:
            return
        *parents, leaf = self.path
        target = obj
        for part in parents:
            if not isinstance(target, dict) or part not in target:
                return
            target = target[part]
        if isinstance(target, dict) and leaf in target:
            if self.only_null and target[leaf] is not None:
                return
            del target[leaf]


def is_volatile_header(name: str) -> bool:
    """Headers that differ between machines and runs: never stored, never matched."""
    name = name.lower()
    return name in VOLATILE_HEADERS or name.startswith(_VOLATILE_HEADER_PREFIXES)


def _filter_headers(headers: dict[str, str]) -> dict[str, str]:
    return {name: value for name, value in headers.items() if not is_volatile_header(name)}


class _Normalizer:
    """Replaces regex matches with ``<norm:N>``: one number per distinct value.

    Numbers are given in order of first appearance across one request body,
    shared by all patterns, so ``a, b, a`` becomes ``<norm:1>, <norm:2>, <norm:1>``.
    """

    def __init__(self, patterns: Sequence[re.Pattern[str]]) -> None:
        self.patterns = patterns
        self.seen: dict[str, int] = {}

    def text(self, text: str) -> str:
        out: list[str] = []
        pos = 0
        while pos <= len(text):
            # The leftmost match of any pattern wins; on a tie, the earlier pattern.
            best: re.Match[str] | None = None
            for pattern in self.patterns:
                found = pattern.search(text, pos)
                if found is not None and (best is None or found.start() < best.start()):
                    best = found
            if best is None:
                break
            out.append(text[pos : best.start()])
            value = best.group(0)
            if value:
                number = self.seen.setdefault(value, len(self.seen) + 1)
                out.append(f"<norm:{number}>")
                pos = best.end()
            else:  # an empty match: keep one character and move on
                out.append(text[best.start() : best.start() + 1])
                pos = best.start() + 1
        out.append(text[pos:])
        return "".join(out)

    def walk(self, obj: Any) -> Any:
        """Normalise every string value; object keys are visited in sorted order."""
        if isinstance(obj, str):
            return self.text(obj)
        if isinstance(obj, list):
            return [self.walk(item) for item in obj]
        if isinstance(obj, dict):
            return {key: self.walk(obj[key]) for key in sorted(obj)}
        return obj


def _compact(value: Any) -> Any:
    """Shorten long strings for display: prefix, length and a sha256 prefix."""
    if isinstance(value, str):
        if len(value) <= _MAX_RENDERED_STRING:
            return value
        digest = hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()[:12]
        return f"{value[:_RENDERED_PREFIX]}…[{len(value)} chars, sha256:{digest}]"
    if isinstance(value, list):
        return [_compact(item) for item in value]
    if isinstance(value, dict):
        return {key: _compact(item) for key, item in value.items()}
    return value


class RequestMatcher:
    """Compares requests on the attributes in ``match_on``.

    ``body`` compares JSON bodies structurally (key order never matters) after
    removing ``ignore_fields``; non-JSON bodies compare as text. A custom
    ``matcher`` callable must also return True for a match; pass
    ``match_on=()`` to rely on it alone.

    ``normalizers`` are regexes applied to both bodies, only for comparing:
    every distinct matched value becomes ``<norm:1>``, ``<norm:2>``... in order
    of first appearance, so variable ids match when they line up the same way.
    """

    def __init__(
        self,
        match_on: Sequence[str] = DEFAULT_MATCH_ON,
        ignore_fields: Sequence[str] = DEFAULT_IGNORE_FIELDS,
        matcher: Matcher | None = None,
        normalizers: Sequence[str | re.Pattern[str]] = (),
    ) -> None:
        self.match_on = tuple(match_on)
        self.ignore_rules = tuple(_IgnoreRule.parse(f) for f in ignore_fields)
        self.custom = matcher
        self.normalizers = tuple(
            p if isinstance(p, re.Pattern) else re.compile(p) for p in normalizers
        )

    # -- normalisation -----------------------------------------------------

    def normalized_body(self, request: RecordedRequest) -> Any:
        """The body as compared: JSON with ignored fields removed, or raw text.

        Then ``normalizers`` replace variable values with ``<norm:N>`` placeholders.
        """
        parsed = request.json()
        if parsed is NOT_JSON:
            text = request.body or ""
            return _Normalizer(self.normalizers).text(text) if self.normalizers else text
        parsed = copy.deepcopy(parsed)
        for rule in self.ignore_rules:
            rule.apply(parsed)
        if self.normalizers:
            parsed = _Normalizer(self.normalizers).walk(parsed)
        return parsed

    def value(self, request: RecordedRequest, field: str) -> Any:
        """The normalised value of one ``match_on`` attribute."""
        if field == "method":
            return request.method.upper()
        if field == "scheme":
            return request.scheme
        if field == "host":
            return request.host.lower()
        if field == "path":
            return request.path
        if field == "query":
            return request.query
        if field == "headers":
            return _filter_headers(request.headers)
        if field == "body":
            return self.normalized_body(request)
        raise ValueError(f"unknown match field {field!r}")

    # -- matching ----------------------------------------------------------

    def mismatched_fields(self, live: RecordedRequest, recorded: RecordedRequest) -> list[str]:
        """The ``match_on`` attributes that differ (plus ``custom matcher`` if it says no)."""
        fields = [f for f in self.match_on if self.value(live, f) != self.value(recorded, f)]
        if self.custom is not None and not self.custom(live, recorded):
            fields.append("custom matcher")
        return fields

    def matches(self, live: RecordedRequest, recorded: RecordedRequest) -> bool:
        for field in self.match_on:
            if self.value(live, field) != self.value(recorded, field):
                return False
        return self.custom is None or bool(self.custom(live, recorded))

    # -- explaining misses -------------------------------------------------

    def closest(
        self, live: RecordedRequest, interactions: Sequence[Interaction]
    ) -> tuple[int, Interaction] | None:
        """The recorded interaction most similar to ``live`` (by fields, then by text)."""
        best: tuple[float, int] | None = None
        live_text = self._render(live)
        for index, interaction in enumerate(interactions):
            recorded = interaction.request
            same = len(self.match_on) - len(
                [f for f in self.match_on if self.value(live, f) != self.value(recorded, f)]
            )
            ratio = difflib.SequenceMatcher(None, live_text, self._render(recorded)).ratio()
            score = same + ratio
            if best is None or score > best[0]:
                best = (score, index)
        if best is None:
            return None
        return best[1], interactions[best[1]]

    def _render(self, request: RecordedRequest) -> str:
        lines = [f"{request.method.upper()} {request.url}"]
        if "headers" in self.match_on:
            lines += [f"{k}: {v}" for k, v in sorted(_filter_headers(request.headers).items())]
        body = _compact(self.normalized_body(request))
        if isinstance(body, str):
            lines.append(body)
        else:
            lines.append(json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False))
        return "\n".join(lines)

    def diff(self, live: RecordedRequest, recorded: RecordedRequest) -> str:
        """A unified diff of the recorded request (``-``) against the live one (``+``)."""
        lines = list(
            difflib.unified_diff(
                self._render(recorded).splitlines(),
                self._render(live).splitlines(),
                fromfile="recorded",
                tofile="live",
                lineterm="",
            )
        )
        if len(lines) > _MAX_DIFF_LINES:
            hidden = len(lines) - _MAX_DIFF_LINES
            lines = [*lines[:_MAX_DIFF_LINES], f"... ({hidden} more diff lines)"]
        return "\n".join(lines)

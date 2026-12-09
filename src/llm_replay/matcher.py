"""Decide whether a live request matches a recorded one, and explain why not."""

from __future__ import annotations

import copy
import difflib
import json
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


class RequestMatcher:
    """Compares requests on the attributes in ``match_on``.

    ``body`` compares JSON bodies structurally (key order never matters) after
    removing ``ignore_fields``; non-JSON bodies compare as text. A custom
    ``matcher`` callable must also return True for a match; pass
    ``match_on=()`` to rely on it alone.
    """

    def __init__(
        self,
        match_on: Sequence[str] = DEFAULT_MATCH_ON,
        ignore_fields: Sequence[str] = DEFAULT_IGNORE_FIELDS,
        matcher: Matcher | None = None,
    ) -> None:
        self.match_on = tuple(match_on)
        self.ignore_rules = tuple(_IgnoreRule.parse(f) for f in ignore_fields)
        self.custom = matcher

    # -- normalisation -----------------------------------------------------

    def normalized_body(self, request: RecordedRequest) -> Any:
        """The body as compared: JSON with ignored fields removed, or raw text."""
        parsed = request.json()
        if parsed is NOT_JSON:
            return request.body or ""
        parsed = copy.deepcopy(parsed)
        for rule in self.ignore_rules:
            rule.apply(parsed)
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
        body = self.normalized_body(request)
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

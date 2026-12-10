"""Remove secrets before anything is written to disk.

Scrubbing happens on the copy that goes into the cassette (and on the live
request before matching, so both sides are compared in the same form). The
response handed back to your code while recording is never modified.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace

import httpx

from .cassette import RecordedRequest, RecordedResponse
from .config import DEFAULT_SCRUB_HEADERS, DEFAULT_SCRUB_QUERY_PARAMS

REDACTED = "REDACTED"

#: Built-in patterns for well-known API key shapes, applied to bodies, URLs and
#: the values of headers that are kept. Disable with ``scrub_api_keys=False``.
API_KEY_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"sk-ant-[A-Za-z0-9_\-]{10,}", "sk-ant-REDACTED"),
    (r"sk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{16,}", "sk-REDACTED"),
    (r"AIza[0-9A-Za-z_\-]{35}", "AIza-REDACTED"),
    (r"gsk_[A-Za-z0-9]{20,}", "gsk_REDACTED"),
    (r"hf_[A-Za-z0-9]{20,}", "hf_REDACTED"),
    (r"xai-[A-Za-z0-9]{20,}", "xai-REDACTED"),
    (r"(?i)\bbearer\s+[A-Za-z0-9._~+/\-]{16,}=*", "Bearer REDACTED"),
    (r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b", "AKIA-REDACTED"),
)

PatternSpec = tuple["str | re.Pattern[str]", str]


@dataclass(frozen=True)
class Scrubber:
    """What to remove from requests and responses before they are saved.

    Args:
        headers: Header names (case-insensitive) dropped entirely.
        patterns: Extra ``(regex, replacement)`` pairs applied to bodies, URLs,
            stream events and kept header values.
        query_params: Query parameters whose values become ``REDACTED``.
        scrub_api_keys: Also apply :data:`API_KEY_PATTERNS`.
    """

    headers: tuple[str, ...] = DEFAULT_SCRUB_HEADERS
    patterns: tuple[PatternSpec, ...] = ()
    query_params: tuple[str, ...] = DEFAULT_SCRUB_QUERY_PARAMS
    scrub_api_keys: bool = True
    _compiled: tuple[tuple[re.Pattern[str], str], ...] = field(
        init=False, repr=False, compare=False
    )
    _header_names: frozenset[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        specs: list[PatternSpec] = list(API_KEY_PATTERNS) if self.scrub_api_keys else []
        specs.extend(self.patterns)
        compiled = tuple(
            (p if isinstance(p, re.Pattern) else re.compile(p), repl) for p, repl in specs
        )
        object.__setattr__(self, "_compiled", compiled)
        object.__setattr__(self, "_header_names", frozenset(h.lower() for h in self.headers))

    def scrub_text(self, text: str) -> str:
        for pattern, replacement in self._compiled:
            text = pattern.sub(replacement, text)
        return text

    def scrub_headers(self, headers: Mapping[str, str]) -> dict[str, str]:
        return {
            name: self.scrub_text(value)
            for name, value in headers.items()
            if name.lower() not in self._header_names
        }

    def scrub_url(self, url: str) -> str:
        parsed = httpx.URL(url)
        if self.query_params and parsed.query:
            secret = {p.lower() for p in self.query_params}
            items = [
                (k, REDACTED if k.lower() in secret else v) for k, v in parsed.params.multi_items()
            ]
            parsed = parsed.copy_with(params=items)
        return self.scrub_text(str(parsed))

    def _scrub_body(self, body: str | None, encoding: str) -> str | None:
        if body is None or encoding != "text":
            return body
        return self.scrub_text(body)

    def scrub_request(self, request: RecordedRequest) -> RecordedRequest:
        return replace(
            request,
            url=self.scrub_url(request.url),
            headers=self.scrub_headers(request.headers),
            body=self._scrub_body(request.body, request.body_encoding),
        )

    def scrub_response(self, response: RecordedResponse) -> RecordedResponse:
        return replace(
            response,
            headers=self.scrub_headers(response.headers),
            body=self._scrub_body(response.body, response.body_encoding),
            stream=self.scrub_events(response.stream) if response.stream is not None else None,
        )

    def scrub_events(self, events: Iterable[str]) -> list[str]:
        return [self.scrub_text(event) for event in events]

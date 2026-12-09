"""Exceptions raised by llm-replay."""

from __future__ import annotations


class LLMReplayError(Exception):
    """Base class for every llm-replay error."""


class CassetteFormatError(LLMReplayError):
    """A cassette file exists but cannot be read as a llm-replay cassette."""


class CassetteMissError(LLMReplayError):
    """No recorded interaction matches a request and the mode forbids calling upstream.

    The message names the cassette, the live request and, when the cassette has
    any interactions, a diff against the closest recorded request.
    """

    def __init__(self, message: str, *, cassette_path: str = "", request_summary: str = "") -> None:
        super().__init__(message)
        self.cassette_path = cassette_path
        self.request_summary = request_summary

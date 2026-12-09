"""Streaming responses: capture Server-Sent Events / NDJSON, replay them as real streams.

While recording, the upstream stream is passed through to your code chunk by
chunk (so streaming code sees tokens as they arrive) and copied on the side.
When the stream finishes or is closed, the copy is split into events and saved.
On replay each event is yielded as its own chunk, optionally with a delay.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Mapping
from types import ModuleType
from typing import Any, NamedTuple

import httpx

SSE = "sse"
NDJSON = "ndjson"

_NDJSON_TYPES = ("application/x-ndjson", "application/ndjson", "application/jsonl")


def detect_stream_format(headers: Mapping[str, str]) -> str | None:
    """``"sse"`` for ``text/event-stream``, ``"ndjson"`` for NDJSON, else None."""
    content_type = headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type == "text/event-stream":
        return SSE
    if content_type in _NDJSON_TYPES:
        return NDJSON
    return None


def split_events(raw: bytes, stream_format: str) -> list[str]:
    """Split a whole stream body into events (SSE) or lines (NDJSON)."""
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    if stream_format == NDJSON:
        return [line for line in text.split("\n") if line.strip()]
    return [event for event in text.split("\n\n") if event.strip()]


def join_events(events: Iterable[str], stream_format: str) -> list[bytes]:
    """The wire chunks for a list of events, one chunk per event."""
    terminator = "\n" if stream_format == NDJSON else "\n\n"
    return [f"{event}{terminator}".encode() for event in events]


def event_payloads(events: Iterable[str], stream_format: str) -> Iterator[Any]:
    """Every JSON payload in the stream (SSE ``data:`` lines or NDJSON lines)."""
    for event in events:
        lines = [event] if stream_format == NDJSON else event.split("\n")
        for line in lines:
            if stream_format == SSE:
                if not line.startswith("data:"):
                    continue
                line = line[len("data:") :]
            try:
                yield json.loads(line)
            except ValueError:
                continue


class ReplayStream(httpx.SyncByteStream):
    """Yields recorded chunks one at a time, sleeping ``delay`` seconds between them."""

    def __init__(self, chunks: list[bytes], delay: float = 0.0) -> None:
        self._chunks = chunks
        self._delay = delay

    def __iter__(self) -> Iterator[bytes]:
        for index, chunk in enumerate(self._chunks):
            if index and self._delay:
                time.sleep(self._delay)
            yield chunk


class AsyncReplayStream(httpx.AsyncByteStream):
    """Async twin of :class:`ReplayStream` (uses ``asyncio.sleep``)."""

    def __init__(self, chunks: list[bytes], delay: float = 0.0) -> None:
        self._chunks = chunks
        self._delay = delay

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for index, chunk in enumerate(self._chunks):
            if index and self._delay:
                await asyncio.sleep(self._delay)
            yield chunk


class RecordingStream(httpx.SyncByteStream):
    """Passes an upstream response through while keeping a copy.

    ``on_complete`` receives the whole decoded body once the stream has been
    read to the end. If your code closes the stream early, the rest is read
    on close so the cassette always holds a complete, replayable stream.
    """

    def __init__(self, upstream: Any, on_complete: Callable[[bytes], None]) -> None:
        self._upstream: httpx.Response = upstream
        self._on_complete = on_complete
        self._buffer = bytearray()
        self._iterator: Iterator[bytes] | None = None
        self._finished = False

    def _chunks(self) -> Iterator[bytes]:
        if self._iterator is None:
            self._iterator = self._upstream.iter_bytes()
        return self._iterator

    def __iter__(self) -> Iterator[bytes]:
        try:
            for chunk in self._chunks():
                self._buffer.extend(chunk)
                yield chunk
        except Exception:
            self._finished = True  # an incomplete stream is never recorded
            raise
        self._finish()

    def close(self) -> None:
        try:
            if not self._finished:
                try:
                    for chunk in self._chunks():
                        self._buffer.extend(chunk)
                except Exception:
                    self._finished = True
                    raise
                self._finish()
        finally:
            self._upstream.close()

    def _finish(self) -> None:
        if not self._finished:
            self._finished = True
            self._on_complete(bytes(self._buffer))


class AsyncRecordingStream(httpx.AsyncByteStream):
    """Async twin of :class:`RecordingStream`."""

    def __init__(self, upstream: Any, on_complete: Callable[[bytes], None]) -> None:
        self._upstream: httpx.Response = upstream
        self._on_complete = on_complete
        self._buffer = bytearray()
        self._iterator: AsyncIterator[bytes] | None = None
        self._finished = False

    def _chunks(self) -> AsyncIterator[bytes]:
        if self._iterator is None:
            self._iterator = self._upstream.aiter_bytes()
        return self._iterator

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._chunks():
                self._buffer.extend(chunk)
                yield chunk
        except Exception:
            self._finished = True  # an incomplete stream is never recorded
            raise
        self._finish()

    async def aclose(self) -> None:
        try:
            if not self._finished:
                try:
                    async for chunk in self._chunks():
                        self._buffer.extend(chunk)
                except Exception:
                    self._finished = True
                    raise
                self._finish()
        finally:
            await self._upstream.aclose()

    def _finish(self) -> None:
        if not self._finished:
            self._finished = True
            self._on_complete(bytes(self._buffer))


class StreamClasses(NamedTuple):
    """The stream classes to use for one httpx-like library."""

    replay: type[ReplayStream]
    async_replay: type[AsyncReplayStream]
    recording: type[RecordingStream]
    async_recording: type[AsyncRecordingStream]


_STREAM_CLASSES: dict[str, StreamClasses] = {}


def stream_classes(flavor: ModuleType) -> StreamClasses:
    """Stream classes that also subclass ``flavor``'s byte-stream base classes.

    ``httpx2`` clients check ``isinstance(response.stream, httpx2.SyncByteStream)``,
    so for a non-httpx library each class gets a subclass that adds its bases.
    """
    if flavor is httpx:
        return StreamClasses(ReplayStream, AsyncReplayStream, RecordingStream, AsyncRecordingStream)
    cached = _STREAM_CLASSES.get(flavor.__name__)
    if cached is None:
        sync_base, async_base = flavor.SyncByteStream, flavor.AsyncByteStream
        cached = _STREAM_CLASSES[flavor.__name__] = StreamClasses(
            type("ReplayStream", (ReplayStream, sync_base), {}),
            type("AsyncReplayStream", (AsyncReplayStream, async_base), {}),
            type("RecordingStream", (RecordingStream, sync_base), {}),
            type("AsyncRecordingStream", (AsyncRecordingStream, async_base), {}),
        )
    return cached

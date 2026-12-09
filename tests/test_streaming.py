"""Recording and replaying streamed responses (SSE and NDJSON), sync and async."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx
import pytest
from fakes import ANTHROPIC_MODEL, ANTHROPIC_URL, OPENAI_URL, FakeLLM, chat_body
from localserver import sse_server

from llm_replay import Cassette, replay
from llm_replay.streaming import detect_stream_format, event_payloads, join_events, split_events


def _stream_text(client: httpx.Client, url: str, body: dict[str, object]) -> list[str]:
    with client.stream("POST", url, json=body) as response:
        return [line for line in response.iter_lines() if line]


def test_openai_sse_round_trip(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport)
    body = chat_body(stream=True, stream_options={"include_usage": True})
    with replay("sse", cassette_dir=cassette_dir):
        recorded = _stream_text(client, OPENAI_URL, body)
    with replay("sse", cassette_dir=cassette_dir, mode="replay"):
        replayed = _stream_text(client, OPENAI_URL, body)
    assert replayed == recorded
    assert recorded[-1] == "data: [DONE]"
    assert len(fake.calls) == 1

    interaction = Cassette.load(cassette_dir / "sse.yaml").interactions[0]
    assert interaction.response.stream_format == "sse"
    assert interaction.response.stream is not None
    assert interaction.response.stream[-1] == "data: [DONE]"
    assert interaction.usage is not None
    assert interaction.usage.total_tokens == 18
    assert interaction.usage.model == "gpt-4o-mini"


def test_replayed_stream_yields_one_chunk_per_event(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport)
    body = chat_body(stream=True)
    with replay("chunks", cassette_dir=cassette_dir):
        _stream_text(client, OPENAI_URL, body)
    events = Cassette.load(cassette_dir / "chunks.yaml").interactions[0].response.stream
    assert events is not None
    with (
        replay("chunks", cassette_dir=cassette_dir, mode="replay"),
        client.stream("POST", OPENAI_URL, json=body) as response,
    ):
        chunks = list(response.iter_raw())
    assert len(chunks) == len(events)
    assert response.headers["content-type"] == "text/event-stream"


def test_anthropic_named_events(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport)
    body = {"model": ANTHROPIC_MODEL, "max_tokens": 10, "stream": True, "messages": []}
    with replay("anthropic", cassette_dir=cassette_dir):
        recorded = _stream_text(client, ANTHROPIC_URL, body)
    with replay("anthropic", cassette_dir=cassette_dir, mode="replay"):
        assert _stream_text(client, ANTHROPIC_URL, body) == recorded
    interaction = Cassette.load(cassette_dir / "anthropic.yaml").interactions[0]
    assert interaction.response.stream is not None
    assert interaction.response.stream[0].startswith("event: message_start\ndata: ")
    assert interaction.usage is not None
    assert (interaction.usage.input_tokens, interaction.usage.output_tokens) == (20, 9)


def test_ollama_ndjson(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport)
    url = "http://localhost:11434/api/chat"
    body = {"model": "llama3.2", "messages": [], "stream": True}
    with replay("ndjson", cassette_dir=cassette_dir):
        recorded = _stream_text(client, url, body)
    with replay("ndjson", cassette_dir=cassette_dir, mode="replay"):
        assert _stream_text(client, url, body) == recorded
    interaction = Cassette.load(cassette_dir / "ndjson.yaml").interactions[0]
    assert interaction.response.stream_format == "ndjson"
    assert interaction.usage is not None
    assert interaction.usage.total_tokens == 9


def test_chunk_delay(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport)
    body = chat_body(stream=True)
    with replay("delay", cassette_dir=cassette_dir):
        events = len(_stream_text(client, OPENAI_URL, body))
    start = time.perf_counter()
    with replay("delay", cassette_dir=cassette_dir, mode="replay", chunk_delay=0.02):
        _stream_text(client, OPENAI_URL, body)
    assert time.perf_counter() - start >= 0.02 * (events - 1) * 0.9


def test_closing_early_still_records_the_whole_stream(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport)
    body = chat_body(stream=True)
    with (
        replay("early", cassette_dir=cassette_dir),
        client.stream("POST", OPENAI_URL, json=body) as response,
    ):
        first = next(response.iter_lines())
    assert first.startswith("data: ")
    events = Cassette.load(cassette_dir / "early.yaml").interactions[0].response.stream
    assert events is not None
    assert events[-1] == "data: [DONE]"


def test_upstream_failure_mid_stream_records_nothing(cassette_dir: Path) -> None:
    def broken() -> Iterator[bytes]:
        yield b"data: {}\n\n"
        raise httpx.ReadError("connection reset")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=broken())

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with replay("broken", cassette_dir=cassette_dir), pytest.raises(httpx.ReadError):
        _stream_text(client, OPENAI_URL, chat_body(stream=True))
    assert not (cassette_dir / "broken.yaml").exists()


async def test_async_upstream_failure_mid_stream_records_nothing(cassette_dir: Path) -> None:
    async def broken() -> AsyncIterator[bytes]:
        yield b"data: {}\n\n"
        raise httpx.ReadError("connection reset")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=broken())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        async with replay("abroken", cassette_dir=cassette_dir):
            with pytest.raises(httpx.ReadError):
                async with client.stream("POST", OPENAI_URL, json=chat_body(stream=True)) as r:
                    async for _ in r.aiter_bytes():
                        pass
    assert not (cassette_dir / "abroken.yaml").exists()


def test_upstream_failure_while_draining_records_nothing(cassette_dir: Path) -> None:
    def broken() -> Iterator[bytes]:
        yield b"data: {}\n\n"
        raise httpx.ReadError("connection reset")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=broken())

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with replay("drain", cassette_dir=cassette_dir), pytest.raises(httpx.ReadError):
        with client.stream("POST", OPENAI_URL, json=chat_body(stream=True)) as response:
            next(response.iter_raw())
    assert not (cassette_dir / "drain.yaml").exists()


def test_recording_passes_chunks_through_over_a_real_socket(cassette_dir: Path) -> None:
    with sse_server() as (base_url, state), httpx.Client(trust_env=False) as client:
        body = {"wait_for_client": True, "words": ["alpha", "beta"]}
        with (
            replay("socket", cassette_dir=cassette_dir),
            client.stream("POST", f"{base_url}/v1/chat/completions", json=body) as response,
        ):
            lines = response.iter_lines()
            assert "alpha" in next(lines)
            state.gate.set()  # only now may the server send the rest
            rest = [line for line in lines if line]
        assert state.gate_opened_in_time is True
        assert rest[-1] == "data: [DONE]"

        with replay("socket", cassette_dir=cassette_dir, mode="replay"):
            replayed = _stream_text(client, f"{base_url}/v1/chat/completions", body)
        assert replayed[-1] == "data: [DONE]"
        assert state.requests == 1


async def test_async_stream_round_trip(fake: FakeLLM, cassette_dir: Path) -> None:
    body = chat_body(stream=True)
    async with httpx.AsyncClient(transport=fake.transport) as client:
        async with replay("async-sse", cassette_dir=cassette_dir):
            async with client.stream("POST", OPENAI_URL, json=body) as response:
                recorded = [line async for line in response.aiter_lines() if line]
        start = time.perf_counter()
        async with replay("async-sse", cassette_dir=cassette_dir, mode="replay", chunk_delay=0.01):
            async with client.stream("POST", OPENAI_URL, json=body) as response:
                replayed = [line async for line in response.aiter_lines() if line]
        assert time.perf_counter() - start >= 0.01 * (len(recorded) - 1) * 0.9
    assert replayed == recorded
    assert len(fake.calls) == 1


async def test_async_early_close_records_whole_stream(fake: FakeLLM, cassette_dir: Path) -> None:
    async with httpx.AsyncClient(transport=fake.transport) as client:
        async with replay("async-early", cassette_dir=cassette_dir):
            async with client.stream("POST", OPENAI_URL, json=chat_body(stream=True)) as response:
                async for _ in response.aiter_lines():
                    break
    events = Cassette.load(cassette_dir / "async-early.yaml").interactions[0].response.stream
    assert events is not None
    assert events[-1] == "data: [DONE]"


async def test_async_real_socket(cassette_dir: Path) -> None:
    with sse_server() as (base_url, state):
        async with httpx.AsyncClient(trust_env=False) as client:
            async with replay("async-socket", cassette_dir=cassette_dir):
                response = await client.post(f"{base_url}/v1/chat/completions", json={})
            async with replay("async-socket", cassette_dir=cassette_dir, mode="replay"):
                again = await client.post(f"{base_url}/v1/chat/completions", json={})
    assert again.text == response.text
    assert state.requests == 1


def test_helpers() -> None:
    assert detect_stream_format({"content-type": "text/event-stream; charset=utf-8"}) == "sse"
    assert detect_stream_format({"content-type": "application/x-ndjson"}) == "ndjson"
    assert detect_stream_format({"content-type": "application/json"}) is None
    assert detect_stream_format({}) is None
    raw = b'event: a\r\ndata: {"x": 1}\r\n\r\n: comment\r\n\r\ndata: [DONE]\r\n\r\n'
    events = split_events(raw, "sse")
    assert events == ['event: a\ndata: {"x": 1}', ": comment", "data: [DONE]"]
    assert list(event_payloads(events, "sse")) == [{"x": 1}]
    assert split_events(b'{"a":1}\n\n{"b":2}\n', "ndjson") == ['{"a":1}', '{"b":2}']
    assert list(event_payloads(['{"a":1}', "oops"], "ndjson")) == [{"a": 1}]
    assert join_events(["a"], "ndjson") == [b"a\n"]
    assert b"".join(join_events(events, "sse")).count(b"\n\n") == 3
    assert json.loads('{"x": 1}') == {"x": 1}

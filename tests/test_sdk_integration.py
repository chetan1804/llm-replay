"""The real OpenAI and Anthropic SDK clients, pointed at a fake upstream.

No test here reaches the network: recording goes to ``FakeLLM`` through a
``MockTransport``, and replay never calls upstream at all. Recent SDKs send
through ``httpx2`` (an httpx fork with the same API) and refuse plain httpx
clients, so each SDK gets a client of the library it is built on.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import anthropic
import httpx
import openai
import pytest
from fakes import ANTHROPIC_MODEL, OPENAI_MODEL, FakeLLM

from llm_replay import Cassette, CassetteMissError, replay


def _http_library(sdk: Any) -> Any:
    """httpx2 for SDKs built on it (openai>=3, anthropic>=2), else httpx."""
    base = importlib.import_module(f"{sdk.__name__}._base_client")
    return getattr(base, "httpx2", httpx)


openai_httpx = _http_library(openai)
anthropic_httpx = _http_library(anthropic)

OPENAI_KEY = "sk-proj-TestKeyThatMustNeverBeWritten000000"
ANTHROPIC_KEY = "sk-ant-api03-TestKeyThatMustNeverBeWritten000"
MESSAGES = [{"role": "user", "content": "Say hello"}]


def _openai(fake: FakeLLM, **kwargs: object) -> openai.OpenAI:
    return openai.OpenAI(
        api_key=OPENAI_KEY,
        http_client=openai_httpx.Client(transport=fake.transport_for(openai_httpx)),
        max_retries=0,
        **kwargs,  # type: ignore[arg-type]
    )


def _anthropic(fake: FakeLLM) -> anthropic.Anthropic:
    return anthropic.Anthropic(
        api_key=ANTHROPIC_KEY,
        http_client=anthropic_httpx.Client(transport=fake.transport_for(anthropic_httpx)),
        max_retries=0,
    )


def _no_secrets(directory: Path) -> None:
    written = b"".join(p.read_bytes() for p in directory.rglob("*.yaml"))
    assert written
    assert OPENAI_KEY.encode() not in written
    assert ANTHROPIC_KEY.encode() not in written


# --------------------------------------------------------------------------- OpenAI


def test_openai_chat(fake: FakeLLM, cassette_dir: Path) -> None:
    client = _openai(fake)
    for mode in ("auto", "replay"):
        with replay("openai_chat", cassette_dir=cassette_dir, mode=mode):
            completion = client.chat.completions.create(model=OPENAI_MODEL, messages=MESSAGES)
        assert completion.choices[0].message.content == "Hello from the fake LLM #1"
        assert completion.usage is not None
        assert completion.usage.total_tokens == 18
    assert len(fake.calls) == 1
    _no_secrets(cassette_dir)


def test_openai_streaming(fake: FakeLLM, cassette_dir: Path) -> None:
    client = _openai(fake)
    texts = []
    for mode in ("auto", "replay"):
        with replay("openai_stream", cassette_dir=cassette_dir, mode=mode):
            stream = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=MESSAGES,
                stream=True,
                stream_options={"include_usage": True},
            )
            texts.append("".join(c.choices[0].delta.content or "" for c in stream if c.choices))
    assert texts[0] == texts[1] == "Hello from the fake LLM #1 "
    assert len(fake.calls) == 1
    usage = Cassette.load(cassette_dir / "openai_stream.yaml").interactions[0].usage
    assert usage is not None
    assert usage.total_tokens == 18


async def test_openai_async(fake: FakeLLM, cassette_dir: Path) -> None:
    client = openai.AsyncOpenAI(
        api_key=OPENAI_KEY,
        http_client=openai_httpx.AsyncClient(transport=fake.transport_for(openai_httpx)),
        max_retries=0,
    )
    results = []
    for mode in ("auto", "replay"):
        async with replay("openai_async", cassette_dir=cassette_dir, mode=mode):
            completion = await client.chat.completions.create(model=OPENAI_MODEL, messages=MESSAGES)
            stream = await client.chat.completions.create(
                model=OPENAI_MODEL, messages=MESSAGES, stream=True
            )
            streamed = "".join(
                [c.choices[0].delta.content or "" async for c in stream if c.choices]
            )
        results.append((completion.choices[0].message.content, streamed))
    assert results[0] == results[1]
    assert len(fake.calls) == 2
    await client.close()


def test_openai_default_http_client_replays_without_network(
    fake: FakeLLM, cassette_dir: Path
) -> None:
    with replay("openai_default", cassette_dir=cassette_dir):
        _openai(fake).chat.completions.create(model=OPENAI_MODEL, messages=MESSAGES)
    # A client with the SDK's own default HTTP client: replay never opens a socket
    # (the network guard in conftest would fail the test if it tried).
    client = openai.OpenAI(api_key=OPENAI_KEY, max_retries=0)
    with replay("openai_default", cassette_dir=cassette_dir, mode="replay"):
        completion = client.chat.completions.create(model=OPENAI_MODEL, messages=MESSAGES)
    assert completion.choices[0].message.content == "Hello from the fake LLM #1"


def test_openai_miss_surfaces_despite_sdk_wrapping(fake: FakeLLM, cassette_dir: Path) -> None:
    client = _openai(fake)
    with (
        pytest.raises(CassetteMissError) as excinfo,
        replay("openai_miss", cassette_dir=cassette_dir, mode="replay"),
    ):
        client.chat.completions.create(model=OPENAI_MODEL, messages=MESSAGES)
    # Depending on the SDK version the miss arrives directly or wrapped in
    # APIConnectionError; either way the block re-raises the miss itself.
    cause = excinfo.value.__cause__
    assert cause is None or isinstance(cause, openai.APIConnectionError)
    assert "/v1/chat/completions" in str(excinfo.value)
    assert not fake.calls


def test_ollama_openai_compatible_base_url(fake: FakeLLM, cassette_dir: Path) -> None:
    client = _openai(fake, base_url="http://localhost:11434/v1")
    for mode in ("auto", "replay"):
        with replay("ollama", cassette_dir=cassette_dir, mode=mode):
            completion = client.chat.completions.create(model="llama3.2", messages=MESSAGES)
            stream = client.chat.completions.create(
                model="llama3.2", messages=MESSAGES, stream=True
            )
            streamed = "".join(c.choices[0].delta.content or "" for c in stream if c.choices)
        assert completion.choices[0].message.content == "Hello from the fake LLM #1"
        assert streamed == "Hello from the fake LLM #2 "
    assert len(fake.calls) == 2
    request = Cassette.load(cassette_dir / "ollama.yaml").interactions[0].request
    assert request.url == "http://localhost:11434/v1/chat/completions"
    assert request.host == "localhost:11434"

    # The same request to a different port is a different server: no match.
    other = _openai(fake, base_url="http://localhost:8080/v1")
    with (
        pytest.raises(CassetteMissError, match="differs in: host"),
        replay("ollama", cassette_dir=cassette_dir, mode="replay"),
    ):
        other.chat.completions.create(model="llama3.2", messages=MESSAGES)


# --------------------------------------------------------------------------- Anthropic


def test_anthropic_messages(fake: FakeLLM, cassette_dir: Path) -> None:
    client = _anthropic(fake)
    for mode in ("auto", "replay"):
        with replay("anthropic_messages", cassette_dir=cassette_dir, mode=mode):
            message = client.messages.create(
                model=ANTHROPIC_MODEL, max_tokens=50, messages=MESSAGES
            )
        block = message.content[0]
        assert block.type == "text"
        assert block.text == "Hello from the fake LLM #1"
        assert message.usage.output_tokens == 9
    assert len(fake.calls) == 1
    _no_secrets(cassette_dir)


def test_anthropic_streaming_helper(fake: FakeLLM, cassette_dir: Path) -> None:
    client = _anthropic(fake)
    texts = []
    for mode in ("auto", "replay"):
        with replay("anthropic_stream", cassette_dir=cassette_dir, mode=mode):
            with client.messages.stream(
                model=ANTHROPIC_MODEL, max_tokens=50, messages=MESSAGES
            ) as stream:
                pieces = list(stream.text_stream)
                final = stream.get_final_message()
            texts.append("".join(pieces))
        assert final.usage.output_tokens == 9
    assert texts[0] == texts[1] == "Hello from the fake LLM #1 "
    assert len(fake.calls) == 1
    usage = Cassette.load(cassette_dir / "anthropic_stream.yaml").interactions[0].usage
    assert usage is not None
    assert (usage.model, usage.input_tokens, usage.output_tokens) == (ANTHROPIC_MODEL, 20, 9)


async def test_anthropic_async(fake: FakeLLM, cassette_dir: Path) -> None:
    client = anthropic.AsyncAnthropic(
        api_key=ANTHROPIC_KEY,
        http_client=anthropic_httpx.AsyncClient(transport=fake.transport_for(anthropic_httpx)),
        max_retries=0,
    )
    results = []
    for mode in ("auto", "replay"):
        async with replay("anthropic_async", cassette_dir=cassette_dir, mode=mode):
            message = await client.messages.create(
                model=ANTHROPIC_MODEL, max_tokens=50, messages=MESSAGES
            )
            stream = await client.messages.create(
                model=ANTHROPIC_MODEL, max_tokens=50, messages=MESSAGES, stream=True
            )
            deltas = [
                event.delta.text
                async for event in stream
                if event.type == "content_block_delta" and event.delta.type == "text_delta"
            ]
        block = message.content[0]
        assert block.type == "text"
        results.append((block.text, "".join(deltas)))
    assert results[0] == results[1]
    assert len(fake.calls) == 2
    await client.close()


def test_sdk_clients_created_before_the_block(fake: FakeLLM, cassette_dir: Path) -> None:
    openai_client, anthropic_client = _openai(fake), _anthropic(fake)
    with replay("both", cassette_dir=cassette_dir):
        openai_client.chat.completions.create(model=OPENAI_MODEL, messages=MESSAGES)
        anthropic_client.messages.create(model=ANTHROPIC_MODEL, max_tokens=5, messages=MESSAGES)
    hosts = [i.request.host for i in Cassette.load(cassette_dir / "both.yaml").interactions]
    assert hosts == ["api.openai.com", "api.anthropic.com"]

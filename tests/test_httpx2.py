"""httpx2 (the httpx fork used by recent OpenAI / Anthropic SDKs) works like httpx."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fakes import OPENAI_URL, FakeLLM, chat_body

from llm_replay import AsyncReplayTransport, Cassette, CassetteMissError, ReplayTransport, replay
from llm_replay._compat import flavor_of, installed_flavors
from llm_replay.streaming import ReplayStream, stream_classes

httpx2 = pytest.importorskip("httpx2")


def test_flavor_detection() -> None:
    assert flavor_of(httpx2.Request("GET", "https://x.test")) is httpx2
    assert flavor_of(httpx.Request("GET", "https://x.test")) is httpx
    assert flavor_of(object()) is httpx
    assert installed_flavors() == [httpx, httpx2]


def test_stream_classes_subclass_both() -> None:
    classes = stream_classes(httpx2)
    assert issubclass(classes.replay, httpx2.SyncByteStream)
    assert issubclass(classes.replay, ReplayStream)
    assert issubclass(classes.async_recording, httpx2.AsyncByteStream)
    assert stream_classes(httpx2) is classes
    assert stream_classes(httpx).replay is ReplayStream


def test_sync_round_trip_with_streaming(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx2.Client(transport=fake.transport_for(httpx2))
    results = []
    for mode in ("auto", "replay"):
        with replay("h2", cassette_dir=cassette_dir, mode=mode):
            body = client.post(OPENAI_URL, json=chat_body()).json()
            with client.stream("POST", OPENAI_URL, json=chat_body(stream=True)) as response:
                assert isinstance(response, httpx2.Response)
                lines = [line for line in response.iter_lines() if line]
        results.append((body, lines))
    assert results[0] == results[1]
    assert len(fake.calls) == 2


async def test_async_round_trip_with_streaming(fake: FakeLLM, cassette_dir: Path) -> None:
    async with httpx2.AsyncClient(transport=fake.transport_for(httpx2)) as client:
        results = []
        for mode in ("auto", "replay"):
            async with replay("ah2", cassette_dir=cassette_dir, mode=mode):
                body = (await client.post(OPENAI_URL, json=chat_body())).json()
                async with client.stream(
                    "POST", OPENAI_URL, json=chat_body(stream=True)
                ) as response:
                    lines = [line async for line in response.aiter_lines() if line]
            results.append((body, lines))
    assert results[0] == results[1]
    assert len(fake.calls) == 2


def test_httpx_and_httpx2_share_one_cassette(fake: FakeLLM, cassette_dir: Path) -> None:
    with replay("shared", cassette_dir=cassette_dir):
        httpx2.Client(transport=fake.transport_for(httpx2)).post(OPENAI_URL, json=chat_body("a"))
    with replay("shared", cassette_dir=cassette_dir, mode="replay"):
        response = httpx.Client().post(OPENAI_URL, json=chat_body("a"))
    assert response.json()["choices"][0]["message"]["content"] == "Hello from the fake LLM #1"


def test_explicit_transports_in_httpx2_clients(fake: FakeLLM, cassette_dir: Path) -> None:
    transport = ReplayTransport(
        "explicit", cassette_dir=cassette_dir, wrapped=fake.transport_for(httpx2)
    )
    with httpx2.Client(transport=transport) as client:
        client.post(OPENAI_URL, json=chat_body())
    # With no wrapped transport, replay needs no upstream of either library.
    with httpx2.Client(transport=ReplayTransport(transport.cassette.path, mode="replay")) as client:
        assert isinstance(client.post(OPENAI_URL, json=chat_body()), httpx2.Response)
    assert len(fake.calls) == 1


async def test_explicit_async_transport_in_httpx2_client(fake: FakeLLM, cassette_dir: Path) -> None:
    transport = AsyncReplayTransport(
        "aexplicit", cassette_dir=cassette_dir, wrapped=fake.transport_for(httpx2)
    )
    async with httpx2.AsyncClient(transport=transport) as client:
        await client.post(OPENAI_URL, json=chat_body())
    assert len(Cassette.load(transport.cassette.path)) == 1


def test_default_upstream_is_per_library(cassette_dir: Path) -> None:
    transport = ReplayTransport("defaults", cassette_dir=cassette_dir)
    assert isinstance(transport.wrapped, httpx.HTTPTransport)
    assert isinstance(transport._default_for(httpx2), httpx2.HTTPTransport)
    transport.close()


async def test_default_async_upstream_is_per_library(cassette_dir: Path) -> None:
    transport = AsyncReplayTransport("adefaults", cassette_dir=cassette_dir)
    assert isinstance(transport._default_for(httpx2), httpx2.AsyncHTTPTransport)
    await transport.aclose()


def test_off_mode_uses_default_upstream_of_the_request(cassette_dir: Path) -> None:
    transport = ReplayTransport("off", cassette_dir=cassette_dir, mode="off")
    with (
        httpx2.Client(transport=transport) as client,
        pytest.raises(httpx2.ConnectError, match="must not reach the network"),
    ):
        client.get("https://api.openai.com/v1/models")


def test_network_guard_is_active(cassette_dir: Path) -> None:
    """Proves the conftest guard: a real request in auto mode fails instead of costing money."""
    with (
        pytest.raises(httpx.ConnectError, match="must not reach the network"),
        replay("guard", cassette_dir=cassette_dir),
    ):
        httpx.Client().post(OPENAI_URL, json=chat_body())
    with (
        pytest.raises(CassetteMissError),
        replay("guard", cassette_dir=cassette_dir, mode="replay"),
    ):
        httpx2.Client().post(OPENAI_URL, json=chat_body())

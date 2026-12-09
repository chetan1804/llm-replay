"""Async API: async with replay(), async decorator, AsyncReplayTransport, task isolation."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
from fakes import OPENAI_URL, FakeLLM, chat_body

from llm_replay import AsyncReplayTransport, Cassette, replay


async def _ask(client: httpx.AsyncClient, prompt: str = "Say hello") -> str:
    response = await client.post(OPENAI_URL, json=chat_body(prompt))
    return str(response.json()["choices"][0]["message"]["content"])


async def test_async_context_manager(fake: FakeLLM, cassette_dir: Path) -> None:
    async with httpx.AsyncClient(transport=fake.transport) as client:
        async with replay("a", cassette_dir=cassette_dir) as cassette:
            first = await _ask(client)
        assert cassette.recorded == 1
        async with replay("a", cassette_dir=cassette_dir, mode="replay") as cassette:
            assert await _ask(client) == first
        assert cassette.replayed == 1
    assert len(fake.calls) == 1


async def test_async_decorator(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.AsyncClient(transport=fake.transport)

    @replay("deco", cassette_dir=cassette_dir)
    async def call() -> str:
        return await _ask(client)

    assert await call() == await call()
    assert len(fake.calls) == 1
    assert asyncio.iscoroutinefunction(call)
    await client.aclose()


async def test_sync_with_works_around_async_client(fake: FakeLLM, cassette_dir: Path) -> None:
    async with httpx.AsyncClient(transport=fake.transport) as client:
        with replay("mixed", cassette_dir=cassette_dir):
            await _ask(client)
    assert (cassette_dir / "mixed.yaml").exists()


async def test_explicit_async_transport(fake: FakeLLM, cassette_dir: Path) -> None:
    transport = AsyncReplayTransport("explicit", cassette_dir=cassette_dir, wrapped=fake.transport)
    async with httpx.AsyncClient(transport=transport) as client:
        first = await _ask(client)
    assert transport.mode.value == "auto"
    assert transport.cassette.recorded == 1

    replayer = AsyncReplayTransport(transport.cassette.path, mode="replay")
    async with httpx.AsyncClient(transport=replayer) as client:
        assert await _ask(client) == first
    assert len(fake.calls) == 1

    lazy = AsyncReplayTransport("lazy", cassette_dir=cassette_dir)
    assert isinstance(lazy.wrapped, httpx.AsyncHTTPTransport)
    await lazy.aclose()


async def test_explicit_async_transport_off_mode(fake: FakeLLM, cassette_dir: Path) -> None:
    transport = AsyncReplayTransport(
        "off", cassette_dir=cassette_dir, wrapped=fake.transport, mode="off"
    )
    async with httpx.AsyncClient(transport=transport) as client:
        await _ask(client)
        await _ask(client)
    assert len(fake.calls) == 2
    assert not (cassette_dir / "off.yaml").exists()


async def test_concurrent_tasks_use_their_own_cassettes(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.AsyncClient(transport=fake.transport)

    async def worker(name: str) -> None:
        async with replay(name, cassette_dir=cassette_dir):
            for n in range(3):
                await _ask(client, f"{name} {n}")
                await asyncio.sleep(0)

    await asyncio.gather(*(worker(f"task{n}") for n in range(5)))
    for n in range(5):
        cassette = Cassette.load(cassette_dir / f"task{n}.yaml")
        assert len(cassette) == 3
        assert all(f"task{n} " in (i.request.body or "") for i in cassette.interactions)
    await client.aclose()


async def test_concurrent_requests_in_one_session(fake: FakeLLM, cassette_dir: Path) -> None:
    async with httpx.AsyncClient(transport=fake.transport) as client:
        async with replay("gather", cassette_dir=cassette_dir):
            await asyncio.gather(*(_ask(client, f"p{n}") for n in range(20)))
        async with replay("gather", cassette_dir=cassette_dir, mode="replay") as cassette:
            await asyncio.gather(*(_ask(client, f"p{n}") for n in range(20)))
    assert cassette.replayed == 20
    assert len(Cassette.load(cassette_dir / "gather.yaml")) == 20

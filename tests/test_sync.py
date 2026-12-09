"""Sync transport, the replay() API and auto mode."""

from __future__ import annotations

import gzip
import json
import threading
from pathlib import Path

import httpx
import pytest
from fakes import OPENAI_URL, FakeLLM, chat_body

from llm_replay import Cassette, ReplayTransport, cassette_path, replay


def _ask(client: httpx.Client, prompt: str = "Say hello") -> str:
    response = client.post(OPENAI_URL, json=chat_body(prompt))
    response.raise_for_status()
    return str(response.json()["choices"][0]["message"]["content"])


def test_auto_records_then_replays(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport)

    with replay("hello", cassette_dir=cassette_dir) as cassette:
        assert _ask(client) == "Hello from the fake LLM #1"
    assert cassette.recorded == 1
    assert len(fake.calls) == 1
    assert (cassette_dir / "hello.yaml").exists()

    with replay("hello", cassette_dir=cassette_dir) as cassette:
        assert _ask(client) == "Hello from the fake LLM #1"
    assert cassette.replayed == 1
    assert len(fake.calls) == 1  # upstream not called again


def test_replayed_response_is_marked(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport)
    with replay("mark", cassette_dir=cassette_dir):
        first = client.post(OPENAI_URL, json=chat_body())
    with replay("mark", cassette_dir=cassette_dir):
        second = client.post(OPENAI_URL, json=chat_body())
    assert "x-llm-replay" not in first.headers
    assert second.headers["x-llm-replay"] == "replayed"
    assert second.json() == first.json()


def test_client_created_inside_block(fake: FakeLLM, cassette_dir: Path) -> None:
    with (
        replay("inside", cassette_dir=cassette_dir),
        httpx.Client(transport=fake.transport) as client,
    ):
        _ask(client)
    assert len(Cassette.load(cassette_dir / "inside.yaml")) == 1


def test_decorator(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport)

    @replay("decorated", cassette_dir=cassette_dir)
    def call(prompt: str) -> tuple[str, str]:
        return _ask(client, prompt), _ask(client, prompt)

    # Inside one session the identical second request is recorded too ...
    assert call("a") == ("Hello from the fake LLM #1", "Hello from the fake LLM #2")
    assert call.__name__ == "call"
    # ... and every later call replays both, in recorded order.
    assert call("a") == ("Hello from the fake LLM #1", "Hello from the fake LLM #2")
    assert len(fake.calls) == 2


def test_new_requests_are_appended_in_auto_mode(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport)
    with replay("grow", cassette_dir=cassette_dir):
        _ask(client, "one")
    with replay("grow", cassette_dir=cassette_dir):
        _ask(client, "one")
        _ask(client, "two")
    assert len(fake.calls) == 2
    assert len(Cassette.load(cassette_dir / "grow.yaml")) == 2


def test_explicit_transport(fake: FakeLLM, cassette_dir: Path) -> None:
    transport = ReplayTransport("explicit", cassette_dir=cassette_dir, wrapped=fake.transport)
    with httpx.Client(transport=transport) as client:
        assert _ask(client) == "Hello from the fake LLM #1"
    assert transport.cassette.recorded == 1
    assert transport.mode.value == "auto"

    replayer = ReplayTransport(transport.cassette.path, mode="replay")
    with httpx.Client(transport=replayer) as client:
        assert _ask(client) == "Hello from the fake LLM #1"
    assert len(fake.calls) == 1


def test_explicit_transport_inside_replay_is_not_double_wrapped(
    fake: FakeLLM, cassette_dir: Path
) -> None:
    transport = ReplayTransport("outer", cassette_dir=cassette_dir, wrapped=fake.transport)
    with replay("other", cassette_dir=cassette_dir), httpx.Client(transport=transport) as client:
        _ask(client)
    assert (cassette_dir / "outer.yaml").exists()
    assert not (cassette_dir / "other.yaml").exists()


def test_transport_rejects_config_and_options(cassette_dir: Path) -> None:
    from llm_replay import ReplayConfig

    with pytest.raises(TypeError, match="either config"):
        ReplayTransport("x", cassette_dir=cassette_dir, config=ReplayConfig(), mode="auto")


def test_transport_with_cassette_object_and_config(fake: FakeLLM, tmp_path: Path) -> None:
    from llm_replay import Mode, ReplayConfig

    cassette = Cassette(tmp_path / "obj.yaml")
    transport = ReplayTransport(
        cassette, wrapped=fake.transport, config=ReplayConfig(mode=Mode.RECORD)
    )
    with httpx.Client(transport=transport) as client:
        _ask(client)
    assert transport.cassette is cassette
    assert cassette.path.exists()


def test_default_wrapped_transport_is_lazy(cassette_dir: Path) -> None:
    transport = ReplayTransport("lazy", cassette_dir=cassette_dir)
    assert transport._wrapped is None
    assert isinstance(transport.wrapped, httpx.HTTPTransport)
    transport.close()


def test_cassette_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert cassette_path("a", tmp_path) == str(tmp_path / "a.yaml")
    assert cassette_path("sub/a.yml", tmp_path) == str(tmp_path / "sub" / "a.yml")
    absolute = tmp_path / "abs.yaml"
    assert cassette_path(absolute, "ignored") == str(absolute)
    assert cassette_path(str(absolute), "ignored") == str(absolute)
    # A Path is a file path (relative to the cwd), never joined with the directory.
    assert cassette_path(Path("here/c.yaml"), tmp_path) == str(Path("here/c.yaml"))
    assert cassette_path(Path("here/c"), tmp_path) == str(Path("here/c")) + ".yaml"
    assert cassette_path("a") == str(Path("tests/cassettes/a.yaml"))
    monkeypatch.setenv("LLM_REPLAY_DIR", str(tmp_path / "env"))
    assert cassette_path("a") == str(tmp_path / "env" / "a.yaml")


def test_gzip_upstream_is_stored_decoded(cassette_dir: Path) -> None:
    payload = {"choices": [{"message": {"content": "zipped"}}]}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-encoding": "gzip", "content-type": "application/json"},
            content=gzip.compress(json.dumps(payload).encode()),
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with replay("gzip", cassette_dir=cassette_dir):
        assert client.post(OPENAI_URL, json=chat_body()).json() == payload
    text = (cassette_dir / "gzip.yaml").read_text()
    assert "zipped" in text
    assert "content-encoding" not in text
    with replay("gzip", cassette_dir=cassette_dir, mode="replay"):
        assert client.post(OPENAI_URL, json=chat_body()).json() == payload


def test_non_json_and_error_responses(cassette_dir: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/text":
            return httpx.Response(200, text="plain text")
        return httpx.Response(429, json={"error": {"message": "rate limited"}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    for mode in ("auto", "replay"):
        with replay("misc", cassette_dir=cassette_dir, mode=mode):
            assert client.get("https://x.test/text").text == "plain text"
            assert client.post("https://x.test/err", json={}).status_code == 429


def test_threads_share_one_session(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport)
    with replay("threads", cassette_dir=cassette_dir):
        threads = [threading.Thread(target=_ask, args=(client, f"prompt {n}")) for n in range(10)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert len(Cassette.load(cassette_dir / "threads.yaml")) == 10

    with replay("threads", cassette_dir=cassette_dir, mode="replay") as cassette:
        threads = [threading.Thread(target=_ask, args=(client, f"prompt {n}")) for n in range(10)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert cassette.replayed == 10
    assert len(fake.calls) == 10


def test_nested_blocks_use_innermost(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport)
    with replay("outer", cassette_dir=cassette_dir):
        with replay("inner", cassette_dir=cassette_dir):
            _ask(client, "inner")
        _ask(client, "outer")
    assert "inner" in (cassette_dir / "inner.yaml").read_text()
    assert '"outer"' in (cassette_dir / "outer.yaml").read_text()
    assert '"inner"' not in (cassette_dir / "outer.yaml").read_text()


def test_invalid_options_fail_early() -> None:
    from llm_replay import LLMReplayError

    with pytest.raises(LLMReplayError, match="invalid llm-replay mode"):
        replay("x", mode="sometimes")
    with pytest.raises(LLMReplayError, match="unknown match_on"):
        replay("x", match_on=["colour"])
    with pytest.raises(LLMReplayError, match="chunk_delay"):
        replay("x", chunk_delay=-1)

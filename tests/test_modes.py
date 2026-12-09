"""record / replay / auto / off, LLM_REPLAY_MODE, and miss errors."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fakes import OPENAI_URL, FakeLLM, chat_body

from llm_replay import Cassette, CassetteMissError, Mode, replay
from llm_replay.config import parse_mode, resolve_mode


def _ask(client: httpx.Client, prompt: str = "Say hello", **extra: object) -> str:
    response = client.post(OPENAI_URL, json=chat_body(prompt, **extra))
    return str(response.json()["choices"][0]["message"]["content"])


@pytest.fixture
def client(fake: FakeLLM) -> httpx.Client:
    return httpx.Client(transport=fake.transport)


def _record(client: httpx.Client, cassette_dir: Path, *prompts: str) -> None:
    with replay("c", cassette_dir=cassette_dir, mode="record"):
        for prompt in prompts:
            _ask(client, prompt)


def test_record_always_calls_upstream_and_overwrites(
    client: httpx.Client, fake: FakeLLM, cassette_dir: Path
) -> None:
    _record(client, cassette_dir, "a", "b")
    _record(client, cassette_dir, "a")
    assert len(fake.calls) == 3
    cassette = Cassette.load(cassette_dir / "c.yaml")
    assert len(cassette) == 1
    assert (
        cassette.interactions[0].response.json()["choices"][0]["message"]["content"].endswith("#3")
    )


def test_record_without_calls_keeps_existing_file(client: httpx.Client, cassette_dir: Path) -> None:
    _record(client, cassette_dir, "a")
    with replay("c", cassette_dir=cassette_dir, mode="record"):
        pass
    assert len(Cassette.load(cassette_dir / "c.yaml")) == 1


def test_replay_never_calls_upstream(
    client: httpx.Client, fake: FakeLLM, cassette_dir: Path
) -> None:
    _record(client, cassette_dir, "a")
    with replay("c", cassette_dir=cassette_dir, mode="replay"):
        assert _ask(client, "a") == "Hello from the fake LLM #1"
        with pytest.raises(CassetteMissError):
            _ask(client, "b")
    assert len(fake.calls) == 1


def test_replay_miss_without_cassette_file(client: httpx.Client, cassette_dir: Path) -> None:
    with (
        pytest.raises(CassetteMissError) as excinfo,
        replay("missing", cassette_dir=cassette_dir, mode="replay"),
    ):
        _ask(client)
    message = str(excinfo.value)
    assert "does not exist yet" in message
    assert "POST https://api.openai.com/v1/chat/completions" in message
    assert "LLM_REPLAY_MODE=auto" in message
    assert excinfo.value.cassette_path.endswith("missing.yaml")
    assert excinfo.value.request_summary.startswith("POST ")
    assert not (cassette_dir / "missing.yaml").exists()


def test_replay_miss_on_empty_cassette(client: httpx.Client, cassette_dir: Path) -> None:
    cassette_dir.mkdir()
    (cassette_dir / "empty.yaml").write_text("version: 1\ninteractions: []\n")
    with (
        pytest.raises(CassetteMissError, match="has no interactions"),
        replay("empty", cassette_dir=cassette_dir, mode="replay"),
    ):
        _ask(client)


def test_miss_shows_diff_of_closest_request(client: httpx.Client, cassette_dir: Path) -> None:
    _record(client, cassette_dir, "What is the capital of France?", "Something else entirely")
    with (
        pytest.raises(CassetteMissError) as excinfo,
        replay("c", cassette_dir=cassette_dir, mode="replay"),
    ):
        _ask(client, "What is the capital of Spain?")
    message = str(excinfo.value)
    assert "Closest recorded request is #1" in message
    assert "it differs in: body" in message
    assert '-      "content": "What is the capital of France?",' in message
    assert '+      "content": "What is the capital of Spain?",' in message


def test_miss_when_all_copies_played(client: httpx.Client, cassette_dir: Path) -> None:
    _record(client, cassette_dir, "a")
    with (
        pytest.raises(CassetteMissError, match="already been replayed"),
        replay("c", cassette_dir=cassette_dir, mode="replay"),
    ):
        _ask(client, "a")
        _ask(client, "a")


def test_allow_playback_repeats(client: httpx.Client, fake: FakeLLM, cassette_dir: Path) -> None:
    _record(client, cassette_dir, "a")
    with replay("c", cassette_dir=cassette_dir, mode="replay", allow_playback_repeats=True):
        assert _ask(client, "a") == _ask(client, "a") == _ask(client, "a")
    assert len(fake.calls) == 1


def test_duplicates_replay_in_recorded_order(client: httpx.Client, cassette_dir: Path) -> None:
    _record(client, cassette_dir, "same", "other", "same", "same")
    with replay("c", cassette_dir=cassette_dir, mode="replay"):
        answers = [_ask(client, "same") for _ in range(3)]
        other = _ask(client, "other")
    assert answers == [
        "Hello from the fake LLM #1",
        "Hello from the fake LLM #3",
        "Hello from the fake LLM #4",
    ]
    assert other == "Hello from the fake LLM #2"


def test_auto_records_only_what_is_missing(
    client: httpx.Client, fake: FakeLLM, cassette_dir: Path
) -> None:
    _record(client, cassette_dir, "a")
    with replay("c", cassette_dir=cassette_dir, mode="auto"):
        assert _ask(client, "a") == "Hello from the fake LLM #1"
        assert _ask(client, "b") == "Hello from the fake LLM #2"
    assert len(fake.calls) == 2
    assert len(Cassette.load(cassette_dir / "c.yaml")) == 2


def test_off_passes_through(client: httpx.Client, fake: FakeLLM, cassette_dir: Path) -> None:
    _record(client, cassette_dir, "a")
    before = (cassette_dir / "c.yaml").read_text()
    with replay("c", cassette_dir=cassette_dir, mode="off") as cassette:
        _ask(client, "a")
        _ask(client, "new")
    assert len(fake.calls) == 3
    assert len(cassette) == 0
    assert (cassette_dir / "c.yaml").read_text() == before


def test_env_var_sets_mode(
    client: httpx.Client, cassette_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_REPLAY_MODE", "replay")
    with pytest.raises(CassetteMissError), replay("env", cassette_dir=cassette_dir):
        _ask(client)
    # An explicit argument beats the environment variable.
    with replay("env", cassette_dir=cassette_dir, mode="auto"):
        _ask(client)


def test_env_var_is_read_when_the_block_starts(
    client: httpx.Client, cassette_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @replay("late", cassette_dir=cassette_dir)
    def call() -> str:
        return _ask(client)

    monkeypatch.setenv("LLM_REPLAY_MODE", "replay")
    with pytest.raises(CassetteMissError):
        call()


def test_miss_is_reraised_when_an_sdk_wraps_it(client: httpx.Client, cassette_dir: Path) -> None:
    class SDKConnectionError(Exception):
        pass

    def sdk_call() -> None:
        try:
            _ask(client)
        except Exception as exc:
            raise SDKConnectionError("Connection error.") from exc

    with (
        pytest.raises(CassetteMissError) as excinfo,
        replay("wrapped", cassette_dir=cassette_dir, mode="replay"),
    ):
        sdk_call()
    assert isinstance(excinfo.value.__cause__, SDKConnectionError)


async def test_async_miss_is_reraised_when_wrapped(fake: FakeLLM, cassette_dir: Path) -> None:
    async with httpx.AsyncClient(transport=fake.transport) as client:
        with pytest.raises(CassetteMissError):
            async with replay("awrapped", cassette_dir=cassette_dir, mode="replay"):
                try:
                    await client.post(OPENAI_URL, json=chat_body())
                except CassetteMissError as exc:
                    raise RuntimeError("wrapped") from exc


def test_unrelated_errors_pass_through(client: httpx.Client, cassette_dir: Path) -> None:
    with pytest.raises(KeyError), replay("plain", cassette_dir=cassette_dir):
        raise KeyError("boom")


def test_mode_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    assert parse_mode(" RePlay ") is Mode.REPLAY
    assert parse_mode(Mode.OFF) is Mode.OFF
    assert str(Mode.AUTO) == "auto"
    assert resolve_mode() is Mode.AUTO
    monkeypatch.setenv("LLM_REPLAY_MODE", "record")
    assert resolve_mode() is Mode.RECORD
    assert resolve_mode("off") is Mode.OFF
    monkeypatch.setenv("LLM_REPLAY_MODE", "  ")
    assert resolve_mode() is Mode.AUTO

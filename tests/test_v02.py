"""v0.2.0: passthrough hosts, match normalizers, set_defaults, AWS scrubbing, compact diffs."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fakes import OPENAI_URL, FakeLLM, chat_body

from llm_replay import (
    ISO_DATETIME_PATTERN,
    TOOL_CALL_ID_PATTERN,
    UUID_PATTERN,
    AsyncReplayTransport,
    Cassette,
    CassetteMissError,
    LLMReplayError,
    RecordedRequest,
    ReplayConfig,
    ReplayTransport,
    RequestMatcher,
    Scrubber,
    replay,
    reset_defaults,
    set_defaults,
)
from llm_replay._compat import flavor_of
from llm_replay.config import ENV_PASSTHROUGH_HOSTS

UUID_A = "3f2b8c1e-9a4d-4e6f-8b7a-1c2d3e4f5a6b"
UUID_B = "7d9e0f1a-2b3c-4d5e-8f6a-7b8c9d0e1f2a"
UUID_C = "a1b2c3d4-e5f6-4a7b-8c9d-0e1f2a3b4c5d"
UUID_D = "b2c3d4e5-f6a7-4b8c-9d0e-1f2a3b4c5d6e"
ALL_NORMALIZERS = [UUID_PATTERN, ISO_DATETIME_PATTERN, TOOL_CALL_ID_PATTERN]


@pytest.fixture(autouse=True)
def _clean_defaults(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(ENV_PASSTHROUGH_HOSTS, raising=False)
    reset_defaults()
    yield
    reset_defaults()


def _app_handler(calls: list[httpx.Request]) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return flavor_of(request).Response(200, json={"app": True, "n": len(calls)})

    return handler


async def _asgi_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
    """A tiny ASGI app standing in for the FastAPI app under test."""
    assert scope["type"] == "http"
    body = json.dumps({"app": True, "path": scope["path"]}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"application/json")],
        }
    )
    await send({"type": "http.response.body", "body": body})


# --------------------------------------------------------------------------- 1. passthrough


async def test_asgi_app_passthrough_in_replay_mode_with_empty_cassette(
    cassette_dir: Path,
) -> None:
    async with (
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=_asgi_app), base_url="http://test"
        ) as client,
        replay("app", cassette_dir=cassette_dir, mode="replay", passthrough_hosts=["test"]) as c,
    ):
        response = await client.get("/health")
        assert response.json() == {"app": True, "path": "/health"}
        assert "x-llm-replay" not in response.headers
    assert not c.misses
    assert len(c) == 0
    assert not (cassette_dir / "app.yaml").exists()


async def test_asgi_app_calling_an_llm_records_only_the_llm(
    fake: FakeLLM, cassette_dir: Path
) -> None:
    llm = httpx.AsyncClient(transport=fake.transport)

    async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        answer = (await llm.post(OPENAI_URL, json=chat_body())).json()
        text = answer["choices"][0]["message"]["content"].encode()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": text})

    for mode in ("auto", "replay"):
        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
            replay("app_llm", cassette_dir=cassette_dir, mode=mode, passthrough_hosts=["test"]),
        ):
            assert (await client.get("/chat")).text == "Hello from the fake LLM #1"
    assert len(fake.calls) == 1
    cassette = Cassette.load(cassette_dir / "app_llm.yaml")
    assert [i.request.host for i in cassette.interactions] == ["api.openai.com"]


def test_passthrough_host_not_recorded_in_record_mode(fake: FakeLLM, cassette_dir: Path) -> None:
    app_calls: list[httpx.Request] = []
    app = httpx.Client(transport=httpx.MockTransport(_app_handler(app_calls)))
    llm = httpx.Client(transport=fake.transport)
    with replay(
        "rec", cassette_dir=cassette_dir, mode="record", passthrough_hosts=["localhost:4318"]
    ) as cassette:
        assert app.post("http://localhost:4318/v1/traces", json={"span": 1}).json()["app"]
        llm.post(OPENAI_URL, json=chat_body())
    assert len(app_calls) == 1
    assert len(fake.calls) == 1
    assert len(cassette) == 1
    text = (cassette_dir / "rec.yaml").read_text()
    assert "api.openai.com" in text
    assert "4318" not in text


def test_non_passthrough_host_is_still_recorded_and_missed(
    fake: FakeLLM, cassette_dir: Path
) -> None:
    llm = httpx.Client(transport=fake.transport)
    with replay("np", cassette_dir=cassette_dir, mode="replay", passthrough_hosts=["test"]):
        with pytest.raises(CassetteMissError):
            llm.post(OPENAI_URL, json=chat_body())
    assert not fake.calls


def test_passthrough_requests_are_not_scrubbed(cassette_dir: Path) -> None:
    calls: list[httpx.Request] = []
    client = httpx.Client(transport=httpx.MockTransport(_app_handler(calls)))
    key = "sk-proj-AbCdEf0123456789AbCdEf0123456789"
    with replay("ns", cassette_dir=cassette_dir, mode="replay", passthrough_hosts=["test"]):
        client.post("http://test/x", json={"key": key}, headers={"authorization": key})
    assert calls[0].headers["authorization"] == key
    assert key in calls[0].content.decode()


@pytest.mark.parametrize(
    ("pattern", "url", "expected"),
    [
        ("test", "http://test/x", True),
        ("TEST", "http://Test/x", True),
        ("localhost:4318", "http://localhost:4318/v1/traces", True),
        ("localhost:4318", "http://localhost:4317/v1/traces", False),
        ("localhost", "http://localhost:4318/v1/traces", True),
        ("*.langfuse.com", "https://cloud.langfuse.com/api", True),
        ("*.langfuse.com", "https://langfuse.com/api", False),
        ("huggingface.co", "https://huggingface.co/model.bin", True),
        ("huggingface.co:443", "https://huggingface.co/model.bin", True),
        ("huggingface.co", "https://cdn-lfs.huggingface.co/x", False),
        ("api.openai.com:80", OPENAI_URL, False),
    ],
)
def test_passthrough_host_patterns(pattern: str, url: str, expected: bool) -> None:
    transport = ReplayTransport(
        Cassette("/nonexistent/x.yaml"), mode="replay", passthrough_hosts=[pattern]
    )
    assert transport._core.is_passthrough(httpx.Request("GET", url)) is expected


def test_explicit_transports_accept_passthrough_hosts(cassette_dir: Path) -> None:
    calls: list[httpx.Request] = []
    sync = ReplayTransport(
        "t",
        cassette_dir=cassette_dir,
        mode="replay",
        wrapped=httpx.MockTransport(_app_handler(calls)),
        passthrough_hosts=["test"],
    )
    assert httpx.Client(transport=sync).get("http://test/").json()["app"]
    assert len(sync.cassette) == 0


async def test_async_explicit_transport_passthrough(cassette_dir: Path) -> None:
    calls: list[httpx.Request] = []
    transport = AsyncReplayTransport(
        "t",
        cassette_dir=cassette_dir,
        mode="replay",
        wrapped=httpx.MockTransport(_app_handler(calls)),
        passthrough_hosts=["test"],
    )
    async with httpx.AsyncClient(transport=transport) as client:
        assert (await client.get("http://test/")).json()["app"]
    assert len(calls) == 1


def test_passthrough_with_httpx2(cassette_dir: Path) -> None:
    httpx2 = pytest.importorskip("httpx2")
    calls: list[Any] = []
    client = httpx2.Client(transport=httpx2.MockTransport(_app_handler(calls)))
    with replay("h2", cassette_dir=cassette_dir, mode="replay", passthrough_hosts=["test"]):
        assert client.get("http://test/").json()["app"]
    assert len(calls) == 1


def test_passthrough_hosts_env_var(monkeypatch: pytest.MonkeyPatch, cassette_dir: Path) -> None:
    monkeypatch.setenv(ENV_PASSTHROUGH_HOSTS, " test , *.langfuse.com ,")
    assert ReplayConfig.build().passthrough_hosts == ("test", "*.langfuse.com")
    assert ReplayConfig.build(passthrough_hosts=[]).passthrough_hosts == ()
    calls: list[httpx.Request] = []
    client = httpx.Client(transport=httpx.MockTransport(_app_handler(calls)))
    with replay("env", cassette_dir=cassette_dir, mode="replay"):
        client.get("http://test/")
    assert len(calls) == 1


@pytest.mark.parametrize("bad", ["test", [""], [3]])
def test_invalid_passthrough_hosts(bad: Any) -> None:
    with pytest.raises(LLMReplayError, match="passthrough"):
        replay("x", passthrough_hosts=bad)


def test_default_config_has_no_passthrough_or_normalizers() -> None:
    config = ReplayConfig.build()
    assert config.passthrough_hosts == ()
    assert config.normalizers == ()


# --------------------------------------------------------------------------- 2. normalizers


def _tool_turn(call_id: str, txn: str, when: str) -> dict[str, Any]:
    return {
        "model": "ollama/llama3.2",
        "messages": [
            {"role": "user", "content": f"Categorise transaction {txn} from {when}"},
            {
                "role": "assistant",
                "tool_calls": [{"id": call_id, "function": {"name": "lookup", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": call_id, "content": f'{{"id": "{txn}"}}'},
        ],
    }


def _req(body: Any) -> RecordedRequest:
    return RecordedRequest("POST", OPENAI_URL, body=json.dumps(body, sort_keys=True))


def test_normalizers_match_requests_with_different_variable_values() -> None:
    matcher = RequestMatcher(normalizers=ALL_NORMALIZERS)
    live = _req(_tool_turn(f"call_{UUID_A}", UUID_B, "2026-12-10T09:15:00Z"))
    recorded = _req(_tool_turn(f"call_{UUID_C}", UUID_D, "2025-01-01T00:00:00.123+05:30"))
    assert matcher.matches(live, recorded)
    assert not RequestMatcher().matches(live, recorded)


def test_normalizers_tool_call_pattern_alone() -> None:
    matcher = RequestMatcher(normalizers=[TOOL_CALL_ID_PATTERN])
    assert matcher.matches(
        _req(_tool_turn("call_abc123XYZ789", UUID_A, "t")),
        _req(_tool_turn("call_zzz999qqq111", UUID_A, "t")),
    )


def test_normalizers_swapped_ids_do_not_match() -> None:
    matcher = RequestMatcher(normalizers=[UUID_PATTERN])

    def body(first: str, second: str) -> dict[str, Any]:
        return {
            "messages": [
                {"role": "tool", "tool_call_id": first, "content": "rent"},
                {"role": "tool", "tool_call_id": second, "content": "salary"},
            ]
        }

    recorded = _req(body(UUID_A, UUID_B))
    assert matcher.matches(_req(body(UUID_C, UUID_D)), recorded)
    assert not matcher.matches(_req(body(UUID_B, UUID_A)), _req(body(UUID_A, UUID_A)))
    assert not matcher.matches(_req(body(UUID_C, UUID_C)), recorded)


def test_normalizer_numbers_are_shared_across_patterns_in_order_of_appearance() -> None:
    matcher = RequestMatcher(normalizers=[UUID_PATTERN, ISO_DATETIME_PATTERN])
    body = {"b": f"{UUID_A} at 2026-12-10T09:15:00Z", "a": [UUID_B, UUID_A], "c": 1}
    assert matcher.normalized_body(_req(body)) == {
        "a": ["<norm:1>", "<norm:2>"],
        "b": "<norm:2> at <norm:3>",
        "c": 1,
    }


def test_normalizers_on_text_bodies() -> None:
    matcher = RequestMatcher(normalizers=[re.compile(UUID_PATTERN)])
    live = RecordedRequest("POST", OPENAI_URL, body=f"id={UUID_A}&again={UUID_A}")
    recorded = RecordedRequest("POST", OPENAI_URL, body=f"id={UUID_B}&again={UUID_B}")
    assert matcher.matches(live, recorded)
    assert matcher.normalized_body(live) == "id=<norm:1>&again=<norm:1>"


def test_empty_regex_matches_are_skipped() -> None:
    matcher = RequestMatcher(normalizers=[r"x*"])
    assert matcher.normalized_body(_req({"a": "axxb"})) == {"a": "a<norm:1>b"}


def test_normalizers_none_is_unchanged() -> None:
    assert RequestMatcher(normalizers=()).normalized_body(_req({"a": UUID_A})) == {"a": UUID_A}
    assert ReplayConfig.build(normalizers=None).normalizers == ()


def test_normalizers_end_to_end_keep_real_values_on_disk(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport)
    first = chat_body(f"txn {UUID_A} at 2026-12-10T09:15:00Z")
    second = chat_body(f"txn {UUID_B} at 2026-12-11T10:00:00Z")
    with replay("norm", cassette_dir=cassette_dir, mode="record", normalizers=ALL_NORMALIZERS):
        client.post(OPENAI_URL, json=first)
    with replay("norm", cassette_dir=cassette_dir, mode="replay", normalizers=ALL_NORMALIZERS):
        assert client.post(OPENAI_URL, json=second).headers["x-llm-replay"] == "replayed"
    text = (cassette_dir / "norm.yaml").read_text()
    assert UUID_A in text
    assert "2026-12-10T09:15:00Z" in text
    assert "<norm:" not in text
    with replay("norm", cassette_dir=cassette_dir, mode="replay"), pytest.raises(CassetteMissError):
        client.post(OPENAI_URL, json=second)


async def test_normalizers_async(fake: FakeLLM, cassette_dir: Path) -> None:
    async with httpx.AsyncClient(transport=fake.transport) as client:
        with replay("na", cassette_dir=cassette_dir, mode="record", normalizers=[UUID_PATTERN]):
            await client.post(OPENAI_URL, json=chat_body(UUID_A))
        async with replay(
            "na", cassette_dir=cassette_dir, mode="replay", normalizers=[UUID_PATTERN]
        ):
            await client.post(OPENAI_URL, json=chat_body(UUID_B))
    assert len(fake.calls) == 1


def test_miss_diff_shows_normalized_form(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport)
    with replay("nd", cassette_dir=cassette_dir, mode="record", normalizers=[UUID_PATTERN]):
        client.post(OPENAI_URL, json=chat_body(f"look up {UUID_A}"))
    with (
        replay("nd", cassette_dir=cassette_dir, mode="replay", normalizers=[UUID_PATTERN]),
        pytest.raises(CassetteMissError) as excinfo,
    ):
        client.post(OPENAI_URL, json=chat_body(f"delete {UUID_B}"))
    message = str(excinfo.value)
    assert '-      "content": "look up <norm:1>",' in message
    assert '+      "content": "delete <norm:1>",' in message
    assert UUID_B not in message.split("---", 1)[1]


@pytest.mark.parametrize("bad", [["(unclosed"], [""], [3], UUID_PATTERN])
def test_invalid_normalizers(bad: Any) -> None:
    with pytest.raises(LLMReplayError, match="normalizer"):
        replay("x", normalizers=bad)


# --------------------------------------------------------------------------- 3. set_defaults


def test_set_defaults_apply_to_replay(cassette_dir: Path) -> None:
    calls: list[httpx.Request] = []
    client = httpx.Client(transport=httpx.MockTransport(_app_handler(calls)))
    set_defaults(passthrough_hosts=["test"])
    with replay("d", cassette_dir=cassette_dir, mode="replay"):
        client.get("http://test/")
    assert len(calls) == 1


def test_set_defaults_are_read_when_the_block_starts(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport)

    @replay("late", cassette_dir=cassette_dir, mode="record")
    def record() -> None:
        client.post("http://localhost:11434/api/chat", json={"model": "m", "messages": []})

    @replay("late", cassette_dir=cassette_dir, mode="replay")
    def replay_elsewhere() -> None:
        url = "http://host.docker.internal:11434/api/chat"
        client.post(url, json={"model": "m", "messages": []})

    record()
    set_defaults(match_on=["method", "path", "body"])  # after the decorators were applied
    replay_elsewhere()
    assert len(fake.calls) == 1


def test_explicit_options_override_defaults(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport)
    set_defaults(passthrough_hosts=["api.openai.com"], allow_playback_repeats=True)
    with replay("o", cassette_dir=cassette_dir, mode="auto", passthrough_hosts=[]) as cassette:
        client.post(OPENAI_URL, json=chat_body())
    assert len(cassette) == 1
    with replay(
        "o",
        cassette_dir=cassette_dir,
        mode="replay",
        allow_playback_repeats=False,
        passthrough_hosts=[],
    ):
        client.post(OPENAI_URL, json=chat_body())
        with pytest.raises(CassetteMissError):
            client.post(OPENAI_URL, json=chat_body())


def test_defaults_beat_the_env_var(monkeypatch: pytest.MonkeyPatch, cassette_dir: Path) -> None:
    monkeypatch.setenv(ENV_PASSTHROUGH_HOSTS, "test")
    set_defaults(passthrough_hosts=["other"])
    client = httpx.Client(transport=httpx.MockTransport(_app_handler([])))
    with replay("e", cassette_dir=cassette_dir, mode="replay"), pytest.raises(CassetteMissError):
        client.get("http://test/")


def test_reset_defaults_restores_builtin_behaviour(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport)
    set_defaults(passthrough_hosts=["api.openai.com"], normalizers=[UUID_PATTERN])
    reset_defaults()
    with replay("r", cassette_dir=cassette_dir, mode="auto") as cassette:
        client.post(OPENAI_URL, json=chat_body())
    assert len(cassette) == 1


def test_set_defaults_merges_and_none_removes(fake: FakeLLM, cassette_dir: Path) -> None:
    from llm_replay.api import current_defaults

    set_defaults(passthrough_hosts=["test"], chunk_delay=0.0)
    set_defaults(normalizers=[UUID_PATTERN], passthrough_hosts=None)
    assert current_defaults() == {"chunk_delay": 0.0, "normalizers": (UUID_PATTERN,)}


def test_set_defaults_usage_log(fake: FakeLLM, cassette_dir: Path, tmp_path: Path) -> None:
    log = tmp_path / "used.txt"
    set_defaults(usage_log=log)
    with replay("u", cassette_dir=cassette_dir):
        pass
    assert log.read_text().strip().endswith("u.yaml")


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "replay"},
        {"name": "x"},
        {"cassette_dir": "x"},
        {"match_on": ["nope"]},
        {"chunk_delay": -1},
        {"chunk_delay": "slow"},
        {"normalizers": ["(bad"]},
        {"passthrough_hosts": "test"},
    ],
)
def test_set_defaults_rejects_invalid_options(options: dict[str, Any]) -> None:
    with pytest.raises(LLMReplayError):
        set_defaults(**options)
    from llm_replay.api import current_defaults

    assert current_defaults() == {}


def test_pytest_marker_and_ini_passthrough(pytester: pytest.Pytester) -> None:
    pytester.makeini(
        "[pytest]\nasyncio_default_fixture_loop_scope = function\n"
        "llm_replay_passthrough_hosts =\n    test\n    *.langfuse.com\n"
    )
    pytester.makepyfile(
        """
        import httpx
        import pytest

        CALLS = []

        def handler(request):
            CALLS.append(request)
            return httpx.Response(200, json={"n": len(CALLS)})

        client = httpx.Client(transport=httpx.MockTransport(handler))

        @pytest.mark.llm_replay(mode="replay")
        def test_ini():
            client.get("http://test/")
            client.get("https://cloud.langfuse.com/api")

        @pytest.mark.llm_replay(mode="replay", passthrough_hosts=["other"])
        def test_marker_wins():
            client.get("http://other/")
            with pytest.raises(Exception):
                client.get("http://test/")
        """
    )
    pytester.runpytest("-p", "no:cacheprovider").assert_outcomes(passed=2)


def test_pytest_env_beats_ini(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_PASSTHROUGH_HOSTS, "envhost")
    pytester.makeini(
        "[pytest]\nasyncio_default_fixture_loop_scope = function\n"
        "llm_replay_passthrough_hosts = test\n"
    )
    pytester.makepyfile(
        """
        import httpx
        import pytest

        client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200)))

        @pytest.mark.llm_replay(mode="replay")
        def test_env(llm_replay):
            client.get("http://envhost/")
            with pytest.raises(Exception):
                client.get("http://test/")
        """
    )
    pytester.runpytest("-p", "no:cacheprovider").assert_outcomes(passed=1)


# --------------------------------------------------------------------------- 4. AWS scrubbing


AWS_KEY_ID = "ASIAQWERTYUIOPASDFGH"


def test_x_amz_security_token_header_is_dropped() -> None:
    scrubbed = Scrubber().scrub_headers(
        {"X-Amz-Security-Token": "IQoJb3JpZ2luX2VjEJr//////////wEaCXVz", "accept": "*/*"}
    )
    assert scrubbed == {"accept": "*/*"}


def test_aws_access_key_ids_are_redacted() -> None:
    scrubber = Scrubber()
    credential = f"AWS4-HMAC-SHA256 Credential={AWS_KEY_ID}/20261210/us-east-1/bedrock/aws4"
    assert scrubber.scrub_text(credential).startswith("AWS4-HMAC-SHA256 Credential=AKIA-REDACTED/")
    assert scrubber.scrub_text("AKIAIOSFODNN7EXAMPLE") == "AKIA-REDACTED"
    assert scrubber.scrub_text("XAKIAIOSFODNN7EXAMPLE") == "XAKIAIOSFODNN7EXAMPLE"
    assert Scrubber(scrub_api_keys=False).scrub_text(AWS_KEY_ID) == AWS_KEY_ID


def test_bedrock_credentials_never_reach_disk(cassette_dir: Path) -> None:
    def bedrock(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"output": "ok"})

    client = httpx.Client(transport=httpx.MockTransport(bedrock))
    with replay("bedrock", cassette_dir=cassette_dir, mode="record"):
        client.post(
            "https://bedrock-runtime.us-east-1.amazonaws.com/model/m/converse",
            json={"messages": [], "note": AWS_KEY_ID},
            headers={
                "x-amz-security-token": "FwoGZXIvYXdzEJr//secret-session-token",
                "x-amz-date": "20261210T091500Z",
                "x-amz-content-sha256": "abc",
            },
        )
    text = (cassette_dir / "bedrock.yaml").read_text()
    assert "secret-session-token" not in text
    assert AWS_KEY_ID not in text
    assert "AKIA-REDACTED" in text


# --------------------------------------------------------------------------- 5. compact diffs


def _data_url(seed: str, size: int = 300_000) -> str:
    return "data:image/png;base64," + (seed * size)[:size]


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:12]


def test_huge_strings_are_compacted_in_miss_diffs(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport)
    recorded_image, live_image = _data_url("A"), _data_url("B")
    with replay("img", cassette_dir=cassette_dir, mode="record"):
        client.post(OPENAI_URL, json=chat_body(recorded_image))
    with (
        replay("img", cassette_dir=cassette_dir, mode="replay"),
        pytest.raises(CassetteMissError) as excinfo,
    ):
        client.post(OPENAI_URL, json=chat_body(live_image))
    message = str(excinfo.value)
    assert len(message.encode()) < 20_000
    assert f"[{len(live_image)} chars, sha256:{_sha(live_image)}]" in message
    assert f"sha256:{_sha(recorded_image)}" in message
    assert recorded_image in (cassette_dir / "img.yaml").read_text()


def test_equal_huge_strings_render_equal() -> None:
    image = _data_url("C", 600)
    matcher = RequestMatcher()
    live = _req({"model": "a", "image": image})
    recorded = _req({"model": "b", "image": image})
    diff = matcher.diff(live, recorded)
    assert f"sha256:{_sha(image)}" not in "".join(
        line for line in diff.splitlines() if line.startswith(("-", "+"))
    )
    rendered = f'"image": "{image[:64]}…[{len(image)} chars, sha256:{_sha(image)}]"'
    assert rendered in matcher._render(live)
    assert matcher.matches(_req({"image": image}), _req({"image": image}))


def test_short_strings_are_not_compacted() -> None:
    value = "x" * 512
    assert value in RequestMatcher()._render(_req({"v": value}))


def test_compiled_normalizers_via_config() -> None:
    pattern = re.compile(UUID_PATTERN)
    assert ReplayConfig.build(normalizers=[pattern]).normalizers == (pattern,)


def test_long_text_bodies_are_compacted() -> None:
    body = "x" * 2_000
    request = RecordedRequest("POST", OPENAI_URL, body=body)
    rendered = RequestMatcher()._render(request)
    assert rendered.endswith(f"…[2000 chars, sha256:{_sha(body)}]")
    assert len(rendered) < 200

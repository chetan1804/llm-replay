"""Request matching rules."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fakes import OPENAI_URL, FakeLLM, chat_body

from llm_replay import (
    DEFAULT_IGNORE_FIELDS,
    Cassette,
    CassetteMissError,
    Interaction,
    RecordedRequest,
    RecordedResponse,
    RequestMatcher,
    replay,
)


def _req(
    body: object = None, url: str = OPENAI_URL, method: str = "POST", **headers: str
) -> RecordedRequest:
    text = json.dumps(body, indent=2, sort_keys=True) if body is not None else None
    return RecordedRequest(method, url, {k.replace("_", "-"): v for k, v in headers.items()}, text)


def test_json_key_order_and_whitespace_do_not_matter() -> None:
    matcher = RequestMatcher()
    live = RecordedRequest("POST", OPENAI_URL, body='{"b": 1, "a": [1, 2]}')
    recorded = RecordedRequest("POST", OPENAI_URL, body='{\n  "a": [1, 2],\n  "b": 1\n}')
    assert matcher.matches(live, recorded)


@pytest.mark.parametrize(
    ("live", "recorded"),
    [
        ({"model": "m", "user": "alice"}, {"model": "m", "user": "bob"}),
        ({"model": "m", "metadata": {"run": 1}}, {"model": "m"}),
        ({"model": "m", "stream_options": {"include_usage": True}}, {"model": "m"}),
        ({"model": "m", "seed": None}, {"model": "m"}),
        ({"model": "m", "request_id": "r1"}, {"model": "m", "request_id": "r2"}),
    ],
)
def test_default_ignored_fields(live: dict[str, object], recorded: dict[str, object]) -> None:
    assert RequestMatcher().matches(_req(live), _req(recorded))


def test_seed_is_only_ignored_when_null() -> None:
    matcher = RequestMatcher()
    assert not matcher.matches(_req({"model": "m", "seed": 1}), _req({"model": "m", "seed": 2}))
    assert not matcher.matches(_req({"model": "m", "seed": 1}), _req({"model": "m"}))


def test_meaningful_differences_do_not_match() -> None:
    matcher = RequestMatcher()
    base = _req({"model": "m", "temperature": 0})
    assert not matcher.matches(_req({"model": "m", "temperature": 1}), base)
    assert not matcher.matches(_req({"model": "m", "temperature": 0}, method="PUT"), base)
    other_host = "https://api.example.com/v1/chat/completions"
    assert not matcher.matches(_req({"model": "m", "temperature": 0}, url=other_host), base)
    other_port = "http://localhost:8080/v1/chat"
    assert not matcher.matches(
        _req({"x": 1}, url="http://localhost:11434/v1/chat"), _req({"x": 1}, url=other_port)
    )


def test_query_is_ignored_by_default_but_can_be_matched() -> None:
    live = _req({"x": 1}, url=f"{OPENAI_URL}?api-version=2024-10-01")
    recorded = _req({"x": 1}, url=f"{OPENAI_URL}?api-version=2024-06-01")
    assert RequestMatcher().matches(live, recorded)
    assert not RequestMatcher(match_on=("method", "path", "query")).matches(live, recorded)


def test_custom_ignore_fields_and_dotted_paths() -> None:
    matcher = RequestMatcher(ignore_fields=(*DEFAULT_IGNORE_FIELDS, "temperature", "a.b", "x.y.z"))
    assert matcher.matches(
        _req({"temperature": 0, "a": {"b": 1, "c": 2}}),
        _req({"temperature": 1, "a": {"b": 9, "c": 2}}),
    )
    assert not matcher.matches(_req({"a": {"b": 1, "c": 2}}), _req({"a": {"b": 1, "c": 3}}))
    # Paths through missing keys and non-objects are harmless.
    assert matcher.matches(_req({"x": [1]}), _req({"x": [1]}))
    assert RequestMatcher(ignore_fields=("",)).matches(_req({"a": 1}), _req({"a": 1}))
    # ignore_fields replaces the defaults
    assert not RequestMatcher(ignore_fields=()).matches(_req({"user": "a"}), _req({"user": "b"}))


def test_headers_matching_skips_volatile_headers() -> None:
    matcher = RequestMatcher(match_on=("method", "path", "headers"))
    live = _req(None, content_type="application/json", user_agent="a", x_stainless_os="Linux")
    recorded = _req(None, content_type="application/json", user_agent="b", x_stainless_os="Mac")
    assert matcher.matches(live, recorded)
    assert not matcher.matches(_req(None, anthropic_version="2023-06-01"), recorded)


def test_volatile_headers_are_not_stored(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport, headers={"x-stainless-os": "Linux"})
    with replay("headers", cassette_dir=cassette_dir):
        client.post(OPENAI_URL, json=chat_body())
    headers = Cassette.load(cassette_dir / "headers.yaml").interactions[0].request.headers
    assert headers == {"accept": "*/*", "content-type": "application/json"}


def test_non_json_bodies_compare_as_text() -> None:
    matcher = RequestMatcher()
    assert matcher.matches(
        RecordedRequest("POST", OPENAI_URL, body="a=1"),
        RecordedRequest("POST", OPENAI_URL, body="a=1"),
    )
    assert not matcher.matches(
        RecordedRequest("POST", OPENAI_URL, body="a=1"),
        RecordedRequest("POST", OPENAI_URL, body="a=2"),
    )
    assert matcher.matches(RecordedRequest("GET", OPENAI_URL), RecordedRequest("GET", OPENAI_URL))


def test_custom_matcher_is_combined_with_match_on() -> None:
    def same_model(live: RecordedRequest, recorded: RecordedRequest) -> bool:
        return bool(live.json()["model"] == recorded.json()["model"])

    only_custom = RequestMatcher(match_on=(), matcher=same_model)
    assert only_custom.matches(_req({"model": "m", "p": 1}), _req({"model": "m", "p": 2}))
    combined = RequestMatcher(matcher=same_model)
    assert not combined.matches(_req({"model": "m", "p": 1}), _req({"model": "m", "p": 2}))
    assert combined.mismatched_fields(_req({"model": "a"}), _req({"model": "b"})) == [
        "body",
        "custom matcher",
    ]


def test_unknown_field_raises() -> None:
    with pytest.raises(ValueError, match="unknown match field"):
        RequestMatcher().value(_req({}), "colour")


def test_closest_and_diff() -> None:
    matcher = RequestMatcher(match_on=("method", "host", "path", "body", "headers"))
    response = RecordedResponse(200)
    interactions = [
        Interaction(
            _req({"q": "unrelated question about birds"}, url="https://x.test/a"), response
        ),
        Interaction(_req({"q": "capital of France"}, content_type="application/json"), response),
    ]
    found = matcher.closest(_req({"q": "capital of Spain"}), interactions)
    assert found is not None
    assert found[0] == 1
    diff = matcher.diff(_req({"q": "capital of Spain"}), found[1].request)
    assert diff.startswith("--- recorded\n+++ live")
    assert '-  "q": "capital of France"' in diff
    assert "-content-type: application/json" in diff
    assert matcher.closest(_req({}), []) is None


def test_long_diffs_are_truncated() -> None:
    matcher = RequestMatcher()
    live = _req({f"k{n}": n for n in range(200)})
    recorded = _req({f"k{n}": -n for n in range(200)})
    diff = matcher.diff(live, recorded)
    assert "more diff lines" in diff
    assert len(diff.splitlines()) <= 81


def test_match_options_through_replay(fake: FakeLLM, cassette_dir: Path) -> None:
    client = httpx.Client(transport=fake.transport)
    with replay("opts", cassette_dir=cassette_dir):
        client.post(OPENAI_URL, json=chat_body(temperature=0.1))
    with replay(
        "opts",
        cassette_dir=cassette_dir,
        mode="replay",
        ignore_fields=(*DEFAULT_IGNORE_FIELDS, "temperature"),
    ):
        client.post(OPENAI_URL, json=chat_body(temperature=0.9))
    with pytest.raises(CassetteMissError), replay("opts", cassette_dir=cassette_dir, mode="replay"):
        client.post(OPENAI_URL, json=chat_body(temperature=0.9))
    with replay(
        "opts",
        cassette_dir=cassette_dir,
        mode="replay",
        match_on=("method", "path"),
        matcher=lambda live, recorded: True,
    ):
        client.post(OPENAI_URL, json=chat_body("totally different"))
    assert len(fake.calls) == 1

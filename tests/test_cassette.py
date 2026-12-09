from __future__ import annotations

import gzip
import json
import threading
from pathlib import Path

import httpx
import pytest
import yaml

from llm_replay import Cassette, CassetteFormatError, Interaction, RecordedRequest, RecordedResponse
from llm_replay.cassette import (
    NOT_JSON,
    Usage,
    decode_body,
    encode_body,
    extract_usage,
    normalize_headers,
)


def _interaction(n: int = 1) -> Interaction:
    return Interaction(
        request=RecordedRequest(
            "POST",
            "https://api.openai.com/v1/chat/completions",
            {"content-type": "application/json"},
            json.dumps({"model": "gpt-4o-mini", "n": n}, indent=2, sort_keys=True),
        ),
        response=RecordedResponse(
            200, {"content-type": "application/json"}, json.dumps({"ok": n}, indent=2)
        ),
        usage=Usage("gpt-4o-mini", 3, 4, 7),
    )


def test_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    cassette = Cassette(path, [_interaction(1), _interaction(2)])
    streamed = _interaction(3)
    streamed.response = RecordedResponse(
        200,
        {"content-type": "text/event-stream"},
        stream=['data: {"a": 1}', "data: [DONE]"],
        stream_format="sse",
    )
    streamed.usage = None
    cassette.interactions.append(streamed)
    binary = _interaction(4)
    binary.response.body, binary.response.body_encoding = encode_body(b"\xff\x00", sort_keys=False)
    cassette.interactions.append(binary)
    cassette.save()

    loaded = Cassette.load(path)
    assert loaded.to_dict() == cassette.to_dict()
    assert loaded.interactions[2].response.content() == b'data: {"a": 1}\n\ndata: [DONE]\n\n'
    assert loaded.interactions[3].response.content() == b"\xff\x00"


def test_yaml_is_readable(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    Cassette(path, [_interaction()]).save()
    text = path.read_text()
    data = yaml.safe_load(text)
    assert data["version"] == 1
    assert "body: |-\n" in text  # pretty JSON as a block literal, not an escaped string
    assert '"model": "gpt-4o-mini"' in text
    assert data["interactions"][0]["usage"] == {
        "model": "gpt-4o-mini",
        "input_tokens": 3,
        "output_tokens": 4,
        "total_tokens": 7,
    }


def test_missing_and_empty_files(tmp_path: Path) -> None:
    assert len(Cassette.load(tmp_path / "nope.yaml")) == 0
    empty = tmp_path / "empty.yaml"
    empty.write_text("")
    assert len(Cassette.load(empty)) == 0


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("a: [unclosed", "not valid YAML"),
        ("- just a list", "not a llm-replay cassette"),
        ("version: 99\ninteractions: []", "version 99 is not supported"),
        ("version: 1\ninteractions:\n- request: {}\n", "malformed interaction"),
    ],
)
def test_bad_files(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(content)
    with pytest.raises(CassetteFormatError, match=message):
        Cassette.load(path)


def test_body_encoding() -> None:
    assert encode_body(b"", sort_keys=True) == (None, "text")
    assert encode_body(b'{"b":1,"a":2}', sort_keys=True) == ('{\n  "a": 2,\n  "b": 1\n}', "text")
    assert encode_body(b'{"b":1,"a":2}', sort_keys=False)[0] == '{\n  "b": 1,\n  "a": 2\n}'
    assert encode_body(b"{not json", sort_keys=True) == ("{not json", "text")
    assert encode_body(b"plain", sort_keys=True) == ("plain", "text")
    body, encoding = encode_body(b"\x89PNG\xff", sort_keys=True)
    assert encoding == "base64"
    assert decode_body(body, encoding) == b"\x89PNG\xff"
    assert decode_body(None, "text") == b""


def test_request_helpers() -> None:
    request = httpx.Request(
        "post", "http://LOCALHOST:11434/v1/chat?b=2&a=1", json={"x": 1}, headers={"X-A": "1"}
    )
    recorded = RecordedRequest.from_httpx(request)
    assert recorded.method == "POST"
    assert recorded.host == "localhost:11434"
    assert recorded.scheme == "http"
    assert recorded.path == "/v1/chat"
    assert recorded.query == [("a", "1"), ("b", "2")]
    assert recorded.headers["x-a"] == "1"
    assert recorded.json() == {"x": 1}
    assert RecordedRequest("GET", "https://x.test/").json() is NOT_JSON
    assert repr(NOT_JSON) == "NOT_JSON"
    assert normalize_headers([("A", "1"), ("a", "2")]) == {"a": "1, 2"}


def test_extract_usage_shapes() -> None:
    assert extract_usage([{"usage": {"prompt_tokens": 1, "completion_tokens": 2}}]) == Usage(
        None, 1, 2, 3
    )
    anthropic = [
        {"type": "message_start", "message": {"model": "claude", "usage": {"input_tokens": 9}}},
        {"type": "message_delta", "usage": {"output_tokens": 4}},
    ]
    assert extract_usage(anthropic) == Usage("claude", 9, 4, 13)
    responses_api = [
        {
            "type": "response.completed",
            "response": {
                "model": "gpt-4.1",
                "usage": {"input_tokens": 2, "output_tokens": 3, "total_tokens": 5},
            },
        }
    ]
    assert extract_usage(responses_api) == Usage("gpt-4.1", 2, 3, 5)
    ollama = [{"model": "llama3", "prompt_eval_count": 5, "eval_count": 4, "done": True}]
    assert extract_usage(ollama) == Usage("llama3", 5, 4, 9)
    assert extract_usage([{"usage": {"total_tokens": 8}}], fallback_model="m") == Usage(
        "m", 0, 0, 8
    )
    assert extract_usage([{"choices": []}, "not a dict", {"usage": {"other": 1}}]) is None


def test_find_plays_in_order_and_add_saves(tmp_path: Path) -> None:
    cassette = Cassette(tmp_path / "c.yaml", [_interaction(1), _interaction(1)])
    first = cassette.find(lambda i: True)
    second = cassette.find(lambda i: True)
    assert first is cassette.interactions[0]
    assert second is cassette.interactions[1]
    assert cassette.find(lambda i: True) is None
    assert cassette.find(lambda i: True, allow_repeats=True) is second
    assert cassette.play_count == 3
    assert cassette.all_played
    assert not cassette.has_unplayed_match(lambda i: True)

    cassette.add(_interaction(2))
    assert len(Cassette.load(cassette.path)) == 3
    assert repr(cassette).endswith("interactions=3)")


def test_discard_on_write(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    Cassette(path, [_interaction(1), _interaction(2)]).save()
    cassette = Cassette.load(path)
    cassette.discard_on_write()
    assert cassette.find(lambda i: True) is None
    cassette.add(_interaction(3))
    assert [i.response.json() for i in Cassette.load(path).interactions] == [{"ok": 3}]


def test_concurrent_adds_are_all_saved(tmp_path: Path) -> None:
    cassette = Cassette(tmp_path / "c.yaml")
    threads = [threading.Thread(target=cassette.add, args=(_interaction(n),)) for n in range(25)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(Cassette.load(cassette.path)) == 25
    assert not list(tmp_path.glob("*.tmp"))


def test_gzip_is_not_stored_encoded() -> None:
    # Guard for the transport: httpx decodes before we store anything.
    raw = gzip.compress(b'{"a": 1}')
    response = httpx.Response(200, headers={"content-encoding": "gzip"}, content=raw)
    assert response.read() == b'{"a": 1}'

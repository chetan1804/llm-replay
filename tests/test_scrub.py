"""Secret scrubbing. The headline test proves no key ever reaches disk."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest
from fakes import OPENAI_URL, chat_body

from llm_replay import Cassette, CassetteMissError, Scrubber, replay
from llm_replay.cassette import RecordedRequest, RecordedResponse

OPENAI_KEY = "sk-proj-AbCdEf0123456789AbCdEf0123456789"
ANTHROPIC_KEY = "sk-ant-api03-ZyXwVu9876543210ZyXwVu9876543210"
AZURE_KEY = "3f9a1c0e7b2d4a6f8e1c3b5d7f9a0c2e"  # no recognisable shape: header must be dropped
GOOGLE_KEY = "AIzaSyA1234567890abcdefghijklmnopqrstuv"
ORG = "org-SecretOrganisation42"
COOKIE = "session=very-secret-cookie-value"
PRIVATE_NOTE = "patient-id-12345"

SECRETS = [OPENAI_KEY, ANTHROPIC_KEY, AZURE_KEY, GOOGLE_KEY, ORG, COOKIE, PRIVATE_NOTE]


def _leaky_upstream(request: httpx.Request) -> httpx.Response:
    """An upstream that echoes secrets back in headers, body and stream."""
    body = json.loads(request.content)
    headers = {
        "openai-organization": ORG,
        "set-cookie": COOKIE,
        "x-echo-key": OPENAI_KEY,
    }
    if body.get("stream"):
        events = f'data: {{"echo": "{OPENAI_KEY}", "note": "{PRIVATE_NOTE}"}}\n\ndata: [DONE]\n\n'
        return httpx.Response(
            200,
            headers={**headers, "content-type": "text/event-stream"},
            content=events.encode(),
        )
    return httpx.Response(
        200, headers=headers, json={"echo": body, "key": ANTHROPIC_KEY, "note": PRIVATE_NOTE}
    )


def test_no_secret_ever_reaches_disk(tmp_path: Path) -> None:
    cassette_dir = tmp_path / "cassettes"
    client = httpx.Client(
        transport=httpx.MockTransport(_leaky_upstream),
        headers={
            "Authorization": f"Bearer {OPENAI_KEY}",
            "x-api-key": ANTHROPIC_KEY,
            "api-key": AZURE_KEY,
            "OpenAI-Organization": ORG,
            "Cookie": COOKIE,
        },
    )
    url = f"{OPENAI_URL}?key={GOOGLE_KEY}"
    prompt = f"my key is {OPENAI_KEY}, note {PRIVATE_NOTE}"
    with replay(
        "secrets", cassette_dir=cassette_dir, scrubbers=[(r"patient-id-\d+", "patient-id-XXX")]
    ):
        live = client.post(url, json=chat_body(prompt))
        with client.stream("POST", url, json=chat_body(prompt, stream=True)) as stream:
            stream.read()
    # Your code still saw the real response while recording.
    assert live.json()["key"] == ANTHROPIC_KEY

    written = b"".join(p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
    assert written, "expected the cassette to be written"
    for secret in SECRETS:
        assert secret.encode() not in written, f"{secret} leaked to disk"
    assert b"sk-REDACTED" in written
    assert b"patient-id-XXX" in written

    # The scrubbed cassette still replays (the live request is scrubbed the same way).
    with replay(
        "secrets",
        cassette_dir=cassette_dir,
        mode="replay",
        scrubbers=[(r"patient-id-\d+", "patient-id-XXX")],
    ):
        replayed = client.post(url, json=chat_body(prompt))
    assert replayed.json()["note"] == "patient-id-XXX"


def test_scrubbed_headers_are_dropped_and_others_kept() -> None:
    scrubber = Scrubber()
    request = RecordedRequest(
        "POST",
        "https://x.test/v1?key=abc&api_key=def&model=m",
        {
            "authorization": "Bearer abc",
            "x-api-key": "k",
            "api-key": "k",
            "cookie": "c",
            "content-type": "application/json",
            "anthropic-version": "2023-06-01",
        },
        "{}",
    )
    scrubbed = scrubber.scrub_request(request)
    assert scrubbed.headers == {
        "content-type": "application/json",
        "anthropic-version": "2023-06-01",
    }
    assert scrubbed.url == "https://x.test/v1?key=REDACTED&api_key=REDACTED&model=m"
    assert request.headers["authorization"] == "Bearer abc"  # original untouched


def test_custom_header_list_and_disabling_key_patterns() -> None:
    scrubber = Scrubber(headers=("x-custom",), scrub_api_keys=False, query_params=())
    request = RecordedRequest(
        "GET", f"https://x.test/?key={GOOGLE_KEY}", {"x-custom": "1", "authorization": "keep"}
    )
    scrubbed = scrubber.scrub_request(request)
    assert scrubbed.headers == {"authorization": "keep"}
    assert GOOGLE_KEY in scrubbed.url


def test_patterns_cover_known_key_shapes() -> None:
    text = " ".join(
        [
            OPENAI_KEY,
            ANTHROPIC_KEY,
            GOOGLE_KEY,
            "gsk_" + "a" * 30,
            "hf_" + "b" * 30,
            "xai-" + "c" * 30,
            "Bearer abcdefghijklmnopqrstuvwxyz.123",
            "sk-short",
        ]
    )
    scrubbed = Scrubber().scrub_text(text)
    assert scrubbed == (
        "sk-REDACTED sk-ant-REDACTED AIza-REDACTED gsk_REDACTED hf_REDACTED xai-REDACTED "
        "Bearer REDACTED sk-short"
    )
    assert Scrubber().scrub_text(scrubbed) == scrubbed  # idempotent


def test_compiled_patterns_and_binary_bodies() -> None:
    scrubber = Scrubber(patterns=((re.compile(r"secret"), "[gone]"),))
    response = RecordedResponse(200, {}, body="AAEC", body_encoding="base64")
    assert scrubber.scrub_response(response).body == "AAEC"
    assert scrubber.scrub_text("a secret") == "a [gone]"
    assert scrubber.scrub_response(RecordedResponse(200)).body is None


def test_scrub_headers_option_replaces_defaults(tmp_path: Path) -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})),
        headers={"x-internal-token": "tok", "authorization": "Basic dXNlcg=="},
    )
    with replay("hdr", cassette_dir=tmp_path, scrub_headers=["x-internal-token"]):
        client.post("https://x.test/", json={})
    headers = Cassette.load(tmp_path / "hdr.yaml").interactions[0].request.headers
    assert "x-internal-token" not in headers
    assert headers["authorization"] == "Basic dXNlcg=="


def test_matching_works_against_scrubbed_cassette(tmp_path: Path) -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    with replay("m", cassette_dir=tmp_path):
        client.post("https://x.test/", json={"prompt": f"key {OPENAI_KEY}"})
    with replay("m", cassette_dir=tmp_path, mode="replay"):
        client.post("https://x.test/", json={"prompt": "key sk-proj-ADifferentKeyValue123456789"})
    with (
        pytest.raises(CassetteMissError) as excinfo,
        replay("m", cassette_dir=tmp_path, mode="replay"),
    ):
        client.post("https://x.test/", json={"prompt": f"another prompt {OPENAI_KEY}"})
    assert OPENAI_KEY not in str(excinfo.value)  # miss errors show the scrubbed request

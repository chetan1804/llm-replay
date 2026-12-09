"""A fake LLM server so the examples run offline, instantly and for free.

You do not need anything like this in your own code: there the first run talks
to the real API and llm-replay records it. The examples use this stand-in so
that `python examples/openai_sdk_example.py` works without an API key.

It answers OpenAI chat completions, Anthropic messages and Ollama's native
chat API, streaming or not, by summarising the last user message.
"""

from __future__ import annotations

import json
import sys
from typing import Any

try:  # recent OpenAI / Anthropic SDKs use httpx2, older ones httpx
    import httpx2 as sdk_httpx
except ImportError:
    import httpx as sdk_httpx  # type: ignore[no-redef]


def _reply(body: dict[str, Any]) -> str:
    messages = body.get("messages") or [{"content": ""}]
    content = messages[-1].get("content", "")
    if isinstance(content, list):  # Anthropic content blocks
        content = " ".join(part.get("text", "") for part in content)
    return f"Summary: {content}"


def _sse(events: list[Any], named: bool = False) -> bytes:
    lines = []
    for event in events:
        data = event if isinstance(event, str) else json.dumps(event)
        prefix = f"event: {event['type']}\n" if named and isinstance(event, dict) else ""
        lines.append(f"{prefix}data: {data}\n\n")
    return "".join(lines).encode()


def _openai(body: dict[str, Any], text: str) -> tuple[str, Any]:
    usage = {"prompt_tokens": 25, "completion_tokens": 12, "total_tokens": 37}
    if not body.get("stream"):
        return "application/json", {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": usage,
        }
    base = {
        "id": "chatcmpl-fake",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": body["model"],
    }
    events: list[Any] = [
        {**base, "choices": [{"index": 0, "delta": {"content": f"{word} "}, "finish_reason": None}]}
        for word in text.split(" ")
    ]
    events.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    if (body.get("stream_options") or {}).get("include_usage"):
        events.append({**base, "choices": [], "usage": usage})
    events.append("[DONE]")
    return "text/event-stream", _sse(events)


def _anthropic(body: dict[str, Any], text: str) -> tuple[str, Any]:
    message = {
        "id": "msg_fake",
        "type": "message",
        "role": "assistant",
        "model": body["model"],
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 25, "output_tokens": 12},
    }
    if not body.get("stream"):
        return "application/json", message
    start = {
        **message,
        "content": [],
        "stop_reason": None,
        "usage": {"input_tokens": 25, "output_tokens": 1},
    }
    events: list[Any] = [
        {"type": "message_start", "message": start},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    ]
    events += [
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": word + " "},
        }
        for word in text.split(" ")
    ]
    events += [
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 12},
        },
        {"type": "message_stop"},
    ]
    return "text/event-stream", _sse(events, named=True)


def _ollama(body: dict[str, Any], text: str) -> tuple[str, Any]:
    done = {"model": body["model"], "done": True, "prompt_eval_count": 25, "eval_count": 12}
    if body.get("stream") is False:
        return "application/json", {**done, "message": {"role": "assistant", "content": text}}
    lines = [
        {
            "model": body["model"],
            "message": {"role": "assistant", "content": word + " "},
            "done": False,
        }
        for word in text.split(" ")
    ]
    lines.append(done)
    return "application/x-ndjson", "".join(json.dumps(line) + "\n" for line in lines).encode()


def handle(request: Any) -> Any:
    """``MockTransport`` handler: route by path, answer with the request's library."""
    # Build the response with the request's own library (httpx or httpx2).
    module = sys.modules[type(request).__module__.partition(".")[0]]
    body = json.loads(request.content or b"{}")
    path = request.url.path
    text = _reply(body)
    if path.endswith("/chat/completions"):
        content_type, payload = _openai(body, text)
    elif path.endswith("/messages"):
        content_type, payload = _anthropic(body, text)
    elif path.endswith("/api/chat"):
        content_type, payload = _ollama(body, text)
    else:
        return sdk_httpx.Response(404, json={"error": f"fake server has no {path}"})
    module = (
        sdk_httpx
        if type(request).__module__.startswith(sdk_httpx.__name__)
        else __import__("httpx")
    )
    if isinstance(payload, bytes):
        return module.Response(200, headers={"content-type": content_type}, content=payload)
    return module.Response(200, json=payload)


def fake_http_client() -> Any:
    """An HTTP client for the OpenAI / Anthropic SDKs that talks to the fake server."""
    return sdk_httpx.Client(transport=sdk_httpx.MockTransport(handle))


def fake_async_http_client() -> Any:
    return sdk_httpx.AsyncClient(transport=sdk_httpx.MockTransport(handle))


def fake_httpx_client() -> Any:
    """A plain ``httpx.Client`` that talks to the fake server (for raw httpx calls)."""
    import httpx

    return httpx.Client(transport=httpx.MockTransport(handle))

"""A fake LLM upstream for tests: speaks OpenAI, Anthropic and Ollama shapes.

Nothing here touches the network. ``FakeLLM`` is an ``httpx.MockTransport``
handler that counts calls, so tests can prove whether upstream was reached.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from llm_replay._compat import flavor_of

OPENAI_MODEL = "gpt-4o-mini"
ANTHROPIC_MODEL = "claude-3-5-haiku-latest"


def sse(events: list[dict[str, Any] | str], *, named: bool = False) -> bytes:
    """Encode events as a Server-Sent Events body."""
    out = []
    for event in events:
        if isinstance(event, str):
            out.append(f"data: {event}\n\n")
        elif named:
            out.append(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n")
        else:
            out.append(f"data: {json.dumps(event)}\n\n")
    return "".join(out).encode()


def openai_chat(text: str, *, model: str = OPENAI_MODEL) -> dict[str, Any]:
    return {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
                "logprobs": None,
            }
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }


def openai_chat_stream(text: str, *, model: str = OPENAI_MODEL, usage: bool = True) -> bytes:
    base = {"id": "chatcmpl-123", "object": "chat.completion.chunk", "created": 1, "model": model}
    events: list[dict[str, Any] | str] = [
        {
            **base,
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}
            ],
        }
    ]
    for word in text.split(" "):
        events.append(
            {
                **base,
                "choices": [{"index": 0, "delta": {"content": word + " "}, "finish_reason": None}],
            }
        )
    events.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    if usage:
        events.append(
            {
                **base,
                "choices": [],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
            }
        )
    events.append("[DONE]")
    return sse(events)


def anthropic_message(text: str, *, model: str = ANTHROPIC_MODEL) -> dict[str, Any]:
    return {
        "id": "msg_123",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 20, "output_tokens": 9},
    }


def anthropic_stream(text: str, *, model: str = ANTHROPIC_MODEL) -> bytes:
    message = anthropic_message("", model=model)
    message["content"] = []
    message["stop_reason"] = None
    message["usage"] = {"input_tokens": 20, "output_tokens": 1}
    events: list[dict[str, Any] | str] = [
        {"type": "message_start", "message": message},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
    ]
    for word in text.split(" "):
        events.append(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": word + " "},
            }
        )
    events += [
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 9},
        },
        {"type": "message_stop"},
    ]
    return sse(events, named=True)


class FakeLLM:
    """An upstream LLM API simulator. Each reply says which call number it was."""

    def __init__(self, reply: str = "Hello from the fake LLM") -> None:
        self.reply = reply
        self.calls: list[httpx.Request] = []

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def transport_for(self, flavor: Any) -> Any:
        """A ``MockTransport`` of another httpx-like library (e.g. httpx2)."""
        return flavor.MockTransport(self)

    def text(self) -> str:
        return f"{self.reply} #{len(self.calls)}"

    def __call__(self, request: httpx.Request) -> httpx.Response:
        flavor = flavor_of(request)  # answer httpx with httpx, httpx2 with httpx2
        self.calls.append(request)
        body: dict[str, Any] = json.loads(request.content) if request.content else {}
        path = request.url.path
        stream = bool(body.get("stream"))
        if path.endswith("/chat/completions"):
            if stream:
                return _event_stream(flavor, openai_chat_stream(self.text(), model=body["model"]))
            return flavor.Response(200, json=openai_chat(self.text(), model=body["model"]))
        if path.endswith("/messages"):
            if stream:
                return _event_stream(flavor, anthropic_stream(self.text(), model=body["model"]))
            return flavor.Response(200, json=anthropic_message(self.text(), model=body["model"]))
        if path.endswith("/api/chat"):  # Ollama native API, NDJSON when streaming
            if stream:
                lines = [
                    {"model": body["model"], "message": {"content": w + " "}, "done": False}
                    for w in self.text().split(" ")
                ]
                lines.append(
                    {"model": body["model"], "done": True, "prompt_eval_count": 5, "eval_count": 4}
                )
                content = "".join(json.dumps(line) + "\n" for line in lines).encode()
                return flavor.Response(
                    200, headers={"content-type": "application/x-ndjson"}, content=content
                )
            return flavor.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {"role": "assistant", "content": self.text()},
                    "done": True,
                    "prompt_eval_count": 5,
                    "eval_count": 4,
                },
            )
        return flavor.Response(200, json={"echo": body, "call": len(self.calls)})


def _event_stream(flavor: Any, content: bytes) -> Any:
    return flavor.Response(200, headers={"content-type": "text/event-stream"}, content=content)


def chat_body(prompt: str = "Say hello", **extra: Any) -> dict[str, Any]:
    return {"model": OPENAI_MODEL, "messages": [{"role": "user", "content": prompt}], **extra}


OPENAI_URL = "https://api.openai.com/v1/chat/completions"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"

"""Record Anthropic SDK calls once, replay them forever (sync and async).

python examples/anthropic_sdk_example.py
    Offline: a fake server stands in for Anthropic. The first run records
    examples/cassettes/anthropic_messages.yaml, every later run replays it.

ANTHROPIC_API_KEY=sk-ant-... python examples/anthropic_sdk_example.py --live
    Re-record against the real Anthropic API.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import anthropic
from fake_llm import fake_async_http_client, fake_http_client

from llm_replay import replay

CASSETTES = Path(__file__).parent / "cassettes"
MODEL = "claude-haiku-4-5"
MESSAGES = [{"role": "user", "content": "Name one benefit of deterministic tests."}]
LIVE = "--live" in sys.argv
MODE = "record" if LIVE else None


@replay("anthropic_messages", cassette_dir=CASSETTES, mode=MODE)
def sync_calls() -> None:
    client = (
        anthropic.Anthropic()
        if LIVE
        else anthropic.Anthropic(api_key="sk-ant-fake", http_client=fake_http_client(anthropic))
    )
    message = client.messages.create(model=MODEL, max_tokens=100, messages=MESSAGES)
    block = message.content[0]
    print("message:", block.text if block.type == "text" else block)

    print("stream: ", end="")
    with client.messages.stream(model=MODEL, max_tokens=100, messages=MESSAGES) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
    print(f"\n         ({stream.get_final_message().usage.output_tokens} output tokens)")


@replay("anthropic_async", cassette_dir=CASSETTES, mode=MODE)
async def async_call() -> None:
    client = (
        anthropic.AsyncAnthropic()
        if LIVE
        else anthropic.AsyncAnthropic(
            api_key="sk-ant-fake", http_client=fake_async_http_client(anthropic)
        )
    )
    message = await client.messages.create(model=MODEL, max_tokens=100, messages=MESSAGES)
    block = message.content[0]
    print("async:  ", block.text if block.type == "text" else block)


if __name__ == "__main__":
    sync_calls()
    asyncio.run(async_call())

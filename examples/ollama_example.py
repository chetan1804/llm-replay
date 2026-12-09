"""Record calls to a local Ollama server once, replay them anywhere (CI has no Ollama).

    python examples/ollama_example.py
        Offline: a fake server stands in for Ollama on localhost:11434.

    python examples/ollama_example.py --live
        Re-record against a real local Ollama (`ollama pull llama3.2` first).

Both of Ollama's APIs are covered: the OpenAI-compatible one through the OpenAI
SDK with a custom base_url, and the native /api/chat (NDJSON streaming) through
plain httpx.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import openai
from fake_llm import fake_http_client, fake_httpx_client

from llm_replay import replay

CASSETTES = Path(__file__).parent / "cassettes"
OLLAMA = "http://localhost:11434"
MODEL = "llama3.2"
MESSAGES = [{"role": "user", "content": "Say hello from a local model."}]


def main() -> None:
    live = "--live" in sys.argv
    sdk = (
        openai.OpenAI(base_url=f"{OLLAMA}/v1", api_key="ollama")
        if live
        else openai.OpenAI(
            base_url=f"{OLLAMA}/v1", api_key="ollama", http_client=fake_http_client(openai)
        )
    )
    raw = httpx.Client(base_url=OLLAMA) if live else fake_httpx_client()

    with replay("ollama", cassette_dir=CASSETTES, mode="record" if live else None) as cassette:
        completion = sdk.chat.completions.create(model=MODEL, messages=MESSAGES)
        print("openai-compatible:", completion.choices[0].message.content)

        print("native stream:    ", end="")
        with raw.stream(
            "POST", f"{OLLAMA}/api/chat", json={"model": MODEL, "messages": MESSAGES}
        ) as response:
            for line in response.iter_lines():
                if line:
                    print(
                        json.loads(line).get("message", {}).get("content", ""), end="", flush=True
                    )
        print()

    print(f"\n{cassette.recorded} recorded, {cassette.replayed} replayed")


if __name__ == "__main__":
    main()

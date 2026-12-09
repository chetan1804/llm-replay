"""Record OpenAI SDK calls once, replay them forever.

    python examples/openai_sdk_example.py
        Offline: a fake server stands in for OpenAI. The first run records
        examples/cassettes/openai_chat.yaml, every later run replays it.

    OPENAI_API_KEY=sk-... python examples/openai_sdk_example.py --live
        Re-record against the real OpenAI API (costs a fraction of a cent).

The only llm-replay line in your own code is the `with replay(...)` block.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import openai
from fake_llm import fake_http_client

from llm_replay import replay

CASSETTES = Path(__file__).parent / "cassettes"
MODEL = "gpt-4o-mini"
PROMPT = [{"role": "user", "content": "In one sentence: why should tests not call paid APIs?"}]


def main() -> None:
    live = "--live" in sys.argv
    client = (
        openai.OpenAI()
        if live
        else openai.OpenAI(api_key="sk-fake", http_client=fake_http_client(openai))
    )

    start = time.perf_counter()
    with replay("openai_chat", cassette_dir=CASSETTES, mode="record" if live else None) as cassette:
        completion = client.chat.completions.create(model=MODEL, messages=PROMPT)
        print("chat:   ", completion.choices[0].message.content)

        stream = client.chat.completions.create(
            model=MODEL, messages=PROMPT, stream=True, stream_options={"include_usage": True}
        )
        print("stream: ", end="")
        for chunk in stream:
            if chunk.choices:
                print(chunk.choices[0].delta.content or "", end="", flush=True)
        print()

    elapsed = (time.perf_counter() - start) * 1000
    print(f"\n{cassette.recorded} recorded, {cassette.replayed} replayed in {elapsed:.0f} ms")
    print(f"cassette: {cassette.path}")


if __name__ == "__main__":
    main()

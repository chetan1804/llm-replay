"""Using llm-replay from pytest.

    pytest examples/test_with_pytest.py
        Records the first time, then replays.
    pytest examples/test_with_pytest.py --llm-replay-mode=replay
        What CI runs: never calls an API; a missing cassette fails the test.

In a real project you would drop the `fake_http_client(openai)` and the
`cassette_dir` marker below: your client talks to the real API on the first
run, and cassettes go to tests/cassettes/<test file>/<test name>.yaml.
"""

from __future__ import annotations

from pathlib import Path

import openai
import pytest
from fake_llm import fake_http_client

from llm_replay import Cassette

# Keep this example's cassettes next to it (normally you would not need this).
pytestmark = pytest.mark.llm_replay(cassette_dir=Path(__file__).parent / "cassettes" / "pytest")


def summarise(client: openai.OpenAI, text: str) -> str:
    """The code under test: any function that calls an LLM."""
    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": f"Summarise: {text}"}],
        temperature=0,
    )
    return completion.choices[0].message.content or ""


@pytest.fixture
def client() -> openai.OpenAI:
    # max_retries=0: a cassette miss fails at once instead of being retried.
    return openai.OpenAI(api_key="sk-fake", http_client=fake_http_client(openai), max_retries=0)


def test_summary_mentions_the_cat(llm_replay: Cassette, client: openai.OpenAI) -> None:
    """The fixture names the cassette after the test.

    Here: test_with_pytest/test_summary_mentions_the_cat.yaml
    """
    assert "cat" in summarise(client, "The cat sat on the mat.").lower()
    assert llm_replay.recorded + llm_replay.replayed == 1


@pytest.mark.parametrize("animal", ["dog", "owl"])
def test_parametrized(llm_replay: Cassette, client: openai.OpenAI, animal: str) -> None:
    """One cassette per parameter: test_parametrized[dog].yaml, test_parametrized[owl].yaml."""
    assert animal in summarise(client, f"The {animal} slept.").lower()


@pytest.mark.llm_replay(name="shared/summaries", allow_playback_repeats=True)
def test_marker_only(client: openai.OpenAI) -> None:
    """The marker alone is enough, and can set the cassette name and any replay() option."""
    assert summarise(client, "The cat sat on the mat.") == summarise(
        client, "The cat sat on the mat."
    )

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fakes import FakeLLM

from llm_replay import api
from llm_replay.config import ENV_DIR, ENV_MODE, ENV_USAGE_LOG

pytest_plugins = ["pytester"]


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """No env var leaks in from the shell or CI, and no patch leaks out of a test."""
    for name in (ENV_MODE, ENV_DIR, ENV_USAGE_LOG):
        monkeypatch.delenv(name, raising=False)
    yield
    assert httpx.Client._transport_for_url is api._original_sync
    assert httpx.AsyncClient._transport_for_url is api._original_async
    assert api.active_session() is None


@pytest.fixture
def fake() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def cassette_dir(tmp_path: Path) -> Path:
    return tmp_path / "cassettes"

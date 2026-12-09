from __future__ import annotations

import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeLLM

from llm_replay import api
from llm_replay._compat import installed_flavors
from llm_replay.config import ENV_DIR, ENV_MODE, ENV_USAGE_LOG

pytest_plugins = ["pytester"]


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """No env var leaks in from the shell or CI, and no patch leaks out of a test."""
    for name in (ENV_MODE, ENV_DIR, ENV_USAGE_LOG):
        monkeypatch.delenv(name, raising=False)
    yield
    for flavor in installed_flavors():
        for cls in (flavor.Client, flavor.AsyncClient):
            assert not hasattr(cls._transport_for_url, "__llm_replay_original__")
    assert api.active_session() is None
    assert not api._patched


_LOOPBACK = {"localhost", "127.0.0.1", "::1"}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Zero-cost rule: a test that tries to reach a real host fails loudly."""
    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        name = host.decode() if isinstance(host, bytes) else host
        if name is not None and name not in _LOOPBACK:
            raise OSError(f"tests must not reach the network (tried to resolve {name})")
        return real_getaddrinfo(host, *args, **kwargs)

    def connect(self: socket.socket, address: Any) -> None:
        if isinstance(address, tuple) and address[0] not in _LOOPBACK:
            raise OSError(f"tests must not reach the network (tried to connect to {address})")
        real_connect(self, address)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", connect)


@pytest.fixture
def fake() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def cassette_dir(tmp_path: Path) -> Path:
    return tmp_path / "cassettes"

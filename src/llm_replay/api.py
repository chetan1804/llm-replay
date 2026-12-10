"""``replay()``: record and replay every httpx call made inside a block or function.

While a ``replay`` block is active, every ``httpx`` and ``httpx2`` ``Client`` and
``AsyncClient`` (including the ones inside the OpenAI, Anthropic and LiteLLM
SDKs, and clients created before the block) sends through a
:class:`~llm_replay.ReplayTransport` wrapped around its real transport.
"""

from __future__ import annotations

import contextvars
import copy
import functools
import inspect
import os
import re
import threading
import weakref
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, TypeVar, cast, overload

import httpx

from ._compat import installed_flavors
from .cassette import Cassette
from .config import Matcher, Mode, ReplayConfig, resolve_usage_log
from .errors import CassetteMissError, LLMReplayError
from .scrub import PatternSpec
from .transport import AsyncReplayTransport, ReplayCore, ReplayTransport, _make_core

F = TypeVar("F", bound=Callable[..., Any])
T = TypeVar("T")


class Session:
    """One active ``replay`` block: a cassette and the transports wrapped for it."""

    def __init__(self, core: ReplayCore) -> None:
        self.core = core
        self._lock = threading.Lock()
        self._sync: weakref.WeakKeyDictionary[httpx.BaseTransport, ReplayTransport] = (
            weakref.WeakKeyDictionary()
        )
        self._async: weakref.WeakKeyDictionary[httpx.AsyncBaseTransport, AsyncReplayTransport] = (
            weakref.WeakKeyDictionary()
        )

    @property
    def cassette(self) -> Cassette:
        return self.core.cassette

    def wrap_sync(self, transport: httpx.BaseTransport) -> httpx.BaseTransport:
        if isinstance(transport, ReplayTransport):
            return transport
        with self._lock:
            try:
                wrapper = self._sync.get(transport)
                if wrapper is None:
                    wrapper = self._sync[transport] = ReplayTransport._from_core(
                        self.core, transport
                    )
            except TypeError:  # transport does not support weak references
                wrapper = ReplayTransport._from_core(self.core, transport)
            return wrapper

    def wrap_async(self, transport: httpx.AsyncBaseTransport) -> httpx.AsyncBaseTransport:
        if isinstance(transport, AsyncReplayTransport):
            return transport
        with self._lock:
            try:
                wrapper = self._async.get(transport)
                if wrapper is None:
                    wrapper = self._async[transport] = AsyncReplayTransport._from_core(
                        self.core, transport
                    )
            except TypeError:
                wrapper = AsyncReplayTransport._from_core(self.core, transport)
            return wrapper


# --------------------------------------------------------------------------- patching

_current: contextvars.ContextVar[Session | None] = contextvars.ContextVar(
    "llm_replay_session", default=None
)
_global_sessions: list[Session] = []
_patch_lock = threading.RLock()
_patch_depth = 0
_PATCHED_METHOD = "_transport_for_url"
#: (client class, original method) for every client class patched right now.
_patched: list[tuple[type, Callable[..., Any]]] = []


def active_session() -> Session | None:
    """The session for this task/thread, else the most recent one in any thread."""
    session = _current.get()
    if session is not None:
        return session
    with _patch_lock:
        return _global_sessions[-1] if _global_sessions else None


def _make_patch(original: Callable[..., Any], *, is_async: bool) -> Callable[..., Any]:
    def _transport_for_url(self: Any, url: Any) -> Any:
        transport = original(self, url)
        session = active_session()
        if session is None:
            return transport
        return session.wrap_async(transport) if is_async else session.wrap_sync(transport)

    _transport_for_url.__llm_replay_original__ = original  # type: ignore[attr-defined]
    return _transport_for_url


def _install_patches() -> None:
    """Wrap ``_transport_for_url`` on httpx's (and httpx2's) Client and AsyncClient."""
    for flavor in installed_flavors():
        for cls, is_async in ((flavor.Client, False), (flavor.AsyncClient, True)):
            original = cls.__dict__[_PATCHED_METHOD]
            _patched.append((cls, original))
            setattr(cls, _PATCHED_METHOD, _make_patch(original, is_async=is_async))


def _remove_patches() -> None:
    while _patched:
        cls, original = _patched.pop()
        setattr(cls, _PATCHED_METHOD, original)


def _activate(session: Session) -> contextvars.Token[Session | None]:
    global _patch_depth
    with _patch_lock:
        if _patch_depth == 0:
            _install_patches()
        _patch_depth += 1
        _global_sessions.append(session)
    return _current.set(session)


def _deactivate(session: Session, token: contextvars.Token[Session | None]) -> None:
    global _patch_depth
    try:
        _current.reset(token)
    except ValueError:  # exited in a different context than it was entered in
        if _current.get() is session:
            _current.set(None)
    with _patch_lock:
        for index in range(len(_global_sessions) - 1, -1, -1):
            if _global_sessions[index] is session:
                del _global_sessions[index]
                break
        _patch_depth -= 1
        if _patch_depth == 0:
            _remove_patches()


_usage_log_lock = threading.Lock()


def _log_usage(log: Path | None, cassette: Cassette) -> None:
    if log is None:
        return
    with _usage_log_lock:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"{cassette.path.resolve()}\n")


# --------------------------------------------------------------------------- defaults


class _Unset:
    def __repr__(self) -> str:
        return "<default>"


#: Marks an option the caller did not pass, so ``set_defaults`` can fill it in.
_UNSET: Any = _Unset()

#: The options ``set_defaults`` accepts: those of ``replay()`` but name, mode, cassette_dir.
_DEFAULTABLE = frozenset(
    {
        "match_on",
        "ignore_fields",
        "matcher",
        "scrub_headers",
        "scrubbers",
        "scrub_api_keys",
        "chunk_delay",
        "allow_playback_repeats",
        "passthrough_hosts",
        "normalizers",
        "usage_log",
    }
)

_defaults: dict[str, Any] = {}


def _validate(options: dict[str, Any]) -> None:
    config_options = {k: v for k, v in options.items() if k != "usage_log"}
    try:
        ReplayConfig.build(mode=Mode.AUTO, **config_options)
    except LLMReplayError:
        raise
    except (TypeError, ValueError, re.error) as exc:
        raise LLMReplayError(f"invalid llm-replay option: {exc}") from None


def set_defaults(**options: Any) -> None:
    """Set project-wide defaults for every later ``replay()`` (and the pytest fixture).

    Accepts the keyword options of :class:`replay` except ``name``, ``mode``
    and ``cassette_dir``. Calls add to (or change) earlier defaults; passing
    ``None`` removes one. An option given to ``replay()`` itself, or as a
    pytest marker kwarg, still wins. A ``replay`` reads the defaults when its
    block starts, so calling this from ``conftest.py`` covers every test::

        llm_replay.set_defaults(
            passthrough_hosts=["test", "*.langfuse.com"],
            match_on=["method", "path", "body"],
        )

    Raises :class:`LLMReplayError` for an unknown or invalid option.
    """
    unknown = set(options) - _DEFAULTABLE
    if unknown:
        allowed = ", ".join(sorted(_DEFAULTABLE))
        raise LLMReplayError(
            f"set_defaults() got unknown option(s): {', '.join(sorted(unknown))}; "
            f"allowed: {allowed}"
        )
    with _patch_lock:
        merged = dict(_defaults)
        for key, value in options.items():
            if value is None:
                merged.pop(key, None)
            elif isinstance(value, list):
                merged[key] = tuple(value)
            else:
                merged[key] = value
        _validate(merged)
        _defaults.clear()
        _defaults.update(merged)


def reset_defaults() -> None:
    """Forget everything :func:`set_defaults` set: back to the built-in defaults."""
    with _patch_lock:
        _defaults.clear()


def current_defaults() -> dict[str, Any]:
    """A copy of the options set with :func:`set_defaults`."""
    with _patch_lock:
        return dict(_defaults)


# --------------------------------------------------------------------------- replay()


class replay:
    """Record and replay the LLM calls made inside a block, function or coroutine.

    Use it as a context manager (sync or async) or as a decorator::

        with replay("chat") as cassette:
            client.chat.completions.create(...)

        @replay("chat")
        async def test_chat(): ...

    Args:
        name: Cassette name: a ``str`` is ``<cassette_dir>/<name>.yaml``; a
            ``Path`` is used as a file path.
        mode: ``record``, ``replay``, ``auto`` or ``off``. Defaults to
            ``LLM_REPLAY_MODE``, then ``auto``.
        cassette_dir: Directory for cassettes. Defaults to ``LLM_REPLAY_DIR``,
            then ``tests/cassettes``.
        match_on: Request attributes to compare (default method, host, path, body).
        ignore_fields: JSON body fields to ignore when matching. Replaces
            :data:`~llm_replay.DEFAULT_IGNORE_FIELDS`.
        matcher: Extra ``(live, recorded) -> bool`` check.
        scrub_headers: Header names never written. Replaces the defaults.
        scrubbers: Extra ``(regex, replacement)`` pairs for bodies and URLs.
        scrub_api_keys: Redact well-known API key shapes (default True).
        chunk_delay: Seconds to wait between replayed stream chunks.
        allow_playback_repeats: Reuse the last match once all copies have played.
        passthrough_hosts: Host patterns (``"test"``, ``"localhost:4318"``,
            ``"*.langfuse.com"``) whose requests go straight upstream in every
            mode: never matched, recorded or scrubbed. Defaults to
            ``LLM_REPLAY_PASSTHROUGH_HOSTS`` (comma-separated).
        normalizers: Regexes for values that change between runs (ids,
            timestamps). Only when comparing bodies, each distinct match becomes
            ``<norm:1>``, ``<norm:2>``...; the cassette keeps the real values.
        usage_log: File to append the cassette path to (for ``llm-replay prune``).
            Defaults to ``LLM_REPLAY_USAGE_LOG``.

    Options not given here fall back to :func:`set_defaults`, read when the
    block starts.
    """

    def __init__(
        self,
        name: str | os.PathLike[str],
        *,
        mode: Mode | str | None = None,
        cassette_dir: str | os.PathLike[str] | None = None,
        match_on: Sequence[str] | None = None,
        ignore_fields: Sequence[str] | None = None,
        matcher: Matcher | None = None,
        scrub_headers: Sequence[str] | None = None,
        scrubbers: Sequence[PatternSpec] | None = None,
        scrub_api_keys: bool = _UNSET,
        chunk_delay: float = _UNSET,
        allow_playback_repeats: bool = _UNSET,
        passthrough_hosts: Sequence[str] | None = None,
        normalizers: Sequence[str | re.Pattern[str]] | None = None,
        usage_log: str | os.PathLike[str] | None = None,
    ) -> None:
        self.name = name
        self.cassette_dir = cassette_dir
        self.usage_log = usage_log
        given = {
            "match_on": match_on,
            "ignore_fields": ignore_fields,
            "matcher": matcher,
            "scrub_headers": scrub_headers,
            "scrubbers": scrubbers,
            "scrub_api_keys": scrub_api_keys,
            "chunk_delay": chunk_delay,
            "allow_playback_repeats": allow_playback_repeats,
            "passthrough_hosts": passthrough_hosts,
            "normalizers": normalizers,
        }
        # Only the options given here; the rest come from set_defaults() at start.
        self._options: dict[str, Any] = {
            "mode": mode,
            **{k: v for k, v in given.items() if v is not None and v is not _UNSET},
        }
        # Validate options now, so mistakes surface where replay() is written.
        ReplayConfig.build(**self._options)
        self._stack: list[tuple[Session, contextvars.Token[Session | None]]] = []

    def _fresh(self) -> replay:
        clone = copy.copy(self)
        clone._stack = []
        return clone

    def _start(self) -> Session:
        defaults = current_defaults()
        default_log = defaults.pop("usage_log", None)
        usage_log = self.usage_log if self.usage_log is not None else default_log
        # Reads LLM_REPLAY_MODE (and set_defaults) now, not when replay() was created.
        config = ReplayConfig.build(**{**defaults, **self._options})
        session = Session(_make_core(self.name, self.cassette_dir, config, {}))
        if config.mode is not Mode.OFF:
            _log_usage(resolve_usage_log(usage_log), session.cassette)
        self._stack.append((session, _activate(session)))
        return session

    def _stop(self, exc: BaseException | None) -> None:
        session, token = self._stack.pop()
        _deactivate(session, token)
        misses = session.core.misses
        if exc is not None and misses and not isinstance(exc, CassetteMissError):
            # An SDK may have wrapped our error (e.g. openai.APIConnectionError).
            raise misses[0] from exc

    def __enter__(self) -> Cassette:
        return self._start().cassette

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._stop(exc)

    async def __aenter__(self) -> Cassette:
        return self.__enter__()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._stop(exc)

    @overload
    def __call__(self, func: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]: ...
    @overload
    def __call__(self, func: F) -> F: ...

    def __call__(self, func: Callable[..., Any]) -> Callable[..., Any]:
        # Each call gets its own copy, so concurrent calls never share a session stack.
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                async with self._fresh():
                    return await func(*args, **kwargs)

            return async_wrapper

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with self._fresh():
                return func(*args, **kwargs)

        return cast(Callable[..., Any], wrapper)

"""httpx transports that record and replay LLM API calls.

Pass one to any httpx-based client yourself::

    client = httpx.Client(transport=ReplayTransport("chat"))
    openai = OpenAI(http_client=httpx.Client(transport=ReplayTransport("chat")))

or let :func:`llm_replay.replay` install them for you on every httpx client.
"""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import httpx

from ._compat import flavor_of
from .cassette import (
    NOT_JSON,
    Cassette,
    Interaction,
    RecordedRequest,
    RecordedResponse,
    encode_body,
    extract_usage,
    normalize_headers,
    strip_hop_headers,
)
from .config import Matcher, Mode, ReplayConfig, resolve_cassette_dir
from .errors import CassetteMissError
from .matcher import RequestMatcher, is_volatile_header
from .streaming import (
    detect_stream_format,
    event_payloads,
    join_events,
    split_events,
    stream_classes,
)

_CASSETTE_SUFFIXES = (".yaml", ".yml")
_DEFAULT_PORTS = {"http": 80, "https": 443}


def cassette_path(
    name: str | os.PathLike[str], cassette_dir: str | os.PathLike[str] | None = None
) -> str:
    """Where a cassette lives.

    * A **string** is a cassette *name* inside the cassette directory:
      ``"chat"`` is ``<cassette_dir>/chat.yaml`` and ``"group/chat.yml"`` is
      ``<cassette_dir>/group/chat.yml``.
    * A :class:`~pathlib.Path` (any ``os.PathLike``) is a file path, used as it
      is (relative paths are relative to the current directory).

    ``.yaml`` is added when the name or path has no ``.yaml`` / ``.yml`` suffix.
    An absolute string is also used as it is.
    """
    path = os.fspath(name)
    if not path.endswith(_CASSETTE_SUFFIXES):
        path += ".yaml"
    if isinstance(name, os.PathLike) or Path(path).is_absolute():
        return path
    return str(resolve_cassette_dir(cassette_dir) / path)


class ReplayCore:
    """Mode logic shared by the sync and async transports for one cassette."""

    def __init__(self, cassette: Cassette, config: ReplayConfig) -> None:
        self.cassette = cassette
        self.config = config
        self.matcher = RequestMatcher(
            config.match_on, config.ignore_fields, config.matcher, normalizers=config.normalizers
        )
        if config.mode is Mode.RECORD:
            cassette.discard_on_write()

    def is_passthrough(self, request: httpx.Request) -> bool:
        """Whether ``request`` goes to a ``passthrough_hosts`` host: never matched or recorded.

        A pattern matches the hostname or ``host:port`` (the scheme's default
        port when the URL has none), case-insensitively, with ``fnmatch`` globs.
        """
        patterns = self.config.passthrough_hosts
        if not patterns:
            return False
        url = request.url
        host = url.host.lower()
        port = url.port if url.port is not None else _DEFAULT_PORTS.get(url.scheme)
        candidates = (host, f"{host}:{port}") if port is not None else (host,)
        return any(
            fnmatch.fnmatchcase(candidate, pattern)
            for pattern in patterns
            for candidate in candidates
        )

    @property
    def mode(self) -> Mode:
        return self.config.mode

    @property
    def misses(self) -> list[CassetteMissError]:
        return self.cassette.misses

    def live_request(self, request: httpx.Request) -> RecordedRequest:
        """The request as it would be stored (scrubbed), for matching and recording."""
        recorded = self.config.scrubber.scrub_request(RecordedRequest.from_httpx(request))
        recorded.headers = {k: v for k, v in recorded.headers.items() if not is_volatile_header(k)}
        return recorded

    def lookup(self, live: RecordedRequest) -> Interaction | None:
        if self.mode is Mode.RECORD:
            return None
        return self.cassette.find(
            lambda interaction: self.matcher.matches(live, interaction.request),
            allow_repeats=self.config.allow_playback_repeats,
        )

    # -- misses ------------------------------------------------------------

    def miss(self, live: RecordedRequest) -> CassetteMissError:
        """Build (and remember) the error for a request with no recorded match."""
        cassette = self.cassette
        lines = [
            f"llm-replay: no recorded response matches this request (mode: {self.mode.value})",
            f"  cassette: {cassette.path} ({len(cassette)} interactions)",
            f"  request:  {live.summary()}",
            "",
        ]
        if not cassette.path.exists() and not cassette.interactions:
            lines.append("The cassette file does not exist yet.")
        elif not cassette.interactions:
            lines.append("The cassette has no interactions.")
        else:
            matching = [
                n
                for n, i in enumerate(cassette.interactions)
                if self.matcher.matches(live, i.request)
            ]
            if matching:
                lines.append(
                    f"A matching request is recorded {len(matching)} time(s) and every copy "
                    "has already been replayed in this session. Record the extra call, or "
                    "pass allow_playback_repeats=True to reuse the last response."
                )
            else:
                found = self.matcher.closest(live, cassette.interactions)
                if found is not None:
                    index, closest = found
                    differs = ", ".join(self.matcher.mismatched_fields(live, closest.request))
                    lines += [
                        f"Closest recorded request is #{index + 1} "
                        f"({closest.request.summary()}); it differs in: {differs}",
                        self.matcher.diff(live, closest.request),
                    ]
        lines += [
            "",
            "To record it, run with LLM_REPLAY_MODE=auto or record "
            "(pytest: --llm-replay-mode=auto).",
        ]
        error = CassetteMissError(
            "\n".join(lines), cassette_path=str(cassette.path), request_summary=live.summary()
        )
        self.misses.append(error)
        return error

    # -- replaying ---------------------------------------------------------

    def replay_response(
        self, interaction: Interaction, request: httpx.Request, *, is_async: bool
    ) -> httpx.Response:
        recorded = interaction.response
        headers = recorded.replay_headers()
        flavor = flavor_of(request)
        if recorded.stream is not None:
            chunks = join_events(recorded.stream, recorded.stream_format or "sse")
            classes = stream_classes(flavor)
            stream: httpx.SyncByteStream | httpx.AsyncByteStream = (
                classes.async_replay(chunks, self.config.chunk_delay)
                if is_async
                else classes.replay(chunks, self.config.chunk_delay)
            )
            return cast(
                httpx.Response,
                flavor.Response(recorded.status, headers=headers, stream=stream, request=request),
            )
        return cast(
            httpx.Response,
            flavor.Response(
                recorded.status, headers=headers, content=recorded.content(), request=request
            ),
        )

    # -- recording ---------------------------------------------------------

    def record(self, live: RecordedRequest, upstream: httpx.Response, content: bytes) -> None:
        """Save the upstream response for ``live`` (scrubbed) to the cassette."""
        headers = strip_hop_headers(normalize_headers(upstream.headers.multi_items()))
        stream_format = detect_stream_format(headers)
        if stream_format is not None:
            events = split_events(content, stream_format)
            response = RecordedResponse(
                upstream.status_code, headers, stream=events, stream_format=stream_format
            )
            payloads: Any = list(event_payloads(events, stream_format))
        else:
            body, encoding = encode_body(content, sort_keys=False)
            response = RecordedResponse(
                upstream.status_code, headers, body=body, body_encoding=encoding
            )
            parsed = response.json()
            payloads = [] if parsed is NOT_JSON else [parsed]
        request_json = live.json()
        fallback_model = request_json.get("model") if isinstance(request_json, dict) else None
        usage = extract_usage(payloads, fallback_model=fallback_model)
        self.cassette.add(
            Interaction(live, self.config.scrubber.scrub_response(response), usage=usage)
        )

    def passthrough_response(
        self,
        live: RecordedRequest,
        upstream: httpx.Response,
        request: httpx.Request,
        *,
        is_async: bool,
    ) -> httpx.Response | None:
        """For a streaming upstream response, a response that records as it streams."""
        if detect_stream_format(normalize_headers(upstream.headers.multi_items())) is None:
            return None

        def on_complete(content: bytes) -> None:
            self.record(live, upstream, content)

        classes = stream_classes(flavor_of(request))
        stream: httpx.SyncByteStream | httpx.AsyncByteStream = (
            classes.async_recording(upstream, on_complete)
            if is_async
            else classes.recording(upstream, on_complete)
        )
        return _response(request, upstream, stream=stream)


def _response(
    request: httpx.Request,
    upstream: httpx.Response,
    *,
    content: bytes | None = None,
    stream: httpx.SyncByteStream | httpx.AsyncByteStream | None = None,
) -> httpx.Response:
    """A response of the request's own library, with upstream's status and headers.

    The body is already decoded, so headers describing the wire encoding go.
    """
    hop = {"content-encoding", "content-length", "transfer-encoding"}
    headers = [(k, v) for k, v in upstream.headers.multi_items() if k.lower() not in hop]
    return cast(
        httpx.Response,
        flavor_of(request).Response(
            upstream.status_code,
            headers=headers,
            content=content,
            stream=stream,
            request=request,
            extensions=upstream.extensions,
        ),
    )


def _make_core(
    cassette: Cassette | str | os.PathLike[str],
    cassette_dir: str | os.PathLike[str] | None,
    config: ReplayConfig | None,
    options: dict[str, Any],
) -> ReplayCore:
    if config is None:
        config = ReplayConfig.build(**options)
    elif options:
        raise TypeError("pass either config= or individual options, not both")
    if isinstance(cassette, Cassette):
        return ReplayCore(cassette, config)
    path = cassette_path(cassette, cassette_dir)
    loaded = Cassette(path) if config.mode in (Mode.RECORD, Mode.OFF) else Cassette.load(path)
    return ReplayCore(loaded, config)


class ReplayTransport(httpx.BaseTransport):
    """A sync transport that records to and replays from a cassette.

    Works with ``httpx.Client`` and with ``httpx2.Client`` (used by recent
    OpenAI and Anthropic SDKs): responses are built with the request's library.

    Args:
        cassette: A :class:`Cassette`, a cassette name (``str``, inside
            ``cassette_dir``) or a file path (``Path``); see :func:`cassette_path`.
        wrapped: The transport used to reach upstream. Defaults to a plain
            ``HTTPTransport`` of the request's library, created only when needed.
        cassette_dir: Directory for cassette names. Defaults to ``LLM_REPLAY_DIR``
            or ``tests/cassettes``.
        config: A ready :class:`ReplayConfig` (instead of the keyword options).
        mode, match_on, ignore_fields, matcher, scrub_headers, scrubbers,
        scrub_api_keys, chunk_delay, allow_playback_repeats, passthrough_hosts,
        normalizers: see :func:`llm_replay.replay`.
    """

    def __init__(
        self,
        cassette: Cassette | str | os.PathLike[str],
        *,
        wrapped: httpx.BaseTransport | None = None,
        cassette_dir: str | os.PathLike[str] | None = None,
        config: ReplayConfig | None = None,
        mode: Mode | str | None = None,
        match_on: tuple[str, ...] | list[str] | None = None,
        ignore_fields: tuple[str, ...] | list[str] | None = None,
        matcher: Matcher | None = None,
        **options: Any,
    ) -> None:
        options.update(
            {
                k: v
                for k, v in {
                    "mode": mode,
                    "match_on": match_on,
                    "ignore_fields": ignore_fields,
                    "matcher": matcher,
                }.items()
                if v is not None
            }
        )
        self._core = _make_core(cassette, cassette_dir, config, options)
        self._wrapped = wrapped
        self._defaults: dict[str, Any] = {}

    @classmethod
    def _from_core(cls, core: ReplayCore, wrapped: httpx.BaseTransport) -> ReplayTransport:
        transport = cls.__new__(cls)
        transport._core = core
        transport._wrapped = wrapped
        transport._defaults = {}
        return transport

    @property
    def cassette(self) -> Cassette:
        return self._core.cassette

    @property
    def mode(self) -> Mode:
        return self._core.mode

    @property
    def wrapped(self) -> httpx.BaseTransport:
        """The upstream transport (for an ``httpx`` request when none was given)."""
        return self._wrapped if self._wrapped is not None else self._default_for(httpx)

    def _default_for(self, flavor: ModuleType) -> httpx.BaseTransport:
        transport = self._defaults.get(flavor.__name__)
        if transport is None:
            transport = self._defaults[flavor.__name__] = flavor.HTTPTransport()
        return cast(httpx.BaseTransport, transport)

    def _upstream(self, request: httpx.Request) -> httpx.BaseTransport:
        if self._wrapped is not None:
            return self._wrapped
        return self._default_for(flavor_of(request))

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        core = self._core
        if core.mode is Mode.OFF or core.is_passthrough(request):
            return self._upstream(request).handle_request(request)
        request.read()
        live = core.live_request(request)
        hit = core.lookup(live)
        if hit is not None:
            return core.replay_response(hit, request, is_async=False)
        if core.mode is Mode.REPLAY:
            raise core.miss(live)

        upstream = self._upstream(request).handle_request(request)
        streamed = core.passthrough_response(live, upstream, request, is_async=False)
        if streamed is not None:
            return streamed
        try:
            content = upstream.read()
        finally:
            upstream.close()
        core.record(live, upstream, content)
        return _response(request, upstream, content=content)

    def close(self) -> None:
        if self._wrapped is not None:
            self._wrapped.close()
        for transport in self._defaults.values():
            transport.close()


class AsyncReplayTransport(httpx.AsyncBaseTransport):
    """The asyncio twin of :class:`ReplayTransport`, for ``httpx.AsyncClient`` and
    ``httpx2.AsyncClient``."""

    def __init__(
        self,
        cassette: Cassette | str | os.PathLike[str],
        *,
        wrapped: httpx.AsyncBaseTransport | None = None,
        cassette_dir: str | os.PathLike[str] | None = None,
        config: ReplayConfig | None = None,
        mode: Mode | str | None = None,
        match_on: tuple[str, ...] | list[str] | None = None,
        ignore_fields: tuple[str, ...] | list[str] | None = None,
        matcher: Matcher | None = None,
        **options: Any,
    ) -> None:
        options.update(
            {
                k: v
                for k, v in {
                    "mode": mode,
                    "match_on": match_on,
                    "ignore_fields": ignore_fields,
                    "matcher": matcher,
                }.items()
                if v is not None
            }
        )
        self._core = _make_core(cassette, cassette_dir, config, options)
        self._wrapped = wrapped
        self._defaults: dict[str, Any] = {}

    @classmethod
    def _from_core(
        cls, core: ReplayCore, wrapped: httpx.AsyncBaseTransport
    ) -> AsyncReplayTransport:
        transport = cls.__new__(cls)
        transport._core = core
        transport._wrapped = wrapped
        transport._defaults = {}
        return transport

    @property
    def cassette(self) -> Cassette:
        return self._core.cassette

    @property
    def mode(self) -> Mode:
        return self._core.mode

    @property
    def wrapped(self) -> httpx.AsyncBaseTransport:
        """The upstream transport (for an ``httpx`` request when none was given)."""
        return self._wrapped if self._wrapped is not None else self._default_for(httpx)

    def _default_for(self, flavor: ModuleType) -> httpx.AsyncBaseTransport:
        transport = self._defaults.get(flavor.__name__)
        if transport is None:
            transport = self._defaults[flavor.__name__] = flavor.AsyncHTTPTransport()
        return cast(httpx.AsyncBaseTransport, transport)

    def _upstream(self, request: httpx.Request) -> httpx.AsyncBaseTransport:
        if self._wrapped is not None:
            return self._wrapped
        return self._default_for(flavor_of(request))

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        core = self._core
        if core.mode is Mode.OFF or core.is_passthrough(request):
            return await self._upstream(request).handle_async_request(request)
        await request.aread()
        live = core.live_request(request)
        hit = core.lookup(live)
        if hit is not None:
            return core.replay_response(hit, request, is_async=True)
        if core.mode is Mode.REPLAY:
            raise core.miss(live)

        upstream = await self._upstream(request).handle_async_request(request)
        streamed = core.passthrough_response(live, upstream, request, is_async=True)
        if streamed is not None:
            return streamed
        try:
            content = await upstream.aread()
        finally:
            await upstream.aclose()
        core.record(live, upstream, content)
        return _response(request, upstream, content=content)

    async def aclose(self) -> None:
        if self._wrapped is not None:
            await self._wrapped.aclose()
        for transport in self._defaults.values():
            await transport.aclose()

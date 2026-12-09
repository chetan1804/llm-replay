# Design decisions

Decisions made while building v0.1.0, with the reasoning, so they can be revisited.

## Interception point: `Client._transport_for_url`

`replay()` patches `httpx.Client._transport_for_url` and
`httpx.AsyncClient._transport_for_url` while a block is active, and wraps whatever
transport the client would have used in a `ReplayTransport`. Compared with
patching `Client.__init__` / `_init_transport`:

- clients created *before* the block (module-level SDK clients, fixtures) are covered;
- a transport the user passed in (e.g. `httpx.MockTransport`, a proxy mount) becomes
  the upstream for recording instead of being bypassed;
- explicit `ReplayTransport`s are detected and never double-wrapped.

It is a private httpx method, but it has existed with the same signature since
httpx 0.18; `httpx>=0.25,<1` is pinned and CI runs against the latest release.
The patch is reference-counted and removed when the last block exits.

## Which session a request belongs to

The active session is a `ContextVar` (so concurrent asyncio tasks can each use
their own cassette), falling back to the most recently entered session in any
thread (so worker threads started inside a block, which do not inherit context
variables, are still recorded).

## Stored bodies are decoded; wire-encoding headers are dropped

Upstream bodies are stored after httpx decodes them (gzip, brotli). On replay
`content-encoding`, `content-length` and `transfer-encoding` are dropped and
httpx sets the length again. Replayed responses get an `x-llm-replay: replayed`
header so you can tell them apart while debugging.

## Request JSON is stored with sorted keys, response JSON keeps its order

Sorted request keys make diffs of re-recorded cassettes stable. Response key
order is kept as the provider sent it. Both are pretty-printed in YAML block
literals; on replay the pretty JSON is sent as is (still valid JSON for every SDK).

## Duplicate requests

Inside one session every interaction plays at most once, first match first, so
identical calls replay in recorded order. In auto mode an identical request with
no unplayed copy left is recorded again (appended). `allow_playback_repeats=True`
reuses the last match instead.

## Record mode overwrites lazily

In record mode the old file is replaced on the first recorded interaction, not
when the block is entered. A record-mode run that makes no calls leaves the
existing cassette untouched.

## Writes

Every recorded interaction is saved immediately (crash-safe) by writing a temp
file in the same directory and atomically renaming it. A per-path re-entrant
lock serialises writers in one process; nothing awaits while holding it, so the
same lock is safe for asyncio tasks.

## Streams are recorded as events, passed through live

While recording, a streamed response (`text/event-stream`, or NDJSON for
Ollama's native API) is handed to your code chunk by chunk and copied on the
side, so streaming code behaves exactly as against the real API. The copy is
split into events (SSE, on blank lines) or lines (NDJSON) and stored one per
list entry, which keeps the cassette readable and gives replay a natural chunk
boundary. Line endings are normalised to `\n`.

- If your code closes a stream early, the remainder is read on close, so the
  cassette always holds a complete, replayable stream.
- If upstream fails mid-stream, nothing is recorded.
- On replay every event is one chunk; `chunk_delay` sleeps between chunks
  (`time.sleep` / `asyncio.sleep`), default 0.

## Mode precedence

- Python API: an explicit `mode=` argument wins, then `LLM_REPLAY_MODE`, then `auto`.
  The environment variable is read when a block is *entered*, not when a
  decorator is applied, so it can be set after import.
- pytest: `--llm-replay-mode` wins over everything (so CI can force `replay`
  even when a test's marker says `record`), then the marker's `mode`, then
  `LLM_REPLAY_MODE`, then the `llm_replay_mode` ini option, then `auto`.

## Matching defaults

`match_on` defaults to method, host (with port, so two local servers on
different ports never collide), path and body. Query strings are not matched by
default (Azure's `api-version` changes often); add `"query"` to opt in. Headers
are only matched when `"headers"` is listed, and volatile headers (user-agent,
`x-stainless-*`, content-length, ...) are always skipped.

`ignore_fields` defaults to `user`, `metadata`, `request_id`,
`idempotency_key`, `stream_options` and `seed=null` (only when null). Passing
`ignore_fields` replaces the defaults; extend them with
`(*DEFAULT_IGNORE_FIELDS, "temperature")`. A custom `matcher` is ANDed with
`match_on`; pass `match_on=()` to rely on it alone.

## Scrubbing

- Secret headers are dropped from requests *and* responses (OpenAI echoes
  `openai-organization`; servers send `set-cookie`).
- Built-in regexes redact well-known key shapes (`sk-...`, `sk-ant-...`,
  `AIza...`, `gsk_...`, `hf_...`, `xai-...`, `Bearer ...`) in bodies, URLs,
  stream events and kept header values. `scrub_api_keys=False` turns them off.
- Query parameters `key`, `api_key`, `api-key`, `token` become `REDACTED`.
- The live request is scrubbed the same way before matching, so a scrubbed
  cassette still matches, and miss errors never print a secret.
- The response returned to your code while recording is never modified.
- Binary (base64) bodies are not regex-scrubbed.

## Miss errors survive SDK retries

The OpenAI and Anthropic SDKs catch transport exceptions and raise
`APIConnectionError` after retrying. The transport remembers each miss; when a
`replay` block exits with any other exception and a miss happened, it raises the
`CassetteMissError` (with the diff) chained from the SDK's error. Tests should
create SDK clients with `max_retries=0` so a miss fails immediately.

## pytest cassette names

`tests/unit/test_chat.py::TestChat::test_hello[gpt-4o]` is stored as
`<cassette dir>/unit/test_chat/TestChat.test_hello[gpt-4o].yaml`: one folder
per test file (without the leading `tests/`), so two files with the same test
name never collide. Characters outside `[A-Za-z0-9_.,=+@[]-]` become `_`
(Windows-safe); very long parametrize ids are cut to 120 characters plus a
stable hash. Marker kwargs merge from module to class to function, the closest
winning, and a test with only the marker gets the fixture automatically.

## Relative cassette directories in pytest are relative to the rootdir

So the same cassettes are used whichever directory pytest is started from. The
Python API resolves relative directories against the current directory, like
any other path.

## Usage log and prune

Every `replay` block that is not `off` appends its cassette's absolute path to
the usage log, if one is configured (`usage_log=`, `LLM_REPLAY_USAGE_LOG`; the
pytest plugin always sets `<cassette dir>/.llm-replay-used.txt`). The plugin
deletes the old log at the start of each run, on the xdist controller only.
`llm-replay prune` deletes cassettes missing from the log, after listing them
and asking (`--yes` to skip, `--dry-run` to only list). It is only safe after a
full test run; the help text and README say so.

## CLI is an optional extra

`typer` and `rich` are imported inside `build_app()`, so the core package keeps
two runtime dependencies (httpx, pyyaml) and the `llm-replay` script prints an
install hint instead of a traceback when the extra is missing. Stats and prune
logic live in `stats.py` with no CLI imports, so they are usable from Python.

## Prices

`stats.DEFAULT_PRICES` is a small table of approximate list prices (USD per 1M
tokens), longest-prefix matched against the recorded model name. Prices go
stale, so `--prices file.yaml` replaces the table. Models with no price (local
Ollama models, for example) count as $0 and are listed.

## httpx and httpx2

The brief assumed the OpenAI and Anthropic SDKs use `httpx`. The current
releases (openai 3.x, anthropic 2.x) send through **`httpx2`**, a fork with the
same API but its own classes, and refuse plain `httpx` clients. Supporting only
`httpx` would silently miss every SDK call made through the default client,
and in `auto` mode those calls would go to the real API.

So llm-replay supports both without depending on either fork:

- `replay()` patches `Client` / `AsyncClient` of every installed flavor
  (`httpx`, plus `httpx2` when importable). No new runtime dependency.
- `ReplayTransport` / `AsyncReplayTransport` are single classes that answer each
  request with objects from the request's own library (`flavor_of(request)`).
  httpx2 type-checks the response stream, so stream classes get a per-library
  subclass that adds that library's `SyncByteStream` / `AsyncByteStream` base.
- With no `wrapped` transport, the default upstream is the request's library's
  own `HTTPTransport`, created on first use.
- The cassette format is library-neutral: a cassette recorded through httpx2
  replays for httpx and the other way round.

## Tests cannot reach the network

`tests/conftest.py` replaces `socket.getaddrinfo` and `socket.socket.connect`
for every test: any host other than loopback raises. A test that would
otherwise call a real API fails with "tests must not reach the network". The
local SSE server tests use 127.0.0.1 and are allowed.

## Volatile request headers are not stored

`user-agent`, `content-length`, `accept-encoding`, `connection`, `host`,
`x-stainless-*` and similar headers are dropped from recorded requests. They
are never used for matching, they churn diffs when a teammate re-records on
another machine, and they reveal the recording machine's OS and runtime.

## Examples run offline

Each example uses `examples/fake_llm.py`, a `MockTransport` stand-in for the
OpenAI, Anthropic and Ollama APIs, so `python examples/<name>.py` works with no
key and no cost; `--live` records against the real service instead. The
cassettes the examples produce are committed so readers can see the format.

## Cassette names versus paths

A `str` is a cassette *name* resolved inside the cassette directory
(`"group/chat"` is `tests/cassettes/group/chat.yaml`); a `pathlib.Path` is a
file path used as is. Without this rule, `"examples/cassettes/chat.yaml"` was
silently treated as a name and looked up under `tests/cassettes`. Absolute
strings are also used as is. `.yaml` is appended when there is no `.yaml` /
`.yml` suffix.

## LiteLLM is supported through httpx, not tested directly

LiteLLM is a large dependency with frequent releases; the test suite does not
install it. Its OpenAI and Anthropic paths go through those SDKs and its other
providers through httpx, all of which are covered. The README says so and
notes that LiteLLM's optional aiohttp transport is not intercepted.


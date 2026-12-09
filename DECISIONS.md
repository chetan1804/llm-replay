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


# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-10

### Added

- `passthrough_hosts` option (on `replay()`, `ReplayConfig`, both transports
  and the pytest marker): requests to these hosts (hostname or `host:port`,
  `fnmatch` globs, case-insensitive) go straight upstream in every mode, never
  matched, recorded, scrubbed or counted as a miss. For apps under test called
  through `httpx.ASGITransport`, tracing exporters and model downloads. Also
  read from `LLM_REPLAY_PASSTHROUGH_HOSTS` and the pytest ini key
  `llm_replay_passthrough_hosts`.
- `normalizers` option: regexes whose matches become numbered `<norm:N>`
  placeholders when comparing request bodies (never in the cassette), so
  generated tool call ids, UUIDs and timestamps no longer cause misses while
  tool call / tool result pairing is still checked. New constants
  `UUID_PATTERN`, `ISO_DATETIME_PATTERN` and `TOOL_CALL_ID_PATTERN`.
- `set_defaults()` and `reset_defaults()`: project-wide `replay()` options,
  set once (for example in `conftest.py`) and read when each block starts.

### Changed

- Cassette miss diffs shorten strings longer than 512 characters to a prefix,
  their length and a SHA-256 prefix, so large base64 images no longer flood the
  error. Matching and stored cassettes are unchanged.

### Security

- `x-amz-security-token` is now dropped from recorded headers, and AWS access
  key ids (`AKIA…` / `ASIA…`) are redacted wherever they appear. Bedrock
  requests signed with temporary credentials previously wrote them to
  cassettes in plain text. Cassettes recorded with an access key id in a
  request body will need to be re-recorded to match.

## [0.1.0] - 2026-12-09

### Added

- `replay()` decorator and context manager (sync and async) that records and
  replays every `httpx` and `httpx2` request made while active, including from
  clients created beforehand.
- `ReplayTransport` and `AsyncReplayTransport` for explicit use with any httpx
  or httpx2 client.
- Modes `record`, `replay`, `auto` (default) and `off`, set by argument or
  `LLM_REPLAY_MODE`.
- Request matching on method, host, path and normalised JSON body, with
  configurable `match_on`, `ignore_fields` (volatile LLM fields ignored by
  default) and custom matchers; identical requests replay in recorded order.
- `CassetteMissError` with a diff against the closest recorded request,
  re-raised even when an SDK wraps it.
- Streaming support for Server-Sent Events (OpenAI, Anthropic) and NDJSON
  (Ollama): live pass-through while recording, event-by-event replay with an
  optional `chunk_delay`.
- Secret scrubbing before anything is written: sensitive headers, well-known
  API key patterns, secret query parameters and custom regexes.
- YAML cassette format v1 with pretty-printed bodies and recorded token usage;
  atomic, thread-safe and asyncio-safe writes.
- pytest plugin: `llm_replay` fixture with cassettes named after the test,
  `--llm-replay-mode`, `--llm-replay-dir`, `--llm-replay-usage-log`, ini keys,
  and the `@pytest.mark.llm_replay` marker.
- `llm-replay` CLI (`[cli]` extra): `stats` (tokens and estimated USD saved per
  run), `prune` (delete unused cassettes) and `show`.

[Unreleased]: https://github.com/chetan1804/llm-replay/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/chetan1804/llm-replay/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/chetan1804/llm-replay/releases/tag/v0.1.0

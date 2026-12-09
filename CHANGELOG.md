# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/YOUR_GITHUB_USERNAME/llm-replay/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/YOUR_GITHUB_USERNAME/llm-replay/releases/tag/v0.1.0

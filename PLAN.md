# llm-replay — build plan

Each milestone ends with `uv run ruff check`, `uv run mypy src` and `uv run pytest`
green, then a conventional commit.

- [x] **M1 — scaffold, cassette format, sync transport, auto mode**
  - uv + hatchling + src layout, pyproject metadata, license, gitignore
  - `config.py`, `errors.py`, `cassette.py` (YAML v1 format, atomic thread-safe writes)
  - `matcher.py` (normalised JSON body, method + host + path + body)
  - `transport.py`: `ReplayTransport` (sync), auto mode
  - `api.py`: `replay()` decorator / context manager, httpx patching
- [x] **M2 — async transport + streaming**
  - `AsyncReplayTransport`, `async with replay()`, async decorator
  - `streaming.py`: SSE / NDJSON capture while streaming, replay as a real stream,
    optional chunk delay; token usage extraction for streams
- [x] **M3 — all modes, matching config, scrubbing, helpful miss errors**
  - record / replay / auto / off, `LLM_REPLAY_MODE`
  - `match_on`, `ignore_fields`, custom matcher, ordered duplicate playback
  - `scrub.py`: header scrubbing, API-key patterns, custom regex scrubbers
  - `CassetteMissError` with closest-request diff
- [x] **M4 — pytest plugin + CLI**
  - `llm_replay` fixture, `--llm-replay-mode`, `--llm-replay-dir`, marker, usage log
  - `llm-replay stats | prune | show`
- [x] **M5 — SDK integration tests, examples, docs, CI, release**
  - openai / anthropic SDK tests over mock transports, Ollama-style base_url
  - examples/, README, CONTRIBUTING, CHANGELOG, GitHub workflows and templates

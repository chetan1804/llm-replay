# Contributing to llm-replay

Thanks for helping. Bug reports, docs fixes and features are all welcome.

## Setup

You need [uv](https://docs.astral.sh/uv/). Then:

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/llm-replay
cd llm-replay
uv sync                      # creates .venv with the package and dev tools
```

## Checks

CI runs exactly these, on Python 3.10 to 3.13 and on Linux, macOS and Windows:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run coverage run -m pytest
uv run coverage report       # fails under 90% coverage
```

`uv run ruff format .` fixes formatting. Coverage runs pytest under
`coverage run` rather than pytest-cov so the pytest plugin, which loads before
pytest-cov starts, is measured too.

## The test suite never calls a real API

This is a hard rule: the suite must stay free and offline.

- Upstream LLM APIs are simulated with `httpx.MockTransport` / `httpx2.MockTransport`
  (`tests/fakes.py`) or a local server on 127.0.0.1 (`tests/localserver.py`).
- `tests/conftest.py` blocks DNS lookups and connections to any non-loopback
  host. A test that tries to reach the internet fails with
  "tests must not reach the network".
- SDK integration tests use the real `openai` and `anthropic` clients with a
  mock HTTP client. Recent SDK versions are built on httpx2, older ones on
  httpx; the tests ask each SDK which one it uses.

To check older SDKs too:

```bash
uv run --with 'openai<2' --with 'anthropic<1' pytest
```

## Making a change

1. Open an issue first for anything larger than a small fix, so we can agree on
   the approach.
2. Add tests next to the area you change (`tests/test_<area>.py`). Bugs get a
   test that fails before the fix.
3. Keep runtime dependencies to `httpx` and `pyyaml`. CLI-only dependencies go
   in the `[cli]` extra.
4. Public API has type hints and docstrings; `mypy --strict` must pass.
5. Add a line under "Unreleased" in [CHANGELOG.md](CHANGELOG.md).
6. Write commit messages in the [Conventional Commits](https://www.conventionalcommits.org/)
   style (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `ci:`, `chore:`).
7. Design decisions worth remembering go in [DECISIONS.md](DECISIONS.md).

## Layout

```
src/llm_replay/
  api.py            replay() and the httpx / httpx2 patching
  transport.py      ReplayTransport, AsyncReplayTransport, mode logic
  cassette.py       the YAML format, Cassette, token usage extraction
  matcher.py        request matching and miss diffs
  scrub.py          secret scrubbing
  streaming.py      SSE / NDJSON capture and replay streams
  config.py         modes, defaults, environment variables
  errors.py         exceptions
  pytest_plugin.py  fixture, options, marker
  cli.py, stats.py  the llm-replay command
  _compat.py        httpx / httpx2 detection
```

## Releasing (maintainers)

1. Update the version in `pyproject.toml` and `src/llm_replay/__init__.py`, and
   move "Unreleased" entries in CHANGELOG.md under the new version.
2. Commit, then tag: `git tag v0.2.0 && git push --tags`.
3. The `release` workflow builds the package and publishes it to PyPI with
   trusted publishing (no API token stored in GitHub).

## Code of conduct

Be kind and assume good intent. Harassment of any kind is not tolerated.

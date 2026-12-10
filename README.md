# llm-replay

[![CI](https://github.com/chetan1804/llm-replay/actions/workflows/ci.yml/badge.svg)](https://github.com/chetan1804/llm-replay/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/llm-replay-cli.svg)](https://pypi.org/project/llm-replay-cli/)
[![Python](https://img.shields.io/pypi/pyversions/llm-replay-cli.svg)](https://pypi.org/project/llm-replay-cli/)
[![Coverage](https://img.shields.io/badge/coverage-%E2%89%A590%25-brightgreen.svg)](#contributing)
[![Typed](https://img.shields.io/badge/typing-mypy%20strict-blue.svg)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

**Record LLM API calls once, replay them forever.** Tests that use LLMs become
fast, deterministic and free in CI.

It's like [vcrpy](https://github.com/kevin1024/vcrpy), but it understands LLM
requests and streaming. It matches requests on normalised JSON, ignores
volatile fields, records Server-Sent Events chunk by chunk and replays them as a
real stream, and scrubs API keys before anything touches disk.

Works with the **OpenAI** and **Anthropic** Python SDKs (both their current
httpx2-based releases and older httpx-based ones), **Ollama**, **LiteLLM** calls
that go through httpx, and raw **httpx** / **httpx2**. It intercepts at the
HTTP transport layer, so your code does not change.

```python
from llm_replay import replay

@replay("summarise")
def test_summary():
    assert "cat" in summarise("The cat sat on the mat.")  # calls OpenAI only the first time
```

## Why

| Your test suite with 40 LLM calls | Calling the API                | Replaying with llm-replay               |
| --------------------------------- | ------------------------------ | --------------------------------------- |
| Time spent in LLM calls           | ~40–80 s (at 1–2 s per call)   | **~0.06 s** (measured: 1.5 ms per call) |
| Cost per CI run                   | real tokens, every push        | **$0**                                  |
| Deterministic                     | no: outputs drift, tests flake | **yes**: same bytes every run           |
| Needs an API key in CI            | yes                            | **no**                                  |
| Works offline / on forks          | no                             | **yes**                                 |

The replay column was measured on a laptop with the OpenAI SDK
(`40 × chat.completions.create`, 1.5 ms each). The live column assumes 1–2 s per
short completion; your models, prompts and network will differ. Run
`llm-replay stats` to see the tokens and estimated dollars your own cassettes
save on every run.

## 30-second quickstart

```bash
pip install llm-replay-cli        # or: uv add --dev llm-replay-cli
```

The package is published on PyPI as `llm-replay-cli`; you import it as
`llm_replay`, and the command line is `llm-replay`.

```python
# test_chat.py
from openai import OpenAI

client = OpenAI(max_retries=0)

def test_haiku(llm_replay):                      # the pytest fixture is all you need
    reply = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "A haiku about tests"}],
    )
    assert reply.choices[0].message.content
```

```bash
OPENAI_API_KEY=sk-... pytest       # 1st run: calls OpenAI, writes tests/cassettes/test_chat/test_haiku.yaml
pytest                             # every later run: replays it, no key, no network, no cost
git add tests/cassettes            # commit the cassettes
pytest --llm-replay-mode=replay    # in CI: fails loudly instead of ever calling the API
```

No pytest? Use the context manager or decorator anywhere:

```python
from llm_replay import replay

with replay("onboarding_email") as cassette:          # tests/cassettes/onboarding_email.yaml
    email = write_onboarding_email(user)              # any code that calls an LLM SDK
print(cassette.recorded, cassette.replayed)

@replay("classify")                                   # sync functions...
async def classify(ticket): ...                       # ...and async ones
```

A string is a cassette _name_ inside the cassette directory (`tests/cassettes`
by default, or `cassette_dir=` / `LLM_REPLAY_DIR`); a `pathlib.Path` is used as
a file path: `replay(Path("fixtures/chat.yaml"))`.

## Modes

| Mode               | Matching request recorded    | Not recorded                          | Use it for                                 |
| ------------------ | ---------------------------- | ------------------------------------- | ------------------------------------------ |
| `auto` _(default)_ | replay                       | call upstream and record              | local development                          |
| `replay`           | replay                       | raise `CassetteMissError` with a diff | **CI**                                     |
| `record`           | call upstream again          | call upstream and record              | refreshing cassettes after a prompt change |
| `off`              | call upstream, write nothing | call upstream, write nothing          | debugging against the live API             |

Set the mode with an argument (`replay("x", mode="replay")`), the
`LLM_REPLAY_MODE` environment variable, or in pytest with `--llm-replay-mode`.
An explicit argument beats the environment variable. In pytest,
`--llm-replay-mode` beats everything, so CI can always force `replay`.

`record` replaces the cassette on its first recorded call (a record run that
makes no calls leaves the file alone). `auto` appends new calls to the existing
cassette.

### When nothing matches

```text
llm_replay.errors.CassetteMissError: llm-replay: no recorded response matches this request (mode: replay)
  cassette: tests/cassettes/test_chat/test_capital.yaml (1 interactions)
  request:  POST https://api.openai.com/v1/chat/completions

Closest recorded request is #1 (POST https://api.openai.com/v1/chat/completions); it differs in: body
--- recorded
+++ live
@@ -2,7 +2,7 @@
 {
   "messages": [
     {
-      "content": "What is the capital of France?",
+      "content": "What is the capital of Spain?",
       "role": "user"
     }
   ],

To record it, run with LLM_REPLAY_MODE=auto or record (pytest: --llm-replay-mode=auto).
```

SDKs catch transport errors and retry them, then raise their own
`APIConnectionError`. llm-replay re-raises the original `CassetteMissError` when
the block exits, chained from the SDK's error, and the pytest plugin adds the
diff to the failure report. Create SDK clients with `max_retries=0` in tests so
a miss fails immediately instead of after the SDK's back-off.

Strings longer than 512 characters, such as base64 images sent as data URLs,
are shortened in the diff to their first 64 characters, their length and a
SHA-256 prefix:

```text
-      "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAyAAAAJYCAIAAAD…[412816 chars, sha256:9c1f04be27aa]"
+      "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAyAAAAJYCAIAAAD…[409332 chars, sha256:e2d7a51c0f93]"
```

Two different images show different hashes; the same image shows the same
hash. This only changes how the error reads: matching and the cassette always
use the full value.

## Request matching

By default two requests match when their **method**, **host** (including the
port), **path** and **JSON body** are equal. JSON is compared structurally, so
key order and whitespace never matter. These body fields are ignored:

| Ignored by default              | Why                                                                 |
| ------------------------------- | ------------------------------------------------------------------- |
| `user`, `metadata`              | per-user / per-run tags                                             |
| `request_id`, `idempotency_key` | random per call                                                     |
| `stream_options`                | `include_usage` does not change the answer                          |
| `seed` **when null**            | `seed: null` is the same as no seed; a real seed still has to match |

Change it per cassette:

```python
from llm_replay import DEFAULT_IGNORE_FIELDS, replay

replay(
    "chat",
    match_on=("method", "host", "path", "query", "body"),       # add the query string (e.g. Azure's api-version)
    ignore_fields=(*DEFAULT_IGNORE_FIELDS, "temperature", "metadata.trace.id"),  # dotted paths reach into objects
    matcher=lambda live, recorded: live.json()["model"] == recorded.json()["model"],  # extra custom check
)
```

- `match_on` accepts `method`, `scheme`, `host`, `path`, `query`, `body` and
  `headers` (volatile headers such as `user-agent` and `x-stainless-*` are always
  skipped).
- `ignore_fields` replaces the defaults; `name=null` ignores a field only when
  it is null.
- `matcher(live, recorded) -> bool` runs in addition to `match_on`. Pass
  `match_on=()` to rely on it alone. Both arguments are `RecordedRequest`s with
  `.method`, `.url`, `.host`, `.path`, `.query`, `.headers`, `.body` and `.json()`.

**Identical requests replay in recorded order.** If a test asks the same
question three times and the cassette recorded three different answers, they
come back in the same order. Once every copy has played, `replay` mode raises
(or pass `allow_playback_repeats=True` to keep returning the last one) and
`auto` mode records another.

### Values that change on every run: `normalizers`

Some requests carry values that differ on every run although the call is
logically the same: LiteLLM's generated `call_<uuid4>` tool call ids (sent
back in the next request's `tool_call_id`), database UUIDs in tool results,
timestamps in prompts. `ignore_fields` cannot reach them inside lists and
message text. `normalizers` can:

```python
from llm_replay import ISO_DATETIME_PATTERN, TOOL_CALL_ID_PATTERN, UUID_PATTERN, replay

with replay("categorise", normalizers=[TOOL_CALL_ID_PATTERN, UUID_PATTERN, ISO_DATETIME_PATTERN]):
    agent.run("Categorise my last transaction")   # LiteLLM + Ollama tool calls
```

Only when comparing, every regex match in either body (every string in the
JSON, or the whole text of a non-JSON body) becomes a numbered placeholder:
the first distinct value is `<norm:1>`, the next `<norm:2>`, and a repeated
value reuses its number. Numbers are shared by all patterns and given in order
of first appearance (object keys in sorted order), so this recorded turn

```json
{"tool_calls": [{"id": "call_9f1c..."}], "tool_call_id": "call_9f1c...", "content": "txn 3f2b8c1e-..."}
```

and a live one with fresh ids both compare as
`{"tool_calls": [{"id": "<norm:2>"}], "tool_call_id": "<norm:2>", "content": "txn <norm:1>"}`.
Requests match only when their variable values line up the same way, so a
swapped tool call / tool result pairing is still a miss. The cassette and the
responses keep the real values: normalizers never change what is stored or
replayed (unlike `scrubbers`, which would give parallel tool calls identical
ids). Miss diffs show the normalized form.

The built-in patterns are `UUID_PATTERN`, `ISO_DATETIME_PATTERN` and
`TOOL_CALL_ID_PATTERN` (`call_[A-Za-z0-9_\-]{8,}`); any regex string or
compiled pattern works.

## Traffic that is not an LLM call: `passthrough_hosts`

Inside a `replay` block every httpx client is intercepted, including your own
app under test, tracing exporters (Langfuse, LangSmith, OTLP) and model
downloads. List those hosts in `passthrough_hosts` and their requests go
straight through in **every** mode, `replay` included: never matched, recorded,
scrubbed or counted as a miss.

```python
import httpx
from llm_replay import replay

from myapp.main import app   # a FastAPI app whose endpoints call an LLM

async def test_chat_endpoint():
    async with (
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
        replay("chat_endpoint", passthrough_hosts=["test", "*.langfuse.com", "localhost:4318"]),
    ):
        response = await client.post("/chat", json={"message": "Where did my money go?"})
        assert response.status_code == 200   # the app ran; only its LLM calls were replayed
```

Each entry matches the hostname or `host:port` (the scheme's default port when
the URL has none), case-insensitively, with `fnmatch` globs: `"test"`,
`"localhost:4318"`, `"*.langfuse.com"`, `"huggingface.co"`. When the option is
not given, `LLM_REPLAY_PASSTHROUGH_HOSTS` (comma-separated) is used, then the
pytest ini key `llm_replay_passthrough_hosts`.

## Streaming

Streaming responses work unchanged: `stream=True` in the OpenAI SDK,
`client.messages.stream(...)` in the Anthropic SDK, `client.stream(...)` in
httpx, sync or async.

- **While recording**, the stream is passed to your code chunk by chunk as it
  arrives (no buffering) and copied on the side.
- **In the cassette**, a stream is a list of events, one per Server-Sent Event
  (OpenAI `data:` lines, Anthropic `event:` + `data:` pairs) or per NDJSON line
  (Ollama's native API). Readable, and diffable in review.
- **On replay**, each event is yielded as its own chunk, so SDK stream parsers
  see a real stream. Add `chunk_delay=0.05` to space chunks out, for example to
  test a UI that renders tokens as they arrive.
- If your code stops reading early, the rest of the stream is still read and
  recorded, so the cassette is always replayable. If upstream fails mid-stream,
  nothing is recorded.

## Secrets never reach disk

Before anything is written:

- **Headers are dropped**: `authorization`, `x-api-key`, `api-key`,
  `openai-organization`, `openai-project`, `anthropic-organization-id`,
  `cookie`, `set-cookie`, `proxy-authorization`, `x-goog-api-key`,
  `x-amz-security-token` (AWS temporary credentials, e.g. Bedrock).
- **API-key shapes are redacted** wherever they appear (bodies, URLs, stream
  events, other headers): `sk-…`, `sk-ant-…`, `AIza…`, `gsk_…`, `hf_…`, `xai-…`,
  `Bearer …`, and AWS access key ids (`AKIA…`, `ASIA…`, for example in a
  presigned URL's `X-Amz-Credential`).
- **Query parameters** `key`, `api_key`, `api-key` and `token` become `REDACTED`.
- **Your own patterns** apply to bodies and URLs as well:

```python
replay("support_bot", scrubbers=[(r"\b\d{3}-\d{2}-\d{4}\b", "XXX-XX-XXXX")])
```

The live request is scrubbed the same way before matching, so scrubbed
cassettes still match. `tests/test_scrub.py` sends keys in every header, the
URL, the request body, the response headers, the response body and a stream,
then reads every byte written to disk and asserts that no key is there.

## The cassette format

One YAML file per cassette, made for code review:

```yaml
version: 1
interactions:
  - request:
      method: POST
      url: https://api.anthropic.com/v1/messages
      headers:
        accept: application/json
        content-type: application/json
        anthropic-version: "2026-10-21"
      body: |-
        {
          "max_tokens": 100,
          "messages": [
            {
              "content": "Name one benefit of deterministic tests.",
              "role": "user"
            }
          ],
          "model": "claude-haiku-4-5",
          "stream": true
        }
    response:
      status: 200
      headers:
        content-type: text/event-stream
      stream_format: sse
      stream:
        - |-
          event: message_start
          data: {"type": "message_start", "message": {"id": "msg_fake", "model": "claude-haiku-4-5", ...}}
        - |-
          event: content_block_delta
          data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Summary: "}}
        # ... one entry per event ...
    usage:
      model: claude-haiku-4-5
      input_tokens: 25
      output_tokens: 12
      total_tokens: 37
    recorded_at: "2026-12-09T10:12:31.511077+00:00"
```

JSON bodies are pretty-printed (request keys sorted), binary bodies are base64,
and token usage is extracted for OpenAI (chat, completions, embeddings,
responses), Anthropic and Ollama. Files are written atomically and safely from
many threads and asyncio tasks. The [`examples/cassettes`](examples/cassettes)
directory has real examples.

## pytest

The plugin is installed with the package. Nothing to configure.

```python
import pytest

def test_summary(llm_replay):          # cassette: tests/cassettes/test_file/test_summary.yaml
    ...                                # llm_replay is the Cassette (.recorded, .replayed, .interactions)

@pytest.mark.llm_replay                # the marker alone also works
def test_marker(): ...

@pytest.mark.llm_replay(name="shared/greeting", mode="replay", ignore_fields=["temperature"])
def test_options(): ...                # any replay() option

pytestmark = pytest.mark.llm_replay(chunk_delay=0)   # module or class level; the closest marker wins
```

Cassettes are named after the test: `tests/unit/test_chat.py::TestBot::test_hi[gpt-4o]`
becomes `tests/cassettes/unit/test_chat/TestBot.test_hi[gpt-4o].yaml`.

| Option                      | ini key                        | Env var                         | Default                                     |
| --------------------------- | ------------------------------ | ------------------------------- | ------------------------------------------- |
| `--llm-replay-mode`         | `llm_replay_mode`              | `LLM_REPLAY_MODE`               | `auto`                                      |
| `--llm-replay-dir`          | `llm_replay_dir`               | `LLM_REPLAY_DIR`                | `tests/cassettes` (relative to the rootdir) |
| `--llm-replay-usage-log`    |                                |                                 | `<dir>/.llm-replay-used.txt`                |
| marker `passthrough_hosts=` | `llm_replay_passthrough_hosts` | `LLM_REPLAY_PASSTHROUGH_HOSTS`  | none                                        |

Mode precedence: `--llm-replay-mode`, then the marker's `mode`, then
`LLM_REPLAY_MODE`, then the ini key. Passthrough hosts: the marker, then
`set_defaults`, then `LLM_REPLAY_PASSTHROUGH_HOSTS`, then the ini key (one host
per line).

### Project-wide defaults: `set_defaults`

When hundreds of tests need the same options, set them once in `conftest.py`:

```python
# tests/conftest.py
import llm_replay
from llm_replay import ISO_DATETIME_PATTERN, TOOL_CALL_ID_PATTERN, UUID_PATTERN

llm_replay.set_defaults(
    passthrough_hosts=["test", "*.langfuse.com", "localhost:4318", "huggingface.co"],
    normalizers=[TOOL_CALL_ID_PATTERN, UUID_PATTERN, ISO_DATETIME_PATTERN],
    # no "host": Ollama is localhost:11434 on a laptop, host.docker.internal:11434 in Docker
    match_on=["method", "path", "body"],
)
```

`set_defaults()` takes the keyword options of `replay()` except `name`, `mode`
and `cassette_dir` (those keep their own CLI / env / ini settings). Options are
checked immediately (an invalid one raises `LLMReplayError`); later calls add
to earlier ones, and passing `None` removes one. An option given to `replay()`
or to a marker still wins. Every `replay()` and the `llm_replay` fixture read
the defaults when their block starts, so decorators defined before
`conftest.py` ran are covered too. `llm_replay.reset_defaults()` goes back to
the built-in defaults. Explicit `ReplayTransport` / `AsyncReplayTransport`
instances do not use them.

## GitHub Actions

Run CI in `replay` mode: a missing or outdated cassette fails the build with a
diff instead of quietly calling (and paying for) the real API. No API key secret
is needed.

```yaml
# .github/workflows/test.yml
name: tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v6
      - run: uv sync
      - run: uv run pytest --llm-replay-mode=replay
        # No OPENAI_API_KEY / ANTHROPIC_API_KEY here: replay never needs one.
```

## Explicit transports

`replay()` patches httpx while it is active. If you prefer to wire things up
yourself, pass a transport:

```python
import httpx
from openai import OpenAI
from llm_replay import ReplayTransport, AsyncReplayTransport

client = OpenAI(http_client=httpx.Client(transport=ReplayTransport("chat", mode="auto")))
# async:  httpx.AsyncClient(transport=AsyncReplayTransport("chat"))
# custom upstream (proxy, mock, ...):  ReplayTransport("chat", wrapped=my_transport)
```

Recent OpenAI (3.x) and Anthropic (2.x) SDKs are built on **httpx2**, an
API-compatible fork of httpx, and the Anthropic SDK refuses plain httpx clients.
The same transports work in httpx2 clients:
`Anthropic(http_client=httpx2.Client(transport=ReplayTransport("chat")))`.
`replay()` patches both libraries, and cassettes are interchangeable between them.

## Command line

```bash
pip install "llm-replay-cli[cli]"
```

```text
$ llm-replay stats examples/cassettes
                     llm-replay cassettes in examples/cassettes
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━┓
┃ cassette                                           ┃ calls ┃ streamed ┃ input tok ┃ output tok ┃ est. USD ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━┩
│ anthropic_async.yaml                               │     1 │        0 │        25 │         12 │  $0.0001 │
│ anthropic_messages.yaml                            │     2 │        1 │        50 │         24 │  $0.0002 │
│ ollama.yaml                                        │     2 │        1 │        50 │         24 │  $0.0000 │
│ openai_chat.yaml                                   │     2 │        1 │        50 │         24 │  $0.0000 │
│ pytest/shared/summaries.yaml                       │     1 │        0 │        25 │         12 │  $0.0000 │
│ ...                                                │       │          │           │            │          │
├────────────────────────────────────────────────────┼───────┼──────────┼───────────┼────────────┼──────────┤
│ 8 cassettes                                        │    11 │          │       275 │        132 │  $0.0003 │
└────────────────────────────────────────────────────┴───────┴──────────┴───────────┴────────────┴──────────┘
Replaying these saves about $0.0003 and 407 tokens per CI run.
No price for: llama3.2 (counted as $0; pass --prices to add them).
```

(The example cassettes hold tiny prompts; a real suite's totals are larger.)

| Command                                                  | What it does                                                                                                                                                               |
| -------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `llm-replay stats [DIR] [--prices prices.yaml] [--json]` | cassettes, calls, tokens and the estimated USD each CI run saves. The built-in price table is approximate; `--prices` takes `model: [input, output]` in USD per 1M tokens. |
| `llm-replay prune [DIR] [--dry-run] [--yes]`             | delete cassettes no test used. The pytest plugin logs every cassette it opens; run the **full** suite first, or other cassettes look unused.                               |
| `llm-replay show CASSETTE [--bodies]`                    | list a cassette's interactions, optionally with bodies and stream events                                                                                                   |

## How it compares

|                                                                       | llm-replay                                                 | vcrpy                                                   | pytest-recording      | Mocking by hand     |
| --------------------------------------------------------------------- | ---------------------------------------------------------- | ------------------------------------------------------- | --------------------- | ------------------- |
| Records real responses                                                | yes                                                        | yes                                                     | yes (uses vcrpy)      | no, you write fakes |
| Understands JSON bodies when matching                                 | yes: structural, with ignored fields                       | raw body bytes, opt-in                                  | same as vcrpy         | n/a                 |
| Ignores volatile LLM fields (`user`, `metadata`, `stream_options`...) | by default                                                 | custom matcher needed                                   | custom matcher needed | n/a                 |
| SSE / NDJSON streaming                                                | event by event, replayed as a real stream                  | stored as one body                                      | same as vcrpy         | hand-written chunks |
| Duplicate identical calls                                             | ordered playback                                           | ordered playback (with `allow_playback_repeats` option) | same as vcrpy         | manual              |
| Secrets scrubbed by default                                           | headers, key patterns, query params                        | opt-in filters                                          | opt-in filters        | n/a                 |
| Token usage and cost report                                           | yes (`llm-replay stats`)                                   | no                                                      | no                    | no                  |
| HTTP libraries                                                        | httpx and httpx2 (used by current OpenAI / Anthropic SDKs) | requests, aiohttp, httpx and more                       | same as vcrpy         | any                 |
| Stays in sync with the real API                                       | re-record with one flag                                    | re-record                                               | re-record             | drifts silently     |

Pick **vcrpy / pytest-recording** if most of your HTTP traffic is not LLM calls
or goes through `requests` or `aiohttp`. Pick **llm-replay** when the calls that
make your tests slow, flaky and expensive are LLM calls. Hand-written mocks
remain right for testing error handling you cannot easily provoke (timeouts,
malformed responses).

## FAQ

**Does it call the API in CI?** Not if you run `--llm-replay-mode=replay` (or set
`LLM_REPLAY_MODE=replay`). Then a missing cassette fails the test.

**I changed a prompt and tests fail with `CassetteMissError`.** That's intended:
the request changed, so the recorded answer may no longer apply. Re-record that
test with `pytest -k test_name --llm-replay-mode=record` and review the cassette
diff in your PR.

**Are LLM outputs not random anyway?** Yes. That's why tests that call the API
flake, and why replaying the same recorded output makes them deterministic.

**Does it work with LiteLLM?** Yes for LiteLLM calls that go through httpx or the
OpenAI / Anthropic SDKs. Some LiteLLM versions use an aiohttp-based transport
for async calls. llm-replay only sees httpx / httpx2 traffic, so switch that
transport off (see LiteLLM's docs) if calls are not being recorded.

**What about requests made by other libraries during the block?** Every httpx /
httpx2 request in the block goes through the cassette, not only LLM calls. That
is usually what you want for tests. Use `mode="off"` or a separate block to
exclude some.

**Threads and asyncio?** Both are supported. Concurrent asyncio tasks can use
different cassettes. Threads started inside a block record into that block's
cassette. Writes are atomic and locked.

**pytest-xdist?** It is designed for it: each test owns its cassette, and the
usage log for `prune` is reset once per run by the controller only. The test
suite does not run under xdist yet, so please report any problems.

**Can I edit cassettes by hand?** Yes, they are plain YAML. Bodies are ordinary
JSON text.

**Multipart uploads (audio transcription, file uploads)?** They record and
replay, but multipart boundaries are random, so add a custom `matcher` or match
on `("method", "host", "path")` for those calls.

## Roadmap

- Matching helpers for multipart uploads (audio, files) and image inputs
- `llm-replay diff` to compare a re-recorded cassette with the committed one
- A "new episodes" mode: replay what exists, record only new calls, fail on changed calls
- WebSocket support (OpenAI Realtime API)
- aiohttp transport support
- Cassette compaction (deduplicate identical interactions across cassettes)

Have a use case? [Open an issue](https://github.com/chetan1804/llm-replay/issues).

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md). The test
suite never touches the network (a guard in `tests/conftest.py` makes sure),
so `uv run pytest` is free and takes a few seconds.

## License

[MIT](LICENSE)

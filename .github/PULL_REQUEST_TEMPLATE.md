## What does this change?

<!-- A short description, and the issue it fixes: "Fixes #123" -->

## How was it tested?

<!-- New or changed tests. Remember: tests must never call a real API. -->

## Checklist

- [ ] `uv run ruff check .` and `uv run ruff format --check .` pass
- [ ] `uv run mypy src` passes
- [ ] `uv run coverage run -m pytest && uv run coverage report` passes (≥ 90%)
- [ ] Tests cover the change (bugs: a test that failed before the fix)
- [ ] CHANGELOG.md has an entry under "Unreleased"
- [ ] No API keys, private prompts or real customer data in code, tests or cassettes

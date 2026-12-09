"""The llm-replay command line and the stats helpers behind it."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from llm_replay import Cassette, Interaction, RecordedRequest, RecordedResponse, Usage
from llm_replay.cli import build_app, main
from llm_replay.stats import (
    DEFAULT_PRICES,
    collect_stats,
    load_prices,
    price_for,
    unused_cassettes,
)

runner = CliRunner(env={"COLUMNS": "250"})


def _interaction(
    model: str | None, tokens_in: int, tokens_out: int, *, stream: bool = False
) -> Interaction:
    response = (
        RecordedResponse(200, {}, stream=["data: {}", "data: [DONE]"], stream_format="sse")
        if stream
        else RecordedResponse(200, {}, body='{\n  "ok": true\n}')
    )
    usage = (
        Usage(model, tokens_in, tokens_out, tokens_in + tokens_out) if model is not None else None
    )
    return Interaction(
        RecordedRequest("POST", "https://api.openai.com/v1/chat/completions", {}, '{\n  "m": 1\n}'),
        response,
        usage,
    )


@pytest.fixture
def cassettes(tmp_path: Path) -> Path:
    root = tmp_path / "cassettes"
    Cassette(
        root / "a.yaml",
        [_interaction("gpt-4o-mini-2024-07-18", 1_000_000, 1_000_000), _interaction(None, 0, 0)],
    ).save()
    Cassette(
        root / "sub" / "b.yml", [_interaction("claude-sonnet-4-5", 1000, 2000, stream=True)]
    ).save()
    Cassette(root / "c.yaml", [_interaction("llama3.2", 10, 10)]).save()
    Cassette(root / "test_x[gpt-4o].yaml", []).save()  # brackets: rich markup must be escaped
    (root / "broken.yaml").write_text("version: 7\ninteractions: []\n")
    (root / ".hidden").mkdir()
    (root / ".hidden" / "x.yaml").write_text("not: a cassette")
    return root


def test_price_lookup() -> None:
    assert price_for("gpt-4o-mini-2024-07-18", DEFAULT_PRICES) == (0.15, 0.60)
    assert price_for("gpt-4o-2024-08-06", DEFAULT_PRICES) == (2.50, 10.00)
    assert price_for("openai/GPT-4o", DEFAULT_PRICES) == (2.50, 10.00)
    assert price_for("claude-opus-4-5-20251101", DEFAULT_PRICES) == (5.00, 25.00)
    assert price_for("claude-opus-4-1", DEFAULT_PRICES) == (15.00, 75.00)
    assert price_for("llama3.2", DEFAULT_PRICES) is None
    assert price_for(None, DEFAULT_PRICES) is None


def test_collect_stats(cassettes: Path) -> None:
    summary = collect_stats(cassettes)
    assert [p.path.name for p in summary.cassettes] == [
        "a.yaml",
        "c.yaml",
        "b.yml",
        "test_x[gpt-4o].yaml",
    ]
    assert summary.interactions == 4
    assert summary.total_tokens == 2_000_000 + 3000 + 20
    assert summary.cost == pytest.approx(0.15 + 0.60 + (1000 * 3 + 2000 * 15) / 1e6)
    assert summary.unpriced_models == {"llama3.2"}
    assert [p.name for p, _ in summary.invalid] == ["broken.yaml"]
    data = summary.to_dict()
    assert data["totals"]["cassettes"] == 4
    assert data["cassettes"][2]["streamed"] == 1


def test_load_prices(tmp_path: Path) -> None:
    path = tmp_path / "prices.yaml"
    path.write_text("llama3: [0.1, 0.2]\nmine: {input: 1, output: 2}\n")
    assert load_prices(path) == {"llama3": (0.1, 0.2), "mine": (1.0, 2.0)}
    path.write_text("- a list\n")
    with pytest.raises(ValueError, match="expected a mapping"):
        load_prices(path)
    path.write_text("bad: 3\n")
    with pytest.raises(ValueError, match="bad price"):
        load_prices(path)
    path.write_text("")
    assert load_prices(path) == {}


def test_stats_command(cassettes: Path, tmp_path: Path) -> None:
    result = runner.invoke(build_app(), ["stats", str(cassettes)])
    assert result.exit_code == 0, result.output
    assert "4 cassettes" in result.output
    assert "test_x[gpt-4o].yaml" in result.output
    assert "saves about" in result.output
    assert "No price for: llama3.2" in result.output
    assert "Skipped" in result.output

    prices = tmp_path / "prices.yaml"
    prices.write_text("llama3: [1000000, 0]\n")
    result = runner.invoke(
        build_app(), ["stats", str(cassettes), "--prices", str(prices), "--json"]
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["totals"]["estimated_usd_saved_per_run"] == pytest.approx(10.0)  # 10 tokens


def test_stats_default_dir(cassettes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_REPLAY_DIR", str(cassettes))
    result = runner.invoke(build_app(), ["stats", "--json"])
    assert result.exit_code == 0
    assert json.loads(result.output)["totals"]["interactions"] == 4


def test_stats_missing_dir(tmp_path: Path) -> None:
    result = runner.invoke(build_app(), ["stats", str(tmp_path / "nope")])
    assert result.exit_code == 1
    assert "No cassette directory" in result.output


def test_prune(cassettes: Path) -> None:
    app = build_app()
    result = runner.invoke(app, ["prune", str(cassettes)])
    assert result.exit_code == 1
    assert "No usage log" in result.output

    log = cassettes / ".llm-replay-used.txt"
    log.write_text(f"{(cassettes / 'a.yaml').resolve()}\n\n")
    assert [p.name for p in unused_cassettes(cassettes, log)] == [
        "broken.yaml",
        "c.yaml",
        "b.yml",
        "test_x[gpt-4o].yaml",
    ]

    result = runner.invoke(app, ["prune", str(cassettes), "--dry-run"])
    assert result.exit_code == 0
    assert "4 cassette(s) were not used" in result.output
    assert "test_x[gpt-4o].yaml" in result.output
    assert (cassettes / "c.yaml").exists()

    result = runner.invoke(app, ["prune", str(cassettes)], input="n\n")
    assert result.exit_code == 1
    assert (cassettes / "c.yaml").exists()

    result = runner.invoke(app, ["prune", str(cassettes)], input="y\n")
    assert result.exit_code == 0, result.output
    assert not (cassettes / "c.yaml").exists()
    assert not (cassettes / "sub" / "b.yml").exists()
    assert (cassettes / "a.yaml").exists()

    result = runner.invoke(app, ["prune", str(cassettes), "--log", str(log), "--yes"])
    assert "Nothing to prune" in result.output


def test_show(cassettes: Path) -> None:
    app = build_app()
    result = runner.invoke(app, ["show", str(cassettes / "sub" / "b.yml")])
    assert result.exit_code == 0, result.output
    assert "sse stream, 2 events" in result.output
    assert "claude-sonnet-4-5" in result.output

    result = runner.invoke(app, ["show", str(cassettes / "a.yaml"), "--bodies"])
    assert result.exit_code == 0, result.output
    assert '"ok": true' in result.output
    assert "request body" in result.output

    result = runner.invoke(app, ["show", str(cassettes / "sub" / "b.yml"), "-b"])
    assert "data: [DONE]" in result.output

    result = runner.invoke(app, ["show", str(cassettes / "missing.yaml")])
    assert result.exit_code == 1
    result = runner.invoke(app, ["show", str(cassettes / "broken.yaml")])
    assert result.exit_code == 1
    assert "not supported" in result.output


def test_main(
    cassettes: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["stats", str(cassettes), "--json"])
    assert excinfo.value.code == 0
    assert '"interactions": 4' in capsys.readouterr().out

    monkeypatch.setitem(sys.modules, "typer", None)
    assert main(["stats"]) == 1
    assert "pip install 'llm-replay-cli[cli]'" in capsys.readouterr().err

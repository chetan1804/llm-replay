"""Cassette statistics, cost estimates and unused-cassette detection (used by the CLI)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .cassette import Cassette
from .errors import CassetteFormatError

#: Approximate list prices in USD per 1M tokens: ``model prefix: (input, output)``.
#: The longest matching prefix wins. These go stale: pass ``--prices prices.yaml``
#: to ``llm-replay stats`` with your own table (same shape, see :func:`load_prices`).
DEFAULT_PRICES: dict[str, tuple[float, float]] = {
    "gpt-5": (1.25, 10.00),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5-nano": (0.05, 0.40),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "o3": (2.00, 8.00),
    "o4-mini": (1.10, 4.40),
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
    "claude-opus-4-5": (5.00, 25.00),
    "claude-opus-4": (15.00, 75.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-3-7-sonnet": (3.00, 15.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
}

#: Default usage log file name, written next to the cassettes by the pytest plugin.
USAGE_LOG_NAME = ".llm-replay-used.txt"


def load_prices(path: str | os.PathLike[str]) -> dict[str, tuple[float, float]]:
    """Read a price table from YAML.

    Either ``model: {input: 2.5, output: 10}`` or ``model: [2.5, 10]``, in USD
    per 1M tokens. The result replaces :data:`DEFAULT_PRICES` entirely.
    """
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping of model -> prices")
    prices: dict[str, tuple[float, float]] = {}
    for model, value in data.items():
        if isinstance(value, Mapping):
            prices[str(model)] = (float(value.get("input", 0)), float(value.get("output", 0)))
        elif isinstance(value, (list, tuple)) and len(value) == 2:
            prices[str(model)] = (float(value[0]), float(value[1]))
        else:
            raise ValueError(f"{path}: bad price for {model!r}: {value!r}")
    return prices


def price_for(
    model: str | None, prices: Mapping[str, tuple[float, float]]
) -> tuple[float, float] | None:
    """The price of the longest model prefix matching ``model`` (case-insensitive)."""
    if not model:
        return None
    name = model.lower().split("/")[-1]  # "openai/gpt-4o" -> "gpt-4o"
    best: str | None = None
    for prefix in prices:
        if name.startswith(prefix.lower()) and (best is None or len(prefix) > len(best)):
            best = prefix
    return prices[best] if best is not None else None


@dataclass
class CassetteStats:
    path: Path
    interactions: int = 0
    streamed: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0
    unpriced_models: set[str] = field(default_factory=set)


@dataclass
class Summary:
    cassettes: list[CassetteStats] = field(default_factory=list)
    invalid: list[tuple[Path, str]] = field(default_factory=list)

    @property
    def interactions(self) -> int:
        return sum(c.interactions for c in self.cassettes)

    @property
    def input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.cassettes)

    @property
    def output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.cassettes)

    @property
    def total_tokens(self) -> int:
        return sum(c.total_tokens for c in self.cassettes)

    @property
    def cost(self) -> float:
        return sum(c.cost for c in self.cassettes)

    @property
    def unpriced_models(self) -> set[str]:
        return set().union(*(c.unpriced_models for c in self.cassettes))

    def to_dict(self) -> dict[str, Any]:
        return {
            "cassettes": [
                {
                    "path": str(c.path),
                    "interactions": c.interactions,
                    "streamed": c.streamed,
                    "input_tokens": c.input_tokens,
                    "output_tokens": c.output_tokens,
                    "total_tokens": c.total_tokens,
                    "estimated_usd": round(c.cost, 6),
                }
                for c in self.cassettes
            ],
            "totals": {
                "cassettes": len(self.cassettes),
                "interactions": self.interactions,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.total_tokens,
                "estimated_usd_saved_per_run": round(self.cost, 6),
            },
            "unpriced_models": sorted(self.unpriced_models),
            "invalid": [{"path": str(p), "error": e} for p, e in self.invalid],
        }


def cassette_files(directory: str | os.PathLike[str]) -> list[Path]:
    """Every ``*.yaml`` / ``*.yml`` under ``directory``, skipping hidden files."""
    root = Path(directory)
    files = [
        p
        for pattern in ("*.yaml", "*.yml")
        for p in root.rglob(pattern)
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(root).parts)
    ]
    return sorted(files)


def cassette_stats(
    cassette: Cassette, prices: Mapping[str, tuple[float, float]] = DEFAULT_PRICES
) -> CassetteStats:
    stats = CassetteStats(cassette.path, interactions=len(cassette))
    for interaction in cassette.interactions:
        if interaction.response.is_stream:
            stats.streamed += 1
        usage = interaction.usage
        if usage is None:
            continue
        stats.input_tokens += usage.input_tokens
        stats.output_tokens += usage.output_tokens
        stats.total_tokens += usage.total_tokens
        price = price_for(usage.model, prices)
        if price is None:
            stats.unpriced_models.add(usage.model or "unknown")
            continue
        stats.cost += (usage.input_tokens * price[0] + usage.output_tokens * price[1]) / 1_000_000
    return stats


def collect_stats(
    directory: str | os.PathLike[str], prices: Mapping[str, tuple[float, float]] = DEFAULT_PRICES
) -> Summary:
    """Stats for every cassette under ``directory``; unreadable files are listed as invalid."""
    summary = Summary()
    for path in cassette_files(directory):
        try:
            cassette = Cassette.load(path)
        except CassetteFormatError as exc:
            summary.invalid.append((path, str(exc)))
            continue
        summary.cassettes.append(cassette_stats(cassette, prices))
    return summary


def read_usage_log(path: str | os.PathLike[str]) -> set[Path]:
    """The cassette paths recorded in a usage log."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {Path(line.strip()).resolve() for line in lines if line.strip()}


def unused_cassettes(
    directory: str | os.PathLike[str], usage_log: str | os.PathLike[str]
) -> list[Path]:
    """Cassettes under ``directory`` that no test opened during the logged run."""
    used = read_usage_log(usage_log)
    return [p for p in cassette_files(directory) if p.resolve() not in used]

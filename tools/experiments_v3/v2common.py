# ruff: noqa: E501, S311, T201
"""Shared helpers for the independent verification (no LLM, no network)."""

import csv
import functools
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

import build_norm  # noqa: E402

from adhd_screener import analysis  # noqa: E402
from adhd_screener.matching import card_decision, card_key  # noqa: E402
from adhd_screener.metrics import evaluate as _evaluate
from adhd_screener.norm import Norm, Null, load_norm, load_null  # noqa: E402
from adhd_screener.schemas import FlashcardSchema  # noqa: E402
from adhd_screener.tokens import tokenize  # noqa: E402,F401

# Pure memoisation of evaluate(): same results, only faster across repeated analyze() calls.
_cached = functools.lru_cache(maxsize=None)(_evaluate)
analysis.evaluate = _cached  # type: ignore[assignment]

META = ROOT / "data/external/polemo_raw/meta.tsv"
SHIPPED_NORM = load_norm(ROOT / "data/norms/polemo.json")
SHIPPED_NULL = load_null(ROOT / "data/norms/polemo_null.json")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fmt(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] ({k}/{n})"


def load_polemo() -> list[str]:
    return build_norm.load_texts(META)


def real_cards() -> list[FlashcardSchema]:
    out = []
    for r in csv.DictReader((ROOT / "docs/flashcards_review.csv").open()):
        out.append(
            FlashcardSchema(
                feature=r["feature"],
                measure=r["measure"],
                direction=r["direction"],
                population=r["population"],
                description="",
                quotes=[],
                metric_id=r["measure"].rsplit("(", 1)[-1].rstrip(") "),
            )
        )
    return out


def card(key_alias: str, direction: str, population: str = "adult") -> FlashcardSchema:
    return FlashcardSchema(
        feature=key_alias,
        measure=key_alias,
        direction=direction,
        population=population,
        description="",
        quotes=[],
        metric_id=key_alias,
    )


def all8_cards() -> list[FlashcardSchema]:
    """One card per registered measure (direction from the 13 real cards, adult preferred), bound by metric_id."""
    chosen: dict[str, str] = {}
    cs = real_cards()
    for c in sorted(cs, key=lambda c: c.population != "adult"):
        k = card_key(c)
        if k and card_decision(c) not in ("speech_only", "needs_annotation"):
            chosen.setdefault(k[0], c.direction)
    return [card(k, d, "adult") for k, d in chosen.items()]


def refit(fit_texts: list[str]) -> tuple[Norm, Null]:
    n, nl = build_norm.build(fit_texts)
    return Norm.model_validate(n), Null.model_validate(nl)


def split(n: int, seed: int):
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    return idx[: n // 2], idx[n // 2 :]

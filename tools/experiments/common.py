# ruff: noqa: E501, S311, T201
"""Shared pieces for the analyze() variant experiments (no LLM, no network).

Everything here is stdlib plus the repo's own code (`metrics.py`, `analysis.py`,
`tools/build_norm.py`). A text is reduced to a small record: its word count and one
number per registered measure (the raw count for the three count measures, the
measure value for the others). All variants then work on records only.
"""

import csv
import json
import math
import random
import sys
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from build_norm import load_texts  # noqa: E402

from adhd_screener.matching import example_decision, match_metric  # noqa: E402
from adhd_screener.metrics import METRICS, compute_all, tokenize  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
META = Path.home() / ".claude/jobs/2c3c7127/tmp/corpora/polemo_raw/meta.tsv"
KEYS = list(METRICS)
METRICS_COUNT = {k for k, m in METRICS.items() if m.count is not None}
REPEAT_MIN = 2  # as in norm.py


def percentile(values: list[float], p: int) -> float:
    """Nearest-rank on sorted values (no interpolation)."""
    ordered = sorted(values)
    return ordered[round(p / 100 * (len(ordered) - 1))]

PHENOMENA = {
    "l1_sga": "repetition",
    "repetitions_per100": "repetition",
    "disfluencies_per100": "repetition",
    "ald": "function_words",
    "cohesion_per100": "function_words",
    "mattr50": "mattr",
    "lsc_sga": "lsc",
    "word_count": "length",  # context only in the phenomenon variants
}
CONTEXT_ALPHA = 0.20  # word count is shown at one-sided P80/P20, never counted


# ---------------------------------------------------------------- data
def record(text: str) -> dict:
    """Word count plus one number per measure (count for count measures)."""
    x: dict[str, float | None] = {}
    for key, value in compute_all(text).items():
        count = METRICS[key].count
        x[key] = None if value is None else float(count(text) if count else value)
    return {"n": len(tokenize(text)), "x": x}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def cards() -> list[dict]:
    """The 13 reviewed cards with the registered function they bind to (or None)."""
    rows = list(csv.DictReader((ROOT / "docs/flashcards_review.csv").open()))
    out = []
    for r in rows:
        metric_id = r["measure"].rsplit("(", 1)[-1].rstrip(") ")
        decision = example_decision(metric_id, [])
        match = match_metric(metric_id, [])
        usable = decision not in ("speech_only", "needs_annotation") and match
        out.append(
            {
                "metric_id": metric_id,
                "direction": r["direction"],
                "population": r["population"],
                "decision": decision,
                "key": match if usable else None,
            }
        )
    return out


def scenario(population: str | None = None) -> dict[str, str]:
    """measure key -> card direction. None = the 8 measures with one card each
    (adult card preferred, so word count is 'more'); else one population only."""
    chosen: dict[str, str] = {}
    for c in sorted(cards(), key=lambda c: c["population"] != "adult"):
        if c["key"] and (population in (None, c["population"])):
            chosen.setdefault(c["key"], c["direction"])
    return chosen


# ---------------------------------------------------------------- statistics
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def mean_ci(values: list[float]) -> tuple[float, float, float]:
    """Mean with a normal-approximation 95% interval."""
    n = len(values)
    m = sum(values) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / max(n - 1, 1))
    return (m, m - 1.96 * sd / math.sqrt(n), m + 1.96 * sd / math.sqrt(n))


def sign_test_p(wins: int, losses: int) -> float:
    """Exact two-sided sign test (= McNemar exact on discordant pairs)."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


# ---------------------------------------------------------------- norm
class Norm:
    """Reference values fitted on a list of records (one split-half)."""

    def __init__(self, recs: list[dict]) -> None:
        ns = sorted(r["n"] for r in recs)
        self.cuts = (ns[len(ns) // 3], ns[2 * len(ns) // 3])
        self.glob = self._arrays(recs)
        self.binned = [
            self._arrays([r for r in recs if self.bin(r["n"]) == b]) for b in range(3)
        ]
        self.band = {
            k: (percentile(a, 20), percentile(a, 80)) for k, a in self.glob.items()
        }

    def bin(self, n: int) -> int:
        return 0 if n <= self.cuts[0] else 1 if n <= self.cuts[1] else 2

    @staticmethod
    def _arrays(recs: list[dict]) -> dict[str, list[float]]:
        return {
            k: sorted(r["x"][k] for r in recs if r["x"][k] is not None) for k in KEYS
        }

    def tail(self, key: str, x: float, direction: str, n: int, bins: bool) -> float:
        """Empirical P(X as extreme or more, in the card direction)."""
        arr = (self.binned[self.bin(n)] if bins and key != "word_count" else self.glob)[
            key
        ]
        if direction == "more":
            return (len(arr) - bisect_left(arr, x)) / len(arr)
        return bisect_right(arr, x) / len(arr)


# ---------------------------------------------------------------- variants
@dataclass(frozen=True)
class Variant:
    name: str
    desc: str
    rule: str  # "band" (P20/P80, count>=2) or "tail" (empirical tail <= alpha)
    two_sided: bool = False
    phenomena: bool = False
    alpha: float | str = 0.0  # a number, or "cal" = chosen so P(>=1 flag) <= 10%
    bins: bool = False
    k: int | str = 1  # alert if counted flags >= k; "cal" = from the null
    any_tail: bool = False  # count out-of-band flags in either tail (variant A)
    strict: float | str = 0.0  # alert also if ONE measure has tail p <= strict


VARIANTS = [
    Variant(
        "A",
        "current: two-sided P20/P80 + count>=2, per measure",
        "band",
        True,
        any_tail=True,
    ),
    Variant(
        "A-zgodne", "A but only flags in the card direction (zgodne)", "band", True
    ),
    Variant("B", "one-sided P80/P20 + count>=2, per measure", "band"),
    Variant(
        "C05",
        "B + phenomena, one-sided tail p<=0.05",
        "tail",
        phenomena=True,
        alpha=0.05,
    ),
    Variant(
        "C01",
        "B + phenomena, one-sided tail p<=0.01",
        "tail",
        phenomena=True,
        alpha=0.01,
    ),
    Variant(
        "C-cal",
        "phenomena, alpha chosen so P(>=1 alert)<=10% on fit half",
        "tail",
        phenomena=True,
        alpha="cal",
    ),
    Variant(
        "C-cal/measure",
        "C-cal without merging (one unit per measure, word count counted)",
        "tail",
        alpha="cal",
    ),
    Variant(
        "C-cal+bins",
        "C-cal with length-tercile norms",
        "tail",
        phenomena=True,
        alpha="cal",
        bins=True,
    ),
    Variant(
        "D10",
        "phenomena, p<=0.10, length bins, alert = count>=k (k from null)",
        "tail",
        phenomena=True,
        alpha=0.10,
        bins=True,
        k="cal",
    ),
    Variant(
        "D10-nobins",
        "D10 with global norms",
        "tail",
        phenomena=True,
        alpha=0.10,
        k="cal",
    ),
    Variant(
        "E*",
        "post hoc: D10 with k from a 5% budget, plus ONE measure beyond "
        "a strict level that fills the rest to 10%",
        "tail",
        phenomena=True,
        alpha=0.10,
        bins=True,
        k="cal5",
        strict="cal",
    ),
    Variant(
        "D20",
        "phenomena, p<=0.20, length bins, count>=k (k from null)",
        "tail",
        phenomena=True,
        alpha=0.20,
        bins=True,
        k="cal",
    ),
]


def fired(
    var: Variant, norm: Norm, key: str, rec: dict, direction: str, alpha: float
) -> tuple[bool, bool]:
    """(flagged in the card direction, flagged in either tail) for one measure."""
    x = rec["x"][key]
    if x is None:
        return (False, False)
    if var.rule == "band":
        if METRICS[key].count is not None:
            hit = x >= REPEAT_MIN
            return (hit and direction == "more", hit)
        lo, hi = norm.band[key]
        up, down = x > hi, x < lo
        in_dir = up if direction == "more" else down
        return (in_dir, up or down if var.two_sided else in_dir)
    context = var.phenomena and key == "word_count"
    a = CONTEXT_ALPHA if context else alpha
    hit = norm.tail(key, x, direction, rec["n"], var.bins and not context) <= a
    return (hit, hit)


def evaluate(var: Variant, norm: Norm, rec: dict, sc: dict[str, str]) -> dict:
    """Flags for one text: counted units, shown items, and the measure-level flags."""
    alpha = var.alpha if isinstance(var.alpha, float) else 0.0
    in_dir, anyf = {}, {}
    for key, direction in sc.items():
        in_dir[key], anyf[key] = fired(var, norm, key, rec, direction, alpha)
    use = anyf if var.any_tail else in_dir
    counted, shown = set(), set()
    for key, on in use.items():
        if not on:
            continue
        unit = PHENOMENA[key] if var.phenomena else key
        shown.add(unit)
        if unit != "length" or not var.phenomena:
            counted.add(unit)
    minp = 1.0
    if var.rule == "tail":
        for key, direction in sc.items():
            x = rec["x"][key]
            if x is not None and not (var.phenomena and key == "word_count"):
                minp = min(minp, norm.tail(key, x, direction, rec["n"], var.bins))
    return {"dir": in_dir, "counted": counted, "shown": shown, "minp": minp}


def resolve(var: Variant, norm: Norm, fit: list[dict], sc: dict[str, str]) -> Variant:
    """Fill in alpha / k from the null on the fit half (still in-sample there)."""
    from dataclasses import replace

    if var.alpha == "cal":
        grid = [
            0.2,
            0.15,
            0.1,
            0.075,
            0.05,
            0.04,
            0.03,
            0.025,
            0.02,
            0.015,
            0.01,
            0.0075,
            0.005,
            0.003,
            0.002,
            0.001,
            0.0005,
        ]
        for a in grid:
            v = replace(var, alpha=a)
            p1 = sum(bool(evaluate(v, norm, r, sc)["counted"]) for r in fit) / len(fit)
            if p1 <= 0.10:
                var = v
                break
        else:
            var = replace(var, alpha=grid[-1])
    if var.k in ("cal", "cal5"):
        budget = 0.10 if var.k == "cal" else 0.05
        counts = [len(evaluate(var, norm, r, sc)["counted"]) for r in fit]
        k = next(
            k for k in range(1, 10) if sum(c >= k for c in counts) / len(fit) <= budget
        )
        var = replace(var, k=k)
    if var.strict == "cal":
        evs = [evaluate(var, norm, r, sc) for r in fit]
        for a in [
            0.05,
            0.04,
            0.03,
            0.025,
            0.02,
            0.015,
            0.01,
            0.0075,
            0.005,
            0.003,
            0.002,
            0.001,
            0.0005,
            0.0,
        ]:
            rate = sum(len(e["counted"]) >= int(var.k) or e["minp"] <= a for e in evs)
            if rate / len(fit) <= 0.10:
                break
        var = replace(var, strict=a)
    return var


def alert(var: Variant, ev: dict) -> bool:
    strict = var.strict if isinstance(var.strict, float) else 0.0
    return len(ev["counted"]) >= int(var.k) or (strict > 0 and ev["minp"] <= strict)


def split(n: int, seed: int) -> tuple[list[int], list[int]]:
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    return idx[: n // 2], idx[n // 2 :]


__all__ = ["load_texts"]

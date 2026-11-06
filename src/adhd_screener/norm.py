import json
import math
from bisect import bisect_left, bisect_right
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from adhd_screener.metrics import METRICS, Direction

REPEAT_MIN = 2


class Tail(BaseModel):
    n: int
    basis: Literal["value", "count"]
    low: float
    high: float
    grid: list[float]
    rate: float = 0.0


class Norm(BaseModel):
    source: str
    alpha: float
    tails: dict[str, Tail]


class Null(BaseModel):
    source: str
    n: int
    columns: list[str]
    patterns: list[tuple[int, int]]


def load_norm(path: Path) -> Norm:
    return Norm.model_validate(json.loads(path.read_text()))


def load_null(path: Path) -> Null:
    return Null.model_validate(json.loads(path.read_text()))


def make_tail(xs: list[float], alpha: float, basis: Literal["value", "count"]) -> Tail:
    ordered = sorted(xs)
    n = len(ordered)
    m = math.floor(alpha * n)
    return Tail(
        n=n,
        basis=basis,
        low=ordered[m],
        high=ordered[n - 1 - m],
        grid=[ordered[round(p / 100 * (n - 1))] for p in range(101)],
    )


def observed(key: str, text: str, value: float) -> float:
    count = METRICS[key].count
    return count(text) if count else value


def count_cutoff(tail: Tail, n_words: int, alpha: float) -> float:
    if tail.basis != "count" or tail.rate <= 0:
        return tail.high
    lam = min(tail.rate * n_words, 700.0)
    c, term = 0, math.exp(-lam)
    cdf = term
    while 1 - cdf > alpha:
        c += 1
        term *= lam / c
        cdf += term
    return max(tail.high, c)


def deviates(
    tail: Tail, x: float, direction: Direction, n_words: int = 0, alpha: float = 0.025
) -> bool:
    if direction == "more":
        return x > count_cutoff(tail, n_words, alpha)
    return x < tail.low


def position(tail: Tail, x: float) -> float:
    below = bisect_left(tail.grid, x)
    equal = bisect_right(tail.grid, x) - below
    return 100 * (below + equal / 2) / len(tail.grid)


def base_rate(null: Null, units: list[set[str]], k: int) -> float:
    bit = {c: 1 << i for i, c in enumerate(null.columns)}
    masks = [sum(bit[c] for c in unit) for unit in units]
    hits = sum(
        n for pattern, n in null.patterns if sum(bool(pattern & m) for m in masks) >= k
    )
    return (hits + 1) / (null.n + 1)

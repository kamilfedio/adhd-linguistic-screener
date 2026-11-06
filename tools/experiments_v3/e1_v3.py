# ruff: noqa: E501, T201, S311
"""Fix 1 check on the real code path: analyze() with count cards, norm refit on a half (seed 0), test on the other half; lengths by concatenation + cut."""

import random

from v2common import *

from adhd_screener.metrics import tokenize_offsets

T = load_polemo()
fit_i, test_i = split(len(T), 0)
fit, test = [T[i] for i in fit_i], [T[i] for i in test_i]
norm, null = refit(fit)
print("rates:", {k: round(t.rate, 6) for k, t in norm.tails.items() if t.rate})
cards = [
    card(k, "more", "adult")
    for k in ("l1_sga", "repetitions_per100", "disfluencies_per100")
]


def sample(pool, L, r):
    parts, n = [], 0
    while n < L:
        t = r.choice(pool)
        parts.append(t)
        n += len(tokenize(t))
    s = " ".join(parts)
    return s[: tokenize_offsets(s)[L - 1].end]


def inject(s, k, r):
    toks = tokenize_offsets(s)
    for p in sorted(r.sample(range(5, len(toks) - 5), k), reverse=True):
        t = toks[p]
        s = s[: t.end] + " " + s[t.start : t.end] + s[t.end :]
    return s


def dev(s):
    return analyze(s, cards, norm).n_deviating >= 1


for L in (60, 100, 300, 600, 1500):
    r = random.Random(40 + L)
    N = 1000
    base = [sample(test, L, r) for _ in range(N)]
    fp = sum(dev(s) for s in base)
    pw = {k: sum(dev(inject(s, k, r)) for s in base[:200]) / 200 for k in (2, 3, 5)}
    print(
        f"L={L}: FP {fmt(fp, N)} | power k=2 {pw[2]:.2f} k=3 {pw[3]:.2f} k=5 {pw[5]:.2f}"
    )

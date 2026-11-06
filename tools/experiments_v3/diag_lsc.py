# ruff: noqa: E501, T201
"""Diagnose the API-level LSC 'less' overlap: among deviating texts, is the lowest-SCC window tied elsewhere?"""

import random

import e2_region as E  # reruns e2 (cheap), then reuse helpers
from v2common import *

from adhd_screener.metrics import largest_scc, sga_ranges, tokenize_offsets

rng = random.Random(9)
tot = hit = tie = 0
for _ in range(400):
    t = rng.choice(E.test)
    s, blk = E.inject(t, E.b_unique(), rng)
    r = analyze(s, [card("LSC", "less")], SHIPPED_NORM, SHIPPED_NULL)
    if not r.n_deviating:
        continue
    tot += 1
    toks = tokenize_offsets(s)
    w = [x.text for x in toks]
    wins = sga_ranges(len(w))
    sc = [largest_scc(w[a:b]) for a, b in wins]
    m = min(sc)
    inb = [
        min(toks[b - 1].end, blk[1]) > max(toks[a].start, blk[0])
        for (a, b), x in zip(wins, sc)
        if x == m
    ]
    h = any(min(x.end, blk[1]) > max(x.start, blk[0]) for x in r.highlights)
    hit += h
    tie += sum(x == m for x in sc) > 1
    if not h:
        print(
            "miss: min SCC",
            m,
            "n min windows",
            sum(x == m for x in sc),
            "any in block",
            any(inb),
            "mean sc",
            sum(sc) / len(sc),
        )
print(tot, hit, "ties:", tie)

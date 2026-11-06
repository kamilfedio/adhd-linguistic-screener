# ruff: noqa: E501, T201
"""E2 region-span direction. Injected block at a known location; hit = region overlaps the block."""

import json
import random

from v2common import *

from adhd_screener import metrics as M
from adhd_screener.metrics import (
    COHESIVE,
    FUNCTION_WORDS,
    extreme_window,
    largest_scc,
    segment_ranges,
    sga_ranges,
    tokenize_offsets,
)

T = load_polemo()
_, test_i = split(len(T), 0)
test = [T[i] for i in test_i if 100 <= len(tokenize(T[i])) <= 200]
rng = random.Random(3)

SCORES = {
    "mattr50": (
        lambda n: [(i, i + 50) for i in range(n - 49)] if n >= 50 else [(0, n)],
        lambda w: len(set(w)) / len(w),
    ),
    "ald": (segment_ranges, lambda w: sum(x not in FUNCTION_WORDS for x in w) / len(w)),
    "cohesion_per100": (
        segment_ranges,
        lambda w: sum(x in COHESIVE for x in w) / len(w),
    ),
    "lsc_sga": (sga_ranges, largest_scc),
}
CURRENT = {
    "mattr50": False,
    "ald": False,
    "cohesion_per100": False,
    "lsc_sga": True,
}  # largest? (False = lowest)


def region(text, key, largest):
    r, s = SCORES[key]
    return extreme_window(text, r, s, largest=largest)[0]


def current(text, key):  # as shipped: ignores the card direction
    return region(text, key, CURRENT[key])


def aware(text, key, direction):
    # v3: the shipped code (metrics.METRICS[key].evidence follows the card direction)
    return M.evidence_spans(key, text, direction)[0]


def inject(text, block, rng):
    toks = tokenize_offsets(text)
    p = rng.randrange(10, len(toks) - 10)
    cut = toks[p].start
    ins = block + " "
    return text[:cut] + ins + text[cut:], (cut, cut + len(block))


# blocks (Polish, ~45 words)
FREQ = ["być", "ten", "to", "się", "nie"]


def b_lowdiv():
    return " ".join(["ale", "to", "jest", "ale", "to", "jest"] * 8)[
        :
    ]  # 48 words, 3 types


def b_highdiv():
    ws = "dom las rzeka okno stół kamień dłoń ptak chmura pole most zegar lampa szkło wiatr drzewo morze góra miasto ulica książka kwiat ogień piasek stal wełna ziarno cień dach brama deska żagiel kosz klucz zamek wieża plac łąka bruk ławka grzbiet kominek skrzynia latarnia pustynia ocean wyspa".split()
    return " ".join(ws[:46])


def b_nocohesion():
    ws = "pies kot dom las rzeka okno stół kamień dłoń ptak chmura pole most zegar lampa szkło wiatr drzewo morze góra miasto ulica książka kwiat ogień piasek stal wełna ziarno cień dach brama deska żagiel kosz klucz zamek wieża plac łąka bruk ławka grzbiet kominek skrzynia latarnia pustynia ocean wyspa".split()
    return " ".join(ws[:48])


def b_cohesive():
    return " ".join(
        "i on to ją mu tak już też i ale to jest co on tam my wy ich i a ale oraz ten ta to te i on go mu się tu tam".split()
        * 2
    )[:200]


def b_funcheavy():
    return "w to na i z się nie to że do ale za po o jak bo już też tak to ja w na z i nie to się i on to w na i z to się nie to że do ale"


def b_loops():
    return " ".join(
        "pies kot dom las rzeka okno stół kamień dłoń ptak chmura pole most zegar lampa szkło wiatr drzewo morze góra".split()
        * 2
    )


def b_unique():
    return b_highdiv()


# (measure, card direction, block fn) tests; 'expected' region direction is that of the block
TESTS = [
    ("mattr50", "less", b_lowdiv),
    ("mattr50", "more", b_highdiv),
    ("cohesion_per100", "less", b_nocohesion),
    ("cohesion_per100", "more", b_cohesive),
    ("ald", "less", b_funcheavy),
    ("ald", "more", b_nocohesion),
    ("lsc_sga", "more", b_loops),
    ("lsc_sga", "less", b_unique),
]


def iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union


N = 300
print(
    "measure | card dir | block | current hit / IoU | direction-aware hit / IoU | random-window hit"
)
rows = []
for key, d, bf in TESTS:
    hc = ha = hr = 0
    ic = ia = 0.0
    valid = 0
    for _ in range(N):
        t = rng.choice(test)
        s, blk = inject(t, bf(), rng)
        r_, sc_ = SCORES[key]

        def ext(x):
            ws = [w.text for w in tokenize_offsets(x)]
            vs = [sc_(ws[a:b]) for a, b in r_(len(ws))]
            return max(vs) if d == "more" else min(vs)

        e0, e1 = ext(t), ext(s)
        if not ((e1 > e0) if d == "more" else (e1 < e0)):
            continue
        valid += 1
        c = current(s, key)
        a = aware(s, key, d)
        hc += min(c.end, blk[1]) > max(c.start, blk[0])
        ha += min(a.end, blk[1]) > max(a.start, blk[0])
        ic += iou((c.start, c.end), blk)
        ia += iou((a.start, a.end), blk)
        # random window of the same char length as the current one
        L = c.end - c.start
        st = rng.randrange(0, max(1, len(s) - L))
        hr += min(st + L, blk[1]) > max(st, blk[0])
    rows.append(
        (
            key,
            d,
            bf.__name__,
            valid,
            hc / max(valid, 1),
            ic / max(valid, 1),
            ha / max(valid, 1),
            ia / max(valid, 1),
            hr / max(valid, 1),
        )
    )
    V = max(valid, 1)
    print(
        f"{key} | {d} | {bf.__name__} | valid {valid}/{N} | {hc / V:.2f} / {ic / V:.2f} | {ha / V:.2f} / {ia / V:.2f} | {hr / V:.2f}"
    )
# API level: highlights only shown on deviation; with the real LSC less card
print(
    "== API: LSC 'less' card, unique-word block into 150-word text: how often a deviation (and so a highlight) exists"
)
norm, null = SHIPPED_NORM, SHIPPED_NULL
dev = 0
hl = 0
for _ in range(200):
    t = rng.choice(test)
    s, blk = inject(t, b_unique(), rng)
    r = analyze(s, [card("LSC", "less")], norm, null)
    if r.n_deviating > 0:
        dev += 1
        hl += any(min(h.end, blk[1]) > max(h.start, blk[0]) for h in r.highlights)
print("deviation", dev, "/200; of those highlight overlaps the injected block:", hl)
json.dump(rows, open(OUT / "e2.json", "w"), indent=1)

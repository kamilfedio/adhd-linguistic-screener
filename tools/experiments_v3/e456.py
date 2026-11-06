# ruff: noqa: E501, T201
"""E4 card-set sensitivity, E5 genre on 36 typical synthetic texts, E6 fuzz."""

import collections
import dataclasses
import json
import random
import statistics
import unicodedata

from v2common import *

from adhd_screener import metrics as M
from adhd_screener.norm import deviates, observed, position
from adhd_screener.spans import render_segments

T = load_polemo()
real = real_cards()


def pop(p):
    return [c for c in real if c.population == p]


single = {}
for k, d in [
    ("l1_sga", "more"),
    ("repetitions_per100", "more"),
    ("disfluencies_per100", "more"),
    ("lsc_sga", "less"),
    ("mattr50", "less"),
    ("cohesion_per100", "less"),
    ("ald", "less"),
    ("word_count", "more"),
]:
    single[f"single:{k}:{d}"] = [card(k, d, "adult")]
flip = [
    c.model_copy(update={"direction": "less" if c.direction == "more" else "more"})
    for c in all8_cards()
]
SETS = {
    "REAL13 (all)": real,
    "ADULT only": pop("adult"),
    "KIDS only": pop("kids"),
    "ALL8": all8_cards(),
    "ALL8 flipped directions": flip,
    "repetition trio (more)": [
        card(k, "more", "adult")
        for k in ("l1_sga", "repetitions_per100", "disfluencies_per100")
    ],
    "mattr+cohesion (less)": [
        card("mattr50", "less", "adult"),
        card("cohesion_per100", "less", "adult"),
    ],
    **single,
}
print("== E4 (10 seeds, refit on fit half, ALL texts of the other half)")
acc = collections.defaultdict(
    lambda: [0, 0, 0, 0.0, 0, 0.0]
)  # k1,k2,N,sum base when dev==0, n0, n_active
for seed in range(10):
    fit, test = split(len(T), seed)
    norm, null = refit([T[i] for i in fit])
    for name, cs in SETS.items():
        for i in test:
            r = analyze(T[i], cs, norm, null)
            a = acc[name]
            a[2] += 1
            a[0] += r.n_deviating >= 1
            a[1] += r.n_deviating >= 2
            if r.n_deviating == 0 and r.base_rate is not None:
                a[3] += r.base_rate
                a[4] += 1
            a[5] = r.n_active
rows = {}
for name, a in acc.items():
    claimed = a[3] / a[4] if a[4] else float("nan")
    print(
        f"{name:34s} active={a[5]:.0f} P>=1 {fmt(a[0], a[2])} | P>=2 {100 * a[1] / a[2]:.2f}% | claimed P(>=1) from null {100 * claimed:.1f}%"
    )
    rows[name] = [a[0], a[1], a[2], claimed, a[5]]
json.dump(rows, open(OUT / "e4.json", "w"), indent=1)

print("== E5 genre on 36 typical synthetic texts (shipped norm)")
import json as _j

sy = [
    _j.loads(l)
    for l in (ROOT / "data/datasets/synthetic_chat/texts.jsonl")
    .read_text()
    .splitlines()
    if l
]
ty = [s for s in sy if s["variant"] == "typical"]
vals = {k: [] for k in METRICS}
for s in ty:
    cv = M.compute_all(s["text"])
    for k, v in cv.items():
        if v is not None:
            vals[k].append(observed(k, s["text"], v))
print(
    "measure | n | median pct | low-tail share | high-tail share | (expected 2.5% each)"
)
e5 = {}
for k, xs in vals.items():
    tail = SHIPPED_NORM.tails[k]
    pcts = [position(tail, x) for x in xs]
    lo = sum(deviates(tail, x, "less") for x in xs)
    hi = sum(deviates(tail, x, "more") for x in xs)
    print(
        f"{k:20s} {len(xs)} | {statistics.median(pcts):5.1f} | {fmt(lo, len(xs))} | {fmt(hi, len(xs))}"
    )
    e5[k] = [statistics.median(pcts), lo, hi, len(xs)]


# with/without cohesion, with ALD counted
def cnt(cards_, ald_counted=False):
    orig = M.METRICS["ald"]
    if ald_counted:
        M.METRICS["ald"] = dataclasses.replace(orig, context_only=False)
    try:
        ds = [
            analyze(s["text"], cards_, SHIPPED_NORM, SHIPPED_NULL).n_deviating
            for s in ty
        ]
    finally:
        M.METRICS["ald"] = orig
    return sum(d >= 1 for d in ds), len(ds)


c8 = all8_cards()
no_coh = [c for c in c8 if c.metric_key != "cohesion_per100"]
print(
    "typical P>=1: ALL8",
    fmt(*cnt(c8)),
    "| without cohesion",
    fmt(*cnt(no_coh)),
    "| ALD counted",
    fmt(*cnt(c8, True)),
    "| ALD counted, no cohesion",
    fmt(*cnt(no_coh, True)),
)
# does the context ALD change the base rate or the counting of cohesion? (ald context-only: n_active same)
r1 = analyze(ty[0]["text"], c8, SHIPPED_NORM, SHIPPED_NULL)
r2 = analyze(
    ty[0]["text"], [c for c in c8 if c.metric_key != "ald"], SHIPPED_NORM, SHIPPED_NULL
)
print(
    "ALD card removed/added changes n_active/base?",
    r1.n_active,
    r2.n_active,
    r1.base_rate,
    r2.base_rate,
)
json.dump(e5, open(OUT / "e5.json", "w"), indent=1)

print("== E6 fuzz 500")
rng = random.Random(99)
atoms = [
    "ale",
    "to",
    "jest",
    "İstanbul",
    "ß",
    "ŁÓDŹ",
    "łódź",
    "😀",
    "http://x.y/z?a=1",
    "12345",
    "...",
    "\n",
    "\t",
    "​",
    "é",
    "ą" * 50,
    "a" * 2000,
    "-",
    "(",
    "”",
    "RTL ‮ text",
    "znaczy",
    ", znaczy",
    "a nie, czekaj",
    "sorry",
    "tfu",
    "ten ten",
    "w lewo w lewo",
    "ZAWSZE",
    "nigdy",
    "ja",
    "cḣ",
    "ǅ",
    "ﬃ",
    "İ",
    "x",
]
crash, empty, oor, reas = [], [], [], []
cards13 = real_cards()
c8 = all8_cards()
for i in range(500):
    mode = i % 5
    if mode == 0:
        t = " ".join(rng.choice(atoms) for _ in range(rng.randrange(0, 80)))
    elif mode == 1:
        t = unicodedata.normalize(
            "NFD", " ".join(rng.choice(atoms) for _ in range(rng.randrange(20, 120)))
        )
    elif mode == 2:
        t = rng.choice(["ten ", "ale ", "to to ", "ja "]) * rng.randrange(1, 400)
    elif mode == 3:
        t = "".join(
            rng.choice("aąbcćdeęfghijklłmnńoóprsśtuwyzźż .,!?\n")
            for _ in range(rng.randrange(0, 600))
        )
    else:
        t = (
            rng.choice(T)[: rng.randrange(0, 1500)].upper()
            if rng.random() < 0.5
            else rng.choice(T)[::-1]
        )
    for nm, cs in (("13", cards13), ("8", c8)):
        try:
            r = analyze(t, cs, SHIPPED_NORM, SHIPPED_NULL)
        except Exception as e:  # noqa: BLE001
            crash.append((i, nm, type(e).__name__, str(e)[:80], t[:60]))
            continue
        allspans = list(r.highlights) + [s for it in r.items for s in it.spans]
        for s in allspans:
            if s.start >= s.end:
                empty.append((i, s))
            if not (0 <= s.start and s.end <= len(t)):
                oor.append((i, s))
        for spans in (r.highlights, allspans):
            if "".join(x for x, _ in render_segments(t, spans)) != t:
                reas.append((i, nm))
print("crashes:", len(crash), crash[:5])
print("empty spans:", len(empty), empty[:3])
print("out of range:", len(oor), oor[:3])
print("render mismatches:", len(reas), reas[:3])

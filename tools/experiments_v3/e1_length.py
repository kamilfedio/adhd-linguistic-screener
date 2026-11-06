# ruff: noqa: E501, T201
"""E1 length robustness. Fit on half, test on the other half (seed 0), lengths by concatenation + cut."""

import json
import random
import statistics

from v2common import *

from adhd_screener.norm import REPEAT_MIN, deviates, make_tail, observed
from adhd_screener.tokens import tokenize, tokenize_offsets

T = load_polemo()
fit_i, test_i = split(len(T), 0)
fit, test = [T[i] for i in fit_i], [T[i] for i in test_i]
norm, null = refit(fit)
LENS = [30, 60, 100, 300, 600, 1500]
N = 500
CNT = ["l1_sga", "repetitions_per100", "disfluencies_per100"]
CONT = ["mattr50", "lsc_sga", "cohesion_per100", "ald"]


def sample(pool, L, rng):
    parts, n = [], 0
    while n < L:
        t = rng.choice(pool)
        parts.append(t)
        n += len(tokenize(t))
    s = " ".join(parts)
    toks = tokenize_offsets(s)
    return s[: toks[L - 1].end]


def vals(s):
    cv = compute_all(s)
    return {k: observed(k, s, v) if v is not None else None for k, v in cv.items()}


def gen(pool, L, n, seed):
    rng = random.Random(seed * 1000 + L)
    return [vals(sample(pool, L, rng)) for _ in range(n)]


test_sets = {L: gen(test, L, N, 1) for L in LENS}
res = {}
print(
    "== E1a deviation rates by length (norm refit on fit half; directions as ALL8: l1/rep/disf more, mattr/lsc/cohesion less, ALD less(ctx))"
)
dirs = {
    "l1_sga": "more",
    "repetitions_per100": "more",
    "disfluencies_per100": "more",
    "mattr50": "less",
    "lsc_sga": "less",
    "cohesion_per100": "less",
    "ald": "less",
}
other = {"mattr50": "more", "lsc_sga": "more", "cohesion_per100": "more", "ald": "more"}
hdr = [
    "L",
    "l1>=2",
    "rep>=2",
    "dis>=2",
    "repetition(any)",
    "mattr low",
    "lsc low",
    "cohes low",
    "ALD low(ctx)",
    "cohes HIGH",
    "lsc HIGH",
    "mattr HIGH",
    "any counted",
]
print(" | ".join(hdr))
for L in LENS:
    rows = test_sets[L]

    def rate(pred):
        k = sum(bool(pred(r)) for r in rows)
        return fmt(k, len(rows))

    dv = lambda r, key, d: r[key] is not None and deviates(norm.tails[key], r[key], d)
    rep_any = lambda r: any(dv(r, k, "more") for k in CNT)
    counted = lambda r: (
        rep_any(r)
        or dv(r, "mattr50", "less")
        or dv(r, "lsc_sga", "less")
        or dv(r, "cohesion_per100", "less")
    )
    out = [
        L,
        rate(lambda r: dv(r, "l1_sga", "more")),
        rate(lambda r: dv(r, "repetitions_per100", "more")),
        rate(lambda r: dv(r, "disfluencies_per100", "more")),
        rate(rep_any),
        rate(lambda r: dv(r, "mattr50", "less")),
        rate(lambda r: dv(r, "lsc_sga", "less")),
        rate(lambda r: dv(r, "cohesion_per100", "less")),
        rate(lambda r: dv(r, "ald", "less")),
        rate(lambda r: dv(r, "cohesion_per100", "more")),
        rate(lambda r: dv(r, "lsc_sga", "more")),
        rate(lambda r: dv(r, "mattr50", "more")),
        rate(counted),
    ]
    print(" | ".join(map(str, out)))
    res[L] = out

# cross-check with analyze() on 100 samples at each length
rng = random.Random(5)
cs = all8_cards()
print("== cross-check analyze() vs direct (n_deviating, ALL8) at L=1500, 100 samples")
mism = 0
for L in (60, 1500):
    for _ in range(100):
        s = sample(test, L, rng)
        v = vals(s)
        r = analyze(s, cs, norm, null)
        direct = len(
            {
                METRICS[k].phenomenon
                for k in ("l1_sga", "repetitions_per100", "disfluencies_per100")
                if v[k] is not None and deviates(norm.tails[k], v[k], "more")
            }
        ) + sum(
            1
            for k in ("mattr50", "lsc_sga", "cohesion_per100")
            if v[k] is not None and deviates(norm.tails[k], v[k], "less") and True
        )
        # cohesion is the only counted function_words measure (ALD ctx)
        mism += r.n_deviating != direct
print("mismatches:", mism)

# word-level mean per length for the count measures
print("== mean counts by length (events per text)")
for L in LENS:
    print(
        L,
        {
            k: round(statistics.mean(r[k] for r in test_sets[L] if r[k] is not None), 3)
            for k in CNT
        },
    )

# candidate rules, fitted on fit half by simulation
print("== E1b candidate rules for the repetition phenomenon (any of 3 count measures)")
fit_sets = {L: gen(fit, L, 2000, 2) for L in LENS}
tables = {
    L: {k: make_tail([r[k] for r in fit_sets[L]], 0.025, "count") for k in CNT}
    for L in LENS
}
print(
    "length-binned cutoffs `count > high` (simulated on fit half):",
    {L: {k[:4]: tables[L][k].high for k in CNT} for L in LENS},
)


# global rate rule: rate per 100 words from fit half texts at the real ref distribution (60-300)
def rate_of(k, s_vals, L):
    return 100 * s_vals[k] / L


ref_rates = {
    k: sorted(100 * observed(k, t, compute_all(t)[k]) / len(tokenize(t)) for t in fit)
    for k in CNT
}
rate_cut = {}
for k in CNT:
    a = ref_rates[k]
    m = int(0.025 * len(a))
    rate_cut[k] = a[len(a) - 1 - m]
print(
    "rate/100w cutoffs (deviate if rate > cut):",
    {k[:4]: round(v, 3) for k, v in rate_cut.items()},
)


def bin_for(n):
    cands = [L for L in LENS if L <= n]
    return cands[-1] if cands else None


rules = {
    "R1 count>=2 (shipped)": lambda r, n: any(r[k] >= REPEAT_MIN for k in CNT),
    "R2 rate/100w > fit cut": lambda r, n: any(
        100 * r[k] / n > rate_cut[k] for k in CNT
    ),
    "R2b R2 only if n>=60": lambda r, n: (
        n >= 60 and any(100 * r[k] / n > rate_cut[k] for k in CNT)
    ),
    "R3 length-binned count cutoff": lambda r, n: any(
        r[k] > tables[bin_for(max(n, 60))][k].high for k in CNT
    ),
    "R4 count >= 2 + n//300": lambda r, n: any(
        r[k] >= REPEAT_MIN + n // 300 for k in CNT
    ),
    "R5 count >= ceil(2*n/180)": lambda r, n: any(
        r[k] >= max(2, -(-2 * n // 180)) for k in CNT
    ),
}
# fresh independent test samples for the rules (different seed) incl. exact lengths
tests2 = {L: gen(test, L, 1500, 7) for L in LENS}
print("rule | " + " | ".join(f"L={L}" for L in LENS))
e1b = {}
for name, f in rules.items():
    row = []
    for L in LENS:
        k = sum(bool(f(r, L)) for r in tests2[L])
        row.append(fmt(k, len(tests2[L])))
    print(name, "|", " | ".join(row))
    e1b[name] = row


# power: inject 2 and 3 repeats (immediate duplicate of a mid word) into sample texts for the rules
def inject(s, k, rng):
    toks = tokenize_offsets(s)
    pos = sorted(rng.sample(range(5, len(toks) - 5), k), reverse=True)
    for p in pos:
        t = toks[p]
        s = s[: t.end] + " " + s[t.start : t.end] + s[t.end :]
    return s


print(
    "== power of rules at L (k injected immediate repeats into a normal text; detection of repetition phenomenon)"
)
rng = random.Random(11)
pw = {}
for L in (60, 100, 300, 600, 1500):
    base = [sample(test, L, rng) for _ in range(300)]
    for k in (2, 3, 5):
        inj = [inject(s, k, rng) for s in base]
        vs = [(vals(s), len(tokenize(s))) for s in inj]
        row = {
            name: sum(bool(f(v, n)) for v, n in vs) / len(vs)
            for name, f in rules.items()
        }
        pw[(L, k)] = row
        print(L, k, {n[:2]: round(x, 2) for n, x in row.items()})
json.dump(
    {
        "e1a": {str(k): v for k, v in res.items()},
        "e1b": e1b,
        "cuts": {str(L): {k: tables[L][k].high for k in CNT} for L in LENS},
        "rate_cut": rate_cut,
        "power": {f"{L}_{k}": v for (L, k), v in pw.items()},
    },
    open(OUT / "e1.json", "w"),
    indent=1,
)

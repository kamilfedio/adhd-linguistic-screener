# ruff: noqa: E501, T201
"""E3 sensitivity curves. Injections into held-out PolEmo texts; norm refit on the fit half (seed 0). PARTLY CIRCULAR: the perturbations are built from the same lexicons the measures use."""

import json
import random

from v2common import *

from adhd_screener.metrics import COHESIVE, FUNCTION_WORDS, tokenize_offsets

T = load_polemo()
fit_i, test_i = split(len(T), 0)
fit, test = [T[i] for i in fit_i], [T[i] for i in test_i]
norm, null = refit(fit)
cs = all8_cards()
rng = random.Random(21)
base = [t for t in rng.sample(test, 400)]
PHEN = {
    "repetition": ("l1_sga", "repetitions_per100", "disfluencies_per100"),
    "function_words": ("cohesion_per100",),
    "mattr": ("mattr50",),
    "lsc": ("lsc_sga",),
}


def detect(s):
    r = analyze(s, cs, norm, null)
    ph = {METRICS[i.metric_key].phenomenon for i in r.items if i.status == "deviation"}
    return r.n_deviating >= 1, ph


def rep_inject(s, k, r, nwords=1):
    toks = tokenize_offsets(s)
    pos = sorted(r.sample(range(3, len(toks) - 3), k), reverse=True)
    for p in pos:
        a = toks[max(0, p - nwords + 1)]
        b = toks[p]
        seg = s[a.start : b.end]
        s = s[: b.end] + " " + seg + s[b.end :]
    return s


def repair_inject(s, k, r):
    toks = tokenize_offsets(s)
    pos = sorted(r.sample(range(3, len(toks) - 3), k), reverse=True)
    for p in pos:
        s = s[: toks[p].end] + ", znaczy" + s[toks[p].end :]
    return s


def delete_fw(s, frac, r):
    toks = tokenize_offsets(s)
    fw = [t for t in toks if t.text in FUNCTION_WORDS]
    kill = sorted(r.sample(fw, int(frac * len(fw))), key=lambda t: -t.start)
    for t in kill:
        s = s[: t.start] + s[t.end :]
    return s


def delete_cohesive(s, frac, r):
    toks = tokenize_offsets(s)
    fw = [t for t in toks if t.text in COHESIVE]
    kill = sorted(r.sample(fw, int(frac * len(fw))), key=lambda t: -t.start)
    for t in kill:
        s = s[: t.start] + s[t.end :]
    return s


def lexical_poverty(s, frac, r):
    toks = tokenize_offsets(s)
    from collections import Counter

    top = [w for w, _ in Counter(t.text for t in toks).most_common(8)]
    idx = sorted(r.sample(range(len(toks)), int(frac * len(toks))), key=lambda i: -i)
    for i in idx:
        t = toks[i]
        s = s[: t.start] + r.choice(top) + s[t.end :]
    return s


def splice(s, r):
    toks = tokenize_offsets(s)
    n = len(toks)
    a, b = toks[n // 3].start, toks[2 * n // 3].end
    other = r.choice(test)
    ot = tokenize_offsets(other)
    chunk = other[ot[0].start : ot[min(len(ot) - 1, n // 3)].end]
    return s[:a] + chunk + " " + s[b:]


def swap_order(
    s, r
):  # shuffle words: preserves all bag-of-words measures except LSC / immediate repeats
    toks = [t.text for t in tokenize_offsets(s)]
    r.shuffle(toks)
    return " ".join(toks)


PERT = {
    "k immediate repeats (1 word)": (
        range(1, 7),
        lambda s, k, r: rep_inject(s, k, r),
        "repetition",
    ),
    "k repeated 2-word strings": (
        range(1, 5),
        lambda s, k, r: rep_inject(s, k, r, 2),
        "repetition",
    ),
    "k repeated 3-word phrases (not covered by the code)": (
        range(1, 5),
        lambda s, k, r: rep_inject(s, k, r, 3),
        "repetition",
    ),
    "k repairs (', znaczy')": (
        range(1, 7),
        lambda s, k, r: repair_inject(s, k, r),
        "repetition",
    ),
    "delete x% function words": (
        [10, 20, 30, 40],
        lambda s, k, r: delete_fw(s, k / 100, r),
        "function_words",
    ),
    "delete x% cohesive words": (
        [10, 20, 30, 40],
        lambda s, k, r: delete_cohesive(s, k / 100, r),
        "function_words",
    ),
    "x% words replaced by 8 frequent words": (
        [10, 20, 30, 40],
        lambda s, k, r: lexical_poverty(s, k / 100, r),
        "mattr",
    ),
    "BLIND SPOT: middle third spliced from another review": (
        [1],
        lambda s, k, r: splice(s, r),
        "none",
    ),
    "BLIND SPOT: word order shuffled": ([1], lambda s, k, r: swap_order(s, r), "none"),
}
res = {}
b = [detect(s) for s in base]
print(
    "baseline FP any:",
    fmt(sum(x for x, _ in b), len(b)),
    "by phenomenon",
    {p: sum(p in ph for _, ph in b) for p in PHEN},
)
res["baseline"] = sum(x for x, _ in b) / len(b)
for name, (doses, fn, target) in PERT.items():
    print("==", name, "(target phenomenon:", target + ")")
    for k in doses:
        r = random.Random(1000 + k)
        out = [detect(fn(s, k, r)) for s in base]
        anyc = sum(x for x, _ in out)
        tgt = sum(target in ph for _, ph in out)
        basetgt = sum(target in ph for _, ph in b)
        print(
            f"  dose {k}: any deviation {fmt(anyc, len(out))} | target {fmt(tgt, len(out))} (baseline target {basetgt}/{len(b)}) | phenomena seen {dict(sorted({p: sum(p in ph for _, ph in out) for p in PHEN}.items()))}"
        )
        res[f"{name}|{k}"] = [anyc, tgt, len(out)]
json.dump(res, open(OUT / "e3.json", "w"), indent=1)

# ruff: noqa: E501, T201
"""A1 held-out false alarms, A2 base-rate calibration. Public analyze() only."""

import json
import statistics

from v2common import *

T = load_polemo()
sets = {"ALL8": all8_cards(), "REAL13": real_cards()}
res = {}


def stats(reports):
    n = len(reports)
    d = [r.n_deviating for r in reports]
    return {
        "n": n,
        "p1": sum(x >= 1 for x in d),
        "p2": sum(x >= 2 for x in d),
        "mean": sum(d) / n,
    }


# in-sample (shipped files)
ins = {}
for name, cs in sets.items():
    reps = [analyze(t, cs, SHIPPED_NORM, SHIPPED_NULL) for t in T]
    ins[name] = stats(reps)
# ALD counted variant: ALL8 where ALD counted -> emulate by using a card set + patch METRICS? use replace on context_only (script-local only)
import dataclasses

from adhd_screener import metrics as M

orig = M.METRICS["ald"]


def with_ald_counted(fn):
    M.METRICS["ald"] = dataclasses.replace(orig, context_only=False)
    try:
        return fn()
    finally:
        M.METRICS["ald"] = orig


ins["ALL8+ALDcounted"] = with_ald_counted(
    lambda: stats([analyze(t, sets["ALL8"], SHIPPED_NORM, SHIPPED_NULL) for t in T])
)

held = {k: [] for k in ["ALL8", "REAL13", "ALL8+ALDcounted"]}
calib = []  # (base_rate_claim, n_deviating) per held-out text for ALL8
for seed in range(20):
    fit, test = split(len(T), seed)
    norm, null = refit([T[i] for i in fit])
    tt = [T[i] for i in test]
    for name in ("ALL8", "REAL13"):
        reps = [analyze(t, sets[name], norm, null) for t in tt]
        held[name].append(stats(reps))
        if name == "ALL8":
            calib += [(r.base_rate, r.n_deviating) for r in reps]
    held["ALL8+ALDcounted"].append(
        with_ald_counted(
            lambda: stats([analyze(t, sets["ALL8"], norm, null) for t in tt])
        )
    )

out = {"insample": ins, "heldout": {}}
print("== A1")
for k, v in ins.items():
    print(
        "in-sample",
        k,
        fmt(v["p1"], v["n"]),
        "P>=2",
        fmt(v["p2"], v["n"]),
        "mean",
        round(v["mean"], 3),
    )
for k, runs in held.items():
    p1 = [r["p1"] / r["n"] for r in runs]
    p2 = [r["p2"] / r["n"] for r in runs]
    mn = [r["mean"] for r in runs]
    K1 = sum(r["p1"] for r in runs)
    K2 = sum(r["p2"] for r in runs)
    N = sum(r["n"] for r in runs)
    print(
        "held-out",
        k,
        "P>=1 mean %.1f%% (min %.1f max %.1f) pooled %s | P>=2 %s | mean dev %.3f"
        % (
            100 * statistics.mean(p1),
            100 * min(p1),
            100 * max(p1),
            fmt(K1, N),
            fmt(K2, N),
            statistics.mean(mn),
        ),
    )
    out["heldout"][k] = {
        "p1_mean": statistics.mean(p1),
        "p1_min": min(p1),
        "p1_max": max(p1),
        "p2_mean": statistics.mean(p2),
        "mean_dev": statistics.mean(mn),
        "pooled_p1": [K1, N],
        "pooled_p2": [K2, N],
    }
# A2: calibration. For held-out texts the claim is base_rate = share of ref texts with >= max(dev,1) deviating.
# Check: among held-out texts with report base_rate <= x, share that actually have the claimed property == base_rate?
# Simple check by deciles of claimed base rate
print("== A2 calibration (ALL8, held-out pooled over 20 splits)")

rows = [(b, d) for b, d in calib if b is not None]
# texts with dev>=1: claim = P(>=dev). texts with dev==0: claim P(>=1).
dev0 = [b for b, d in rows if d == 0]
dev1 = [(b, d) for b, d in rows if d >= 1]
print("dev==0 texts:", len(dev0), "claimed P(>=1) mean %.3f" % statistics.mean(dev0))
print("dev>=1 texts:", len(dev1), "frac of held-out", len(dev1) / len(rows))
# realized: among all held-out texts, fraction with dev >= k vs claimed value for k
for k in (1, 2, 3):
    ks = [b for b, d in rows if d == k]
    real = sum(d >= k for _, d in rows) / len(rows)
    print(
        f"k={k}: texts with dev=={k}: {len(ks)}; claimed mean {statistics.mean(ks) if ks else float('nan'):.4f}; realized held-out P(dev>={k}) {real:.4f}"
    )
# decile table: sort the dev>=1 texts by claim; compare claim with realized rate of 'texts alerting at that severity' -- the proper test is P(dev>=k) on held-out.
# 'Texts the report flags with base rate <= 10%': what share of ALL held-out texts is that?
for thr in (0.01, 0.025, 0.05, 0.10, 0.20):
    flagged = sum(1 for b, d in rows if d >= 1 and b <= thr)
    print(
        f"share of held-out texts with a deviation AND base_rate<={thr}: {100 * flagged / len(rows):.2f}%"
    )
out["calib"] = {"rows": len(rows)}
# decile table of the claim for dev>=1 texts: realized = mean of 1[ d' >= k ] needs k; report for dev>=1 texts by k.
tab = []
for k in (1, 2, 3):
    ks = [b for b, d in rows if d == k]
    if ks:
        tab.append(
            (k, len(ks), statistics.mean(ks), sum(d >= k for _, d in rows) / len(rows))
        )
out["calib"]["by_k"] = tab
json.dump(out, open(OUT / "a12.json", "w"), indent=1)

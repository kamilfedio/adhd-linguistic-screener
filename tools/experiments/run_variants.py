# ruff: noqa: E501, S311, T201
"""Step 2: compare the analyze() variants with split-half validation.

    uv run python tools/experiments/run_variants.py

Reads out/cache.json (prep.py). Writes out/results.json and out/tables.md.
Cutoffs, length bins, alpha and k are fitted on a random half of PolEmo and every
number below is measured on the other half (20 random splits, seeds 1000..1019;
split 0 is the one used for confidence intervals).
"""

import json
from collections import defaultdict

from common import (
    OUT,
    PHENOMENA,
    VARIANTS,
    Norm,
    alert,
    evaluate,
    mean_ci,
    resolve,
    scenario,
    sign_test_p,
    split,
    wilson,
)

from adhd_screener.analysis import match_metric

N_SPLITS = 20


def null_stats(var, norm, recs, sc):
    evs = [evaluate(var, norm, r, sc) for r in recs]
    nc = [len(e["counted"]) for e in evs]
    n = len(recs)
    return {
        "n": n,
        "p1": sum(c >= 1 for c in nc) / n,
        "p2": sum(c >= 2 for c in nc) / n,
        "p3": sum(c >= 3 for c in nc) / n,
        "p4": sum(c >= 4 for c in nc) / n,
        "mean_flags": sum(nc) / n,
        "alert": sum(alert(var, e) for e in evs) / n,
        "items": sum(len(e["shown"]) for e in evs) / n,
        "alert_k": sum(alert(var, e) for e in evs),
    }


def target_key(measure: str):
    m = match_metric(measure, [])
    return m[0] if m else None


def main() -> None:
    cache = json.loads((OUT / "cache.json").read_text())
    polemo, perturbed = cache["polemo"], cache["perturbed"]
    synth, examples = cache["synth"], cache["examples"]
    sc = scenario()
    scen = {"ALL8": sc, "ADULT": scenario("adult"), "KIDS": scenario("kids")}
    typical = [s for s in synth if s["variant"] == "typical"]
    pairs = {}
    for s in synth:
        if s["pair_id"]:
            pairs.setdefault(s["pair_id"], {})[s["variant"]] = s["rec"]
    res = defaultdict(lambda: defaultdict(list))  # variant -> metric -> per-split list
    percard = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # var->card->[pres,abs]
    detail0 = {}

    for s in range(N_SPLITS):
        fit_i, test_i = split(len(polemo), 1000 + s)
        fit = [polemo[i] for i in fit_i]
        test = [polemo[i] for i in test_i]
        norm = Norm(fit)
        test_set = set(test_i)
        for v0 in VARIANTS:
            v = resolve(v0, norm, fit, sc)
            out = res[v0.name]
            out["alpha"].append(v.alpha if isinstance(v.alpha, float) else 0)
            out["k"].append(int(v.k))
            out["strict"].append(v.strict if isinstance(v.strict, float) else 0)
            for name, scn in scen.items():
                vs = resolve(v0, norm, fit, scn) if name != "ALL8" else v
                st = null_stats(vs, norm, test, scn)
                for key, val in st.items():
                    out[f"{name}.{key}"].append(val)
            ts = null_stats(v, norm, [t["rec"] for t in typical], sc)
            sc_recs = [p["scattered"] for p in pairs.values()]
            ss = null_stats(v, norm, sc_recs, sc)
            for key in ("p1", "p2", "p3"):
                out[f"scattered.{key}"].append(ss[key])
            for key in ("p1", "p2", "p3", "mean_flags", "alert", "alert_k"):
                out[f"typical.{key}"].append(ts[key])
            # examples: target card hit in its direction, present vs absent
            hits = {"present": 0, "absent": 0}
            alerts = {"present": 0, "absent": 0}
            attr = {
                "present": 0,
                "absent": 0,
            }  # alert AND the target is among the reasons
            nowc = {
                "present": 0,
                "absent": 0,
            }  # flag-level hits without word-count cards
            for e in examples:
                key = target_key(e["measure"])
                ev = evaluate(v, norm, e["rec"], sc)
                alerts[e["label"]] += alert(v, ev)
                if key is None:
                    continue
                from common import fired

                a = v.alpha if isinstance(v.alpha, float) else 0.0
                on = fired(v, norm, key, e["rec"], e["direction"], a)[0]
                hits[e["label"]] += on
                if key != "word_count":
                    nowc[e["label"]] += on
                unit = PHENOMENA[key] if v.phenomena else key
                strict_on = v.strict > 0 and (
                    norm.tail(
                        key, e["rec"]["x"][key], e["direction"], e["rec"]["n"], v.bins
                    )
                    <= v.strict
                    if isinstance(v.strict, float)
                    else False
                )
                if alert(v, ev) and on and (unit in ev["counted"] or strict_on):
                    attr[e["label"]] += 1
                percard[v0.name][e["measure"]][0 if e["label"] == "present" else 1] += (
                    on
                )
            out["hits_present"].append(hits["present"])
            out["hits_absent"].append(hits["absent"])
            out["attr_present"].append(attr["present"])
            out["attr_absent"].append(attr["absent"])
            out["nowc_present"].append(nowc["present"])
            out["nowc_absent"].append(nowc["absent"])
            out["alert_present"].append(alerts["present"])
            out["alert_absent"].append(alerts["absent"])
            # synthetic pairs: scattered vs typical
            w = lo = t = b = c = 0
            for p in pairs.values():
                ev_t = evaluate(v, norm, p["typical"], sc)
                ev_s = evaluate(v, norm, p["scattered"], sc)
                d = len(ev_s["counted"]) - len(ev_t["counted"])
                w, lo, t = w + (d > 0), lo + (d < 0), t + (d == 0)
                b += alert(v, ev_s) and not alert(v, ev_t)
                c += alert(v, ev_t) and not alert(v, ev_s)
            out["pair_wins"].append(w)
            out["pair_losses"].append(lo)
            out["pair_ties"].append(t)
            out["pair_b"].append(b)
            out["pair_c"].append(c)
            out["pair_p_count"].append(sign_test_p(w, lo))
            out["pair_p_alert"].append(sign_test_p(b, c))
            out["scattered_alert"].append(
                sum(
                    alert(v, evaluate(v, norm, p["scattered"], sc))
                    for p in pairs.values()
                )
            )
            # perturbation dose-response on held-out perturbed texts
            ids = [i for i in perturbed if int(i) in test_set]
            conds = list(next(iter(perturbed.values())))
            for cnd in conds:
                recs = [perturbed[i][cnd] for i in ids]
                out[f"pert.{cnd}"].append(
                    sum(alert(v, evaluate(v, norm, r, sc)) for r in recs) / len(recs)
                )
            if s == 0:
                detail0[v0.name] = {"alpha": out["alpha"][0], "k": out["k"][0]}

    # ---- aggregate
    agg = {}
    for name, m in res.items():
        agg[name] = {}
        for key, vals in m.items():
            mean, lo, hi = mean_ci(vals) if len(vals) > 1 else (vals[0],) * 3
            agg[name][key] = {
                "mean": mean,
                "min": min(vals),
                "max": max(vals),
                "split0": vals[0],
            }
    (OUT / "results.json").write_text(
        json.dumps(
            {
                "agg": agg,
                "detail0": detail0,
                "percard": {v: dict(c) for v, c in percard.items()},
                "n_splits": N_SPLITS,
            },
            indent=1,
        )
    )
    write_tables(agg, percard, len(examples), len(typical), len(pairs))


def pct(x):
    return f"{100 * x:.1f}%"


def write_tables(agg, percard, n_ex, n_typ, n_pairs):
    lines = []
    a = lambda v, k: agg[v][k]  # noqa: E731
    n_test = 5868 - 5868 // 2
    lines.append("### T1 held-out PolEmo false alarms (ALL8 card set)\n")
    lines.append(
        "| variant | alert rule | P(alert) mean [min-max] | split0 Wilson 95% | P(>=1 flag) | P(>=2) | mean flags | items shown |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for v in agg:
        k = a(v, "k")["mean"]
        al = a(v, "alpha")["mean"]
        rule = f"k>={k:.1f}, alpha={al:.3f}" if al else f"k>={k:.1f}"
        if a(v, "strict")["mean"]:
            rule += f" or one p<={a(v, 'strict')['mean']:.4f}"
        x = a(v, "ALL8.alert")
        c = round(a(v, "ALL8.alert_k")["split0"])
        lo, hi = wilson(c, n_test)
        lines.append(
            f"| {v} | {rule} | {pct(x['mean'])} [{pct(x['min'])}-{pct(x['max'])}] | {pct(x['split0'])} ({pct(lo)}-{pct(hi)}) | {pct(a(v, 'ALL8.p1')['mean'])} | {pct(a(v, 'ALL8.p2')['mean'])} | {a(v, 'ALL8.mean_flags')['mean']:.2f} | {a(v, 'ALL8.items')['mean']:.2f} |"
        )
    lines.append(
        "\n### T1b P(alert) per card population (alpha/k re-fitted for each card set)\n"
    )
    lines.append("| variant | ALL8 | ADULT cards | KIDS cards |")
    lines.append("|---|---|---|---|")
    for v in agg:
        lines.append(
            f"| {v} | "
            + " | ".join(
                f"{pct(a(v, s + '.alert')['mean'])} [{pct(a(v, s + '.alert')['min'])}-{pct(a(v, s + '.alert')['max'])}]"
                for s in ("ALL8", "ADULT", "KIDS")
            )
            + " |"
        )
    lines.append(
        f"\n### T2 synthetic typical texts (n={n_typ}) vs PolEmo (rules fitted on PolEmo)\n"
    )
    lines.append(
        "| variant | P(alert) typical (Wilson, split mean) | P(alert) PolEmo | P(>=1 flag) typical | PolEmo | mean flags typical | PolEmo |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for v in agg:
        t = a(v, "typical.alert")["mean"]
        lo, hi = wilson(round(t * n_typ), n_typ)
        lines.append(
            f"| {v} | {pct(t)} ({pct(lo)}-{pct(hi)}) | {pct(a(v, 'ALL8.alert')['mean'])} | {pct(a(v, 'typical.p1')['mean'])} | {pct(a(v, 'ALL8.p1')['mean'])} | {a(v, 'typical.mean_flags')['mean']:.2f} | {a(v, 'ALL8.mean_flags')['mean']:.2f} |"
        )
    lines.append(
        "\n### T3 examples.jsonl: target card flagged in its direction (n=25 present, 25 absent; flag level)\n"
    )
    lines.append(
        "| variant | flag-level hits present [min-max] | absent | same, without the 4 word-count pairs (present/absent) | alert on present / absent (any reason) | TARGET-ATTRIBUTED alert present / absent |"
    )
    lines.append("|---|---|---|---|---|---|")
    for v in agg:
        p, q = a(v, "hits_present"), a(v, "hits_absent")
        lines.append(
            f"| {v} | {p['mean']:.1f} [{p['min']:.0f}-{p['max']:.0f}] | {q['mean']:.1f} [{q['min']:.0f}-{q['max']:.0f}] | {a(v, 'nowc_present')['mean']:.1f} / {a(v, 'nowc_absent')['mean']:.1f} | {a(v, 'alert_present')['mean']:.1f} / {a(v, 'alert_absent')['mean']:.1f} | {a(v, 'attr_present')['mean']:.1f} / {a(v, 'attr_absent')['mean']:.1f} |"
        )
    cards_ = sorted({c for v in percard.values() for c in v})
    lines.append(
        "\n### T3b per card, present/absent hits (mean over splits, 2-3 pairs per card)\n"
    )
    lines.append("| variant | " + " | ".join(cards_) + " |")
    lines.append("|---|" + "---|" * len(cards_))
    for v in agg:
        lines.append(
            f"| {v} | "
            + " | ".join(
                f"{percard[v][c][0] / N_SPLITS:.1f}/{percard[v][c][1] / N_SPLITS:.1f}"
                for c in cards_
            )
            + " |"
        )
    lines.append(
        f"\n### T4 synthetic pairs ({n_pairs}): scattered vs typical (split mean)\n"
    )
    lines.append(
        "| variant | flag count: scattered > / = / < typical | sign-test p on flag counts (mean of 20 per-split p) | alert scattered | alert only on scattered / only on typical (mean p of the discordant sign test) |"
    )
    lines.append("|---|---|---|---|---|")
    for v in agg:
        w, t, lo = (
            a(v, "pair_wins")["mean"],
            a(v, "pair_ties")["mean"],
            a(v, "pair_losses")["mean"],
        )
        lines.append(
            f"| {v} | {w:.1f} / {t:.1f} / {lo:.1f} | {a(v, 'pair_p_count')['mean']:.4f} | {a(v, 'scattered_alert')['mean']:.1f}/{n_pairs} | {a(v, 'pair_b')['mean']:.1f} / {a(v, 'pair_c')['mean']:.1f} (p {a(v, 'pair_p_alert')['mean']:.4f}) |"
        )
    lines.append(
        "\n### T6 flag-count distribution P(count >= j): held-out PolEmo vs synthetic typical vs scattered\n"
    )
    lines.append(
        "| variant | PolEmo j=1 / 2 / 3 / 4 | typical j=1 / 2 / 3 | scattered j=1 / 2 / 3 |"
    )
    lines.append("|---|---|---|---|")
    for v in agg:
        lines.append(
            f"| {v} | "
            + " / ".join(
                pct(a(v, "ALL8." + k)["mean"]) for k in ("p1", "p2", "p3", "p4")
            )
            + " | "
            + " / ".join(pct(a(v, "typical." + k)["mean"]) for k in ("p1", "p2", "p3"))
            + " | "
            + " / ".join(
                pct(a(v, "scattered." + k)["mean"]) for k in ("p1", "p2", "p3")
            )
            + " |"
        )
    conds = [k[5:] for k in agg["A"] if k.startswith("pert.")]
    lines.append(
        "\n### T5 perturbation dose-response: alert rate on held-out perturbed PolEmo\n"
    )
    lines.append("| variant | " + " | ".join(conds) + " |")
    lines.append("|---|" + "---|" * len(conds))
    for v in agg:
        lines.append(
            f"| {v} | "
            + " | ".join(pct(a(v, "pert." + c)["mean"]) for c in conds)
            + " |"
        )
    (OUT / "tables.md").write_text("\n".join(lines) + "\n")


N_SPLITS_REF = N_SPLITS

if __name__ == "__main__":
    main()

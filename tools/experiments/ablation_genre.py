# ruff: noqa: E501, S311, T201
"""Step 5: leave-one-phenomenon-out for C01 and C-cal. Which phenomenon drives the
false alarms on typical synthetic chat, and what does dropping it cost? Same 20
split-half norms as run_variants.py (fit on one half, PolEmo evaluation on the other).

    uv run python tools/experiments/ablation_genre.py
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
    resolve,
    scenario,
    split,
)

DROP = {
    "none": [],
    "function_words (ALD+cohesion)": ["ald", "cohesion_per100"],
    "ALD only": ["ald"],
    "mattr": ["mattr50"],
    "lsc": ["lsc_sga"],
    "repetition (L1+rep+disf)": ["l1_sga", "repetitions_per100", "disfluencies_per100"],
}


def main() -> None:
    cache = json.loads((OUT / "cache.json").read_text())
    polemo = cache["polemo"]
    typ = [s["rec"] for s in cache["synth"] if s["variant"] == "typical"]
    sca = [s["rec"] for s in cache["synth"] if s["variant"] == "scattered"]
    full = scenario()
    acc = defaultdict(lambda: defaultdict(list))
    for s in range(20):
        fit_i, test_i = split(len(polemo), 1000 + s)
        fit, test = [polemo[i] for i in fit_i], [polemo[i] for i in test_i]
        norm = Norm(fit)
        for vname in ("C01", "C-cal"):
            v0 = next(v for v in VARIANTS if v.name == vname)
            for label, drop in DROP.items():
                sc = {k: d for k, d in full.items() if k not in drop}
                v = resolve(v0, norm, fit, sc)
                for tag, recs in (
                    ("polemo", test),
                    ("typical", typ),
                    ("scattered", sca),
                ):
                    rate = sum(alert(v, evaluate(v, norm, r, sc)) for r in recs) / len(
                        recs
                    )
                    acc[(vname, label)][tag].append(rate)
    rows = []
    print(
        "| variant | dropped | PolEmo alert | typical chat alert | scattered chat alert |"
    )
    print("|---|---|---|---|---|")
    for (vname, label), d in acc.items():
        m = {k: sum(v) / len(v) for k, v in d.items()}
        rows.append({"variant": vname, "dropped": label, **m})
        print(
            f"| {vname} | {label} | {100 * m['polemo']:.1f}% | {100 * m['typical']:.1f}% | {100 * m['scattered']:.1f}% |"
        )
    (OUT / "ablation_genre.json").write_text(json.dumps(rows, indent=1))
    _ = PHENOMENA


if __name__ == "__main__":
    main()

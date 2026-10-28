# ruff: noqa: E501, S311, T201
"""Step 3: genre-shift probe. Where do the 36 typical synthetic chat texts sit in the
PolEmo distribution, measure by measure? Descriptive only (full PolEmo as reference;
the synthetic texts are LLM-written and smoother than human text).

    uv run python tools/experiments/genre_probe.py
"""

import json
from bisect import bisect_left, bisect_right
from statistics import median

from common import KEYS, METRICS_COUNT, OUT, scenario, wilson


def ecdf_pct(arr, x):
    return 100 * (bisect_left(arr, x) + bisect_right(arr, x)) / (2 * len(arr))


def main() -> None:
    cache = json.loads((OUT / "cache.json").read_text())
    sc = scenario()
    ref = {k: sorted(r["x"][k] for r in cache["polemo"]) for k in KEYS}
    typ = [s["rec"] for s in cache["synth"] if s["variant"] == "typical"]
    sca = [s["rec"] for s in cache["synth"] if s["variant"] == "scattered"]
    rows = []
    for k in KEYS:
        d = sc[k]
        arr = ref[k]

        def in_tail(x, d=d, arr=arr, k=k):
            if k in METRICS_COUNT:
                return x >= 1
            if d == "more":
                return (len(arr) - bisect_left(arr, x)) / len(arr) <= 0.2
            return bisect_right(arr, x) / len(arr) <= 0.2

        pol = sum(in_tail(r["x"][k]) for r in cache["polemo"]) / len(cache["polemo"])
        t = sum(in_tail(r["x"][k]) for r in typ)
        s = sum(in_tail(r["x"][k]) for r in sca)
        lo, hi = wilson(t, len(typ))
        med = median(ecdf_pct(arr, r["x"][k]) for r in typ)
        sens = not (lo <= pol <= hi) or not (35 <= med <= 65)
        rows.append(
            {
                "measure": k,
                "direction": d,
                "typical_median_pct": round(med, 1),
                "polemo_tail_rate": round(pol, 3),
                "typical_tail_rate": round(t / len(typ), 3),
                "typical_tail_ci": [round(lo, 3), round(hi, 3)],
                "scattered_tail_rate": round(s / len(sca), 3),
                "genre_sensitive": sens,
            }
        )
    (OUT / "genre_probe.json").write_text(json.dumps(rows, indent=1))
    print(
        "| measure | card dir | typical median percentile in PolEmo | tail rate PolEmo | tail rate typical (Wilson) | tail rate scattered | genre-sensitive |"
    )  # noqa: T201,E501
    print("|---|---|---|---|---|---|---|")  # noqa: T201
    for r in rows:
        print(
            f"| {r['measure']} | {r['direction']} | {r['typical_median_pct']} | {100 * r['polemo_tail_rate']:.0f}% | {100 * r['typical_tail_rate']:.0f}% ({100 * r['typical_tail_ci'][0]:.0f}-{100 * r['typical_tail_ci'][1]:.0f}) | {100 * r['scattered_tail_rate']:.0f}% | {'YES' if r['genre_sensitive'] else 'no'} |"
        )  # noqa: T201,E501


if __name__ == "__main__":
    main()

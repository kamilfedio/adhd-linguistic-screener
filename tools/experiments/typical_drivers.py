# ruff: noqa: E501, S311, T201
"""Step 4: which measures raise flags on typical synthetic chat texts (split 0 norm)
and on held-out PolEmo, for the C-cal and D10 rules. Diagnostic for the genre probe.

    uv run python tools/experiments/typical_drivers.py
"""

import json
from collections import Counter

from common import OUT, VARIANTS, Norm, evaluate, resolve, scenario, split


def main() -> None:
    cache = json.loads((OUT / "cache.json").read_text())
    polemo = cache["polemo"]
    sc = scenario()
    fit_i, test_i = split(len(polemo), 1000)
    fit, test = [polemo[i] for i in fit_i], [polemo[i] for i in test_i]
    norm = Norm(fit)
    typ = [s["rec"] for s in cache["synth"] if s["variant"] == "typical"]
    rows = []
    for name in ("C-cal", "D10"):
        v = resolve(next(x for x in VARIANTS if x.name == name), norm, fit, sc)
        for label, recs in (("polemo_heldout", test), ("typical_chat", typ)):
            c = Counter()
            for r in recs:
                c.update(k for k, on in evaluate(v, norm, r, sc)["dir"].items() if on)
            rows.append(
                {
                    "variant": name,
                    "texts": label,
                    "n": len(recs),
                    "flag_rate_by_measure": {
                        k: round(n / len(recs), 3) for k, n in sorted(c.items())
                    },
                }
            )
    (OUT / "typical_drivers.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r["variant"], r["texts"], r["flag_rate_by_measure"])  # noqa: T201


if __name__ == "__main__":
    main()

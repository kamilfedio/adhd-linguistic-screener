# ruff: noqa: E501, T201
"""A3 per-pair decomposition (+ LSC on content words), A5 long text from PolEmo (statuses only), 0.0% base-rate check."""

import collections
import json
import random

from v2common import *

from adhd_screener.metrics import (
    FUNCTION_WORDS,
    largest_scc,
    sga_ranges,
    tokenize_offsets,
)
from adhd_screener.spans import render_segments

T = load_polemo()
ex = [
    json.loads(l)
    for l in (ROOT / "data/datasets/flashcard_examples/examples.jsonl")
    .read_text()
    .splitlines()
    if l
]
tails = SHIPPED_NORM.tails


def lsc_content(text):
    w = [x for x in tokenize(text) if x not in FUNCTION_WORDS]
    wins = [w[a:b] for a, b in sga_ranges(len(w))]
    return sum(largest_scc(x) for x in wins) / len(wins)


ref_lsc_c = sorted(lsc_content(t) for t in T)
lo_c = ref_lsc_c[int(0.025 * len(ref_lsc_c))]
print(
    "PolEmo content-word LSC: 2.5% low cutoff",
    lo_c,
    "median",
    ref_lsc_c[len(ref_lsc_c) // 2],
)
print(
    "== A3 per pair: target, present vs absent percentile in the CARD direction (higher = more extreme), reason for miss"
)
TARGET = {
    "L1": "l1_sga",
    "TNW": "word_count",
    "LSC": "lsc_sga",
    "words_produced": "word_count",
    "repetitions": "repetitions_per100",
    "disfluencies": "disfluencies_per100",
    "wordcount": "word_count",
    "ALD": "ald",
    "MATTR": "mattr50",
    "textual_cohesion": "cohesion_per100",
}
by = collections.defaultdict(dict)
for e in ex:
    by[(e["measure"], e["pair"])][e["label"]] = e
n_pairs = 0
res = collections.Counter()
for (m, p), d in by.items():
    if m not in TARGET:
        print(f"{m}-{p}: not checkable (no function / speech / annotation)")
        continue
    key = TARGET[m]
    dirn = d["present"]["direction"]
    out = {}
    for lab in ("present", "absent"):
        t = d[lab]["text"]
        r = analyze(t, [card(m, dirn)], SHIPPED_NORM, SHIPPED_NULL)
        it = r.items[0]
        pc = it.percentile
        ext = pc if dirn == "more" else 100 - pc  # extremeness in the card direction
        out[lab] = (it.status, ext, it.value)
    sep = out["present"][1] > out["absent"][1]
    reason = ""
    if out["present"][0] == "context_only":
        reason = "context-only (never tested)"
    elif out["present"][0] == "deviation":
        reason = "hit"
    elif not sep:
        reason = "pair direction wrong (absent at least as extreme as present)"
    else:
        reason = f"right direction but present only at tail position {out['present'][1]:.1f} (needs >97.5)"
    extra = ""
    if key == "lsc_sga":
        pc_, ac_ = lsc_content(d["present"]["text"]), lsc_content(d["absent"]["text"])
        extra = f" | content-word LSC present={pc_:.2f} absent={ac_:.2f} (low cutoff {lo_c:.2f}) -> present deviates on content words: {pc_ < lo_c}"
    print(
        f"{m}-{p} [{dirn}]: present {out['present'][0]} ext={out['present'][1]:.1f} | absent {out['absent'][0]} ext={out['absent'][1]:.1f} | {reason}{extra}"
    )
    if out["present"][0] != "context_only":
        n_pairs += 1
        res["hit"] += out["present"][0] == "deviation"
        res["absent_dev"] += out["absent"][0] == "deviation"
        res["sep"] += sep
print("tested pairs (not context-only):", n_pairs, dict(res))

print("== A5 long text from PolEmo (statuses only; no text printed)")
rng = random.Random(8)


def sample(pool, L):
    parts, n = [], 0
    while n < L:
        t = rng.choice(pool)
        parts.append(t)
        n += len(tokenize(t))
    s = " ".join(parts)
    toks = tokenize_offsets(s)
    return s[: toks[L - 1].end]


for L in (1500, 3000):
    s = sample(T, L)
    for lab, cs in (("ALL8", all8_cards()), ("REAL13", real_cards())):
        r = analyze(s, cs, SHIPPED_NORM, SHIPPED_NULL)
        print(
            L,
            lab,
            "words",
            r.n_words,
            "dev",
            r.n_deviating,
            "/",
            r.n_active,
            collections.Counter(i.status for i in r.items),
            "ok-reassemble",
            "".join(x for x, _ in render_segments(s, r.highlights)) == s,
        )
# frequency of "deviation" on 1500-word texts: 87/500=17.4% (E1)

print("== base-rate 0.0% display with 3 deviations")
t = ("ja ja ja poszedłem do do sklepu i i kupiłem kupiłem chleb. " * 3) + " ".join(
    ["ale to jest ale to jest"] * 12
)
r = analyze(t, all8_cards(), SHIPPED_NORM, SHIPPED_NULL)
print(
    "n_dev", r.n_deviating, "/", r.n_active, "base", r.base_rate, "|", r.base_rate_note
)

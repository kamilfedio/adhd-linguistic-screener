# ruff: noqa: E501, T201
"""A3 example pairs, A4 synthetic chat, A5 statuses on hand-written texts."""

import collections
import json

from v2common import *

from adhd_screener.spans import render_segments

ex = [
    json.loads(l)
    for l in (ROOT / "data/datasets/flashcard_examples/examples.jsonl")
    .read_text()
    .splitlines()
    if l
]
print("== A3 examples")
rows = collections.defaultdict(dict)
for e in ex:
    c = card(e["measure"], e["direction"])
    rep = analyze(e["text"], [c], SHIPPED_NORM, SHIPPED_NULL)
    it = rep.items[0]
    rows[(e["measure"], e["pair"])][e["label"]] = (
        it.status,
        it.metric_key,
        it.value,
        it.percentile,
        rep.n_deviating,
        [u.metric_key + ":" + u.direction for u in rep.unmatched_deviations],
    )
pres = absn = 0
nt = 0
for (m, p), d in rows.items():
    ps, as_ = d["present"][0], d["absent"][0]
    testable = d["present"][1] is not None and ps in (
        "deviation",
        "in_range",
        "too_short",
        "context_only",
    )
    print(
        f"{m}-{p}: present={ps} v={d['present'][2]} pct={d['present'][3]} | absent={as_} v={d['absent'][2]} pct={d['absent'][3]} | unmatched(present)={d['present'][5]}"
    )
    if d["present"][1] and ps != "context_only":
        nt += 1
        pres += ps == "deviation"
        absn += as_ == "deviation"
print(
    f"testable pairs (matched, not context-only) = {nt}; present deviations={pres}; absent deviations={absn}"
)
# strict: count only cards where present is counted-> same as above. Also with ALD counted? skip.
ctx = [(m, p) for (m, p), d in rows.items() if d["present"][0] == "context_only"]
print("context-only pairs", ctx)
nm = [(m, p, d["present"][0]) for (m, p), d in rows.items() if d["present"][1] is None]
print("unmatched/no-function pairs", nm)

print("== A4 synthetic")
sy = [
    json.loads(l)
    for l in (ROOT / "data/datasets/synthetic_chat/texts.jsonl")
    .read_text()
    .splitlines()
    if l
]
cs = all8_cards()
dev_by = collections.defaultdict(list)
byid = {}
for s in sy:
    r = analyze(s["text"], cs, SHIPPED_NORM, SHIPPED_NULL)
    devs = sorted(i.metric_key for i in r.items if i.status == "deviation")
    byid[s["id"]] = (r.n_deviating, devs, r.base_rate)
    dev_by[s["variant"]].append(r.n_deviating)
for v, d in dev_by.items():
    print(
        v,
        "P>=1",
        fmt(sum(x >= 1 for x in d), len(d)),
        "P>=2",
        fmt(sum(x >= 2 for x in d), len(d)),
        "mean",
        sum(d) / len(d),
    )
print(
    "typical with deviation:",
    {k: v for k, v in byid.items() if k.endswith("_t") and v[0]},
)
for s in sy:
    if s["variant"] == "scattered":
        t = next(
            x for x in sy if x["pair_id"] == s["pair_id"] and x["variant"] == "typical"
        )
        print(s["pair_id"], "typ", byid[t["id"]][:2], "| scat", byid[s["id"]][:3])
json.dump({k: v for k, v in byid.items()}, open(OUT / "a4.json", "w"), indent=1)

print("== A5 hand-written")
normal = "Wczoraj po pracy poszedłem do sklepu, bo skończyło się mleko i chleb. W kolejce stała starsza pani, która opowiadała kasjerce o swoim wnuku, który wyjechał do Gdańska. Kupiłem jeszcze pomidory, ser i kawę, a potem wróciłem do domu piechotą, żeby trochę odetchnąć. Wieczorem ugotowałem zupę, obejrzałem odcinek serialu i położyłem się wcześnie spać, bo rano miałem ważne spotkanie z klientem."
rep = "Ja ja ja poszedłem do do sklepu, no no wiesz, w lewo, znaczy w prawo. Kupiłem kupiłem chleb, sorry, mleko mleko. Potem potem wróciłem, a nie, czekaj, najpierw poszedłem do do kolegi. Tfu, no no no."
short = "Cześć, jak się masz?"
long_ = " ".join(normal for _ in range(8))  # ~ 1500 words
caps = normal.upper()
junk = "Wow 😀😀 zobacz https://example.com/a?b=1 !!! 12345 678 90 :) :) co ty na to??? 100% pewne, nr 5 #hash @user"
texts = {
    "normal": normal,
    "repetitive": rep,
    "short": short,
    "long1500": long_,
    "caps": caps,
    "emoji_url_num": junk,
    "empty": "",
    "spaces": "   \n\t ",
    "only_digits": "123 456 789",
    "one_word": "tak",
    "english": "I went to the store yesterday and bought some milk and bread because we had run out of both.",
}
for name, t in texts.items():
    for label, cards_ in (("ALL8", cs), ("REAL13", real_cards())):
        try:
            r = analyze(t, cards_, SHIPPED_NORM, SHIPPED_NULL)
            st = collections.Counter(i.status for i in r.items)
            segs = render_segments(t, r.highlights)
            ok = "".join(s for s, _ in segs) == t
            bad = [h for h in r.highlights if not (0 <= h.start < h.end <= len(t))]
            print(
                f"{name:14s} {label:7s} words={r.n_words:5d} dev={r.n_deviating}/{r.n_active} base={r.base_rate} statuses={dict(st)} reassemble={ok} badspans={len(bad)}"
            )
            if label == "ALL8":
                print(
                    "      deviating:",
                    [
                        (i.metric_key, i.card.direction, i.value)
                        for i in r.items
                        if i.status == "deviation"
                    ],
                    "| unmatched:",
                    [(u.metric_key, u.direction) for u in r.unmatched_deviations],
                    "|",
                    r.base_rate_note,
                )
        except Exception as e:  # noqa: BLE001
            print(f"{name:14s} {label} CRASH {type(e).__name__}: {e}")

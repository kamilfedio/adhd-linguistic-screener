# ruff: noqa: E501, S311, T201
"""Step 1: compute and cache the per-text records (PolEmo, probes, perturbations).

uv run python tools/experiments/prep.py
"""

import json
import random
import re

from common import META, OUT, ROOT, load_texts, read_jsonl, record

from adhd_screener.metrics import FUNCTION_WORDS

N_PERTURB = 1000  # PolEmo texts perturbed; about half land in each held-out half
SENT_RE = re.compile(r"(?<=[.!?])\s+")


def inject(text: str, k: int, rng: random.Random, repair: bool) -> str:
    """Duplicate (or 'w, znaczy w') k random words."""
    toks = text.split()
    ok = [i for i, t in enumerate(toks) if len(t.strip(".,!?;:")) >= 2]
    for i in rng.sample(ok, k):
        w = toks[i].strip(".,!?;:")
        toks[i] = f"{toks[i]}, znaczy {w}" if repair else f"{toks[i]} {w}"
    return " ".join(toks)


def delete_function_words(text: str, p: float, rng: random.Random) -> str:
    keep = [
        t
        for t in text.split()
        if not (t.strip('.,!?;:"()').lower() in FUNCTION_WORDS and rng.random() < p)
    ]
    return " ".join(keep)


def splice(text: str, other: str, rng: random.Random) -> str:
    sents = SENT_RE.split(text)
    donor = [s for s in SENT_RE.split(other) if len(s.split()) >= 6]
    sents.insert(rng.randrange(len(sents) + 1), rng.choice(donor))
    return " ".join(sents)


def main() -> None:
    texts = load_texts(META)
    print("polemo texts", len(texts))  # noqa: T201
    polemo = [record(t) for t in texts]

    rng = random.Random(7)
    ids = rng.sample(range(len(texts)), N_PERTURB)
    perturbed: dict[str, dict] = {}
    for i in ids:
        r = random.Random(i)
        t = texts[i]
        conds = {"base": t}
        for k in range(1, 5):
            conds[f"repeat_{k}"] = inject(t, k, r, repair=False)
            conds[f"repair_{k}"] = inject(t, k, r, repair=True)
        for pct in (10, 20, 30):
            conds[f"delfw_{pct}"] = delete_function_words(t, pct / 100, r)
        other = texts[r.choice([j for j in ids if j != i])]
        conds["splice_1"] = splice(t, other, r)
        perturbed[str(i)] = {c: record(x) for c, x in conds.items()}

    synth = read_jsonl(ROOT / "data/datasets/synthetic_chat/texts.jsonl")
    for s in synth:
        s["rec"] = record(s.pop("text"))
    ex = [
        e
        for e in read_jsonl(ROOT / "data/datasets/flashcard_examples/examples.jsonl")
        if e["modality"] == "written"
    ]
    examples = [
        {k: e[k] for k in ("id", "measure", "direction", "label", "pair")}
        | {"rec": record(e["text"])}
        for e in ex
    ]
    OUT.mkdir(exist_ok=True)
    (OUT / "cache.json").write_text(
        json.dumps(
            {
                "polemo": polemo,
                "perturbed": perturbed,
                "synth": synth,
                "examples": examples,
            }
        )
    )
    print("examples", len(examples), "synth", len(synth))  # noqa: T201


if __name__ == "__main__":
    main()

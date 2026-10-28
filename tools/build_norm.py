"""Build a proxy norm (percentiles of every measure) from PolEmo 2.0.

PolEmo 2.0 (Kocoń et al. 2019, CC BY 4.0): http://hdl.handle.net/11321/710
Download the raw version and pass its `meta.tsv`. Only the percentiles are written;
the texts (which contain names of doctors) never enter the repository.

    uv run python tools/build_norm.py --meta path/to/polemo_raw/meta.tsv
"""

import csv
import json
import re
import sys
from argparse import ArgumentParser
from datetime import date
from pathlib import Path

from loguru import logger

from adhd_screener.metrics import compute_all, tokenize

DOMAINS = ("medycyna", "hotele")  # first-person accounts of a visit or a stay
MIN_WORDS, MAX_WORDS = 60, 300  # the length of our written texts
PERCENTILES = (10, 20, 50, 80, 90)
# PolEmo is tokenized: "Byłe m", "Chciał em", "byli śmy". Glue the clitic back.
_CLITIC_RE = re.compile(r"(\w*(?:ł|ła|ło|li|ły)) (em|eś|m|ś|śmy|ście)\b")
_POLISH_RE = re.compile(r"[ąćęłńóśźż]", re.IGNORECASE)


def detokenize(text: str) -> str:
    return _CLITIC_RE.sub(r"\1\2", text)


def percentile(values: list[float], p: int) -> float:
    """Nearest-rank on sorted values (no interpolation)."""
    ordered = sorted(values)
    return ordered[round(p / 100 * (len(ordered) - 1))]


def load_texts(meta: Path) -> list[str]:
    csv.field_size_limit(sys.maxsize)
    with meta.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    texts = [detokenize(r["text"]) for r in rows if r["domain"] in DOMAINS]
    return [
        t
        for t in texts
        if MIN_WORDS <= len(tokenize(t)) <= MAX_WORDS and _POLISH_RE.search(t)
    ]


def build(meta: Path) -> dict[str, object]:
    texts = load_texts(meta)
    logger.info("Norm: {} PolEmo texts after filters", len(texts))
    values: dict[str, list[float]] = {}
    for text in texts:
        for key, value in compute_all(text).items():
            if value is not None:
                values.setdefault(key, []).append(value)
    return {
        "source": "PolEmo 2.0 (Kocoń et al. 2019), CC BY 4.0, hdl.handle.net/11321/710",
        "filters": {
            "domains": list(DOMAINS),
            "words": [MIN_WORDS, MAX_WORDS],
            "polish_diacritics": True,
            "detokenized_clitics": True,
        },
        "built": date.today().isoformat(),
        "metrics": {
            key: {"n": len(vs), **{f"p{p}": percentile(vs, p) for p in PERCENTILES}}
            for key, vs in values.items()
        },
    }


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/norms/polemo.json"))
    args = parser.parse_args()

    norm = build(args.meta)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(norm, ensure_ascii=False, indent=2) + "\n")
    logger.info("Norm: written {}", args.output)

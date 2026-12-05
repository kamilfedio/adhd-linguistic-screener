"""Build a proxy norm from PolEmo 2.0.
uv run python tools/build_norm.py [--meta path/to/meta.tsv]
"""

import csv
import json
import re
import sys
from argparse import ArgumentParser
from collections import Counter
from datetime import date
from pathlib import Path

from loguru import logger

from adhd_screener.config import ROOT
from adhd_screener.screening.definition import registry_hash
from adhd_screener.screening.metrics import (
    METRICS,
    NORM_MAX_WORDS,
    NORM_MIN_WORDS,
    compute_all,
    tokenize,
)
from adhd_screener.screening.norm import REPEAT_MIN, Tail, deviates, make_tail, observed

DOMAINS = ("medycyna", "hotele")  # first-person accounts of a visit or a stay
MIN_WORDS, MAX_WORDS = NORM_MIN_WORDS, NORM_MAX_WORDS  # our written texts
ALPHA = 0.025  # one-sided tail per phenomenon (variant C-cal of the experiments)
DIRECTIONS = ("more", "less")
SOURCE = "PolEmo 2.0 (Kocoń et al. 2019), CC BY 4.0, hdl.handle.net/11321/710"
# PolEmo is tokenized: "Byłe m", "Chciał em", "byli śmy". Glue the clitic back.
_CLITIC_RE = re.compile(r"(\w*(?:ł|ła|ło|li|ły)) (em|eś|m|ś|śmy|ście)\b")
_POLISH_RE = re.compile(r"[ąćęłńóśźż]", re.IGNORECASE)


def detokenize(text: str) -> str:
    return _CLITIC_RE.sub(r"\1\2", text)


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


def build(texts: list[str]) -> tuple[dict[str, object], dict[str, object]]:
    """The norm and the null for a list of reference texts."""
    logger.info("Norm: {} PolEmo texts", len(texts))
    tested: dict[
        str, list[float]
    ] = {}  # the value, or the raw count for count measures
    for text in texts:
        for key, value in compute_all(text).items():
            if value is not None:
                tested.setdefault(key, []).append(observed(key, text, value))
    tails = {
        key: make_tail(xs, ALPHA, "count" if METRICS[key].count else "value")
        for key, xs in tested.items()
    }
    words = sum(len(tokenize(t)) for t in texts)
    for key, tail in tails.items():
        if tail.basis == "count":  # events per word: the cutoff grows with the length
            tail.rate = sum(tested[key]) / words
    for key, tail in tails.items():
        if METRICS[key].count and tail.high != REPEAT_MIN - 1:
            logger.warning("{}: count cutoff is {}, not REPEAT_MIN", key, tail.high)
    built = date.today().isoformat()
    norm = {
        "source": SOURCE,
        "filters": {
            "domains": list(DOMAINS),
            "words": [MIN_WORDS, MAX_WORDS],
            "polish_diacritics": True,
            "detokenized_clitics": True,
        },
        "built": built,
        "alpha": ALPHA,
        "definition_hash": registry_hash(METRICS),
        "tails": {key: tail.model_dump() for key, tail in tails.items()},
    }
    null = {
        "source": SOURCE,
        "built": built,
        "alpha": ALPHA,
        "n": len(texts),
        **null_patterns(tested, tails),
    }
    return norm, null


def null_patterns(
    tested: dict[str, list[float]], tails: dict[str, Tail]
) -> dict[str, object]:
    """Per text a bit mask of the (measure, direction) tails it is in, with counts."""
    columns = [(key, d) for key in tested for d in DIRECTIONS]
    n = len(next(iter(tested.values())))
    masks = Counter(
        sum(
            deviates(tails[key], tested[key][i], d) << j
            for j, (key, d) in enumerate(columns)
        )
        for i in range(n)
    )
    return {
        "columns": [f"{key}:{d}" for key, d in columns],
        "patterns": sorted(masks.items()),
    }


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--meta",
        type=Path,
        default=ROOT / "data/external/polemo_raw/meta.tsv",
        help="default: %(default)s",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/norms/polemo.json",
        help="default: %(default)s",
    )
    parser.add_argument(
        "--null-output",
        type=Path,
        default=ROOT / "data/norms/polemo_null.json",
        help="default: %(default)s",
    )
    args = parser.parse_args()

    norm, null = build(load_texts(args.meta))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path, data, indent in ((args.output, norm, 2), (args.null_output, null, None)):
        path.write_text(json.dumps(data, ensure_ascii=False, indent=indent) + "\n")
        logger.info("Norm: written {}", path)

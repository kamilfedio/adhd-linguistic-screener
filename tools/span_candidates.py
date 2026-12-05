"""Write the sentences with repeat or repair spans as proposed span labels.
uv run python tools/span_candidates.py [--output PATH]
"""

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path

from loguru import logger

from adhd_screener.config import ROOT
from adhd_screener.screening.metrics import disfluency_spans

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
DATASETS = ROOT / "data" / "datasets"
SOURCES = [
    DATASETS / "flashcard_examples" / "examples.jsonl",
    DATASETS / "synthetic_chat" / "texts.jsonl",
]


def candidates(path: Path) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        for n, sentence in enumerate(SENTENCE_RE.split(row["text"])):
            spans = disfluency_spans(sentence)
            if not spans:
                continue
            repair = any(s.kind == "repair" for s in spans)
            out.append(
                {
                    "id": f"{row['id']}:{n}",
                    "source": row["id"],
                    "metric_key": "disfluencies_per100"
                    if repair
                    else "repetitions_per100",
                    "sentence": sentence,
                    "spans": [[s.start, s.end, s.kind] for s in spans],
                    "label": None,
                    "kind": None,
                    "reason": None,
                    "status": "proposed",
                }
            )
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output", type=Path, default=DATASETS / "span_labels" / "candidates.jsonl"
    )
    args = parser.parse_args(argv)
    rows: list[dict[str, object]] = []
    for path in SOURCES:
        found = candidates(path)
        logger.info("{}: {} sentences", path.name, len(found))
        rows += found
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    logger.info("Wrote {} rows to {}", len(rows), args.output)


if __name__ == "__main__":
    main()

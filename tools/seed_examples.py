"""Store and index the accepted span labels as measure examples; known ids are skipped.
uv run python tools/seed_examples.py [--db PATH] [--labels PATH]
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from loguru import logger

from adhd_screener.app.bootstrap import build
from adhd_screener.config import ROOT, Config
from adhd_screener.contracts import Example


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=Config().storage.db_path)
    parser.add_argument(
        "--labels",
        type=Path,
        default=ROOT / "data" / "datasets" / "span_labels" / "candidates.jsonl",
    )
    args = parser.parse_args(argv)
    config = Config()
    config = config.model_copy(
        update={"storage": config.storage.model_copy(update={"db_path": args.db})}
    )
    services = build(config)
    known = {e.id for e in services.examples.list()}
    rows = [json.loads(line) for line in args.labels.read_text().splitlines()]
    rows = [r for r in rows if r["status"] == "accepted"]
    stored = 0
    for row in rows:
        if row["id"] in known:
            continue
        example = Example(
            id=row["id"],
            metric_key=row["metric_key"],
            text=row["sentence"],
            label=row["label"],
            status="accepted",
        )
        services.examples.add(example)
        services.example_index.index(example)
        stored += 1
    logger.info("Seed: {} examples stored, {} skipped", stored, len(rows) - stored)


if __name__ == "__main__":
    main()

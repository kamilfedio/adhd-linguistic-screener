"""Score an Analyzer on the example pairs and on typical chat texts (P2.6).
    uv run python tools/eval_analysis.py --analyzer norm \
        --output data/eval/analysis_baseline_norm.json
"""

import hashlib
import json
import os
import sys
from argparse import ArgumentParser, Namespace
from collections.abc import Sequence
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

from adhd_screener.app.bootstrap import norm_analyzer
from adhd_screener.config import Config
from adhd_screener.screening import Analyzer, evaluation
from adhd_screener.screening.evaluation import (
    card_summaries,
    false_alarms,
    load_review_cards,
    pair_rows,
    pair_summary,
)

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "docs/flashcards_review.csv"
EXAMPLES = ROOT / "data/datasets/flashcard_examples/examples.jsonl"
CHAT = ROOT / "data/datasets/synthetic_chat/texts.jsonl"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main(argv: Sequence[str] | None = None) -> None:
    parser = ArgumentParser("eval_analysis", description="Score an Analyzer.")
    parser.add_argument("--analyzer", choices=("norm",), default="norm")
    parser.add_argument("--cards", type=Path, default=CARDS)
    parser.add_argument("--examples", type=Path, default=EXAMPLES)
    parser.add_argument("--chat", type=Path, default=CHAT)
    parser.add_argument("--population", choices=("adult", "kids"), default="adult")
    parser.add_argument("--output", type=Path, help="JSON artefact; default stdout")
    args = parser.parse_args(argv)
    config = Config()  # the norm analyzer opens no database
    evaluate_and_write(args, config, norm_analyzer(config))


def evaluate_and_write(args: Namespace, config: Config, analyzer: Analyzer) -> None:
    cards = load_review_cards(args.cards)
    rows, incomplete = pair_rows(analyzer, read_jsonl(args.examples), cards)
    summary = pair_summary(rows, incomplete)
    typical = [r["text"] for r in read_jsonl(args.chat) if r["variant"] == "typical"]
    alarms = false_alarms(analyzer, typical, cards, args.population)

    inputs = {
        "cards": args.cards,
        "examples": args.examples,
        "chat": args.chat,
        "norm": config.screening.norm_path,
        "null": config.screening.null_path,
    }
    record = {
        "date": date.today().isoformat(),
        "provenance": analyzer.provenance.model_dump(),
        "registry_hash": analyzer.provenance.registry_hash,
        "inputs": {
            k: {"path": os.path.relpath(p, ROOT), "sha256": file_hash(p)}
            for k, p in inputs.items()
        },
        "rules": (evaluation.__doc__ or "").split("\n\n", 1)[1].strip(),
        "pairs": {
            "summary": asdict(summary),
            "rows": [asdict(r) | {"testable": r.testable, "hit": r.hit} for r in rows],
        },
        "cards": [asdict(c) for c in card_summaries(rows, cards)],
        "typical_chat": asdict(alarms)
        | {
            "rate": round(alarms.rate, 4),
            "cards": len(cards),
            "cards_after_population_filter": len(alarms.per_card),
        },
    }
    text = json.dumps(record, ensure_ascii=False, indent=1) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    sys.stderr.write(
        f"pairs: {asdict(summary)}\n"
        f"typical chat: {alarms.with_deviation}/{alarms.texts} = {alarms.rate:.1%}"
        f" {[(c.metric_id, c.deviations) for c in alarms.per_card.values()]}\n"
    )


if __name__ == "__main__":
    main()

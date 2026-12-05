"""Score the configured Extractor against the reviewed cards (P1.6).
    uv run python tools/eval_extraction.py \
        --output data/eval/extraction_baseline_gpt-4o-mini.json
"""

import json
import re
import sys
import tempfile
from argparse import ArgumentParser
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from adhd_screener.app.bootstrap import build
from adhd_screener.app.eval_meta import meta, summarise
from adhd_screener.config import Config, StorageConfig
from adhd_screener.knowledge.evaluation import artefact, evaluate, load_reviewed
from adhd_screener.llm import LLM
from adhd_screener.screening.matching import match_metric

REVIEWED = Path("docs/flashcards_review.csv")
ARTICLES_DIR = Path("data/cleaned")
# Articles with no reviewed card: every card produced there is a false alarm.
NO_CARD_ARTICLES = ("hill_et_al_2025",)


def registry_key(metric_id: str, measure: str) -> str | None:
    """The registry key a card names (`TNW` and `word_count` both give `word_count`)."""
    return match_metric(metric_id, re.findall(r"\(([^()]*)\)", measure))


def main(
    argv: Sequence[str] | None = None,
    *,
    llm: LLM | None = None,
    llm_name: str | None = None,
) -> None:
    parser = ArgumentParser("eval_extraction", description="Score the Extractor.")
    parser.add_argument("--reviewed", type=Path, default=REVIEWED)
    parser.add_argument("--articles-dir", type=Path, default=ARTICLES_DIR)
    parser.add_argument(
        "--article",
        action="append",
        help="evaluate only this article (repeatable); default: all reviewed "
        f"articles plus {', '.join(NO_CARD_ARTICLES)}",
    )
    parser.add_argument("--runs", type=int, default=1, help="repeat to see variance")
    parser.add_argument("--output", type=Path, help="JSON artefact; default stdout")
    args = parser.parse_args(argv)

    reviewed = load_reviewed(args.reviewed)
    names = args.article or [
        *dict.fromkeys(r.article for r in reviewed),
        *NO_CARD_ARTICLES,
    ]
    articles = {name: args.articles_dir / f"{name}.md" for name in names}
    missing = [str(p) for p in articles.values() if not p.exists()]
    if missing:
        parser.error(f"missing articles: {', '.join(missing)}")

    with tempfile.TemporaryDirectory() as tmp:
        config = Config(
            storage=StorageConfig(db_path=Path(tmp) / "eval.db"),  # not data/app.db
        )
        services = build(config, llm=llm, llm_name=llm_name)
        runs = [
            evaluate(
                services.extractor,
                services.ingestor,
                articles,
                reviewed,
                registry_key,
            )
            for _ in range(args.runs)
        ]

    record = artefact(
        runs,
        services.extractor.provenance,
        {"date": date.today().isoformat(), "reviewed": str(args.reviewed)},
    )
    record["run"] = meta(config)
    record["llm"] = summarise(getattr(services.llm, "timings", []))
    text = json.dumps(record, ensure_ascii=False, indent=1) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    for i, run in enumerate(runs, 1):
        sys.stderr.write(f"run {i}: {run.totals()}\n")


if __name__ == "__main__":
    main()

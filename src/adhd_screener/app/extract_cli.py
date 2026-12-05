import sys
from argparse import ArgumentParser
from collections.abc import Sequence
from pathlib import Path

from loguru import logger

from adhd_screener.app.bootstrap import build
from adhd_screener.config import Config
from adhd_screener.llm import LLM


def main(argv: Sequence[str] | None = None, *, llm: LLM | None = None) -> None:
    parser = ArgumentParser(
        "adhd_screener.app.extract_cli",
        description="Extract flashcards from one document (JSON lines).",
    )
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="write here instead of stdout")
    args = parser.parse_args(argv)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)

    services = build(Config(), llm=llm)
    cards = services.extractor.extract(services.ingestor.ingest(args.path))
    lines = "".join(card.model_dump_json() + "\n" for card in cards)
    if args.output:
        args.output.write_text(lines)
    else:
        sys.stdout.write(lines)
    logger.info("Extract: {} flashcards", len(cards))


if __name__ == "__main__":
    main()

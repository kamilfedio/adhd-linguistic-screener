"""Store the reviewed cards as accepted v1 cards; known ids are skipped.
uv run python tools/seed_cards.py [--db PATH] [--csv PATH]
"""

import argparse
import sqlite3
from pathlib import Path

from loguru import logger

from adhd_screener.app.bootstrap import sqlite_repo
from adhd_screener.config import ROOT, Config
from adhd_screener.knowledge.seed import review_cards, seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=Config().storage.db_path)
    parser.add_argument(
        "--csv", type=Path, default=ROOT / "docs" / "flashcards_review.csv"
    )
    args = parser.parse_args()
    if not args.csv.is_file():
        raise SystemExit(f"CSV not found: {args.csv}")
    try:
        cards = review_cards(args.csv)
        repo = sqlite_repo(args.db)
        stored, skipped = seed(repo, repo.documents, cards)
    except KeyError as e:
        raise SystemExit(f"{args.csv}: missing column {e}") from e
    except (OSError, sqlite3.Error) as e:
        raise SystemExit(f"cannot write {args.db}: {e}") from e
    logger.info("Seed: {} cards stored, {} skipped", stored, skipped)


if __name__ == "__main__":
    main()

"""Create the demo database: accepted cards, documents, examples, synthetic sessions.
uv run python tools/seed_demo.py [--db PATH] [--csv PATH] [--force]
"""

import argparse
from pathlib import Path

from loguru import logger

from adhd_screener.app.demo import CSV, seed_demo
from adhd_screener.config import Config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=Config().storage.db_path)
    parser.add_argument("--csv", type=Path, default=CSV)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        summary = seed_demo(args.db, csv_path=args.csv, force=args.force)
    except (FileExistsError, FileNotFoundError) as e:
        raise SystemExit(str(e)) from e
    logger.info("Demo database {}: {}", args.db, summary)
    logger.info("Open link for the patient chat (shown once): {}", summary.active_link)


if __name__ == "__main__":
    main()

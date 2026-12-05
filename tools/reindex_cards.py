"""Index the current version of every accepted card; running it again changes nothing.
uv run python tools/reindex_cards.py [--db PATH]
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from loguru import logger

from adhd_screener.app.bootstrap import build
from adhd_screener.config import Config


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=Config().storage.db_path)
    args = parser.parse_args(argv)
    config = Config()
    config = config.model_copy(
        update={
            "adapters": config.adapters.model_copy(update={"repo": "sqlite"}),
            "storage": config.storage.model_copy(update={"db_path": args.db}),
        }
    )
    count = build(config).index.reindex_all()
    logger.info("Reindex: {} accepted cards indexed", count)


if __name__ == "__main__":
    main()

from argparse import ArgumentParser
from pathlib import Path

from loguru import logger

from adhd_screener.services import DocumentLoader


def main() -> None:
    parser = ArgumentParser("adhd_screener.app.load_document_cli")
    parser.add_argument("--path", type=Path, required=True, help="document to load")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/cleaned"), help="cleaned output"
    )
    args = parser.parse_args()

    cleaned = DocumentLoader().load(args.path)
    suffix = ".txt" if args.path.suffix.lower() == ".txt" else ".md"
    out = args.output_dir / f"{args.path.stem}{suffix}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(cleaned, encoding="utf-8")
    logger.info("Saved cleaned text to {}", out)


if __name__ == "__main__":
    main()

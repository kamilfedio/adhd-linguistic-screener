from pathlib import Path

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    HeadingHierarchyOptions,
    PdfPipelineOptions,
)
from docling.document_converter import (
    DocumentConverter,
    FormatOption,
    HTMLFormatOption,
    LatexFormatOption,
    MarkdownFormatOption,
    PdfFormatOption,
    WordFormatOption,
)
from loguru import logger

from adhd_screener.services.document_cleaner import DocumentCleaner


class DocumentLoader:
    def __init__(
        self,
        save_path: Path = Path("./data/cleaned"),
        save_raw_path: Path = Path("./data/raw"),
        cleaner: DocumentCleaner | None = None,
    ):
        self._save_path = save_path
        self._save_raw_path = save_raw_path
        self._cleaner = cleaner or DocumentCleaner()

        self._converter = DocumentConverter(
            allowed_formats=[
                InputFormat.PDF,
                InputFormat.MD,
                InputFormat.DOCX,
                InputFormat.HTML,
                InputFormat.LATEX,
            ],
            format_options=self._get_format_options(),
        )

        self._save_path.mkdir(parents=True, exist_ok=True)
        self._save_raw_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"DocumentLoader initialized with save path: {self._save_path}")

    @staticmethod
    def _get_format_options() -> dict[InputFormat, FormatOption]:
        pdf_options = PdfPipelineOptions(
            accelerator_options=AcceleratorOptions(device=AcceleratorDevice.CPU),
            heading_hierarchy_options=HeadingHierarchyOptions(enabled=True),
            generate_parsed_pages=True,
        )

        return {
            InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
            InputFormat.DOCX: WordFormatOption(),
            InputFormat.HTML: HTMLFormatOption(),
            InputFormat.LATEX: LatexFormatOption(),
            InputFormat.MD: MarkdownFormatOption(),
        }

    def _save(self, path: Path, content: str) -> None:
        logger.info(f"Saving content to: {path}")
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)

    def _load(self, path: Path) -> str:
        logger.info(f"Loading content from: {path}")
        with open(path, encoding="utf-8") as f:
            content = f.read()

        raw_path = self._save_raw_path / path.name
        self._save(raw_path, content)

        cleaned = self._cleaner.clean(content)
        save_path = self._save_path / f"{path.stem}.txt"
        self._save(save_path, cleaned)

        return cleaned

    def _parse_file(self, path: Path) -> str:
        logger.info(f"Parsing file: {path}")

        doc = self._converter.convert(path).document

        md = doc.export_to_markdown(compact_tables=True)
        raw_path = self._save_raw_path / f"{path.stem}.md"
        self._save(raw_path, md)

        cleaned = self._cleaner.clean(md)
        save_path = self._save_path / f"{path.stem}.md"
        self._save(save_path, cleaned)

        return cleaned

    def load(self, path: Path) -> str:
        logger.info(f"Loading: {path}")

        if not path.exists():
            logger.error(f"File not found: {path}")
            raise FileNotFoundError(f"File not found: {path}")

        suffix = path.suffix.lower()
        match suffix:
            case ".txt":
                return self._load(path)
            case ".pdf" | ".docx" | ".html" | ".htm" | ".tex" | ".latex" | ".md":
                return self._parse_file(path)
            case _:
                logger.error(f"Unsupported file type: {suffix}")
                raise ValueError(f"Unsupported file type: {suffix}")


if __name__ == "__main__":
    from argparse import ArgumentParser

    from adhd_screener.config import Config

    parser = ArgumentParser("Document Loader")
    parser.add_argument("--path", type=Path, help="Path to the document to load")
    args = parser.parse_args()

    config = Config()

    loader = DocumentLoader(
        save_path=config.document_loader.save_path,
        save_raw_path=config.document_loader.raw_path,
    )
    result = loader.load(args.path)
    logger.info(result)

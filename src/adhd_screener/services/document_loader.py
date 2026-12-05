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
    def __init__(self, cleaner: DocumentCleaner | None = None):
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

    def _load(self, path: Path) -> str:
        logger.info(f"Loading content from: {path}")
        with open(path, encoding="utf-8") as f:
            return self._cleaner.clean(f.read())

    def _parse_file(self, path: Path) -> str:
        logger.info(f"Parsing file: {path}")
        doc = self._converter.convert(path).document
        return self._cleaner.clean(doc.export_to_markdown(compact_tables=True))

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

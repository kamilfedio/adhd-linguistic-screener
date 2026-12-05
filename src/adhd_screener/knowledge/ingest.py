import hashlib
from pathlib import Path

from adhd_screener.contracts import Document
from adhd_screener.services import DocumentCleaner, DocumentLoader

PLAIN_TEXT_SUFFIXES = (".txt", ".md")


def document_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


class DoclingIngestor:
    """PDF, DOCX, HTML, LaTeX, Markdown and TXT through `DocumentLoader` (docling).

    Keeps today's side effects: the raw and cleaned copies are written to the
    loader's folders.
    """

    def __init__(self, loader: DocumentLoader) -> None:
        self._loader = loader

    def ingest(self, path: Path) -> Document:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        # Hash first: the loader may overwrite `path` with its cleaned copy.
        doc_id = document_id(path.read_bytes())
        return Document(
            id=doc_id,
            title=path.stem,
            source=path.name,
            text=self._loader.load(path),
        )


class PlainTextIngestor:
    """TXT/Markdown files and pasted notes: read, clean, no docling, no copies."""

    def __init__(self, cleaner: DocumentCleaner | None = None) -> None:
        self._cleaner = cleaner or DocumentCleaner()

    def ingest(self, path: Path) -> Document:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.suffix.lower() not in PLAIN_TEXT_SUFFIXES:
            raise ValueError(f"Unsupported file type: {path.suffix.lower()}")
        data = path.read_bytes()
        return Document(
            id=document_id(data),
            title=path.stem,
            source=path.name,
            text=self._cleaner.clean(data.decode("utf-8")),
        )

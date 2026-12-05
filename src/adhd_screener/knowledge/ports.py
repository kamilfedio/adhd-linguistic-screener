from __future__ import annotations  # methods named `list` shadow the builtin

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from adhd_screener.contracts import (
    CardEvent,
    CardSource,
    CardStatus,
    Document,
    DocumentInfo,
    DocumentStatus,
    Example,
    Flashcard,
    Provenance,
)


class Ingestor(Protocol):
    """File in, cleaned `Document` out."""

    def ingest(self, path: Path) -> Document: ...


class Extractor(Protocol):
    """The whole extraction flow: one document in, proposed flashcards out."""

    @property
    def name(self) -> str: ...

    @property
    def provenance(self) -> Provenance:
        """What every card it emits carries: extractor id/version, model, prompts."""
        ...

    def extract(self, document: Document) -> list[Flashcard]: ...


class DocumentRepo(Protocol):
    def get(self, doc_id: str) -> DocumentInfo: ...
    def list(self, status: DocumentStatus | None = None) -> list[DocumentInfo]: ...


class FlashcardRepo(Protocol):
    """Cards with versions, sources and history; rows come in insertion order.

    Status is card-level and the current version is the highest. A card's
    `source_doc_ids` and `quotes` are filled from its active sources.
    """

    def save_extraction(
        self, document: Document, cards: Sequence[Flashcard], *, actor: str
    ) -> list[Flashcard]:
        """Store the document and its proposed cards in one transaction.

        A card whose merge key equals a stored card that is not withdrawn gets
        attached to it as a new source instead.
        """
        ...

    def add(
        self, card: Flashcard, *, actor: str, document: DocumentInfo | None = None
    ) -> Flashcard:
        """A card stored as it is, e.g. a seeded one (its quotes from `document`)."""
        ...

    def get(self, card_id: str, version: int | None = None) -> Flashcard: ...
    def list(self, status: CardStatus | None = None) -> list[Flashcard]: ...
    def versions(self, card_id: str) -> list[Flashcard]: ...
    def sources(self, card_id: str) -> list[CardSource]: ...
    def history(self, card_id: str) -> list[CardEvent]: ...

    def set_status(
        self, card_id: str, status: CardStatus, *, actor: str, note: str = ""
    ) -> Flashcard: ...

    def update_proposal(
        self, card_id: str, *, description: str, actor: str
    ) -> Flashcard:
        """Proposed cards only; the version stays."""
        ...

    def new_version(self, card_id: str, *, description: str, actor: str) -> Flashcard:
        """Accepted cards only; version + 1, still accepted, older versions kept."""
        ...

    def withdraw_document(self, doc_id: str, *, actor: str) -> list[str]:
        """Deactivate the document's sources; withdraw the cards left without one."""
        ...

    def erase_document(self, doc_id: str) -> list[str]:
        """Hard delete (GDPR): the document and every card it was the only source of.

        Returns the erased card ids, then the ids of the cards it withdrew (left
        without an active source), so the caller can drop their vectors.
        """
        ...


class ExampleRepo(Protocol):
    def add(self, example: Example) -> None: ...
    def get(self, example_id: str) -> Example: ...
    def set_status(self, example_id: str, status: str) -> Example: ...
    def list(self, status: str | None = None) -> list[Example]: ...

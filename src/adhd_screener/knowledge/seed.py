import csv
import hashlib
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from adhd_screener.contracts import (
    DocumentInfo,
    Flashcard,
    Provenance,
    card_id,
    utc_now,
)

from .ports import DocumentRepo, FlashcardRepo

SEED_PROVENANCE = Provenance(
    extractor="review-2026-10", model="gpt-4o-mini", prompt_hash="unknown"
)


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# The reviewed CSV repeats the metric id in a second parenthesis.
DOUBLE_PARENTHESIS = re.compile(r"^(.*\([^()]+\)) \([^()]+\)$")


def tidy(card: Flashcard) -> Flashcard:
    """The card with its measure name repaired (the id and `metric_id` stay)."""
    match = DOUBLE_PARENTHESIS.match(card.measure)
    measure = match.group(1) if match else card.measure
    return card.model_copy(update={"measure": measure})


def review_cards(
    csv_path: Path, *, added_at: datetime | None = None
) -> list[tuple[DocumentInfo, Flashcard]]:
    """One document per article and one tidied card per row, in row order.

    The id is computed from the original measure, so tidying never changes it.
    """
    added_at = added_at or utc_now()
    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    pairs: list[tuple[DocumentInfo, Flashcard]] = []
    for row in rows:
        document = DocumentInfo(
            id=_sha16(row["article"]),
            title=row["article"],
            source=row["source_file"],
            added_at=added_at,
        )
        card = Flashcard.model_validate(
            {
                "id": card_id(row["measure"], row["direction"], row["population"]),
                "source_doc_ids": (document.id,),
                "status": "accepted",
                "feature": row["feature"],
                "measure": row["measure"],
                "direction": row["direction"],
                "population": row["population"],
                "description": row["description"],
                "quotes": (row["quotes"],),
                "metric_id": row["measure"].rsplit("(", 1)[-1].rstrip(") "),
                "provenance": SEED_PROVENANCE,
            }
        )
        pairs.append((document, tidy(card)))
    return pairs


def seed(
    repo: FlashcardRepo,
    documents: DocumentRepo,
    pairs: Sequence[tuple[DocumentInfo, Flashcard]],
) -> tuple[int, int]:
    """Store the pairs, skipping known card ids and withdrawn documents.

    Returns (stored, skipped); a duplicate id within `pairs` is skipped too.
    """
    known = {card.id for card in repo.list()}
    withdrawn = {d.id for d in documents.list("withdrawn")}
    stored = 0
    for document, card in pairs:
        if card.id in known or document.id in withdrawn:
            continue
        repo.add(card, actor="seed", document=document)
        known.add(card.id)
        stored += 1
    return stored, len(pairs) - stored

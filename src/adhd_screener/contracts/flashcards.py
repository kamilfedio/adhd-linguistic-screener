import hashlib
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

CardStatus = Literal["proposed", "accepted", "rejected", "withdrawn"]
Direction = Literal["more", "less"]
Population = Literal["adult", "kids"]
CardEventKind = Literal[
    "created", "status", "edited", "new_version", "source_added", "source_withdrawn"
]


def card_id(measure: str, direction: str, population: str) -> str:
    """The stable id of a reviewed card: sha256 of measure|direction|population."""
    key = "|".join([measure, direction, population])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


class Provenance(BaseModel):
    """Who produced a card: extractor id/version, model and a hash of its prompts."""

    model_config = ConfigDict(frozen=True)

    extractor: str
    model: str
    prompt_hash: str


class Flashcard(BaseModel):
    """One unit of knowledge: how one measure changes with ADHD.

    An accepted version is immutable; an edit creates the next version.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    version: int = 1
    source_doc_ids: tuple[str, ...] = ()
    status: CardStatus = "proposed"
    feature: str
    measure: str
    direction: Direction
    population: Population
    description: str
    quotes: tuple[str, ...]
    metric_id: str = ""
    provenance: Provenance
    schema_version: Literal[1] = 1


class CardSource(BaseModel):
    """One quote of a card and the document it came from (card-level, unversioned).

    `doc_id` is None for a quote with no document (a manual card). A withdrawn
    document's sources stay stored with `active=False`.
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str | None
    quote: str
    active: bool = True


class CardEvent(BaseModel):
    """One entry of a card's history; `version` is the card version it concerns."""

    model_config = ConfigDict(frozen=True)

    card_id: str
    version: int
    from_status: CardStatus | None = None
    to_status: CardStatus | None = None
    kind: CardEventKind
    at: datetime
    actor: str
    note: str = ""

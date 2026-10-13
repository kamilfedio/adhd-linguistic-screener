import re
from dataclasses import dataclass, field, replace
from typing import Literal

from adhd_screener.schemas import FlashcardSchema

FlashcardStatus = Literal["staged", "accepted", "deleted"]
FlashcardFilter = Literal["all", "staged", "accepted", "deleted"]
ProposalStatus = Literal["pending", "applied", "discarded"]

STATUS_LABELS: dict[FlashcardStatus, str] = {
    "staged": "Oczekująca",
    "accepted": "Zaakceptowana",
    "deleted": "Usunięta",
}
FILTER_LABELS: dict[FlashcardFilter, str] = {
    "all": "Wszystkie",
    "staged": "Oczekujące",
    "accepted": "Zaakceptowane",
    "deleted": "Usunięte",
}


@dataclass(frozen=True)
class Flashcard:
    id: str
    description: str
    source_fragment: str
    measure: str = ""
    feature: str = ""
    direction: str = ""
    population: str = ""
    scope: str = ""
    category: str = ""
    attention_required: bool = False
    quotes: list[str] = field(default_factory=list)
    section: str | None = None
    status: FlashcardStatus = "staged"
    edited: bool = False
    origin: Literal["extracted", "manual"] = "extracted"

    @property
    def title(self) -> str:
        if self.measure:
            return self.measure
        text = self.id.replace("-", " ").replace("_", " ").strip()
        return text[:1].upper() + text[1:]

    @classmethod
    def from_schema(cls, card: FlashcardSchema) -> "Flashcard":
        chunks = ", ".join(str(i + 1) for i in card.chunk_ids)
        return cls(
            id=slugify(f"{card.measure}-{card.direction}-{card.population}"),
            description=card.description,
            source_fragment=card.source_fragment,
            measure=card.measure,
            feature=card.feature,
            direction=card.direction,
            population=card.population,
            scope=card.scope,
            category=card.category,
            attention_required=card.attention_required,
            quotes=card.quotes,
            section=f"fragmenty {chunks}",
        )


@dataclass(frozen=True)
class Proposal:
    flashcard_id: str
    before: str
    after: str
    delete_flashcards: list[Flashcard] = field(default_factory=list)
    new_flashcard: Flashcard | None = None
    status: ProposalStatus = "pending"

    @property
    def changes_description(self) -> bool:
        return self.after.strip() != self.before.strip()

    @property
    def has_changes(self) -> bool:
        return (
            self.changes_description
            or bool(self.delete_flashcards)
            or self.new_flashcard is not None
        )


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["user", "bot"]
    text: str
    proposal: Proposal | None = None


def count_by_status(cards: list[Flashcard]) -> dict[FlashcardFilter, int]:
    counts: dict[FlashcardFilter, int] = {
        "all": len(cards),
        "staged": 0,
        "accepted": 0,
        "deleted": 0,
    }
    for card in cards:
        counts[card.status] += 1
    return counts


def filter_flashcards(cards: list[Flashcard], flt: FlashcardFilter) -> list[Flashcard]:
    return [card for card in cards if flt == "all" or card.status == flt]


def set_status(
    cards: list[Flashcard], card_id: str, status: FlashcardStatus
) -> list[Flashcard]:
    return [
        replace(card, status=status) if card.id == card_id else card for card in cards
    ]


def accept_all_staged(cards: list[Flashcard]) -> list[Flashcard]:
    return [
        replace(card, status="accepted") if card.status == "staged" else card
        for card in cards
    ]


def merge_new_flashcards(
    existing: list[Flashcard], incoming: list[Flashcard]
) -> list[Flashcard]:
    known = {card.id for card in existing}
    return existing + [card for card in incoming if card.id not in known]


def slugify(text: str) -> str:
    return re.sub(r"[^\w]+", "-", text.strip().lower()).strip("-_")


def unique_flashcard_id(base: str, existing: list[Flashcard]) -> str:
    slug = slugify(base) or "nowa-fiszka"
    known = {card.id for card in existing}
    candidate, n = slug, 2
    while candidate in known:
        candidate = f"{slug}-{n}"
        n += 1
    return candidate


def apply_proposal(cards: list[Flashcard], proposal: Proposal) -> list[Flashcard]:
    if proposal.new_flashcard is not None:
        new = replace(
            proposal.new_flashcard,
            id=unique_flashcard_id(proposal.new_flashcard.id, cards),
        )
        return [*cards, new]
    if proposal.delete_flashcards:
        doomed = {card.id for card in proposal.delete_flashcards}
        return [
            replace(card, status="deleted")
            if card.id in doomed and card.status == "staged"
            else card
            for card in cards
        ]
    return [
        replace(card, description=proposal.after, edited=True)
        if card.id == proposal.flashcard_id
        and card.status == "staged"
        and proposal.changes_description
        else card
        for card in cards
    ]


def initial_messages() -> list[ChatMessage]:
    return [
        ChatMessage(
            "bot",
            "Wybierz oczekującą fiszkę po lewej i napisz, jak zmienić jej opis. "
            "Gdy żadna fiszka nie jest wybrana, napisz, jaką fiszkę dodać albo "
            "którą usunąć. Zaakceptowanych fiszek nie można edytować.",
        )
    ]

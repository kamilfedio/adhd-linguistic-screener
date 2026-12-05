from dataclasses import dataclass, field
from typing import Literal

from adhd_screener import contracts
from adhd_screener.knowledge.assistant import Proposal

__all__ = [
    "FILTER_LABELS",
    "STATUS_LABELS",
    "ChatMessage",
    "Flashcard",
    "FlashcardFilter",
    "FlashcardStatus",
    "Proposal",
    "count_by_status",
    "filter_flashcards",
    "initial_messages",
]

FlashcardStatus = Literal["staged", "accepted", "deleted", "withdrawn"]
FlashcardFilter = Literal["all", "staged", "accepted", "deleted", "withdrawn"]


STATUS_LABELS: dict[FlashcardStatus, str] = {
    "staged": "Oczekująca",
    "accepted": "Zaakceptowana",
    "deleted": "Usunięta",
    "withdrawn": "Wycofana",
}
FILTER_LABELS: dict[FlashcardFilter, str] = {
    "all": "Wszystkie",
    "staged": "Oczekujące",
    "accepted": "Zaakceptowane",
    "deleted": "Usunięte",
    "withdrawn": "Wycofane",
}
VIEW_STATUS: dict[contracts.CardStatus, FlashcardStatus] = {
    "proposed": "staged",
    "accepted": "accepted",
    "rejected": "deleted",
    "withdrawn": "withdrawn",
}


@dataclass(frozen=True)
class Flashcard:
    id: str
    description: str
    measure: str = ""
    feature: str = ""
    direction: str = ""
    population: str = ""
    quotes: list[str] = field(default_factory=list)
    status: FlashcardStatus = "staged"
    edited: bool = False
    version: int = 1

    @property
    def title(self) -> str:
        if self.measure:
            return self.measure
        text = self.id.replace("-", " ").replace("_", " ").strip()
        return text[:1].upper() + text[1:]

    @property
    def source(self) -> str:
        return self.quotes[0] if self.quotes else ""

    @classmethod
    def from_contract(
        cls, card: contracts.Flashcard, *, edited: bool = False
    ) -> "Flashcard":
        """A stored card: its contract id and version, the Studio status."""
        return cls(
            id=card.id,
            description=card.description,
            measure=card.measure,
            feature=card.feature,
            direction=card.direction,
            population=card.population,
            quotes=list(card.quotes),
            status=VIEW_STATUS[card.status],
            edited=edited,
            version=card.version,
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
        "withdrawn": 0,
    }
    for card in cards:
        counts[card.status] += 1
    return counts


def filter_flashcards(cards: list[Flashcard], flt: FlashcardFilter) -> list[Flashcard]:
    return [card for card in cards if flt == "all" or card.status == flt]


def initial_messages() -> list[ChatMessage]:
    return [
        ChatMessage(
            "bot",
            "Wybierz fiszkę po lewej i napisz, jak zmienić jej opis. Zastosowana "
            "zmiana oczekującej fiszki zmienia jej opis, a zatwierdzona zmiana "
            "zaakceptowanej fiszki tworzy jej nową wersję.",
        )
    ]

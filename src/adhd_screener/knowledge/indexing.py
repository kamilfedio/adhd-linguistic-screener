from collections.abc import Sequence

from adhd_screener.contracts import Flashcard, Hit
from adhd_screener.contracts.retrieval import CARDS, FieldType

from .ports import FlashcardRepo
from .retrieval import Retriever

CARD_FIELDS: dict[str, FieldType] = {
    "version": int,
    "direction": str,
    "population": str,
}
OVERFETCH = 3  # hits per wanted result, before the repository check


def card_text(card: Flashcard) -> str:
    return f"{card.measure}\n{card.description}"


class CardIndex:
    def __init__(self, retriever: Retriever, repo: FlashcardRepo) -> None:
        self.retriever = retriever
        self._repo = repo
        self._ready: set[str] = set()  # tables ensured and filled this process

    def _ensure_cards(self) -> None:
        if CARDS not in self._ready:
            self.retriever.ensure(CARDS, CARD_FIELDS)
            self._upsert(self._repo.list("accepted"))
            self._ready.add(CARDS)  # only once the backfill succeeded

    def _upsert(self, cards: Sequence[Flashcard]) -> None:
        self.retriever.index(
            CARDS,
            {card.id: card_text(card) for card in cards},
            {
                card.id: {
                    "version": card.version,
                    "direction": card.direction,
                    "population": card.population,
                }
                for card in cards
            },
        )

    def index(self, card: Flashcard) -> None:
        self._ensure_cards()
        self._upsert([card])

    def forget(self, card_ids: Sequence[str]) -> None:
        self.retriever.forget(CARDS, card_ids)

    def reindex_all(self) -> int:
        """Index the current version of every accepted card; returns how many."""
        cards = self._repo.list("accepted")
        self.retriever.ensure(CARDS, CARD_FIELDS)
        self._upsert(cards)
        self._ready.add(CARDS)
        return len(cards)

    def _accepted(self, hits: Sequence[Hit], k: int) -> list[tuple[Flashcard, float]]:
        accepted = {card.id: card for card in self._repo.list("accepted")}
        found: list[tuple[Flashcard, float]] = []
        for hit in hits:
            card = accepted.get(hit.ref_id)
            if card and card.version == hit.fields["version"]:
                found.append((card, hit.score))
        return found[:k]

    def search(self, query: str, k: int = 5) -> list[tuple[Flashcard, float]]:
        """Accepted cards nearest to the clinician's query."""
        self._ensure_cards()
        hits = self.retriever.search(CARDS, query, k * OVERFETCH)
        return self._accepted(hits, k)

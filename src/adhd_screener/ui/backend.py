from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from adhd_screener import contracts
from adhd_screener.app import cards as flows
from adhd_screener.app.bootstrap import Services, build
from adhd_screener.contracts import can_transition
from adhd_screener.knowledge.assistant import (
    MAX_COMPLETION_TOKENS,
    AssistantReply,
    FlashcardAssistant,
)
from adhd_screener.ui.flashcards import (
    VIEW_STATUS,
    Flashcard,
    FlashcardStatus,
    Proposal,
)

Flow = Callable[..., object]
ACTOR = "clinician"  # until identity exists (P4)
STALE_CARD = "Ta fiszka zmieniła się w międzyczasie; lista została odświeżona."
STALE_LIST = "Nie ma już oczekujących fiszek; lista została odświeżona."
CARD_STATUS: dict[FlashcardStatus, contracts.CardStatus] = {
    view: status for status, view in VIEW_STATUS.items()
}


@dataclass(frozen=True)
class ExtractionResult:
    flashcards: list[Flashcard]
    error: str | None = None


class Backend:
    """The Studio's view of the services: cards are read from the repository
    and every write goes through `app.cards`."""

    def __init__(self, services: Services | None = None) -> None:
        self._services = services or build()
        self.assistant = FlashcardAssistant(
            self._services.llm,
            max_completion_tokens=MAX_COMPLETION_TOKENS,
            disable_thinking=self._services.disable_thinking,
        )

    def _view(self, card: contracts.Flashcard) -> Flashcard:
        history = self._services.cards.history(card.id)
        edited = any(e.kind in ("edited", "new_version") for e in history)
        return Flashcard.from_contract(card, edited=edited)

    def cards(self) -> list[Flashcard]:
        return [self._view(c) for c in self._services.cards.list()]

    def extract(self, path: Path) -> ExtractionResult:
        document = self._services.ingestor.ingest(path)
        cards = self._services.extractor.extract(document)
        saved = flows.save_extraction(self._services, document, cards, actor=ACTOR)
        return ExtractionResult([self._view(c) for c in saved])

    def _change(
        self, card_id: str, status: contracts.CardStatus, flow: Flow
    ) -> str | None:
        """None when done; a warning when the card changed or is gone."""
        try:
            current = self._services.cards.get(card_id).status
            if not can_transition(current, status):
                return STALE_CARD
            flow(self._services, card_id, actor=ACTOR)
        except KeyError:  # erased from another process after the page showed it
            return STALE_CARD
        return None

    def set_status(self, card_id: str, status: FlashcardStatus) -> str | None:
        """None when done; a warning when the card changed since the page showed it."""
        flow = {
            "staged": flows.restore_card,
            "accepted": flows.accept_card,
            "deleted": flows.reject_card,
            "withdrawn": flows.withdraw_card,
        }[status]
        return self._change(card_id, CARD_STATUS[status], flow)

    def withdraw(self, card_id: str) -> str | None:
        return self.set_status(card_id, "withdrawn")

    def reindex(self) -> int:
        """Index every accepted card again; returns how many."""
        return self._services.index.reindex_all()

    def accept_all(self, ids: Sequence[str]) -> str | None:
        """Accept the proposed cards among `ids`; a warning when one changed or
        none is left."""
        proposed = [c for c in self._services.cards.list("proposed") if c.id in ids]
        stale = [self.set_status(card.id, "accepted") for card in proposed]
        return STALE_LIST if not proposed or any(stale) else None

    def reply(self, card_id: str, request: str) -> AssistantReply:
        try:
            card = self._services.cards.get(card_id)
        except KeyError:
            return AssistantReply(STALE_CARD)
        return self.assistant.reply(card, request)

    def apply(self, proposal: Proposal) -> bool:
        try:
            return flows.apply_proposal(self._services, proposal, actor=ACTOR)
        except KeyError:  # the card is gone: the proposal is stale
            return False

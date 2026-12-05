from collections.abc import Sequence

from adhd_screener.app.bootstrap import Services
from adhd_screener.contracts import (
    Document,
    Flashcard,
)
from adhd_screener.knowledge import assistant
from adhd_screener.knowledge.assistant import Proposal
from adhd_screener.screening.matching import EXAMPLE_DECISIONS, card_decision


def save_extraction(
    services: Services, document: Document, cards: Sequence[Flashcard], *, actor: str
) -> list[Flashcard]:
    """Store a finished extraction; merged cards come back once, in order."""
    saved = services.cards.save_extraction(document, cards, actor=actor)
    return list({card.id: card for card in saved}.values())


def accept_card(services: Services, card_id: str, *, actor: str) -> Flashcard:
    services.index.index(services.cards.get(card_id))
    card = services.cards.set_status(card_id, "accepted", actor=actor)
    _enqueue_examples(services, card)
    return card


def _enqueue_examples(services: Services, card: Flashcard) -> None:
    """Only cards the LLM sees get examples; for the others the job would do nothing."""
    if card_decision(card) in EXAMPLE_DECISIONS:
        services.jobs.enqueue("examples", {"card_id": card.id})


def reject_card(services: Services, card_id: str, *, actor: str) -> Flashcard:
    return services.cards.set_status(card_id, "rejected", actor=actor)


def restore_card(services: Services, card_id: str, *, actor: str) -> Flashcard:
    return services.cards.set_status(card_id, "proposed", actor=actor)


def _forget_examples(services: Services, card_ids: Sequence[str]) -> None:
    ids = set(card_ids)
    eids = [e.id for e in services.examples.list() if e.card_id in ids]
    if eids:
        services.example_index.forget(eids)


def withdraw_card(services: Services, card_id: str, *, actor: str) -> Flashcard:
    """The clinician withdraws an accepted card; it leaves the index."""
    card = services.cards.set_status(card_id, "withdrawn", actor=actor)
    services.index.forget([card_id])
    _forget_examples(services, [card_id])
    return card


def withdraw_document(services: Services, doc_id: str, *, actor: str) -> list[str]:
    """Withdraw a document; the cards it leaves without a source leave the index."""
    withdrawn = services.cards.withdraw_document(doc_id, actor=actor)
    services.index.forget(withdrawn)
    _forget_examples(services, withdrawn)
    return withdrawn


def erase_document(services: Services, doc_id: str) -> list[str]:
    """Hard delete (GDPR). The sqlite repository deletes the sqlite-vec card
    vectors in its own transaction; `forget` covers the other stores."""
    examples = services.examples.list()
    affected = services.cards.erase_document(doc_id)
    services.index.forget(affected)
    hit = set(affected)
    services.example_index.forget([e.id for e in examples if e.card_id in hit])
    return affected


def approve_edit(
    services: Services, card_id: str, *, description: str, actor: str
) -> Flashcard:
    """The clinician approved an edit of an accepted card: its next version."""
    card = services.cards.new_version(card_id, description=description, actor=actor)
    services.index.index(card)
    _enqueue_examples(services, card)
    return card


def apply_proposal(services: Services, proposal: Proposal, *, actor: str) -> bool:
    """Apply a proposal the clinician approved; False when it no longer applies
    (also when the description changed after the proposal was made)."""
    if proposal.new_version:
        card = services.cards.get(proposal.flashcard_id)
        stale = card.description != proposal.before
        if card.status != "accepted" or stale or not proposal.changes_description:
            return False
        approve_edit(services, card.id, description=proposal.after, actor=actor)
        return True
    return assistant.apply_proposal(services.cards, proposal, actor=actor)

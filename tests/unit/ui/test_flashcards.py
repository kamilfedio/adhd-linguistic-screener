import pytest

from adhd_screener.schemas import FlashcardSchema
from adhd_screener.ui.components import flashcard_card
from adhd_screener.ui.flashcards import (
    Flashcard,
    FlashcardStatus,
    Proposal,
    accept_all_staged,
    apply_proposal,
    count_by_status,
    filter_flashcards,
    merge_new_flashcards,
    set_status,
    unique_flashcard_id,
)

pytestmark = pytest.mark.unit


def _card(card_id: str, status: FlashcardStatus = "staged") -> Flashcard:
    return Flashcard(
        id=card_id,
        description=f"opis {card_id}",
        source_fragment="źródło",
        status=status,
    )


def sample_cards() -> list[Flashcard]:
    return [_card("a"), _card("b"), _card("c", "accepted"), _card("d", "deleted")]


SCHEMA = FlashcardSchema(
    feature="powtarzanie słów",
    measure="pętle jednego węzła (L1)",
    direction="more",
    population="adult",
    scope="total_symptoms",
    attention_required=True,
    description="Mierzono pętle.",
    source_fragment="L1 was positively correlated.",
    quotes=["L1 was positively correlated.", "Higher L1 in ADHD."],
    chunk_ids=[1, 4],
    category="discourse_organization",
)


def test_from_schema_keeps_card_fields() -> None:
    card = Flashcard.from_schema(SCHEMA)
    assert card.id == "pętle-jednego-węzła-l1-more-adult"
    assert card.title == "pętle jednego węzła (L1)"
    assert card.section == "fragmenty 2, 5"
    assert card.attention_required
    assert card.status == "staged"


def test_flashcard_card_shows_facts_badge_and_other_quotes() -> None:
    html = flashcard_card(Flashcard.from_schema(SCHEMA))
    assert "↑ więcej" in html
    assert "nasilenie objawów" in html
    assert "discourse_organization" in html
    assert "Wymaga uwagi" in html
    assert "Inne zdania ze źródła · 1" in html


def test_flashcard_card_escapes_user_text() -> None:
    card = Flashcard(
        id="x", description="<script>alert(1)</script>", source_fragment="a&b"
    )
    html = flashcard_card(card)
    assert "<script>" not in html
    assert "a&amp;b" in html


def test_status_transitions_and_counts() -> None:
    cards = sample_cards()
    assert count_by_status(cards) == {
        "all": 4,
        "staged": 2,
        "accepted": 1,
        "deleted": 1,
    }
    cards = accept_all_staged(cards)
    assert count_by_status(cards)["staged"] == 0
    cards = set_status(cards, "a", "deleted")
    assert [c.id for c in filter_flashcards(cards, "deleted")] == ["a", "d"]


def test_merge_new_flashcards_skips_known_ids() -> None:
    cards = sample_cards()
    assert merge_new_flashcards(cards, cards[:2]) == cards


def test_apply_proposal_edits_staged_description() -> None:
    card = apply_proposal(sample_cards(), Proposal("a", "opis a", "nowy opis"))[0]
    assert (card.description, card.edited, card.status) == ("nowy opis", True, "staged")


@pytest.mark.parametrize("card_id", ["c", "d"])
def test_apply_proposal_never_edits_accepted_or_deleted(card_id: str) -> None:
    cards = sample_cards()
    assert apply_proposal(cards, Proposal(card_id, "x", "nowy")) == cards


def test_apply_delete_proposal_only_deletes_staged() -> None:
    cards = sample_cards()
    proposal = Proposal("a", "", "", delete_flashcards=cards[:3])
    out = {c.id: c.status for c in apply_proposal(cards, proposal)}
    assert out == {"a": "deleted", "b": "deleted", "c": "accepted", "d": "deleted"}


def test_apply_new_flashcard_appends_with_unique_id() -> None:
    new = Flashcard("a", "opis", "komentarz", origin="manual")
    out = apply_proposal(sample_cards(), Proposal("a", "", "", new_flashcard=new))
    assert [c.id for c in out] == ["a", "b", "c", "d", "a-2"]


def test_new_flashcard_and_delete_count_as_changes() -> None:
    assert Proposal("a", "", "", delete_flashcards=[_card("a")]).has_changes
    assert Proposal("a", "", "", new_flashcard=_card("a")).has_changes


def test_unique_flashcard_id_slugifies() -> None:
    assert unique_flashcard_id("  Moja Fiszka! ", []) == "moja-fiszka"
    assert unique_flashcard_id("", []) == "nowa-fiszka"
    assert unique_flashcard_id("a", sample_cards()) == "a-2"

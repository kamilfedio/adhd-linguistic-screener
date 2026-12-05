from pathlib import Path

import pytest

from adhd_screener.app import cards as flows
from adhd_screener.app.bootstrap import sqlite_repo
from adhd_screener.contracts import CardStatus
from adhd_screener.infra.sqlite_repo import SqliteKnowledgeRepo
from adhd_screener.knowledge.assistant import (
    FALLBACK_TEXT,
    MAX_COMPLETION_TOKENS,
    UNPARSABLE_TEXT,
    FlashcardAssistant,
    Proposal,
    apply_proposal,
)
from adhd_screener.llm import CompletionError
from adhd_screener.ui.backend import Backend
from tests.fakes import ScriptedLLM, contract_card, make_services

pytestmark = pytest.mark.unit

CARD = contract_card("r", description="stara")
CARDS = [CARD, contract_card("done", status="accepted")]


def FakeLLM(response: str | Exception) -> ScriptedLLM:  # noqa: N802
    return ScriptedLLM(default=response)


def repo_with_sample_cards(tmp_path: Path) -> SqliteKnowledgeRepo:
    repo = sqlite_repo(tmp_path / "app.db")
    statuses: dict[str, CardStatus] = {
        "a": "proposed",
        "b": "proposed",
        "c": "accepted",
        "d": "rejected",
    }
    for card_id, status in statuses.items():
        repo.add(contract_card(card_id, status=status), actor="test")
    return repo


def test_reply_requests_room_for_thinking() -> None:
    llm = FakeLLM('{"message":"ok","description":""}')
    FlashcardAssistant(llm).reply(CARD, "?")
    assert llm.calls[-1]["max_completion_tokens"] == MAX_COMPLETION_TOKENS


def test_reply_proposes_new_description() -> None:
    llm = FakeLLM('```json\n{"message":"Proponuję","description":"nowa"}\n```')
    reply = FlashcardAssistant(llm).reply(CARD, "zaostrz")
    assert reply.text == "Proponuję"
    assert reply.proposal is not None
    assert (reply.proposal.before, reply.proposal.after) == ("stara", "nowa")
    assert reply.proposal.new_version is False


def test_reply_on_an_accepted_card_proposes_a_new_version() -> None:
    llm = FakeLLM('{"message":"Proponuję","description":"nowa"}')
    reply = FlashcardAssistant(llm).reply(CARDS[1], "zaostrz")
    assert reply.proposal is not None
    assert reply.proposal.new_version is True


def test_reply_without_change_has_no_proposal() -> None:
    llm = FakeLLM('{"message":"nic do zmiany","description":"stara"}')
    assert FlashcardAssistant(llm).reply(CARD, "?").proposal is None


@pytest.mark.parametrize(
    ("response", "expected"),
    [("not json", UNPARSABLE_TEXT), (CompletionError("down"), FALLBACK_TEXT)],
)
def test_reply_falls_back_on_bad_llm_output(
    response: str | Exception, expected: str
) -> None:
    reply = FlashcardAssistant(FakeLLM(response)).reply(CARD, "?")
    assert (reply.text, reply.proposal) == (expected, None)


def test_apply_proposal_edits_staged_description(tmp_path: Path) -> None:
    repo = repo_with_sample_cards(tmp_path)
    assert apply_proposal(repo, Proposal("a", "opis a", "nowy opis"), actor="t")
    card = repo.get("a")
    assert (card.description, card.version, card.status) == ("nowy opis", 1, "proposed")
    assert repo.history("a")[-1].kind == "edited"


@pytest.mark.parametrize("card_id", ["c", "d"])
def test_apply_proposal_never_edits_accepted_or_deleted(
    card_id: str, tmp_path: Path
) -> None:
    repo = repo_with_sample_cards(tmp_path)
    before = (repo.versions(card_id), repo.history(card_id))
    assert not apply_proposal(repo, Proposal(card_id, "x", "nowy"), actor="t")
    assert (repo.versions(card_id), repo.history(card_id)) == before


def accepted_card_backend(reply: str) -> Backend:
    services = make_services(FakeLLM(reply))
    services.cards.add(contract_card("c", status="accepted"), actor="seed")
    return Backend(services)


def test_an_unapproved_proposal_changes_nothing() -> None:
    services = make_services(FakeLLM('{"message":"Proponuję","description":"nowa"}'))
    services.cards.add(contract_card("c", status="accepted"), actor="seed")
    before = (services.cards.versions("c"), services.cards.history("c"))

    reply = Backend(services).reply("c", "zaostrz")

    assert reply.proposal is not None
    assert reply.proposal.new_version
    assert (services.cards.versions("c"), services.cards.history("c")) == before
    assert services.cards.get("c").description == "opis c"


def test_an_approved_edit_of_an_accepted_card_is_its_next_version() -> None:
    services = make_services(FakeLLM('{"message":"Proponuję","description":"nowa"}'))
    services.cards.add(contract_card("c", status="accepted"), actor="seed")
    backend = Backend(services)
    reply = backend.reply("c", "zaostrz")
    assert reply.proposal is not None

    assert backend.apply(reply.proposal)

    v1, v2 = services.cards.versions("c")
    assert (v1.version, v1.description) == (1, "opis c")
    assert (v2.version, v2.description, v2.status) == (2, "nowa", "accepted")
    event = services.cards.history("c")[-1]
    assert (event.kind, event.version, event.actor) == ("new_version", 2, "clinician")
    assert backend.cards()[0].edited


def test_an_edit_meant_for_a_proposed_card_never_makes_a_version() -> None:
    services = make_services()
    services.cards.add(contract_card("c", status="accepted"), actor="seed")
    proposal = Proposal("c", "opis c", "nowa")  # proposed for a then-proposed card
    assert not flows.apply_proposal(services, proposal, actor="t")
    assert len(services.cards.versions("c")) == 1


def test_a_stale_edit_of_a_proposed_card_applies_nothing(tmp_path: Path) -> None:
    repo = repo_with_sample_cards(tmp_path)
    proposal = Proposal("a", "opis a", "propozycja")
    repo.update_proposal("a", description="nowsza edycja", actor="t")
    before = repo.history("a")
    assert not apply_proposal(repo, proposal, actor="t")
    assert repo.get("a").description == "nowsza edycja"
    assert repo.history("a") == before


def test_a_stale_new_version_proposal_applies_nothing() -> None:
    services = make_services()
    services.cards.add(contract_card("c", status="accepted"), actor="seed")
    proposal = Proposal("c", "opis c", "propozycja", new_version=True)
    flows.approve_edit(services, "c", description="nowsza wersja", actor="t")
    assert not flows.apply_proposal(services, proposal, actor="t")
    assert [v.description for v in services.cards.versions("c")] == [
        "opis c",
        "nowsza wersja",
    ]

"""The card index through the app flows, on the memory repo and the SQLite repo
(both with sqlite-vec)."""

import dataclasses
import runpy
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from adhd_screener.app import cards as flows
from adhd_screener.app.bootstrap import Services, sqlite_repo
from adhd_screener.config import ROOT
from adhd_screener.contracts import Document, Flashcard
from adhd_screener.contracts.retrieval import CARDS
from adhd_screener.infra.sqlite import Database
from adhd_screener.infra.sqlite_vec import SqliteVecStore
from adhd_screener.knowledge import CardIndex, Retriever
from tests.fakes import HashEmbedder, contract_card, make_services

pytestmark = pytest.mark.unit

DOC = Document(id="d1", title="T", source="t.md", text="")


@pytest.fixture
def services() -> Services:
    return make_services()


def indexed(services: Services) -> dict[str, int | str]:
    """Every stored card vector and its version, unchecked by the repository."""
    hits = services.index.retriever.search(CARDS, "cokolwiek", 100)
    return {h.ref_id: h.fields["version"] for h in hits}


def card(card_id: str, text: str = "", **update: str) -> Flashcard:
    return contract_card(card_id, description=text).model_copy(update=update)


def accepted(services: Services, *cards: Flashcard) -> None:
    for c in cards:
        services.cards.add(c, actor="seed")
        flows.accept_card(services, c.id, actor="dr")


def ids(found: list[tuple[Flashcard, float]]) -> list[str]:
    return [c.id for c, _ in found]


def test_accepting_a_card_indexes_it(services: Services) -> None:
    services.cards.add(card("a"), actor="seed")
    assert indexed(services) == {}
    flows.accept_card(services, "a", actor="dr")
    assert indexed(services) == {"a": 1}


def test_an_approved_edit_leaves_only_the_new_version(services: Services) -> None:
    accepted(services, card("a", "pętle jednego węzła"))
    flows.approve_edit(services, "a", description="nowy opis pętli", actor="dr")
    assert indexed(services) == {"a": 2}
    ((found, _),) = services.index.search("nowy opis pętli", k=1)
    assert (found.id, found.version) == ("a", 2)


def test_withdrawing_a_card_removes_its_vector(services: Services) -> None:
    accepted(services, card("a"), card("b"))
    flows.withdraw_card(services, "a", actor="dr")
    assert indexed(services) == {"b": 1}


def test_withdrawing_a_document_removes_its_cards(services: Services) -> None:
    flows.save_extraction(services, DOC, [card("a")], actor="dr")
    flows.accept_card(services, "a", actor="dr")
    assert flows.withdraw_document(services, "d1", actor="system") == ["a"]
    assert indexed(services) == {}


def test_erasing_a_document_removes_its_cards(services: Services) -> None:
    flows.save_extraction(services, DOC, [card("a")], actor="dr")
    flows.accept_card(services, "a", actor="dr")
    assert flows.erase_document(services, "d1") == ["a"]
    assert indexed(services) == {}


def test_search_returns_accepted_cards_only(services: Services) -> None:
    accepted(services, card("a", "pętle jednego węzła"))
    services.cards.add(card("b", "pętle jednego węzła u dzieci"), actor="seed")
    services.index.index(services.cards.get("b"))  # a vector the flows never write
    assert ids(services.index.search("pętle jednego węzła")) == ["a"]


def test_a_stale_vector_is_never_returned(services: Services) -> None:
    accepted(services, card("a", "pętle jednego węzła"), card("b", "pętle węzła"))
    services.cards.new_version("a", description="pętle", actor="dr")  # no re-index
    services.cards.set_status("b", "withdrawn", actor="dr")  # no forget
    assert set(indexed(services)) == {"a", "b"}
    assert services.index.search("pętle jednego węzła") == []


def test_reindex_all_backfills_the_accepted_cards_once(services: Services) -> None:
    services.cards.add(card("a", "pętle", status="accepted"), actor="seed")
    services.cards.add(card("b", "spójność", status="accepted"), actor="seed")
    services.cards.add(card("c", "pętle"), actor="seed")  # proposed
    assert indexed(services) == {}

    assert services.index.reindex_all() == 2
    assert indexed(services) == {"a": 1, "b": 1}
    first = services.index.search("pętle")
    assert services.index.reindex_all() == 2
    assert indexed(services) == {"a": 1, "b": 1}
    again = services.index.search("pętle")
    assert ids(again) == ids(first) == ["a", "b"]
    assert [s for _, s in again] == pytest.approx([s for _, s in first], abs=1e-6)


def test_the_first_use_backfills_cards_accepted_without_a_vector(
    services: Services,
) -> None:
    services.cards.add(card("a", "pętle", status="accepted"), actor="seed")
    assert indexed(services) == {}
    assert ids(services.index.search("pętle")) == ["a"]  # no reindex_all call


class BrokenEmbedder(HashEmbedder):
    def embed(self, texts: Sequence[str], *, query: bool = False) -> np.ndarray:
        raise RuntimeError("model unavailable")


def test_a_failed_embedding_leaves_the_card_proposed(tmp_path: Path) -> None:
    services = make_services()
    store = SqliteVecStore(Database(tmp_path / "broken.db"))
    index = CardIndex(Retriever(BrokenEmbedder(), store), services.cards)
    services = dataclasses.replace(services, index=index)
    services.cards.add(card("a"), actor="seed")
    with pytest.raises(RuntimeError, match="unavailable"):
        flows.accept_card(services, "a", actor="dr")
    assert services.cards.get("a").status == "proposed"


def test_the_reindex_tool_indexes_the_accepted_cards(tmp_path: Path) -> None:
    db = tmp_path / "app.db"
    repo = sqlite_repo(db)
    repo.add(card("a", status="accepted"), actor="seed")
    repo.add(card("b"), actor="seed")
    tool = runpy.run_path(str(ROOT / "tools" / "reindex_cards.py"))
    main = cast(Callable[[list[str]], None], tool["main"])

    main(["--db", str(db)])

    rows = Database(db).conn.execute("SELECT table_name, ref_id FROM embedding_map")
    assert rows.fetchall() == [("cards__hash_1", "a")]

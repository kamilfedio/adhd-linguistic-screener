"""The `FlashcardRepo` contract, on the SQLite repository."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from itertools import count
from pathlib import Path

import pytest

from adhd_screener.app.bootstrap import sqlite_repo
from adhd_screener.contracts import Document, DocumentInfo, Flashcard, Provenance
from adhd_screener.infra.sqlite import Database
from adhd_screener.knowledge import FlashcardRepo

pytestmark = pytest.mark.unit

PROVENANCE = Provenance(extractor="labeling/1", model="fake", prompt_hash="ab")
DOC_A = Document(id="doc-a", title="Coelho", source="coelho.md", text="A.")
DOC_B = Document(id="doc-b", title="Kim", source="kim.md", text="B.")
TABLES = ("documents", "cards", "card_versions", "card_sources", "card_events")


def card(
    card_id: str,
    metric_id: str = "L1",
    *,
    direction: str = "more",
    quotes: tuple[str, ...] = ("Quote one.",),
    status: str = "proposed",
) -> Flashcard:
    return Flashcard.model_validate(
        {
            "id": card_id,
            "status": status,
            "feature": "powtarzanie",
            "measure": f"miara ({metric_id})",
            "direction": direction,
            "population": "adult",
            "description": f"Opis {metric_id}.",
            "quotes": quotes,
            "metric_id": metric_id,
            "provenance": PROVENANCE,
        }
    )


def clock() -> Callable[[], datetime]:
    ticks = count()
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return lambda: start + timedelta(seconds=next(ticks))


type Factory = Callable[[], FlashcardRepo]


@pytest.fixture
def make_repo(tmp_path: Path) -> Factory:
    """Repeated calls give a repository on the same store (a reopened file DB)."""
    tick = clock()
    return lambda: sqlite_repo(tmp_path / "app.db", clock=tick)


@pytest.fixture
def repo(make_repo: Factory) -> FlashcardRepo:
    return make_repo()


def documents(repo: FlashcardRepo) -> list[DocumentInfo]:
    return repo.documents.list()  # pyright: ignore[reportAttributeAccessIssue]


def test_save_extraction_stores_the_document_and_proposed_cards(
    repo: FlashcardRepo,
) -> None:
    saved = repo.save_extraction(DOC_A, [card("c1"), card("c2", "LSC")], actor="dr")
    assert [c.id for c in saved] == ["c1", "c2"]
    assert [c.id for c in repo.list()] == ["c1", "c2"]
    first = repo.get("c1")
    assert (first.status, first.version) == ("proposed", 1)
    assert (first.source_doc_ids, first.quotes) == (("doc-a",), ("Quote one.",))
    assert first.provenance == PROVENANCE
    (doc,) = documents(repo)
    assert (doc.id, doc.title, doc.status) == ("doc-a", "Coelho", "active")
    assert [(e.kind, e.to_status, e.actor) for e in repo.history("c1")] == [
        ("created", "proposed", "dr")
    ]


def test_a_bad_card_rolls_back_the_whole_save(repo: FlashcardRepo) -> None:
    # The same id with another merge key fails after the document and c1 are written.
    bad = [card("c1"), card("c2", "LSC"), card("c1", "MATTR")]
    with pytest.raises(ValueError, match="c1"):
        repo.save_extraction(DOC_A, bad, actor="dr")
    assert repo.list() == []
    assert documents(repo) == []


def test_resaving_a_document_adds_nothing(repo: FlashcardRepo) -> None:
    repo.save_extraction(DOC_A, [card("c1")], actor="dr")
    again = repo.save_extraction(DOC_A, [card("c1")], actor="dr")
    assert [c.id for c in again] == ["c1"]
    assert len(repo.list()) == 1
    assert len(repo.sources("c1")) == 1
    assert len(repo.history("c1")) == 1


def test_a_card_from_another_document_becomes_a_source(repo: FlashcardRepo) -> None:
    repo.save_extraction(DOC_A, [card("c1")], actor="dr")
    (merged,) = repo.save_extraction(
        DOC_B, [card("other-id", "l1", quotes=("Quote two.",))], actor="dr"
    )
    assert merged.id == "c1"
    assert [c.id for c in repo.list()] == ["c1"]
    assert merged.source_doc_ids == ("doc-a", "doc-b")
    assert merged.quotes == ("Quote one.", "Quote two.")
    assert [e.kind for e in repo.history("c1")] == ["created", "source_added"]


def test_the_other_direction_is_another_card(repo: FlashcardRepo) -> None:
    repo.save_extraction(DOC_A, [card("c1")], actor="dr")
    repo.save_extraction(DOC_B, [card("c2", direction="less")], actor="dr")
    assert [c.id for c in repo.list()] == ["c1", "c2"]


def test_a_rejected_card_stays_rejected_when_merged(repo: FlashcardRepo) -> None:
    repo.save_extraction(DOC_A, [card("c1")], actor="dr")
    repo.set_status("c1", "rejected", actor="dr")
    (merged,) = repo.save_extraction(DOC_B, [card("c9")], actor="dr")
    assert (merged.id, merged.status) == ("c1", "rejected")


def test_saving_a_withdrawn_document_is_refused(repo: FlashcardRepo) -> None:
    repo.save_extraction(DOC_A, [card("c1")], actor="dr")
    repo.withdraw_document("doc-a", actor="system")
    with pytest.raises(ValueError, match="withdrawn"):
        repo.save_extraction(DOC_A, [card("c1")], actor="dr")


def test_transitions_follow_the_table_and_log_events(repo: FlashcardRepo) -> None:
    repo.save_extraction(DOC_A, [card("c1"), card("c2", "LSC")], actor="dr")
    assert repo.set_status("c1", "accepted", actor="dr", note="ok").status == (
        "accepted"
    )
    repo.set_status("c2", "rejected", actor="dr")
    repo.set_status("c2", "proposed", actor="dr")
    for old, new in [("c1", "proposed"), ("c1", "rejected"), ("c2", "withdrawn")]:
        with pytest.raises(ValueError, match="cannot"):
            repo.set_status(old, new, actor="dr")  # pyright: ignore[reportArgumentType]
    assert repo.set_status("c1", "withdrawn", actor="dr").status == "withdrawn"
    events = [(e.kind, e.from_status, e.to_status, e.note) for e in repo.history("c1")]
    assert events == [
        ("created", None, "proposed", ""),
        ("status", "proposed", "accepted", "ok"),
        ("status", "accepted", "withdrawn", ""),
    ]
    assert [e.at for e in repo.history("c1")] == sorted(
        e.at for e in repo.history("c1")
    )


def test_update_proposal_keeps_the_version(repo: FlashcardRepo) -> None:
    repo.save_extraction(DOC_A, [card("c1")], actor="dr")
    edited = repo.update_proposal("c1", description="Nowy opis.", actor="dr")
    assert (edited.version, edited.description) == (1, "Nowy opis.")
    assert len(repo.versions("c1")) == 1
    assert repo.history("c1")[-1].kind == "edited"
    repo.set_status("c1", "accepted", actor="dr")
    with pytest.raises(ValueError, match="proposed"):
        repo.update_proposal("c1", description="Inny.", actor="dr")


def test_new_version_keeps_the_old_one_readable(repo: FlashcardRepo) -> None:
    repo.save_extraction(DOC_A, [card("c1")], actor="dr")
    with pytest.raises(ValueError, match="accepted"):
        repo.new_version("c1", description="v2", actor="dr")
    repo.set_status("c1", "accepted", actor="dr")
    v2 = repo.new_version("c1", description="Opis v2.", actor="dr")
    assert (v2.version, v2.status, v2.description) == (2, "accepted", "Opis v2.")
    assert repo.get("c1") == v2
    v1 = repo.get("c1", 1)
    assert (v1.version, v1.description) == (1, "Opis L1.")
    assert [v.version for v in repo.versions("c1")] == [1, 2]
    last = repo.history("c1")[-1]
    assert (last.kind, last.version, last.actor) == ("new_version", 2, "dr")


def test_add_stores_a_card_with_or_without_a_document(repo: FlashcardRepo) -> None:
    plain = repo.add(card("m1", quotes=("Prośba lekarza.",)), actor="dr")
    assert (plain.status, plain.source_doc_ids, plain.quotes) == (
        "proposed",
        (),
        ("Prośba lekarza.",),
    )
    seed_doc = DocumentInfo(
        id="doc-s", title="Seed", source="seed.md", added_at=datetime(2026, 1, 1)
    )
    seeded = repo.add(
        card("s1", "LSC", status="accepted"), actor="seed", document=seed_doc
    )
    assert (seeded.status, seeded.source_doc_ids) == ("accepted", ("doc-s",))
    assert [d.id for d in documents(repo)] == ["doc-s"]
    with pytest.raises(ValueError, match="exists"):
        repo.add(card("s1", "LSC"), actor="seed")
    assert [c.id for c in repo.list("accepted")] == ["s1"]


def test_unknown_ids_raise_key_error(repo: FlashcardRepo) -> None:
    with pytest.raises(KeyError):
        repo.get("nope")


def test_reads_survive_reopening_the_store(make_repo: Factory) -> None:
    first = make_repo()
    first.save_extraction(DOC_A, [card("c1"), card("c2", "LSC")], actor="dr")
    first.set_status("c1", "accepted", actor="dr")
    first.new_version("c1", description="Opis v2.", actor="dr")
    again = make_repo()
    assert again.list() == first.list()
    assert again.versions("c1") == first.versions("c1")
    assert again.history("c1") == first.history("c1")
    assert again.sources("c1") == first.sources("c1")


# Withdrawal and erasure (P3.4)


def two_documents(repo: FlashcardRepo) -> None:
    """c1 from both documents, c2 only from A, m1 without a document."""
    repo.save_extraction(DOC_A, [card("c1"), card("c2", "LSC")], actor="dr")
    repo.save_extraction(DOC_B, [card("x", quotes=("Quote two.",))], actor="dr")
    repo.set_status("c2", "accepted", actor="dr")
    repo.add(card("m1", "MATTR", quotes=("Prośba.",)), actor="dr")


def test_withdrawal_keeps_a_card_with_another_source(repo: FlashcardRepo) -> None:
    two_documents(repo)
    assert repo.withdraw_document("doc-a", actor="system") == ["c2"]
    c1, c2, m1 = repo.list()
    assert (c1.status, c1.source_doc_ids, c1.quotes) == (
        "proposed",
        ("doc-b",),
        ("Quote two.",),
    )
    assert (c2.status, c2.source_doc_ids, c2.quotes) == ("withdrawn", (), ())
    assert m1.status == "proposed"
    assert [s.active for s in repo.sources("c1")] == [False, True]
    assert [(e.kind, e.to_status, e.actor) for e in repo.history("c2")][-2:] == [
        ("source_withdrawn", None, "system"),
        ("status", "withdrawn", "system"),
    ]
    assert len(repo.versions("c2")) == 1  # withdrawal makes no version
    assert repo.withdraw_document("doc-a", actor="system") == []
    assert [d.status for d in documents(repo)] == ["withdrawn", "active"]
    assert repo.withdraw_document("doc-b", actor="system") == ["c1"]
    assert repo.get("m1").status == "proposed"


def test_withdrawal_of_a_proposed_card_is_a_system_transition(
    repo: FlashcardRepo,
) -> None:
    repo.save_extraction(DOC_A, [card("c1")], actor="dr")
    repo.set_status("c1", "rejected", actor="dr")
    assert repo.withdraw_document("doc-a", actor="system") == ["c1"]
    assert repo.get("c1").status == "withdrawn"


def dump(make_repo: Factory, tmp_path: Path) -> str:
    """Every stored row as text."""
    make_repo()
    conn = Database(tmp_path / "app.db").conn
    return repr([conn.execute(f"SELECT * FROM {t}").fetchall() for t in TABLES])  # noqa: S608


def test_erasure_leaves_no_trace(make_repo: Factory, tmp_path: Path) -> None:
    repo = make_repo()
    two_documents(repo)
    assert repo.erase_document("doc-a") == ["c2"]
    assert [c.id for c in repo.list()] == ["c1", "m1"]
    assert repo.get("c1").quotes == ("Quote two.",)
    assert [s.doc_id for s in repo.sources("c1")] == ["doc-b"]
    assert [d.id for d in documents(repo)] == ["doc-b"]
    with pytest.raises(KeyError):
        repo.get("c2")
    rows = dump(make_repo, tmp_path)
    for gone in ("doc-a", "Coelho", "c2", "Quote one.", "Opis LSC."):
        assert gone not in rows
    assert "Quote two." in rows


def test_erasure_withdraws_a_card_left_without_an_active_source(
    repo: FlashcardRepo,
) -> None:
    repo.save_extraction(DOC_A, [card("c1")], actor="dr")
    repo.save_extraction(DOC_B, [card("x", quotes=("Quote two.",))], actor="dr")
    repo.set_status("c1", "accepted", actor="dr")
    repo.withdraw_document("doc-b", actor="system")
    assert repo.get("c1").status == "accepted"  # doc-a is still active

    assert repo.erase_document("doc-a") == ["c1"]  # withdrawn, not erased

    c1 = repo.get("c1")
    assert (c1.status, c1.source_doc_ids, c1.quotes) == ("withdrawn", (), ())
    last = repo.history("c1")[-1]
    assert (last.kind, last.from_status, last.to_status, last.actor) == (
        "status",
        "accepted",
        "withdrawn",
        "system",
    )

from pathlib import Path

import pytest

from adhd_screener.app import cards as flows
from adhd_screener.app.bootstrap import Services, build
from adhd_screener.config import AdaptersConfig, Config, StorageConfig
from adhd_screener.contracts import Document
from adhd_screener.ui.backend import Backend
from tests.extraction_script import ARTICLE, scripted_llm
from tests.fakes import ScriptedLLM, contract_card, make_services

pytestmark = pytest.mark.unit


def file_services(path: Path) -> Services:
    config = Config(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        adapters=AdaptersConfig(ingestor="plain_text"),
        storage=StorageConfig(db_path=path),
    )
    return build(config, llm=scripted_llm())


def test_an_accepted_card_is_still_accepted_after_a_restart(tmp_path: Path) -> None:
    db = tmp_path / "app.db"
    article = tmp_path / "article.txt"
    article.write_text(ARTICLE, encoding="utf-8")
    backend = Backend(file_services(db))
    extracted = backend.extract(article).flashcards
    assert len(extracted) == 2

    backend.set_status(extracted[0].id, "accepted")

    reopened = Backend(file_services(db)).cards()
    assert [(c.id, c.status) for c in reopened] == [
        (extracted[0].id, "accepted"),
        (extracted[1].id, "staged"),
    ]


def test_save_extraction_twice_adds_nothing_and_returns_each_card_once() -> None:
    services = make_services()
    document = Document(id="d", title="T", source="t.md", text="")
    first = contract_card("x")
    same_key = contract_card("y").model_copy(update={"measure": first.measure})

    saved = flows.save_extraction(services, document, [first, same_key], actor="t")
    again = flows.save_extraction(services, document, [first], actor="t")

    assert [c.id for c in saved] == ["x"]
    assert [c.id for c in again] == ["x"]
    assert [c.id for c in services.cards.list()] == ["x"]


def test_the_flows_log_the_actor() -> None:
    services = make_services()
    services.cards.add(contract_card("a"), actor="seed")

    flows.reject_card(services, "a", actor="clinician")
    flows.restore_card(services, "a", actor="clinician")
    flows.accept_card(services, "a", actor="clinician")

    events = services.cards.history("a")[1:]
    assert [(e.to_status, e.actor) for e in events] == [
        ("rejected", "clinician"),
        ("proposed", "clinician"),
        ("accepted", "clinician"),
    ]


def test_approve_edit_needs_an_accepted_card() -> None:
    services = make_services(ScriptedLLM())
    services.cards.add(contract_card("a"), actor="seed")
    with pytest.raises(ValueError, match="accepted"):
        flows.approve_edit(services, "a", description="nowy", actor="clinician")

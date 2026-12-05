import json
import runpy
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest

from adhd_screener.app import cards as flows
from adhd_screener.app.bootstrap import Services, build
from adhd_screener.config import ROOT, AdaptersConfig, Config, StorageConfig
from adhd_screener.contracts import Document, Example, Flashcard
from adhd_screener.contracts.retrieval import JUDGE_EXAMPLES
from adhd_screener.infra.sqlite import Database
from adhd_screener.infra.sqlite_examples import SqliteExamples
from tests.fakes import HashEmbedder, ScriptedLLM, contract_card

pytestmark = pytest.mark.unit


@pytest.fixture
def services(tmp_path: Path) -> Services:
    config = Config(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        adapters=AdaptersConfig(ingestor="plain_text"),
        storage=StorageConfig(db_path=tmp_path / "app.db"),
    )
    return build(config, llm=ScriptedLLM(), embedder=HashEmbedder())


def example(example_id: str, **fields: object) -> Example:
    return Example.model_validate(
        {"id": example_id, "text": "tak tak no", "label": "present", **fields}
    )


def add(services: Services, *examples: Example) -> None:
    for e in examples:
        services.examples.add(e)
        services.example_index.index(e)


def ids(
    services: Services, metric_key: str | None = None, card: Flashcard | None = None
) -> list[str]:
    found = services.example_index.snippets("tak tak", metric_key=metric_key, card=card)
    return [s.id for s in found]


def test_the_repo_stores_lists_and_sets_the_status(tmp_path: Path) -> None:
    repo = SqliteExamples(Database(tmp_path / "app.db"))
    repo.add(example("a", metric_key="repetitions_per100"))
    repo.add(example("b", status="accepted"))
    assert repo.get("a") == example("a", metric_key="repetitions_per100")
    assert [e.id for e in repo.list()] == ["a", "b"]
    assert [e.id for e in repo.list("accepted")] == ["b"]
    assert repo.set_status("a", "rejected").status == "rejected"
    with pytest.raises(KeyError):
        repo.get("zz")


def test_snippets_by_measure_are_accepted_only(services: Services) -> None:
    key = "repetitions_per100"
    add(
        services,
        example("a", metric_key=key, status="accepted"),
        example("b", metric_key=key),
        example("c", metric_key="disfluencies_per100", status="accepted"),
    )
    assert ids(services, metric_key=key) == ["a"]


def test_snippets_by_card_are_of_its_current_version(services: Services) -> None:
    services.cards.add(contract_card("k", status="accepted"), actor="seed")
    add(services, example("v1", card_id="k", card_version=1, status="accepted"))
    card = services.cards.new_version("k", description="nowy", actor="dr")
    add(services, example("v2", card_id="k", card_version=2, status="accepted"))
    assert ids(services, card=card) == ["v2"]
    assert ids(services, metric_key="repetitions_per100") == []


def test_an_empty_source_gives_no_snippets(services: Services) -> None:
    assert ids(services, metric_key="repetitions_per100") == []


def test_erasing_a_document_drops_its_card_examples(services: Services) -> None:
    doc = Document(id="d1", title="T", source="t.md", text="")
    flows.save_extraction(services, doc, [contract_card("k")], actor="dr")
    add(services, example("e", card_id="k", card_version=1, status="accepted"))
    flows.erase_document(services, "d1")
    assert services.examples.list() == []
    assert services.example_index.retriever.search(JUDGE_EXAMPLES, "tak", 5) == []


def test_withdrawing_a_document_forgets_its_card_examples(services: Services) -> None:
    doc = Document(id="d1", title="T", source="t.md", text="")
    flows.save_extraction(services, doc, [contract_card("k")], actor="dr")
    flows.accept_card(services, "k", actor="dr")
    add(services, example("e", card_id="k", card_version=1, status="accepted"))
    flows.withdraw_document(services, "d1", actor="system")
    assert services.example_index.retriever.search(JUDGE_EXAMPLES, "tak", 5) == []


def test_withdrawing_a_card_forgets_its_examples(services: Services) -> None:
    services.cards.add(contract_card("k", status="accepted"), actor="seed")
    add(services, example("e", card_id="k", card_version=1, status="accepted"))
    flows.withdraw_card(services, "k", actor="dr")
    assert services.example_index.retriever.search(JUDGE_EXAMPLES, "tak", 5) == []


def test_the_seed_tool_stores_accepted_rows_once(tmp_path: Path) -> None:
    labels = tmp_path / "labels.jsonl"
    rows = [
        {"id": "a", "metric_key": "repetitions_per100", "sentence": "tak tak no",
         "label": "present", "status": "accepted"},
        {"id": "b", "metric_key": "repetitions_per100", "sentence": "nie nie",
         "label": "absent", "status": "proposed"},
    ]  # fmt: skip
    labels.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tool = runpy.run_path(str(ROOT / "tools" / "seed_examples.py"))
    main = cast(Callable[[list[str]], None], tool["main"])
    argv = ["--db", str(tmp_path / "seed.db"), "--labels", str(labels)]
    main(argv)
    main(argv)
    config = Config(storage=StorageConfig(db_path=tmp_path / "seed.db"))
    services = build(config, llm=ScriptedLLM(), embedder=HashEmbedder())
    assert [e.id for e in services.examples.list()] == ["a"]
    assert ids(services, metric_key="repetitions_per100") == ["a"]

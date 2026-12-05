from pathlib import Path

import pytest

from adhd_screener.app import cards as flows
from adhd_screener.app.bootstrap import Services, build
from adhd_screener.app.examples import SYSTEM, generate_examples
from adhd_screener.app.worker import run_once
from adhd_screener.config import AdaptersConfig, Config, StorageConfig
from adhd_screener.contracts.retrieval import JUDGE_EXAMPLES
from tests.fakes import HashEmbedder, ScriptedLLM
from tests.unit.screening.cards import contract_card
from tests.unit.screening.test_analysis import filler

pytestmark = pytest.mark.unit


@pytest.fixture
def services(tmp_path: Path) -> Services:
    config = Config(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        adapters=AdaptersConfig(ingestor="plain_text"),
        storage=StorageConfig(db_path=tmp_path / "app.db"),
    )
    return build(config, llm=ScriptedLLM(), embedder=HashEmbedder())


def with_llm(services: Services, present: str, absent: str) -> Services:
    config = Config(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        adapters=AdaptersConfig(ingestor="plain_text"),
        storage=StorageConfig(db_path=services.config.storage.db_path),
    )
    return build(
        config, llm=ScriptedLLM(gen_script(present, absent)), embedder=HashEmbedder()
    )


def words(n: int) -> str:
    return filler(n)


def gen_script(present: str, absent: str) -> dict:
    def reply(prompt: str) -> dict:
        label = prompt.split("\n", 1)[0].removeprefix("etykieta: ")
        return {"text": present if label == "present" else absent}

    return {SYSTEM: reply}


def test_happy_path_stores_proposed_pairs(services: Services) -> None:
    base = words(70)
    svc = with_llm(services, base + " tak tak", base)
    card = contract_card("repetitions", "more")
    svc.cards.add(card, actor="seed")
    flows.accept_card(svc, card.id, actor="dr")
    ids = generate_examples(svc, card.id)
    assert len(ids) == 2
    assert svc.llm.ask_count == 2  # pyright: ignore[reportAttributeAccessIssue]
    rows = svc.examples.list()
    assert {(e.label, e.status, e.card_version) for e in rows} == {
        ("present", "proposed", 1),
        ("absent", "proposed", 1),
    }


def test_running_generation_twice_for_one_version_stores_two_examples(
    services: Services,
) -> None:
    base = words(70)
    svc = with_llm(services, base + " tak tak", base)
    card = contract_card("repetitions", "more")
    svc.cards.add(card.model_copy(update={"status": "accepted"}), actor="seed")
    generate_examples(svc, card.id)
    generate_examples(svc, card.id)
    assert len(svc.examples.list()) == 2


def test_a_failed_length_gate_stores_nothing(services: Services) -> None:
    svc = with_llm(services, words(70), words(90))
    card = contract_card("repetitions", "more")
    svc.cards.add(card.model_copy(update={"status": "accepted"}), actor="seed")
    assert generate_examples(svc, card.id) == []
    assert svc.examples.list() == []


def test_a_failed_candidate_gate_on_a_judged_key_stores_nothing(
    services: Services,
) -> None:
    base = words(70)
    svc = with_llm(services, base, base + " tak tak")
    card = contract_card("repetitions", "more")
    svc.cards.add(card.model_copy(update={"status": "accepted"}), actor="seed")
    assert generate_examples(svc, card.id) == []


def test_computed_decision_makes_no_llm_call(services: Services) -> None:
    svc = with_llm(services, "x", "x")
    card = contract_card("lsc", "less")
    svc.cards.add(card.model_copy(update={"status": "accepted"}), actor="seed")
    assert generate_examples(svc, card.id) == []
    assert svc.llm.ask_count == 0  # pyright: ignore[reportAttributeAccessIssue]


def test_only_accepted_examples_appear_in_snippets(services: Services) -> None:
    base = words(70)
    svc = with_llm(services, base + " tak tak", base)
    card = contract_card("repetitions", "more")
    svc.cards.add(card.model_copy(update={"status": "accepted"}), actor="seed")
    generate_examples(svc, card.id)
    card = svc.cards.get(card.id)
    proposed = svc.examples.list("proposed")
    for ex in proposed:
        svc.example_index.index(ex)
    assert svc.example_index.snippets(base, card=card) == []
    ex = svc.examples.set_status(proposed[0].id, "accepted")
    svc.example_index.index(ex)
    assert len(svc.example_index.snippets(base, card=card)) == 1
    rej = svc.examples.set_status(proposed[1].id, "rejected")
    svc.example_index.index(rej)
    assert len(svc.example_index.snippets(base, card=card)) == 1


def test_a_v2_edit_leaves_v1_examples_unused(services: Services) -> None:
    base = words(70)
    svc = with_llm(services, base + " tak tak", base)
    card = contract_card("repetitions", "more")
    svc.cards.add(card.model_copy(update={"status": "accepted"}), actor="seed")
    generate_examples(svc, card.id)
    for ex in svc.examples.list():
        svc.example_index.index(svc.examples.set_status(ex.id, "accepted"))
    card = flows.approve_edit(svc, card.id, description="nowy", actor="dr")
    generate_examples(svc, card.id)
    for ex in svc.examples.list("proposed"):
        svc.example_index.index(svc.examples.set_status(ex.id, "accepted"))
    v2_ids = {e.id for e in svc.examples.list() if e.card_version == 2}
    found = {s.id for s in svc.example_index.snippets(base, card=card)}
    assert found <= v2_ids
    assert found


def test_accept_enqueues_an_examples_job(services: Services) -> None:
    services.cards.add(contract_card("repetitions", "more"), actor="seed")
    flows.accept_card(services, "repetitions-more-adult", actor="dr")
    (job,) = [j for j in services.jobs.list() if j.kind == "examples"]
    assert job.payload == {"card_id": "repetitions-more-adult"}


def test_accepting_a_card_computed_in_code_enqueues_no_examples_job(
    services: Services,
) -> None:
    card = contract_card("lsc", "more")
    services.cards.add(card, actor="seed")
    flows.accept_card(services, card.id, actor="dr")
    assert [j for j in services.jobs.list() if j.kind == "examples"] == []


def test_the_worker_runs_examples_generation(services: Services) -> None:
    base = words(70)
    svc = with_llm(services, base + " tak tak", base)
    svc.cards.add(contract_card("repetitions", "more"), actor="seed")
    flows.accept_card(svc, "repetitions-more-adult", actor="dr")
    assert run_once(svc)
    assert len(svc.examples.list()) == 2


def test_rejecting_an_accepted_example_forgets_its_vector(services: Services) -> None:
    base = words(70)
    svc = with_llm(services, base + " tak tak", base)
    card = contract_card("repetitions", "more")
    svc.cards.add(card.model_copy(update={"status": "accepted"}), actor="seed")
    (eid,) = generate_examples(svc, card.id)[:1]
    ex = svc.examples.set_status(eid, "accepted")
    svc.example_index.index(ex)
    assert svc.example_index.retriever.search(JUDGE_EXAMPLES, base, 5)
    svc.examples.set_status(eid, "rejected")
    svc.example_index.forget([eid])
    assert svc.example_index.retriever.search(JUDGE_EXAMPLES, base, 5) == []


def test_missing_examples_are_queued_only_for_judged_cards_without_examples(
    services: Services,
) -> None:
    from adhd_screener.app.examples import enqueue_missing_examples

    base = words(70)
    svc = with_llm(services, base + " tak tak", base)
    for key in ("repetitions", "lsc"):
        svc.cards.add(
            contract_card(key, "more").model_copy(update={"status": "accepted"}),
            actor="seed",
        )
    assert enqueue_missing_examples(svc) == 1  # lsc is computed in code
    assert run_once(svc)
    assert enqueue_missing_examples(svc) == 0  # the repetitions card has examples now


def test_missing_examples_are_not_queued_twice(services: Services) -> None:
    from adhd_screener.app.examples import enqueue_missing_examples

    card = contract_card("repetitions", "more")
    services.cards.add(card.model_copy(update={"status": "accepted"}), actor="seed")
    assert enqueue_missing_examples(services) == 1
    assert enqueue_missing_examples(services) == 0  # the first job still waits


def test_the_prompt_carries_the_hint_of_the_card_measure(services: Services) -> None:
    prompts: list[str] = []
    base = words(70)

    def reply(prompt: str) -> dict:
        prompts.append(prompt)
        return {"text": base + " tak tak" if "present" in prompt else base}

    config = Config(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        adapters=AdaptersConfig(ingestor="plain_text"),
        storage=StorageConfig(db_path=services.config.storage.db_path),
    )
    svc = build(config, llm=ScriptedLLM({SYSTEM: reply}), embedder=HashEmbedder())
    for key in ("repetitions", "disfluencies"):
        card = contract_card(key, "more")
        svc.cards.add(card.model_copy(update={"status": "accepted"}), actor="seed")
        generate_examples(svc, card.id)
    repetitions, disfluencies = prompts[0], prompts[2]
    assert "powtórzona od razu" in repetitions
    assert "bez poprawiania" in repetitions
    assert "znaczy" in disfluencies
    assert "powtórzona od razu" in disfluencies

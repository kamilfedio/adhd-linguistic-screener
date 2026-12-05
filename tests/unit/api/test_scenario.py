"""Scenario test: an article becomes an accepted card, a patient chats through a
link, closing the session yields revision 1 (code measures against the norm) and
the judge's revision 2. The clinician steps call the same `app` flows as the
Streamlit console; the patient steps go through the HTTP routes of `chat.html`.
Every LLM answer is scripted."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from adhd_screener.api import create_app
from adhd_screener.app import bootstrap
from adhd_screener.app import cards as flows
from adhd_screener.app.bootstrap import Services
from adhd_screener.app.panel import accept_example, create_link
from adhd_screener.app.worker import run_once
from adhd_screener.contracts import Example
from adhd_screener.judge.assessor import SINGLE_SYSTEM as JUDGE_SINGLE
from adhd_screener.judge.candidates import SYSTEM as JUDGE_CANDIDATES
from adhd_screener.judge.explainer import SYSTEM as JUDGE_EXPLAIN
from tests.extraction_script import ARTICLE, scripted_llm
from tests.fakes import FakeAnonymiser, ScriptedLLM, make_services
from tests.unit.screening.cards import contract_card

pytestmark = pytest.mark.unit

MESSAGES = [
    "Zwykle wstaję wcześnie rano, robię sobie kawę i od razu siadam do pracy, "
    "ale bardzo szybko zaczynam myśleć o zupełnie innych sprawach.",
    "W pracy mam dużo spotkań, na których trudno mi usiedzieć w miejscu, "
    "więc często wychodzę na korytarz i wracam po kilku minutach.",
    "Wieczorem lubię gotować obiad dla całej rodziny, chociaż czasem tak tak "
    "zapominam kupić ważne rzeczy i ten ten potem muszę iść do sklepu.",
]


def _llm() -> ScriptedLLM:
    """Extraction and chat from `scripted_llm`; the judge confirms every
    candidate, finds the retrieved card present and explains each deviation."""

    def confirm(prompt: str) -> dict:
        block = json.loads(prompt.split("<candidates>")[1].split("</candidates>")[0])
        return {
            "candidates": [
                {"id": c["id"], "quote": c["fragment"], "verdict": "confirm"}
                for c in block
            ]
        }

    return ScriptedLLM(
        scripted_llm().script
        | {
            JUDGE_CANDIDATES: confirm,
            JUDGE_SINGLE: {"verdict": "present", "evidence": "tak tak", "reason": "r"},
            JUDGE_EXPLAIN: {"explanation": "Badacze opisali to.", "quote": "cytat"},
        }
    )


def _knowledge(services: Services, tmp_path: Path) -> str:
    """The clinician extracts an article and accepts its card, plus two seeded
    cards: repetitions (a code function the judge checks) and narrative
    discourse (no code function: the knowledge index may pick it for the LLM)."""
    path = tmp_path / "artykul.md"
    path.write_text(ARTICLE, encoding="utf-8")
    document = services.ingestor.ingest(path)
    extracted = flows.save_extraction(
        services, document, services.extractor.extract(document), actor="dr"
    )[0]
    seeded = [
        contract_card("repetitions", "more", card_id="rep"),
        contract_card("narrative_discourse", "more", card_id="nd"),
    ]
    for card in seeded:
        services.cards.add(card, actor="seed")
    for card in [extracted, *seeded]:
        flows.accept_card(services, card.id, actor="dr")
    example = Example(
        id="ex-rep",
        metric_key="repetitions_per100",
        text="nie nie tak",
        label="present",
        status="proposed",
    )
    services.examples.add(example)
    accept_example(services, example.id)
    return extracted.id


def _chat(services: Services, code: str) -> str:
    """A link, then the patient's browser: consent, three messages, close."""
    session, url = create_link(services, code, "adult", 1)
    patient = TestClient(create_app(services, worker=False))
    patient.post("/api/patient/session", json={"token": url.removeprefix("/p#t=")})
    patient.post("/api/patient/consent")
    for text in MESSAGES:
        response = patient.post("/api/patient/messages", json={"text": text})
        assert response.status_code == 200
    patient.post("/api/patient/close")
    return session.id


def test_article_link_chat_close_report_and_judge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(
        bootstrap.ANONYMISERS, "ner", lambda config: FakeAnonymiser(["Kowalski"])
    )
    services = make_services(_llm())
    extracted = _knowledge(services, tmp_path)
    sid = _chat(services, "SCEN-1")

    # the worker: (examples jobs,) analyse -> revision 1, judge -> revision 2
    while services.reports.list(sid) == []:
        assert run_once(services)
    rev1_json = services.reports.get(sid, 1).model_dump_json()
    while run_once(services):
        pass
    assert services.reports.list(sid) == [1, 2]
    rev1, rev2 = services.reports.get(sid, 1), services.reports.get(sid, 2)

    # revision 1: the accepted card versions, code measures, frozen by the judge
    assert rev1.model_dump_json() == rev1_json
    assert (extracted, 1) in [(c.id, c.version) for c in rev1.card_snapshots]
    assert rev1.n_words >= 60
    assert rev1.provenance.judge_pass is None
    assert rev1.provenance.anonymiser == "fake@1"
    assert "SCEN-1" in services.renderer.render(rev1)

    # revision 2: same snapshots and norm counts; the judge's verdicts on top
    assert rev2.card_snapshots == rev1.card_snapshots
    for key in ("base_rate", "norm_section", "n_active", "n_deviating"):
        assert getattr(rev2, key) == getattr(rev1, key)
    assert rev2.n_cards_deviating == rev1.n_cards_deviating
    assert rev2.provenance.judge_pass
    assert rev2.provenance.anonymiser == "fake@1"
    by_id = {i.card_id: i for i in rev2.items}
    assert by_id["rep"].judge == "confirmed"
    assert by_id["rep"].note == "Badacze opisali to. Źródło: „cytat”"
    assert (by_id["nd"].method, by_id["nd"].status) == ("llm", "deviation")
    html = services.renderer.render(rev2)
    assert "<th>Model oceniający</th>" in html
    assert "Ocena modelu językowego" in html
    assert "Objaśnienie z literatury" in html

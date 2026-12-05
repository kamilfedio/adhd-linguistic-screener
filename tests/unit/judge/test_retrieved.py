"""RAG-selected assessment of cards without a code function, and literature notes
on code deviations (`judge.judged.JudgedAnalyzer`)."""

import json

import pytest

from adhd_screener.app.bootstrap import JUDGED_KEYS
from adhd_screener.contracts import AnalysisInput, Flashcard
from adhd_screener.contracts.screening import CardResult
from adhd_screener.judge.assessor import SINGLE_SYSTEM, CardAssessor
from adhd_screener.judge.candidates import SYSTEM as CANDIDATES_SYSTEM
from adhd_screener.judge.candidates import CandidateJudge
from adhd_screener.judge.explainer import SYSTEM as EXPLAIN_SYSTEM
from adhd_screener.judge.explainer import Explainer
from adhd_screener.judge.judged import JudgedAnalyzer
from adhd_screener.screening.renderer import HtmlReportRenderer
from tests.fakes import ScriptedLLM
from tests.unit.judge.test_candidates import FakeExamples
from tests.unit.judge.test_judged import LONG_TURN, FakeCards, FakeInner, report_with
from tests.unit.screening.cards import contract_card

pytestmark = pytest.mark.unit


def with_second_awaiting():
    """r1 (norm deviation), u1 and u2 (awaiting_llm)."""
    base = report_with()
    u2 = base.card_snapshots[1].model_copy(update={"id": "u2"})
    return base.model_copy(
        update={
            "card_snapshots": (*base.card_snapshots, u2),
            "items": (
                *base.items,
                base.items[1].model_copy(update={"card_id": "u2"}),
            ),
        }
    )


def confirm_all(prompt: str) -> dict:
    listed = json.loads(prompt.split("<candidates>")[1].split("</candidates>")[0])
    return {
        "candidates": [
            {"id": c["id"], "quote": c["fragment"], "verdict": "confirm"}
            for c in listed
        ]
    }


def single_llm(verdict: str = "present", quote: str = "tak tak") -> ScriptedLLM:
    return ScriptedLLM(
        {
            CANDIDATES_SYSTEM: confirm_all,
            SINGLE_SYSTEM: {"verdict": verdict, "evidence": quote, "reason": "widać"},
            EXPLAIN_SYSTEM: {"explanation": "Badacze opisali to.", "quote": "cytat"},
        }
    )


def analyzer(llm: ScriptedLLM, hits, judged=JUDGED_KEYS) -> JudgedAnalyzer:
    ex = FakeExamples()
    return JudgedAnalyzer(
        FakeInner(report_with()),
        CandidateJudge(llm, ex, judged),
        CardAssessor(llm, ex),
        "fake",
        cards=FakeCards(hits),
        explainer=Explainer(llm),
    )


def hits_with_noise() -> list[tuple[Flashcard, float]]:
    rep = with_second_awaiting()
    live_u1 = rep.card_snapshots[1].model_copy(update={"version": 2})
    other = contract_card("narrative_discourse", "more", "kids", card_id="kids1")
    # a norm card and a card filtered out by population come first
    return [(rep.card_snapshots[0], 0.9), (other, 0.8), (live_u1, 0.7)]


def run(llm: ScriptedLLM, hits) -> tuple[CardResult, ...]:
    out = analyzer(llm, hits).judge_report(
        AnalysisInput(patient_turns=(LONG_TURN,)), with_second_awaiting()
    )
    return out.items


def test_only_retrieved_awaiting_cards_are_assessed_one_call_each() -> None:
    llm = single_llm()
    r1, u1, u2 = run(llm, hits_with_noise())
    assert llm.system_prompts.count(SINGLE_SYSTEM) == 1
    assert (u1.method, u1.status, u1.card_version) == ("llm", "deviation", 1)
    assert u1.note is not None
    assert "podobieństwo 0.70" in u1.note
    span = u1.evidence[0]
    assert LONG_TURN[span.start : span.end] == "tak tak"
    # never retrieved: not asked about, so not "absent"
    assert (u2.method, u2.status, u2.reason) == ("norm", "not_checked", "awaiting_llm")
    assert r1.method == "norm"


def test_the_prompt_carries_the_source_quotes() -> None:
    llm = single_llm()
    run(llm, hits_with_noise())
    prompt = next(
        str(c["prompt"]) for c in llm.calls if c["system_prompt"] == SINGLE_SYSTEM
    )
    card = json.loads(prompt.split("<flashcard>")[1].split("</flashcard>")[0])
    assert card["source_quotes"] == ["cytat"]
    assert card["examples"][0]["label"] == "present"


def test_a_quote_not_in_the_text_is_absent() -> None:
    _, u1, _ = run(single_llm(quote="nie ma tego"), hits_with_noise())
    assert (u1.method, u1.status) == ("llm", "in_range")


def test_a_short_text_asks_nothing() -> None:
    llm = single_llm()
    analyzer(llm, hits_with_noise()).judge_report(
        AnalysisInput(patient_turns=("za krótko",)), with_second_awaiting()
    )
    assert SINGLE_SYSTEM not in llm.system_prompts


def test_a_code_deviation_gets_a_grounded_note() -> None:
    llm = single_llm()
    # no judged keys: the code deviation stays as it is
    out = analyzer(llm, [], frozenset()).judge_report(
        AnalysisInput(patient_turns=(LONG_TURN,)), report_with()
    )
    r1 = out.items[0]
    assert r1.status == "deviation"
    assert r1.note == "Badacze opisali to. Źródło: „cytat”"
    assert llm.system_prompts.count(EXPLAIN_SYSTEM) == 1
    html = HtmlReportRenderer().render(out)
    assert "Objaśnienie z literatury" in html


@pytest.mark.parametrize(
    "reply",
    [
        {"explanation": "Badacze opisali to.", "quote": "zmyślony cytat"},
        {"explanation": "To wskazuje na ADHD.", "quote": "cytat"},
    ],
)
def test_an_ungrounded_or_diagnostic_note_is_dropped(reply: dict) -> None:
    llm = ScriptedLLM({CANDIDATES_SYSTEM: confirm_all, EXPLAIN_SYSTEM: reply})
    # no judged keys: the code deviation stays as it is
    out = analyzer(llm, [], frozenset()).judge_report(
        AnalysisInput(patient_turns=(LONG_TURN,)), report_with()
    )
    assert out.items[0].note is None

import json
from datetime import date
from pathlib import Path

import pytest

from adhd_screener.app.bootstrap import JUDGED_KEYS
from adhd_screener.contracts import AnalysisInput, Flashcard
from adhd_screener.contracts.screening import (
    AnalysisProvenance,
    AnalysisReport,
    CardResult,
    EvidenceSpan,
)
from adhd_screener.judge.assessor import SINGLE_SYSTEM, CardAssessor
from adhd_screener.judge.candidates import SYSTEM as CANDIDATES_SYSTEM
from adhd_screener.judge.candidates import CandidateJudge
from adhd_screener.judge.explainer import SYSTEM as EXPLAIN_SYSTEM
from adhd_screener.judge.explainer import Explainer
from adhd_screener.judge.judged import JUDGE_PROMPT_HASH, JudgedAnalyzer
from adhd_screener.screening import METRICS, NormAnalyzer, load_norm, load_null
from adhd_screener.screening.analysis import base_rate_note, headline
from tests.fakes import ScriptedLLM
from tests.unit.judge.test_candidates import REP, FakeExamples
from tests.unit.screening.cards import contract_card

pytestmark = pytest.mark.unit

TEXT = "Pierwsze zdanie. Drugie tak tak trzecie."


class FakeCards:
    def __init__(self, hits: list[tuple[Flashcard, float]]) -> None:
        self.hits = hits

    def search(self, query: str, k: int = 5) -> list[tuple[Flashcard, float]]:
        return self.hits[:k]


EXPLAIN = {"explanation": "Badacze opisali to.", "quote": "cytat"}


class FakeInner:
    def __init__(self, report: AnalysisReport) -> None:
        self._report = report
        self._provenance = report.provenance

    @property
    def provenance(self) -> AnalysisProvenance:
        return self._provenance

    def analyze(self, request: AnalysisInput, cards) -> AnalysisReport:
        return self._report


def report_with(
    items: tuple[CardResult, ...] | None = None,
) -> AnalysisReport:
    rep_card = contract_card("repetitions", "more", card_id="r1")
    unk_card = contract_card("narrative_discourse", "more", card_id="u1").model_copy(
        update={"measure": "dyskurs narracyjny", "metric_id": "narrative_discourse"}
    )
    if items is None:
        items = (
            CardResult(
                card_id="r1",
                card_version=1,
                metric_key=REP,
                metric_name=rep_card.measure,
                status="deviation",
                basis="count",
                cutoff=1.0,
                evidence=(
                    EvidenceSpan(start=23, end=29, kind="repeat", metric_key=REP),
                ),
            ),
            CardResult(
                card_id="u1",
                card_version=1,
                metric_name=unk_card.measure,
                status="not_checked",
                reason="awaiting_llm",
            ),
        )
    return AnalysisReport(
        text=TEXT,
        n_words=10,
        population="adult",
        source="t",
        created_on=date(2026, 1, 1),
        card_snapshots=(rep_card, unk_card),
        items=items,
        n_active=2,
        n_deviating=1,
        n_cards_deviating=1,
        base_rate=0.05,
        provenance=AnalysisProvenance(analyzer="norm", analyzer_version="1"),
    )


def judged_llm() -> ScriptedLLM:
    return ScriptedLLM(
        {
            CANDIDATES_SYSTEM: lambda p: {
                "candidates": [
                    {
                        "id": c["id"],
                        "quote": c["fragment"],
                        "verdict": "confirm",
                    }
                    for c in json.loads(
                        p.split("<candidates>")[1].split("</candidates>")[0]
                    )
                ]
            },
            SINGLE_SYSTEM: {"verdict": "present", "evidence": "tak tak", "reason": "r"},
            EXPLAIN_SYSTEM: EXPLAIN,
        }
    )


def judged_analyzer(llm: ScriptedLLM) -> JudgedAnalyzer:
    ex = FakeExamples()
    report = report_with()
    return JudgedAnalyzer(
        FakeInner(report),
        CandidateJudge(llm, ex, JUDGED_KEYS),
        CardAssessor(llm, ex),
        "fake",
        cards=FakeCards([(report.card_snapshots[1], 0.5)]),  # u1 is retrieved
        explainer=Explainer(llm),
    )


def test_rejudge_keeps_counts_and_order() -> None:
    llm = judged_llm()
    out = judged_analyzer(llm).judge_report(
        AnalysisInput(patient_turns=(TEXT,)), report_with()
    )
    assert (out.n_active, out.n_deviating, out.n_cards_deviating, out.base_rate) == (
        2,
        1,
        1,
        0.05,
    )
    assert [i.card_id for i in out.items] == ["r1", "u1"]
    assert out.card_snapshots == report_with().card_snapshots


def test_role1_and_role2_and_judge_pass() -> None:
    llm = judged_llm()
    turn = TEXT + " " + " ".join(["tło"] * 60)  # a window needs 60 words
    out = judged_analyzer(llm).judge_report(
        AnalysisInput(patient_turns=(turn,)), report_with()
    )
    assert out.items[0].judge is not None
    assert out.items[1].method == "llm"
    assert out.items[1].status == "deviation"
    assert out.provenance.judge_pass is not None
    assert out.provenance.judge_pass.startswith("fake:")
    assert out.provenance.model == "fake"
    assert out.provenance.prompt_hash == JUDGE_PROMPT_HASH
    assert report_with().provenance.model is None  # revision 1 is untouched
    assert llm.ask_count >= 2


def run_with_reason(reason: str, turn: str) -> tuple[CardResult, ScriptedLLM]:
    llm = judged_llm()
    base = report_with()
    items = (
        base.items[0],
        base.items[1].model_copy(update={"reason": reason}),
    )
    out = judged_analyzer(llm).judge_report(
        AnalysisInput(patient_turns=(turn,)), report_with(items)
    )
    return out.items[1], llm


LONG_TURN = TEXT + " " + " ".join(["tło"] * 60)


@pytest.mark.parametrize(
    "reason", ["speech_only", "context_only", "untestable", "needs_annotation"]
)
def test_other_unchecked_cards_never_reach_the_assessor(reason: str) -> None:
    item, llm = run_with_reason(reason, LONG_TURN)
    assert (item.method, item.reason) == ("norm", reason)
    assert SINGLE_SYSTEM not in llm.system_prompts


def test_a_text_under_60_words_keeps_the_code_reason_and_asks_nothing() -> None:
    item, llm = run_with_reason("awaiting_llm", TEXT)
    assert (item.method, item.status, item.reason) == (
        "norm",
        "not_checked",
        "awaiting_llm",
    )
    assert SINGLE_SYSTEM not in llm.system_prompts


def test_nothing_to_judge_skips_llm_but_sets_pass() -> None:
    llm = ScriptedLLM({})
    rep = report_with(
        (
            CardResult(
                card_id="r1",
                card_version=1,
                metric_key="lsc",
                status="in_range",
            ),
            CardResult(
                card_id="u1",
                card_version=1,
                status="not_checked",
                reason="speech_only",
            ),
        )
    )
    inner = FakeInner(rep)
    ja = JudgedAnalyzer(
        inner,
        CandidateJudge(llm, FakeExamples(), JUDGED_KEYS),
        CardAssessor(llm, FakeExamples()),
        "fake",
        cards=FakeCards([]),
        explainer=Explainer(llm),
    )
    out = ja.judge_report(AnalysisInput(patient_turns=(TEXT,)), rep)
    assert llm.ask_count == 0
    assert out.provenance.judge_pass
    assert out.items == rep.items


REPAIRS = (
    "Wczoraj poszedłem do sklepu po chleb i mleko, a potem wróciłem do domu. "
    "Czekaj tu na mnie, powiedziała mama, kiedy wyszła z kuchni. "
    "Sorry, że tak długo, mówił sąsiad, który stał pod drzwiami od rana. "
    "W domu było cicho, więc zjadłem obiad, umyłem naczynia i poszedłem na spacer "
    "nad rzekę, gdzie spotkałem starego znajomego z pracy, z którym rozmawialiśmy "
    "długo o wspólnych planach na lato."
)


def norm_judged(verdict: str) -> tuple[JudgedAnalyzer, NormAnalyzer, Flashcard]:
    inner = NormAnalyzer(
        METRICS,
        load_norm(Path("data/norms/polemo.json")),
        load_null(Path("data/norms/polemo_null.json")),
        clock=lambda: date(2026, 1, 1),
    )
    llm = ScriptedLLM(
        {
            CANDIDATES_SYSTEM: lambda p: {
                "candidates": [
                    {"id": c["id"], "quote": c["fragment"], "verdict": verdict}
                    for c in json.loads(
                        p.split("<candidates>")[1].split("</candidates>")[0]
                    )
                ]
            },
            EXPLAIN_SYSTEM: EXPLAIN,
        }
    )
    ex = FakeExamples()
    judged = JudgedAnalyzer(
        inner,
        CandidateJudge(llm, ex, JUDGED_KEYS),
        CardAssessor(llm, ex),
        "fake",
        cards=FakeCards([]),
        explainer=Explainer(llm),
    )
    return judged, inner, contract_card("disfluencies", "more", card_id="d1")


def test_all_rejected_candidates_downgrade_the_card_and_the_headline() -> None:
    judged, inner, card = norm_judged("reject")
    request = AnalysisInput(patient_turns=(REPAIRS,), population="adult")
    rev1 = inner.analyze(request, [card])
    assert (rev1.n_deviating, rev1.n_cards_deviating) == (1, 1)
    assert rev1.highlights

    rev2 = judged.judge_report(request, rev1)
    item = rev2.items[0]
    assert (item.status, item.judge, item.show) == ("in_range", "rejected", False)
    assert (rev2.n_active, rev2.n_deviating, rev2.n_cards_deviating) == (1, 0, 0)
    assert rev2.highlights == ()
    assert rev2.norm_section == rev1.norm_section
    # with no deviation the base rate is the share with at least one (as in analyze)
    assert rev2.base_rate == rev1.base_rate is not None
    assert "co najmniej jedno odchylenie" in base_rate_note(rev2.base_rate, 0)
    head = headline(rev2.n_words, rev2.n_active, rev2.n_deviating, 0)
    assert head.startswith("Nie stwierdzono odchylenia")
    assert rev1.items[0].status == "deviation"  # revision 1 is a frozen value


def test_confirmed_candidates_keep_the_deviation_and_the_counts() -> None:
    judged, inner, card = norm_judged("confirm")
    request = AnalysisInput(patient_turns=(REPAIRS,), population="adult")
    rev1 = inner.analyze(request, [card])
    rev2 = judged.judge_report(request, rev1)
    assert rev2.items[0].status == "deviation"
    assert rev2.items[0].judge == "confirmed"
    for field in ("n_active", "n_deviating", "n_cards_deviating", "base_rate"):
        assert getattr(rev2, field) == getattr(rev1, field)
    assert rev2.highlights == rev1.highlights


def test_recount_of_an_unjudged_report_is_the_identity() -> None:
    judged, inner, card = norm_judged("confirm")
    request = AnalysisInput(patient_turns=(REPAIRS,), population="adult")
    rev1 = inner.analyze(request, [card])
    assert inner.recount(rev1) == rev1

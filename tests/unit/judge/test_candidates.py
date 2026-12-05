import pytest

from adhd_screener.app.bootstrap import JUDGED_KEYS
from adhd_screener.contracts import ExampleSnippet
from adhd_screener.contracts.screening import CardResult, EvidenceSpan
from adhd_screener.judge.candidates import SYSTEM, CandidateJudge, build_candidates
from adhd_screener.screening.metrics import repeat_spans
from tests.fakes import ScriptedLLM

pytestmark = pytest.mark.unit

TEXT = "Pierwsze zdanie. Drugie tak tak trzecie. Czwarte nie nie nie wiem."
REP = "repetitions_per100"


class FakeExamples:
    def __init__(self, rows: list[ExampleSnippet] | None = None) -> None:
        if rows is None:
            rows = [ExampleSnippet(id="e1", text="nie nie", label="present")]
        self.rows = rows

    def snippets(self, text, *, metric_key=None, card=None, k=3):
        return self.rows[:k]


TAK = EvidenceSpan(start=23, end=30, kind="repeat", metric_key=REP)
NIE = EvidenceSpan(start=47, end=53, kind="repeat", metric_key=REP)


def item(**kw) -> CardResult:
    base = dict(
        card_id="c1",
        card_version=1,
        metric_key=REP,
        status="deviation",
        basis="count",
        cutoff=1.0,
        evidence=(TAK, NIE),
    )
    return CardResult.model_validate(base | kw)


def judge_llm(reply: object) -> CandidateJudge:
    return CandidateJudge(ScriptedLLM({SYSTEM: reply}), FakeExamples(), JUDGED_KEYS)


def test_confirmed_rejected_abstained() -> None:
    j = judge_llm(
        {
            "candidates": [
                {"id": "1", "quote": "tak tak", "verdict": "confirm"},
                {"id": "2", "quote": "nie nie", "verdict": "confirm"},
            ]
        }
    )
    assert j.judge(TEXT, item(cutoff=1.0)).judge == "confirmed"

    j = judge_llm(
        {"candidates": [{"id": "1", "quote": "tak tak", "verdict": "reject"}]}
    )
    assert j.judge(TEXT, item(cutoff=2.0, evidence=(TAK,))).judge == "rejected"

    j = judge_llm(
        {
            "candidates": [
                {"id": "1", "quote": "tak tak", "verdict": "confirm"},
                {"id": "2", "quote": "nie nie", "verdict": "abstain"},
            ]
        }
    )
    assert j.judge(TEXT, item(cutoff=1.0)).judge == "abstained"


def test_bad_quote_counts_as_abstain() -> None:
    llm = ScriptedLLM(
        {
            SYSTEM: {
                "candidates": [
                    {"id": "1", "quote": "brak w zdaniu", "verdict": "confirm"},
                    {"id": "2", "quote": "nie nie", "verdict": "confirm"},
                ]
            }
        }
    )
    j = CandidateJudge(llm, FakeExamples(), JUDGED_KEYS)
    out = j.judge(TEXT, item(cutoff=1.0))
    assert out.judge == "abstained"
    assert llm.ask_count == 1


def test_no_examples_abstains_without_call() -> None:
    llm = ScriptedLLM({SYSTEM: {"candidates": []}})
    j = CandidateJudge(llm, FakeExamples([]), JUDGED_KEYS)
    out = j.judge(TEXT, item())
    assert out.judge == "abstained"
    assert llm.ask_count == 0


def test_in_range_and_non_judged_skip_llm() -> None:
    llm = ScriptedLLM({SYSTEM: {"candidates": []}})
    j = CandidateJudge(llm, FakeExamples(), JUDGED_KEYS)
    assert j.judge(TEXT, item(status="in_range")) == item(status="in_range")
    assert j.judge(TEXT, item(metric_key="lsc")).metric_key == "lsc"
    assert llm.ask_count == 0


def test_a_run_of_repeats_is_one_candidate_that_weighs_its_spans() -> None:
    text = "To było ha ha ha dobre. Nie, nie, nie, tym razem."
    spans = tuple(
        EvidenceSpan(start=s.start, end=s.end, kind="repeat", metric_key=REP)
        for s in repeat_spans(text)
    )
    assert len(spans) == 4  # two overlapping spans per run: the count is unchanged
    rows = build_candidates(text, spans)
    assert [r["fragment"] for r in rows] == ["ha ha ha", "Nie, nie, nie"]

    def verdicts(first: str, second: str) -> CandidateJudge:
        reply = {
            "candidates": [
                {"id": "1", "quote": "ha ha ha", "verdict": first},
                {"id": "2", "quote": "Nie, nie, nie", "verdict": second},
            ]
        }
        return judge_llm(reply)

    one_run = item(cutoff=1.0, evidence=spans[:2])
    assert verdicts("confirm", "reject").judge(text, one_run).judge == "confirmed"
    assert (
        verdicts("reject", "reject").judge(text, item(cutoff=1.0, evidence=spans)).judge
        == "rejected"
    )
    assert (
        verdicts("confirm", "reject")
        .judge(text, item(cutoff=2.0, evidence=spans))
        .judge
        == "rejected"
    )


def test_prompt_rejects_laughter_and_emphasis_with_examples() -> None:
    for phrase in ("ha ha ha", "bardzo, bardzo", "nie, nie, nie", "Poszedłem do do"):
        assert phrase in SYSTEM

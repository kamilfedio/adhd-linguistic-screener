"""The contract of the `Analyzer` port (its adapter: `NormAnalyzer`), and the judge
wrapper over it.

`JudgedAnalyzer` is not an `Analyzer` (it wraps one and also exposes
`judge_report`), so it has its own check: the code part stays as it was.
"""

import json
from collections.abc import Sequence

import pytest

from adhd_screener.app.bootstrap import JUDGED_KEYS, norm_analyzer
from adhd_screener.config import Config
from adhd_screener.contracts import AnalysisInput, AnalysisReport, Flashcard
from adhd_screener.judge import CandidateJudge, CardAssessor, Explainer, JudgedAnalyzer
from adhd_screener.judge.assessor import SINGLE_SYSTEM
from adhd_screener.judge.candidates import SYSTEM as CANDIDATES_SYSTEM
from adhd_screener.judge.explainer import SYSTEM as EXPLAIN_SYSTEM
from adhd_screener.screening import Analyzer
from tests.fakes import ScriptedLLM
from tests.unit.judge.test_candidates import FakeExamples
from tests.unit.judge.test_judged import EXPLAIN, FakeCards
from tests.unit.screening.cards import contract_card
from tests.unit.screening.test_analysis import filler

pytestmark = pytest.mark.unit

TURNS = (
    filler(40) + " ten ten ale ale",
    filler(80)[200:] + " no no i i potem",
)
REQUEST = AnalysisInput(patient_turns=TURNS, population="adult")


def cards() -> list[Flashcard]:
    return [
        contract_card("L1", "more", version=3),
        contract_card("LSC", "less"),
        contract_card("TNW", "more"),
        contract_card("ND", "more"),
        contract_card("repetitions", "more"),
    ]


def scripted_judge() -> ScriptedLLM:
    def candidates(prompt: str) -> dict[str, object]:
        listing = prompt.split("<candidates>")[1].split("</candidates>")[0]
        return {
            "candidates": [
                {"id": c["id"], "quote": c["fragment"], "verdict": "confirm"}
                for c in json.loads(listing)
            ]
        }

    return ScriptedLLM(
        {
            CANDIDATES_SYSTEM: candidates,
            SINGLE_SYSTEM: {"verdict": "absent", "evidence": "", "reason": "nie"},
            EXPLAIN_SYSTEM: EXPLAIN,
        }
    )


def norm(clean_env: None) -> Analyzer:
    return norm_analyzer(Config(_env_file=None))  # pyright: ignore[reportCallIssue]


@pytest.fixture
def analyzer(clean_env: None) -> Analyzer:
    return norm(clean_env)


def run(analyzer: Analyzer) -> AnalysisReport:
    return analyzer.analyze(REQUEST, cards())


def test_one_result_per_card_in_input_order(analyzer: Analyzer) -> None:
    report = run(analyzer)
    expected = [(c.id, c.version) for c in cards()]
    assert [(r.card_id, r.card_version) for r in report.items] == expected
    assert [(c.id, c.version) for c in report.card_snapshots] == expected


def test_the_report_carries_the_input_and_the_provenance(analyzer: Analyzer) -> None:
    report = run(analyzer)
    assert report.text == "\n\n".join(TURNS)
    assert report.population == "adult"
    assert report.provenance == analyzer.provenance
    assert report.provenance.analyzer_version


def test_not_checked_iff_a_reason_is_given(analyzer: Analyzer) -> None:
    for item in run(analyzer).items:
        assert (item.status == "not_checked") == (item.reason is not None)


def test_evidence_lies_inside_the_text(analyzer: Analyzer) -> None:
    report = run(analyzer)
    spans = [s for r in report.items for s in r.evidence] + list(report.highlights)
    assert all(0 <= s.start < s.end <= len(report.text) for s in spans)


def test_the_report_round_trips_through_json(analyzer: Analyzer) -> None:
    report = run(analyzer)
    assert AnalysisReport.model_validate_json(report.model_dump_json()) == report


def test_the_same_input_gives_the_same_report(analyzer: Analyzer) -> None:
    assert run(analyzer) == run(analyzer)


def test_the_norm_analyzer_stamps_the_registry_hash(analyzer: Analyzer) -> None:
    report = run(analyzer)
    assert report.provenance.registry_hash
    assert report.norm_section is not None


class Recorded:
    """An `Analyzer` that returns the same report and counts the calls."""

    def __init__(self, inner: Analyzer) -> None:
        self.inner = inner
        self.provenance = inner.provenance
        self.calls = 0

    def analyze(
        self, request: AnalysisInput, cards: Sequence[Flashcard]
    ) -> AnalysisReport:
        self.calls += 1
        return self.inner.analyze(request, cards)


def test_the_judge_leaves_the_code_part_of_the_report_as_it_was(
    clean_env: None,
) -> None:
    inner = Recorded(norm(clean_env))
    llm = scripted_judge()
    examples = FakeExamples()
    judged = JudgedAnalyzer(
        inner,
        CandidateJudge(llm, examples, JUDGED_KEYS),
        CardAssessor(llm, examples),
        "scripted",
        cards=FakeCards([(cards()[3], 0.5)]),  # ND has no code function
        explainer=Explainer(llm),
    )
    before = run(inner)
    after = judged.analyze(REQUEST, cards())

    assert inner.calls == 2
    for field in (
        "text",
        "n_words",
        "population",
        "card_snapshots",
        "highlights",
        "n_active",
        "n_deviating",
        "n_cards_deviating",
        "base_rate",
        "norm_section",
    ):
        assert getattr(after, field) == getattr(before, field), field
    code_before = [i for i in before.items if i.reason != "awaiting_llm"]
    plain = {"judge": None, "judge_examples": (), "judge_raw": None, "note": None}
    code_after = [i.model_copy(update=plain) for i in after.items if i.method != "llm"]
    assert code_after == code_before
    assert [i.method for i in after.items].count("llm") == 1
    assert after.provenance.judge_pass
    judge_fields = {"judge_pass": None, "model": None, "prompt_hash": None}
    assert after.provenance.model_copy(update=judge_fields) == before.provenance
    assert after.provenance.model == "scripted"

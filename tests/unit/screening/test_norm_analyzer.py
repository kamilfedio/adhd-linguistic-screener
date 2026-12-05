from datetime import date

import pytest

from adhd_screener.contracts import AnalysisInput
from adhd_screener.screening import METRICS, NormAnalyzer, analyze
from adhd_screener.screening.norm import count_cutoff
from tests.unit.screening.cards import contract_card
from tests.unit.screening.test_analysis import filler, make_norm

pytestmark = pytest.mark.unit

STUTTER = filler(60) + " ten ten ale ale"


def analyzer() -> NormAnalyzer:
    return NormAnalyzer(METRICS, make_norm(), None, clock=lambda: date(2026, 1, 1))


def test_one_turn_is_the_text_and_turns_join_with_a_blank_line() -> None:
    cards = [contract_card("L1", "more")]
    one = analyzer().analyze(AnalysisInput(patient_turns=(STUTTER,)), cards)
    assert one.text == STUTTER
    two = analyzer().analyze(AnalysisInput(patient_turns=("a b", "c")), cards)
    assert two.text == "a b\n\nc"
    assert one.created_on == date(2026, 1, 1)


def test_results_match_the_internal_analysis_and_carry_the_cutoff() -> None:
    cards = [contract_card("L1", "more"), contract_card("MATTR", "less")]
    report = analyzer().analyze(AnalysisInput(patient_turns=(STUTTER,)), cards)
    internal = analyze(STUTTER, cards, make_norm())
    norm = make_norm()

    l1, mattr = report.items
    assert (l1.status, l1.observed) == (internal.items[0].status, 2)
    assert l1.metric_name == METRICS["l1_sga"].name
    assert l1.basis == "count"
    assert l1.cutoff == count_cutoff(norm.tails["l1_sga"], report.n_words, norm.alpha)
    assert mattr.basis == "value"
    assert mattr.cutoff == norm.tails["mattr50"].low
    assert report.norm_section is not None
    assert report.norm_section.alpha == norm.alpha


def test_mixed_populations_still_require_a_choice() -> None:
    cards = [contract_card("TNW", "more"), contract_card("TNW", "less", "kids")]
    with pytest.raises(ValueError, match="różnych populacji"):
        analyzer().analyze(AnalysisInput(patient_turns=(STUTTER,)), cards)

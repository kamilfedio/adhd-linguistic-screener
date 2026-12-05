from datetime import date

import pytest

from adhd_screener.screening import METRICS, NormAnalyzer
from adhd_screener.screening.evaluation import (
    CardAlarms,
    PairRow,
    card_summaries,
    false_alarms,
    pair_rows,
    pair_summary,
)
from tests.unit.screening.cards import contract_card
from tests.unit.screening.test_analysis import filler, make_norm

pytestmark = pytest.mark.unit

STUTTER = filler(60) + " ten ten ale ale"


def analyzer() -> NormAnalyzer:
    return NormAnalyzer(METRICS, make_norm(), None, clock=lambda: date(2026, 1, 1))


def example(measure: str, pair: int, label: str, text: str) -> dict[str, object]:
    return {"measure": measure, "pair": pair, "label": label, "text": text}


def test_pair_rows_follow_the_notebook_rule() -> None:
    cards = [contract_card("l1", "more"), contract_card("TNW", "more")]  # casefold
    examples = [
        example("L1", 1, "present", STUTTER),
        example("L1", 1, "absent", filler(64)),
        example("L1", 2, "present", filler(64)),
        example("L1", 2, "absent", STUTTER),
        example("TNW", 1, "present", filler(90)),
        example("TNW", 1, "absent", filler(60)),
    ]
    rows, incomplete = pair_rows(analyzer(), examples, cards)
    assert incomplete == 0
    assert rows == [
        PairRow("L1", 1, "deviation", "in_range"),
        PairRow("L1", 2, "in_range", "deviation"),
        PairRow("TNW", 1, "context_only", "context_only"),
    ]
    assert [(r.testable, r.hit) for r in rows] == [
        (True, True),
        (True, False),
        (False, False),
    ]
    summary = pair_summary(rows)
    assert (summary.pairs, summary.testable, summary.hits) == (3, 2, 1)
    assert (summary.present_dev, summary.absent_dev) == (1, 1)
    l1, tnw = card_summaries(rows, cards)
    assert (l1.testable, l1.present_dev, l1.absent_dev) == (2, 1, 1)
    assert tnw.testable == 0


def test_false_alarms_count_texts_with_a_card_deviation() -> None:
    cards = [
        contract_card("L1", "more"),
        contract_card("repetitions", "more"),
        contract_card("MATTR", "less", "kids"),
    ]
    alarms = false_alarms(analyzer(), [STUTTER, filler(70)], cards, "adult")
    assert (alarms.texts, alarms.with_deviation, alarms.rate) == (2, 1, 0.5)
    assert alarms.per_card == {  # by card id; the kids card is out
        "L1-more-adult": CardAlarms("L1", 1),
        "repetitions-more-adult": CardAlarms("repetitions", 1),
    }


def test_a_pair_with_one_text_is_skipped_and_counted() -> None:
    cards = [contract_card("L1", "more")]
    examples = [
        example("L1", 1, "present", STUTTER),
        example("L1", 1, "absent", filler(64)),
        example("L1", 2, "present", STUTTER),
    ]
    rows, incomplete = pair_rows(analyzer(), examples, cards)
    assert [(r.measure, r.pair) for r in rows] == [("L1", 1)]
    assert pair_summary(rows, incomplete).incomplete == 1

from bisect import bisect_left, bisect_right
from itertools import product

import pytest

from adhd_screener.schemas import FlashcardSchema
from adhd_screener.screening.analysis import analyze
from adhd_screener.screening.matching import card_key, example_decision, match_metric
from adhd_screener.screening.metrics import METRICS
from adhd_screener.screening.norm import (
    Norm,
    Null,
    base_rate,
    count_cutoff,
    deviates,
    make_tail,
)

pytestmark = pytest.mark.unit

ALPHA = 0.05
COUNTS = [0.0] * 94 + [1.0, 1.0, 1.0, 2.0, 2.0, 3.0]  # count cutoff: 2 or more
SCALE = [i / 100 for i in range(100)]
# Reference of 100 texts per measure; with alpha 0.05 the cutoffs are ref[5], ref[94].
REFS = {
    "word_count": [float(i) for i in range(100)],
    "l1_sga": COUNTS,
    "lsc_sga": [float(i) for i in range(10, 110)],
    "mattr50": SCALE,
    "ald": SCALE,
    "repetitions_per100": COUNTS,
    "disfluencies_per100": COUNTS,
    "cohesion_per100": [float(i) for i in range(100)],
}
COLUMNS = [f"{key}:{d}" for key in METRICS for d in ("more", "less")]


def make_norm() -> Norm:
    return Norm(
        source="test",
        alpha=ALPHA,
        tails={
            key: make_tail(xs, ALPHA, "count" if METRICS[key].count else "value")
            for key, xs in REFS.items()
        },
    )


def filler(n: int) -> str:
    """n distinct words (no function words)."""
    words = ["".join(p) for p in product("abcdefg", repeat=3)]
    return " ".join(words[:n])


def card(metric_id: str, direction: str, population: str = "adult") -> FlashcardSchema:
    return FlashcardSchema(
        feature="f",
        measure=f"miara ({metric_id})",
        direction=direction,  # pyright: ignore[reportArgumentType]
        population=population,
        description="d",
        quotes=["q"],
        metric_id=metric_id,
    )


def test_match_metric_prefers_exact_names() -> None:
    assert match_metric("MATTR", []) == "mattr50"
    assert match_metric("TNW", ["total number of words"]) == "word_count"
    assert match_metric("ND", ["narrative discourse"]) is None
    # similar words are not enough: only an exact name links a card to a function
    assert (
        match_metric("mattr_score", ["moving average type token ratio score"]) is None
    )
    assert match_metric("density_index", []) is None


@pytest.mark.parametrize(
    ("metric_id", "decision"),
    [
        ("unfilled_pauses", "speech_only"),
        ("density_index", "needs_annotation"),
        ("L1", "computed"),
        ("repetitions", "judged"),
        ("ND", "unknown"),
    ],
)
def test_example_decision(metric_id: str, decision: str) -> None:
    assert example_decision(metric_id, []) == decision


def test_make_tail_matches_the_empirical_tail_with_ties() -> None:
    ref = [0.0] * 40 + [1.0] * 30 + [2.0] * 20 + [5.0] * 10
    for alpha in (0.05, 0.1, 0.25):
        tail = make_tail(ref, alpha, "value")
        for x in (-1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 6.0):
            upper = (len(ref) - bisect_left(ref, x)) / len(ref)
            lower = bisect_right(ref, x) / len(ref)
            assert deviates(tail, x, "more") == (upper <= alpha)
            assert deviates(tail, x, "less") == (lower <= alpha)


def test_every_status_branch() -> None:
    cards = [
        card("unfilled_pauses", "more"),
        card("density_index", "less"),
        card("ND", "more"),  # no function, never matched
        card("TNW", "more"),
        card("MATTR", "less"),
        card("L1", "more"),
        card("repetitions", "more"),
        card("TNW", "more", population="kids"),
    ]
    text = filler(60) + " ten ten ale ale"
    report = analyze(text, cards, make_norm(), population="adult")
    assert [(i.status, i.reason) for i in report.items] == [
        ("not_checked", "speech_only"),
        ("not_checked", "needs_annotation"),
        ("not_checked", "awaiting_llm"),
        ("not_checked", "context_only"),
        ("in_range", None),  # all distinct but two repeats: MATTR high, card says less
        ("deviation", None),
        ("deviation", None),
    ]
    assert report.n_words == 64
    short = analyze("kot " * 20, [card("MATTR", "less")], make_norm())
    assert short.items[0].reason == "too_short"
    assert short.items[0].value is None


def test_test_is_one_sided_in_the_card_direction() -> None:
    text = filler(60) + " ten ten ale ale"
    norm = make_norm()
    more = analyze(text, [card("L1", "more")], norm)
    less = analyze(text, [card("L1", "less")], norm)
    assert more.items[0].status == "deviation"
    assert less.items[0].reason == "untestable"  # a count is never below 0
    assert less.n_deviating == 0
    assert less.n_active == 0
    flat = " ".join(["kot", "pies"] * 30)  # MATTR far below the reference
    assert analyze(flat, [card("MATTR", "less")], norm).items[0].status == "deviation"
    assert analyze(flat, [card("MATTR", "more")], norm).items[0].status == "in_range"
    # ...but it is listed, apart from the findings, since no card names it
    assert ("repetition", "more") in [
        (u.phenomenon, u.direction) for u in less.unmatched_deviations
    ]
    assert ("repetition", "more") not in [
        (u.phenomenon, u.direction) for u in more.unmatched_deviations
    ]


def test_population_filter_comes_first() -> None:
    cards = [card("TNW", "more"), card("TNW", "less", population="kids")]
    assert len(analyze(filler(60), cards, make_norm(), population="kids").items) == 1


def test_context_only_measures_are_shown_not_counted() -> None:
    report = analyze(
        filler(120), [card("TNW", "more"), card("ALD", "less")], make_norm()
    )
    assert [i.reason for i in report.items] == ["context_only", "context_only"]
    assert {c.metric_key for c in report.context} == {"word_count", "ald"}
    assert all(c.where in {"below", "within", "above"} for c in report.context)
    assert report.n_active == 0
    assert report.n_deviating == 0
    assert report.base_rate is None


def test_base_rate_counts_phenomena_once() -> None:
    bit = {c: 1 << i for i, c in enumerate(COLUMNS)}
    l1, rep, mat = (
        bit["l1_sga:more"],
        bit["repetitions_per100:more"],
        bit["mattr50:less"],
    )
    null = Null(
        source="test",
        n=10,
        columns=COLUMNS,
        patterns=[(0, 6), (l1 | rep, 2), (l1, 1), (l1 | mat, 1)],
    )
    repetition = {"l1_sga:more", "repetitions_per100:more"}
    units = [repetition, {"mattr50:less"}]
    # smoothed: (hits + 1) / (n + 1)
    assert base_rate(null, units, 1) == pytest.approx(5 / 11)
    assert base_rate(null, units, 2) == pytest.approx(2 / 11)  # l1 + rep is one unit
    assert base_rate(null, [], 1) == pytest.approx(1 / 11)

    text = filler(60) + " ten ten ale ale"
    cards = [card("L1", "more"), card("repetitions", "more"), card("MATTR", "less")]
    report = analyze(text, cards, make_norm(), null)
    assert (report.n_active, report.n_deviating) == (2, 1)
    assert report.base_rate == pytest.approx(5 / 11)
    assert "Zjawisk z odchyleniem: 1 z 2 (fiszek: 2)" in report.headline
    assert "45.5%" in report.base_rate_note
    assert "nie prawdopodobieństwo dla pacjenta" in report.base_rate_note
    clean = analyze(filler(60), cards, make_norm(), null)
    assert clean.n_deviating == 0
    assert "co najmniej jedno odchylenie" in clean.base_rate_note
    assert "Zjawisk z odchyleniem: 0 z 2 (fiszek: 0)" in clean.headline
    assert "Nie stwierdzono" in clean.headline
    assert "Żadna z fiszek" in analyze(filler(60), [], make_norm(), null).headline
    assert "mniej niż 60" in analyze("a b", cards, make_norm(), null).headline
    assert analyze(text, cards, make_norm()).base_rate is None


def test_only_deviation_spans_are_highlighted() -> None:
    text = filler(60) + " ten ten ale ale"
    cards = [card("L1", "more"), card("MATTR", "less")]
    report = analyze(text, cards, make_norm())
    deviation, in_range = report.items
    assert (deviation.show, in_range.show) == (True, False)
    assert in_range.spans  # kept, only hidden
    assert [text[s.start : s.end] for s in report.highlights] == [
        "ten ten",
        "ale ale",
    ]


def test_count_cutoff_is_the_repeat_rule() -> None:
    norm = make_norm()
    one = analyze(filler(60) + " ten ten", [card("L1", "more")], norm)
    two = analyze(filler(60) + " ten ten ale ale", [card("L1", "more")], norm)
    assert one.items[0].status == "in_range"
    assert two.items[0].status == "deviation"


def test_card_key_uses_names() -> None:
    assert card_key(card("wordcount", "less")) == "word_count"
    assert card_key(card("TNW", "more")) == "word_count"
    assert card_key(card("L1", "more")) == "l1_sga"
    assert card_key(card("TNW_alias_only", "more")) is None


def test_rare_base_rate_is_not_printed_as_zero() -> None:
    null = Null(source="test", n=5000, columns=COLUMNS, patterns=[(0, 5000)])
    cards = [card("L1", "more")]
    report = analyze(filler(60) + " ten ten ale ale", cards, make_norm(), null)
    assert report.base_rate == pytest.approx(1 / 5001)
    assert "< 0.1%" in report.base_rate_note
    assert "0.0%" not in report.base_rate_note


def test_texts_under_the_norm_range_are_too_short() -> None:
    cards = [card("L1", "more"), card("repetitions", "more"), card("TNW", "more")]
    cards += [card("cohesion", "more"), card("MATTR", "less")]
    for text in ("Nie nie, tak tak, dobrze.", "tak", "Cześć, jak się masz?", ""):
        report = analyze(text, cards, make_norm(), make_null())
        assert {i.reason for i in report.items} == {"too_short"}
        assert all(i.value is None for i in report.items)
        assert report.unmatched_deviations == []
        assert report.context == []
        assert report.highlights == []
        assert report.base_rate is None
    ok = analyze(filler(59) + " ten", cards, make_norm())
    assert ok.items[0].reason != "too_short"  # 60 words is the lower edge


def make_null() -> Null:
    return Null(source="test", n=10, columns=COLUMNS, patterns=[(0, 10)])


def test_count_cutoff_grows_with_the_length() -> None:
    tail = make_tail(COUNTS, ALPHA, "count").model_copy(update={"rate": 0.0005})
    at = {n: count_cutoff(tail, n, 0.025) for n in (60, 100, 300, 600, 1500)}
    assert at == {60: 1, 100: 1, 300: 1, 600: 2, 1500: 3}
    assert count_cutoff(tail.model_copy(update={"rate": 0.0}), 1500, 0.025) == 1
    assert count_cutoff(tail, 10**9, 0.025) > 3  # no underflow, no endless loop
    words = filler(300).split() * 3  # 900 words, two repeats: normal for the length
    text = " ".join(w for i, w in enumerate(words)) + " ten ten ale ale"
    norm = make_norm()
    norm.tails["l1_sga"] = tail
    assert analyze(text, [card("L1", "more")], norm).items[0].status == "in_range"
    text3 = text + " oko oko"
    assert analyze(text3, [card("L1", "more")], norm).items[0].status == "deviation"


def test_an_injected_registry_replaces_the_global() -> None:
    cards = [card("L1", "more"), card("MATTR", "less")]
    text = filler(60) + " ten ten ale ale"
    full = analyze(text, cards, make_norm())
    without_l1 = {k: v for k, v in METRICS.items() if k != "l1_sga"}
    reduced = analyze(text, cards, make_norm(), registry=without_l1)

    assert full.items[0].status == "deviation"
    assert (reduced.items[0].status, reduced.items[0].reason) == (
        "not_checked",
        "awaiting_llm",
    )
    assert reduced.items[1] == full.items[1]
    assert card_key(card("L1", "more"), registry=without_l1) is None

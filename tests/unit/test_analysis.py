import pytest

from adhd_screener.analysis import (
    Norm,
    Percentiles,
    analyze,
    band,
    example_decision,
    match_cards,
    match_metric,
)
from adhd_screener.schemas import FlashcardSchema

pytestmark = pytest.mark.unit

PCT = Percentiles(n=10, p10=1.0, p20=2.0, p50=3.0, p80=4.0, p90=5.0)


def card(metric_id: str, direction: str, population: str = "adult") -> FlashcardSchema:
    return FlashcardSchema(
        feature="f",
        measure=f"miara ({metric_id})",
        direction=direction,  # pyright: ignore[reportArgumentType]
        population=population,
        scope="clinical_group",
        attention_required=False,
        description="d",
        source_fragment="q",
        quotes=["q"],
        chunk_ids=[0],
        metric_id=metric_id,
    )


def test_match_metric_prefers_exact_names() -> None:
    assert match_metric("MATTR", []) == ("mattr50", "exact")
    assert match_metric("TNW", ["total number of words"]) == ("word_count", "exact")
    assert match_metric("ND", ["narrative discourse"]) is None
    assert match_metric("ND", [], min_score=0.0) is None  # all-zero BM25 scores


def test_match_metric_falls_back_to_bm25() -> None:
    assert match_metric("mattr_score", ["moving average type token ratio score"]) == (
        "mattr50",
        "bm25",
    )
    # "density index" shares one word with ALD; too weak for the fallback.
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


def test_band_edges() -> None:
    assert band(1.9, PCT) == "less"
    assert band(2.0, PCT) == "normal"
    assert band(4.0, PCT) == "normal"
    assert band(4.1, PCT) == "more"
    assert band(1.5, PCT, low="p10", high="p90") == "normal"


def test_match_cards_ignores_direction_and_works_for_one_card() -> None:
    cards = [card("wordcount", "less"), card("MATTR", "less"), card("TNW", "more")]
    found = {c.metric_id for c, _ in match_cards("word_count", cards)}
    assert found == {"wordcount", "TNW"}
    assert [c.metric_id for c, _ in match_cards("l1_sga", [card("L1", "more")])] == [
        "L1"
    ]


def test_count_rule_replaces_percentiles_for_repeats() -> None:
    norm = Norm(source="test", metrics={})
    one = analyze("poszedłem do do sklepu po chleb", [card("L1", "more")], norm)
    two = analyze("poszedłem do do sklepu po po chleb", [card("L1", "more")], norm)
    assert {f.metric_key: f.band for f in one}["repetitions_per100"] == "normal"
    l1 = {f.metric_key: f for f in two}["repetitions_per100"]
    assert l1.band == "more"


def test_analyze_skips_speech_only_cards() -> None:
    norm = Norm(source="test", metrics={})
    findings = analyze("a a b b", [card("unfilled_pauses", "more")], norm)
    assert all(not f.matches for f in findings)


def test_analyze_compares_band_with_card_direction() -> None:
    norm = Norm(source="test", metrics={"word_count": PCT})
    cards = [
        card("TNW", "more"),
        card("wordcount", "less", population="kids"),
        card("MATTR", "less"),
        card("LSC", "less"),
    ]
    findings = {
        f.metric_key: f for f in analyze("jeden dwa trzy cztery pięć", cards, norm)
    }

    words = findings["word_count"]
    assert words.band == "more"
    assert {(m.card.metric_id, m.verdict) for m in words.matches} == {
        ("TNW", "zgodne"),
        ("wordcount", "przeciwne"),
    }
    assert findings["mattr50"].band == "too_short"
    assert findings["cohesion_per100"].band == "no_norm"

    adults = analyze("jeden dwa trzy cztery pięć", cards, norm, population="adult")
    assert [m.card.metric_id for m in adults[0].matches] == ["TNW"]


def test_analyze_skips_search_inside_norm() -> None:
    norm = Norm(source="test", metrics={"word_count": PCT})
    findings = analyze("jeden dwa trzy", [card("TNW", "more")], norm)
    assert findings[0].band == "normal"
    assert findings[0].matches == []


def test_metric_key_links_card_without_name_match() -> None:
    linked = card("TNW_alias_only", "more").model_copy(
        update={"metric_key": "word_count", "example_decision": "computed"}
    )
    assert [c.metric_id for c, _ in match_cards("word_count", [linked])] == [
        "TNW_alias_only"
    ]
    assert match_cards("word_count", [card("TNW_alias_only", "more")]) == []

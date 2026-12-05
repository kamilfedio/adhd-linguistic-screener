import random
import re

import pytest

from adhd_screener.screening.metrics import (
    METRICS,
    ald,
    compute_all,
    evaluate,
    l1_sga,
    l1_spans,
    mattr50,
    repetition_count,
    word_count,
)
from adhd_screener.screening.tokens import tokenize, tokenize_offsets

pytestmark = pytest.mark.unit


def test_tokenize_keeps_polish_letters_and_drops_punctuation() -> None:
    assert tokenize("Żaba, skoczyła do wody!") == ["żaba", "skoczyła", "do", "wody"]
    assert word_count("Żaba, skoczyła do wody!") == 4


def test_l1_counts_immediate_repeats() -> None:
    assert l1_sga("poszedłem do do sklepu") == 1
    assert l1_sga("poszedłem do sklepu") == 0


def test_repetitions_counts_two_word_repeats() -> None:
    assert repetition_count("w lewo w lewo i dalej") == 1


def test_mattr_falls_back_to_ttr_below_window() -> None:
    assert mattr50("ala ma kota ala") == 3 / 4


def test_ald_merges_a_short_last_segment() -> None:
    text = " ".join(["kot"] * 50 + ["i"] * 10)
    assert ald(text) == 50 / 60


def test_compute_all_returns_none_below_min_words() -> None:
    values = compute_all("krótki tekst")
    assert values["word_count"] == 2
    assert values["mattr50"] is None
    assert values["l1_sga"] is None


def spans_of(text: str, key: str) -> list[str]:
    return [text[s.start : s.end] for s in evaluate(text)[key].spans]


def filler(n: int, start: int = 0) -> list[str]:
    return [
        f"w{chr(97 + i // 26 % 26)}{chr(97 + i % 26)}" for i in range(start, start + n)
    ]


def test_tokenize_offsets_gives_the_same_tokens_with_original_ranges() -> None:
    text = "Żaba, SKOCZYŁA do  WODY!"
    tokens = tokenize_offsets(text)
    assert [t.text for t in tokens] == tokenize(text)
    assert [text[t.start : t.end] for t in tokens] == ["Żaba", "SKOCZYŁA", "do", "WODY"]


def test_tokenize_offsets_matches_tokenize_on_odd_unicode() -> None:
    rng = random.Random(0)  # noqa: S311
    alphabet = "aAbćĆżŻ İıKſΣ ,.!1\n-"  # "İ" lowercases to two characters
    for _ in range(300):
        text = "".join(rng.choice(alphabet) for _ in range(40))
        tokens = tokenize_offsets(text)
        assert [t.text for t in tokens] == tokenize(text)
        for t in tokens:
            assert re.fullmatch(r"[^\W\d_]+", text[t.start : t.end])


def test_evaluate_matches_compute_all_and_marks_short_texts() -> None:
    text = " ".join(filler(60)) + " ten ten"
    assert {k: r.value for k, r in evaluate(text).items()} == compute_all(text)
    short = evaluate("krótki tekst")
    assert short["mattr50"].value is None
    assert short["mattr50"].spans == []
    assert short["word_count"].value == 2


def test_registry_phenomena_and_context() -> None:
    assert {k: m.phenomenon for k, m in METRICS.items()} == {
        "word_count": "length",
        "l1_sga": "repetition",
        "lsc_sga": "lsc",
        "mattr50": "mattr",
        "ald": "function_words",
        "repetitions_per100": "repetition",
        "disfluencies_per100": "repetition",
        "cohesion_per100": "function_words",
    }
    assert {k for k, m in METRICS.items() if m.context_only} == {"word_count", "ald"}


def test_repeat_spans_cover_words_and_two_word_strings() -> None:
    text = "Poszedłem w lewo w lewo, potem ten ten sklep."
    assert spans_of(text, "repetitions_per100") == ["w lewo w lewo", "ten ten"]
    loops = [text[s.start : s.end] for s in l1_spans(text)]
    assert loops == ["ten ten"]  # L1 loops are single words
    repeats = evaluate(text)["repetitions_per100"]
    assert all(
        s.kind == "repeat" and s.metric_key == "repetitions_per100"
        for s in repeats.spans
    )


def test_repeat_spans_are_as_many_as_the_count() -> None:
    for text in ("a a a b", "x y x y x y z", "ten ten ten ten", "a b a b a b a b"):
        assert len(evaluate(text)["repetitions_per100"].spans) == repetition_count(text)


def test_repair_spans_are_in_disfluencies_only() -> None:
    text = "Idź w lewo, znaczy w prawo."
    disfluencies = evaluate(text)["disfluencies_per100"]
    assert [(s.kind, text[s.start : s.end]) for s in disfluencies.spans] == [
        ("repair", ", znaczy")
    ]
    assert evaluate(text)["repetitions_per100"].spans == []


def test_mattr_region_is_the_window_with_the_lowest_ttr() -> None:
    words = filler(40) + ["kot"] * 50 + filler(40, 40)
    text = " ".join(words)
    (span,) = evaluate(text, "less")["mattr50"].spans
    assert span.kind == "region"
    assert text[span.start : span.end] == " ".join(["kot"] * 50)


def test_region_follows_the_card_direction() -> None:
    words = filler(60) + ["kot", "pies"] * 25 + filler(60, 60)
    text = " ".join(words)
    # "more": the most diverse window (the earliest all-distinct one), "less": the
    # least diverse one
    (more,) = evaluate(text, "more")["mattr50"].spans
    assert text[more.start : more.end] == " ".join(words[:50])
    (less,) = evaluate(text, "less")["mattr50"].spans
    assert text[less.start : less.end] == " ".join(["kot", "pies"] * 25)
    # LSC: "less" is the smallest component, "more" the largest
    words = filler(30) + ["a", "b"] * 15
    mixed = " ".join(words)
    (big,) = evaluate(mixed, "more")["lsc_sga"].spans
    (small,) = evaluate(mixed, "less")["lsc_sga"].spans
    assert mixed[small.start : small.end] == " ".join(words[:30])
    assert mixed[big.start : big.end] == " ".join(words[15:45])


def test_region_tie_goes_to_the_earliest_window() -> None:
    words = filler(110)
    text = " ".join(words)
    (span,) = evaluate(text)["mattr50"].spans
    assert text[span.start : span.end] == " ".join(words[:50])
    (span,) = evaluate(text)["lsc_sga"].spans
    assert text[span.start : span.end] == " ".join(words[:30])


def test_ald_region_is_the_segment_with_the_fewest_content_words() -> None:
    text = " ".join(filler(50) + ["w", "na", "do", "i"] * 12 + ["w", "na"])
    (span,) = evaluate(text, "less")["ald"].spans
    assert text[span.start : span.end] == " ".join(
        ["w", "na", "do", "i"] * 12 + ["w", "na"]
    )
    (span,) = evaluate(text, "more")["ald"].spans
    assert text[span.start : span.end] == " ".join(filler(50))


def test_lsc_region_is_the_window_with_the_largest_component() -> None:
    words = filler(30) + ["a", "b"] * 15  # loops in the second half only
    text = " ".join(words)
    (span,) = evaluate(text)["lsc_sga"].spans
    # windows (15, 45) and (30, 60) both hold the loop; the earlier one wins
    assert text[span.start : span.end] == " ".join(words[15:45])

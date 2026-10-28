import pytest

from adhd_screener.metrics import (
    ald,
    compute_all,
    l1_sga,
    mattr50,
    repetitions,
    tokenize,
    word_count,
)

pytestmark = pytest.mark.unit


def test_tokenize_keeps_polish_letters_and_drops_punctuation() -> None:
    assert tokenize("Żaba, skoczyła do wody!") == ["żaba", "skoczyła", "do", "wody"]
    assert word_count("Żaba, skoczyła do wody!") == 4


def test_l1_counts_immediate_repeats() -> None:
    assert l1_sga("poszedłem do do sklepu") == 1
    assert l1_sga("poszedłem do sklepu") == 0


def test_repetitions_counts_two_word_repeats() -> None:
    assert repetitions(tokenize("w lewo w lewo i dalej")) == 1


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

import pytest

from adhd_screener.judge.windows import pack_windows, turn_offsets

pytestmark = pytest.mark.unit


def test_offsets_match_joined_text() -> None:
    turns = ("alpha", "beta", "gamma")
    text = "\n\n".join(turns)
    offs = turn_offsets(turns)
    assert text[offs[1] : offs[1] + len(turns[1])] == "beta"


def test_pack_joins_short_turns() -> None:
    turns = ("one two", "three four", "five six")
    packed = pack_windows(turns, max_words=10)
    assert len(packed) == 1
    window, start = packed[0]
    assert window == "\n\n".join(turns)
    full = "\n\n".join(turns)
    assert full[start : start + len(window)] == window


def test_long_turn_is_its_own_window() -> None:
    long = " ".join(["słowo"] * 301)
    turns = ("krótki", long, "koniec")
    packed = pack_windows(turns, max_words=300)
    assert len(packed) == 3
    full = "\n\n".join(turns)
    mid = packed[1]
    assert mid[0] == long
    assert full[mid[1] : mid[1] + len(long)] == long


def test_packing_respects_word_limit() -> None:
    a = " ".join(["a"] * 200)
    b = " ".join(["b"] * 200)
    packed = pack_windows((a, b), max_words=300)
    assert len(packed) == 2

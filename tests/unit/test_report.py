import pytest

from adhd_screener.report import _compare, _fmt, build_report
from adhd_screener.schemas import FlashcardSchema
from tests.unit.test_analysis import card, filler, make_norm

pytestmark = pytest.mark.unit

STUTTER = filler(60) + " ten ten ale ale"


def cards() -> list[FlashcardSchema]:
    return [
        card("L1", "more"),
        card("repetitions", "more"),
        card("MATTR", "less"),
        card("TNW", "more"),
        card("unfilled_pauses", "more"),
        card("ND", "more"),
    ]


def test_report_is_a_standalone_page_with_all_sections() -> None:
    page = build_report(STUTTER, cards(), make_norm(), source="test")
    assert page.startswith("<!doctype html>")
    for heading in (
        "Tekst z zaznaczonymi fragmentami",
        "Fiszki z odchyleniem",
        "Pomiary",
        "Kontekst i fiszki niesprawdzone",
        "Ograniczenia",
    ):
        assert f"<h2>{heading}</h2>" in page


def test_deviating_text_has_marks_and_quoted_fragments() -> None:
    page = build_report(STUTTER, cards(), make_norm())
    assert "<mark title=" in page
    assert "«ten ten»" in page
    assert "Stwierdzono odchylenia" in page
    assert "To nie jest diagnoza" in page


def test_cards_with_the_same_evidence_are_listed_together() -> None:
    page = build_report(STUTTER, cards(), make_norm())
    assert page.count("«ten ten»") == 1  # L1 and repetitions share one list


def test_clean_text_has_no_marks() -> None:
    page = build_report(filler(80), cards(), make_norm())
    assert "<mark title=" not in page  # the legend has marks, the text has none
    assert "Brak odchyleń, więc nic nie jest zaznaczone." in page
    assert "Nie stwierdzono odchylenia" in page


def test_unchecked_cards_are_listed_with_a_reason() -> None:
    page = build_report(STUTTER, cards(), make_norm())
    assert "dotyczy mowy" in page
    assert "brak funkcji w rejestrze" in page or "czeka na ocenę LLM" in page


def test_short_text_is_not_tested() -> None:
    page = build_report("kot " * 20, cards(), make_norm())
    assert "mniej niż 60 słów" in page
    assert "<mark title=" not in page


def test_text_and_card_names_are_escaped() -> None:
    evil = card("L1", "more").model_copy(update={"measure": "<b>x</b> (L1)"})
    page = build_report("<script>alert(1)</script> " + STUTTER, [evil], make_norm())
    assert "<script>" not in page
    assert "<b>x</b>" not in page
    assert "&lt;script&gt;" in page


def test_source_is_escaped_and_under_100_words_is_warned() -> None:
    page = build_report(STUTTER, cards(), make_norm(), source="<i>x</i>")
    assert "<i>x</i>" not in page
    assert "mniej niż 100 słów" in page


def test_fmt_keeps_integer_zeros() -> None:
    assert (_fmt(0, 0), _fmt(10, 0), _fmt(120.0), _fmt(0.5, 3)) == (
        "0",
        "10",
        "120",
        "0.5",
    )


def test_compare_digits_agree_with_relation() -> None:
    digits = (3, 4, 5, 6)
    assert _compare(0.8134, 0.8126, ">", digits) == "0.8134 &gt; 0.8126"
    assert _compare(0.8126, 0.8134, "<", digits) == "0.8126 &lt; 0.8134"
    assert _compare(0.8128, 0.8132, "≤", digits) == "0.813 ≤ 0.813"
    assert _compare(0.8134, 0.8126, "≥", digits) == "0.813 ≥ 0.813"
    assert _compare(3, 1, ">", (0,)) == "3 &gt; 1"

from datetime import date

import pytest

from adhd_screener.contracts import AnalysisInput, Flashcard
from adhd_screener.contracts.screening import CardResult
from adhd_screener.screening import METRICS, HtmlReportRenderer, NormAnalyzer
from adhd_screener.screening.renderer import _compare, _fmt
from adhd_screener.screening.report import build_report
from tests.unit.screening.cards import contract_card as card
from tests.unit.screening.test_analysis import filler, make_norm

pytestmark = pytest.mark.unit

STUTTER = filler(60) + " ten ten ale ale"


def cards() -> list[Flashcard]:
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


def test_truncated_evidence_says_how_many_fragments_are_shown() -> None:
    words = ("dom", "kot", "las", "rak", "sok", "żuk", "pies")
    text = filler(60) + " " + " ".join(f"{w} {w} i" for w in words)
    page = build_report(text, [card("repetitions", "more")], make_norm())
    assert page.count("<li>powtórzenie: «") == 5
    assert "pokazano 5 z 7 fragmentów" in page
    few = build_report(STUTTER, [card("repetitions", "more")], make_norm())
    assert "«ten ten»" in few
    assert "pokazano" not in few


def test_clean_text_has_no_marks() -> None:
    page = build_report(filler(80), cards(), make_norm())
    assert "<mark title=" not in page  # the legend has marks, the text has none
    assert "Brak odchyleń, więc nic nie jest zaznaczone." in page
    assert "Nie stwierdzono odchylenia" in page


def test_unchecked_cards_are_listed_with_a_reason() -> None:
    page = build_report(STUTTER, cards(), make_norm())
    assert "dotyczy mowy" in page
    assert "brak funkcji w kodzie dla tej miary" in page
    assert "niezbudowana" not in page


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


def test_rev2_shows_judge_column_and_llm_section() -> None:
    analyzer = NormAnalyzer(METRICS, make_norm(), None, clock=lambda: date(2026, 3, 4))
    cards_in = cards()
    rep = analyzer.analyze(AnalysisInput(patient_turns=(STUTTER,)), cards_in)
    llm_card = cards_in[-1]
    items = list(rep.items)
    items[1] = items[1].model_copy(
        update={"judge": "rejected", "status": "deviation", "method": "norm"}
    )
    items[-1] = CardResult(
        card_id=llm_card.id,
        card_version=llm_card.version,
        metric_name=llm_card.measure,
        status="deviation",
        method="llm",
        note="sygnał",
        show=True,
    )
    judged = rep.model_copy(
        update={
            "items": tuple(items),
            "provenance": rep.provenance.model_copy(update={"judge_pass": "fake:abc"}),
        }
    )
    page = HtmlReportRenderer().render(judged)
    assert "<th>Model oceniający</th>" in page
    assert "odrzucone" in page
    assert "Ocena modelu językowego" in page
    assert f"v{llm_card.version}" in page
    page_rev1 = HtmlReportRenderer().render(rep)
    assert "<th>Model oceniający</th>" not in page_rev1
    assert "Ocena modelu językowego" not in page_rev1


def test_the_renderer_reads_only_the_report() -> None:
    analyzer = NormAnalyzer(METRICS, make_norm(), None, clock=lambda: date(2026, 3, 4))
    report = analyzer.analyze(
        AnalysisInput(patient_turns=(STUTTER,), source="sesja 7"),
        cards(),
    )
    page = HtmlReportRenderer().render(report)
    assert "2026-03-04 · sesja 7" in page
    assert "populacja fiszek: adult" in page  # no population: the cards' one
    empty = HtmlReportRenderer().render(
        report.model_copy(update={"items": (), "card_snapshots": ()})
    )
    assert "populacja fiszek: brak fiszek" in empty


ENGLISH = (
    "the quick brown fox is jumping over the lazy dog and that is why it works "
    "with the rest of the group to find the way back home "
) * 3


def test_long_and_non_polish_texts_are_warned_but_not_reclassified() -> None:
    plain = build_report(STUTTER, cards(), make_norm())
    assert "więcej niż 300 słów" not in plain
    assert "nie jest po polsku" not in plain

    long = build_report(filler(120) + " ten ten " + filler(200), cards(), make_norm())
    assert "więcej niż 300 słów" in long

    english = build_report(ENGLISH, cards(), make_norm())
    assert "nie jest po polsku" in english
    assert "Zjawisk z odchyleniem" in english  # still scored, only warned

    polish = build_report(ENGLISH + " żółć", cards(), make_norm())
    assert "nie jest po polsku" not in polish  # a Polish letter is enough


def test_two_stop_words_or_a_short_text_do_not_look_english() -> None:
    few = "the " + filler(80) + " and"
    assert "nie jest po polsku" not in build_report(few, cards(), make_norm())
    short = "the and is to of " * 5  # 25 words
    assert "nie jest po polsku" not in build_report(short, cards(), make_norm())


def test_rev2_footer_names_model_prompt_and_anonymiser() -> None:
    analyzer = NormAnalyzer(METRICS, make_norm(), None, clock=lambda: date(2026, 3, 4))
    rep = analyzer.analyze(AnalysisInput(patient_turns=(STUTTER,)), [cards()[0]])
    assert "Model:" not in HtmlReportRenderer().render(rep)
    prov = rep.provenance.model_copy(
        update={
            "model": "gpt-x",
            "prompt_hash": "0123456789abcdef9999",
            "anonymiser": "regex@1",
            "judge_pass": "gpt-x:0123456789abcdef9999",
        }
    )
    page = HtmlReportRenderer().render(rep.model_copy(update={"provenance": prov}))
    assert "Model: gpt-x" in page
    assert "prompt modelu oceniającego: 0123456789ab" in page
    assert "anonimizator: regex@1" in page

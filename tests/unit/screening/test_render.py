import pytest

from adhd_screener.screening.render import highlight_html, legend_html
from adhd_screener.screening.spans import Span

pytestmark = pytest.mark.unit


def test_highlight_marks_the_span_and_escapes_the_text() -> None:
    text = "a <script> b b"
    html = highlight_html(text, [Span(11, 14, "repeat", "l1")])
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert html.count("<mark") == 1
    assert ">b b</mark>" in html


def test_highlight_without_spans_has_no_mark_and_no_newline() -> None:
    html = highlight_html("jeden\n\ndwa", [])
    assert "<mark" not in html
    assert "\n" not in html
    assert "<br><br>" in html


def test_highlight_title_names_kind_and_measure() -> None:
    html = highlight_html("ten ten", [Span(0, 7, "repeat", "l1_loops,nope")])
    assert 'title="powtórzenie: ' in html
    assert "nope" in html  # an unknown key is shown as it is, not a crash


def test_legend_lists_every_kind() -> None:
    legend = legend_html()
    for label in ("powtórzenie", "naprawa", "okno"):
        assert label in legend

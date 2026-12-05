import pytest

from adhd_screener.screening.metrics import Span
from adhd_screener.screening.spans import merge_spans, render_segments

pytestmark = pytest.mark.unit


def span(start: int, end: int, kind: str = "repeat", key: str = "a") -> Span:
    return Span(start, end, kind, key)


def test_merge_spans_joins_overlaps_of_the_same_kind() -> None:
    merged = merge_spans([span(10, 20), span(0, 7), span(5, 12), span(30, 32)])
    assert [(s.start, s.end) for s in merged] == [(0, 20), (30, 32)]


def test_merge_spans_keeps_touching_spans_and_other_kinds_apart() -> None:
    merged = merge_spans([span(0, 5), span(5, 9), span(2, 8, "repair")])
    assert [(s.start, s.end, s.kind) for s in merged] == [
        (0, 5, "repeat"),
        (2, 8, "repair"),
        (5, 9, "repeat"),
    ]


def test_merge_spans_lists_the_measures_once() -> None:
    merged = merge_spans(
        [span(0, 6, key="l1"), span(0, 6, key="rep"), span(3, 9, key="l1")]
    )
    assert len(merged) == 1
    assert merged[0].metric_key == "l1,rep"
    assert merge_spans([]) == []


def test_render_segments_cuts_the_text_at_span_edges() -> None:
    text = "ten ten sklep, znaczy lasek"
    spans = [span(0, 7), span(13, 21, "repair")]
    assert render_segments(text, spans) == [
        ("ten ten", ("repeat",)),
        (" sklep", ()),
        (", znaczy", ("repair",)),
        (" lasek", ()),
    ]
    assert "".join(t for t, _ in render_segments(text, spans)) == text


def test_render_segments_lists_every_kind_on_overlap() -> None:
    assert render_segments("abcdef", [span(0, 4), span(2, 6, "region")]) == [
        ("ab", ("repeat",)),
        ("cd", ("region", "repeat")),
        ("ef", ("region",)),
    ]
    assert render_segments("abc", []) == [("abc", ())]

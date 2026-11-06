from html import escape

from adhd_screener.metrics import METRICS
from adhd_screener.spans import Span, render_segments

KIND_STYLE = {
    "repeat": ("powtórzenie", "#f7b731"),
    "repair": ("naprawa", "#fd9644"),
    "region": ("okno (przybliżone)", "#a5d8ff"),
}

BOX = (
    "padding:12px;border:1px solid rgba(128,128,128,.4);border-radius:6px;"
    "line-height:1.6"
)


def legend_html() -> str:
    return " · ".join(
        f'<mark style="background:{color};color:#000;padding:0 4px">{label}</mark>'
        for label, color in KIND_STYLE.values()
    )


def highlight_html(text: str, spans: list[Span]) -> str:
    parts: list[str] = []
    pos = 0
    for chunk, kinds in render_segments(text, spans):
        a, b = pos, pos + len(chunk)
        pos = b
        body = escape(chunk).replace("\n", "<br>")
        if not kinds:
            parts.append(body)
            continue
        keys = sorted(
            {
                key
                for s in spans
                if s.start < b and s.end > a
                for key in s.metric_key.split(",")
            }
        )
        names = ", ".join(METRICS[k].name if k in METRICS else k for k in keys)
        labels = "/".join(KIND_STYLE[k][0] for k in kinds)
        color = KIND_STYLE[min(kinds, key=list(KIND_STYLE).index)][1]
        parts.append(
            f'<mark title="{escape(labels)}: {escape(names)}" '
            f'style="background:{color};color:#000;padding:0 2px;'
            f'border-radius:3px">{body}</mark>'
        )
    return f'<div style="{BOX}">{"".join(parts)}</div>'

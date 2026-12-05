from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str
    metric_key: str


@dataclass
class Result:
    value: float | None
    spans: list[Span] = field(default_factory=list)


def merge_spans(spans: list[Span]) -> list[Span]:
    merged: list[Span] = []
    for span in sorted(spans, key=lambda s: (s.kind, s.start)):
        last = merged[-1] if merged else None
        if last is None or last.kind != span.kind or span.start >= last.end:
            merged.append(span)
            continue
        keys = last.metric_key.split(",")
        if span.metric_key not in keys:
            keys.append(span.metric_key)
        merged[-1] = replace(
            last, end=max(last.end, span.end), metric_key=",".join(keys)
        )
    return sorted(merged, key=lambda s: (s.start, s.end))


def render_segments(text: str, spans: list[Span]) -> list[tuple[str, tuple[str, ...]]]:
    cuts = sorted({0, len(text), *(p for s in spans for p in (s.start, s.end))})
    out: list[tuple[str, tuple[str, ...]]] = []
    for a, b in zip(cuts, cuts[1:], strict=False):
        kinds = tuple(sorted({s.kind for s in spans if s.start < b and s.end > a}))
        if out and out[-1][1] == kinds:
            out[-1] = (out[-1][0] + text[a:b], kinds)
        else:
            out.append((text[a:b], kinds))
    return out

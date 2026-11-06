from datetime import date
from html import escape
from typing import Literal

from adhd_screener.analysis import CardStatus, Report, analyze
from adhd_screener.metrics import METRICS, NORM_MAX_WORDS, NORM_MIN_WORDS
from adhd_screener.norm import Norm, Null, count_cutoff
from adhd_screener.render import KIND_STYLE, highlight_html, legend_html
from adhd_screener.schemas import FlashcardSchema

EVIDENCE_LIMIT = 5
REGION_CHARS = 120
QUOTE_CHARS = 260
SHORT_TEXT_WORDS = 100

DIRECTION = {"more": "więcej", "less": "mniej"}
STATUS = {"deviation": "odchylenie", "in_range": "w normie"}
NOT_CHECKED = {
    "too_short": f"tekst ma mniej niż {NORM_MIN_WORDS} słów",
    "untestable": "licznik nie może spaść poniżej 0, więc fiszka „mniej” nie ma testu",
    "speech_only": "miara dotyczy mowy, nie tekstu pisanego",
    "needs_annotation": "wymaga ręcznej adnotacji",
    "awaiting_llm": "brak funkcji w rejestrze; oceni ją warstwa LLM (niezbudowana)",
}
LIMITS = [
    "Referencją są recenzje PolEmo 2.0, a nie grupa kontrolna; odsetek tekstów "
    "referencyjnych dotyczy recenzji, dla czatu jest nieznany.",
    "Około 7,6% zwykłych tekstów ma co najmniej jedno odchylenie (zestaw 8 fiszek, "
    "held-out PolEmo). Narzędzie nie zostało zwalidowane jako przesiew ADHD.",
    "Powtórzenia i naprawy są liczone leksykalnie (np. „ha ha ha”, „znaczy”) i mogą "
    "dawać fałszywe trafienia.",
]
CSS = (
    "body{font-family:system-ui,sans-serif;max-width:920px;margin:2rem auto;"
    "padding:0 1rem;line-height:1.5;color:#222}"
    ".rep{line-height:1.5}.rep h1{margin-bottom:.2rem}"
    ".rep h2{border-bottom:1px solid rgba(128,128,128,.4);padding-bottom:.2rem;"
    "margin-top:1.6rem}"
    ".rep table{border-collapse:collapse;margin:.5rem 0;width:100%}"
    ".rep th,.rep td{border:1px solid #ccc;padding:4px 10px;text-align:left;"
    "vertical-align:top}.rep th{background:rgba(128,128,128,.15)}"
    ".rep .meta{color:#666;margin:0}"
    ".rep .summary{border-left:4px solid #888;padding:.4rem 1rem;"
    "background:rgba(128,128,128,.08)}"
    ".rep .dev{font-weight:600}.rep .quote{color:#555;font-size:.9em}"
    ".rep small{color:#666}"
)


def _fmt(x: float | None, digits: int = 2) -> str:
    if x is None:
        return "—"
    out = f"{x:.{digits}f}"
    return out.rstrip("0").rstrip(".") if digits else out


def _pct(item: CardStatus) -> str:
    return "—" if item.percentile is None else f"P{item.percentile:.0f}"


def _compare(x: float, cutoff: float, op: str, digits: tuple[int, ...]) -> str:
    strict = op in (">", "<")
    sign = 1 if op in (">", "≥") else -1
    d = digits[-1]
    for d in digits:
        gap = sign * (float(f"{x:.{d}f}") - float(f"{cutoff:.{d}f}"))
        if gap > 0 or (gap == 0 and not strict):
            break
    return (
        f"{_fmt(x, d)} {op.replace('<', '&lt;').replace('>', '&gt;')} {_fmt(cutoff, d)}"
    )


def _threshold(item: CardStatus, text: str, n_words: int, norm: Norm) -> str:
    if item.metric_key is None or item.value is None or item.observed is None:
        return "—"
    tail = norm.tails[item.metric_key]
    digits = (0,) if tail.basis == "count" else (3, 4, 5, 6)
    if METRICS[item.metric_key].context_only:
        return _fmt(item.observed, digits[0])
    dev = item.status == "deviation"
    if item.card.direction == "more":
        cutoff = count_cutoff(tail, n_words, norm.alpha)
        return _compare(item.observed, cutoff, ">" if dev else "≤", digits)
    return _compare(item.observed, tail.low, "<" if dev else "≥", digits)


def _fragments(item: CardStatus, text: str) -> list[str]:
    out: list[str] = []
    for span in sorted(item.spans, key=lambda s: (s.kind == "region", s.start)):
        piece = " ".join(text[span.start : span.end].split())
        if span.kind == "region" and len(piece) > REGION_CHARS:
            piece = piece[:REGION_CHARS].rstrip() + "…"
        line = f"{KIND_STYLE[span.kind][0]}: «{escape(piece)}»"
        if piece and line not in out:
            out.append(line)
    return out[:EVIDENCE_LIMIT]


def _source(card: FlashcardSchema) -> str:
    quote = " ".join((card.quotes[0] if card.quotes else "").split())
    if not quote:
        return ""
    if len(quote) > QUOTE_CHARS:
        quote = quote[:QUOTE_CHARS].rstrip() + "…"
    return f'<div class="quote">Źródło: „{escape(quote)}”</div>'


def _table(head: list[str], rows: list[list[str]]) -> str:
    cells = "".join(f"<th>{h}</th>" for h in head)
    body = "".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows
    )
    return f"<table><tr>{cells}</tr>{body}</table>"


def _summary(rep: Report, tested: list[CardStatus]) -> str:
    head = escape(rep.headline)
    note = escape(rep.base_rate_note) if tested else ""
    return (
        f'<div class="summary"><p>{head} {note}</p>'
        "<p><small>To nie jest diagnoza ani ocena prawdopodobieństwa ADHD, tylko "
        "sygnał do przeglądu przez klinicystę.</small></p></div>"
    )


def _findings(deviations: list[CardStatus], text: str) -> str:
    if not deviations:
        return "<p>Brak odchyleń.</p>"
    groups: dict[tuple[str, ...], list[CardStatus]] = {}
    for item in deviations:
        groups.setdefault(tuple(_fragments(item, text)), []).append(item)
    parts: list[str] = []
    for fragments, items in groups.items():
        cards = "".join(
            f'<p class="dev">{escape(i.card.measure)} '
            f"<small>({DIRECTION[i.card.direction]}, {escape(i.card.population)})"
            f"</small></p>{_source(i.card)}"
            for i in items
        )
        evidence = "".join(f"<li>{f}</li>" for f in fragments) or "<li>brak</li>"
        parts.append(f"{cards}<ul>{evidence}</ul>")
    note = (
        "<p><small>„Okno” to przybliżona atrybucja (najbardziej skrajne okno "
        "miary), a nie przyczyna odchylenia.</small></p>"
        if any(s.kind == "region" for i in deviations for s in i.spans)
        else ""
    )
    return "".join(parts) + note


def _measurements(tested: list[CardStatus], text: str, norm: Norm, n_words: int) -> str:
    if not tested:
        return "<p>Brak testowanych pomiarów.</p>"
    rows = [
        [
            escape(i.card.measure),
            DIRECTION[i.card.direction],
            _threshold(i, text, n_words, norm),
            _pct(i),
            f'<span class="{"dev" if i.status == "deviation" else ""}">'
            f"{STATUS[i.status]}</span>",
        ]
        for i in tested
    ]
    return _table(
        [
            "Fiszka",
            "Kierunek",
            "Test (obserwowane vs próg)",
            "Percentyl",
            "Wynik",
        ],
        rows,
    )


def _not_checked(rep: Report) -> str:
    parts: list[str] = []
    if rep.context:
        shown = "; ".join(
            f"{METRICS[c.metric_key].name}: {_fmt(c.value)} (P{c.percentile:.0f})"
            for c in rep.context
        )
        parts.append(f"<p><b>Kontekst (pokazany, nie liczony):</b> {shown}</p>")
    skipped = [i for i in rep.items if i.reason in NOT_CHECKED]
    if skipped:
        rows = [[escape(i.card.measure), NOT_CHECKED[i.reason or ""]] for i in skipped]
        parts.append(
            "<p><b>Nie sprawdzono:</b></p>" + _table(["Fiszka", "Powód"], rows)
        )
    for u in rep.unmatched_deviations:
        parts.append(
            f"<p>Odchylenie bez fiszki: {METRICS[u.metric_key].name} ({u.direction}), "
            f"{_fmt(u.value)}, P{u.percentile:.0f}. Żadna aktywna fiszka nie nazywa "
            "tego kierunku, więc nie jest to wynik.</p>"
        )
    return "".join(parts) or "<p>Brak.</p>"


def build_report(
    text: str,
    cards: list[FlashcardSchema],
    norm: Norm,
    null: Null | None = None,
    population: Literal["adult", "kids"] | None = None,
    source: str = "tekst własny",
) -> str:
    rep = analyze(text, cards, norm, null, population)
    rep_population = cards[0].population if cards else "brak fiszek"
    deviations = [i for i in rep.items if i.status == "deviation"]
    tested = [i for i in rep.items if i.status in ("deviation", "in_range")]
    limits = list(LIMITS)
    if NORM_MIN_WORDS <= rep.n_words < SHORT_TEXT_WORDS:
        limits.append(
            f"Tekst ma mniej niż {SHORT_TEXT_WORDS} słów: ogon „mniej” dla LSC jest w "
            "tym zakresie zawyżony, więc pojedyncze odchylenie LSC nie jest sygnałem."
        )
    marked = (
        f"{legend_html()}<p></p>{highlight_html(text, rep.highlights)}"
        "<p><small>Zaznaczone są tylko ślady fiszek z odchyleniem.</small></p>"
        if rep.highlights
        else "<p>Brak odchyleń, więc nic nie jest zaznaczone.</p>"
    )
    body = (
        '<div class="rep"><h1>Raport z analizy językowej tekstu</h1>'
        f'<p class="meta">{date.today().isoformat()} · {escape(source)} · '
        f"{rep.n_words} słów · populacja fiszek: {population or rep_population} · "
        f"referencja PolEmo 2.0, {NORM_MIN_WORDS}–{NORM_MAX_WORDS} słów</p>"
        f"{_summary(rep, tested)}"
        f"<h2>Tekst z zaznaczonymi fragmentami</h2>{marked}"
        f"<h2>Fiszki z odchyleniem</h2>{_findings(deviations, text)}"
        f"<h2>Pomiary</h2>{_measurements(tested, text, norm, rep.n_words)}"
        f"<h2>Kontekst i fiszki niesprawdzone</h2>{_not_checked(rep)}"
        "<h2>Ograniczenia</h2><ul>"
        + "".join(f"<li>{escape(x)}</li>" for x in limits)
        + "</ul></div>"
    )
    return (
        '<!doctype html><html lang="pl"><head><meta charset="utf-8">'
        "<title>Raport z analizy językowej tekstu</title>"
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )

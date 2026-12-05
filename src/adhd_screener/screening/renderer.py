from collections.abc import Mapping, Sequence
from html import escape

from adhd_screener.contracts import AnalysisReport, CardResult, Flashcard
from adhd_screener.screening.analysis import base_rate_note, headline
from adhd_screener.screening.metrics import NORM_MAX_WORDS, NORM_MIN_WORDS
from adhd_screener.screening.render import KIND_STYLE, highlight_html, legend_html
from adhd_screener.screening.spans import Span

Pair = tuple[CardResult, Flashcard]

EVIDENCE_LIMIT = 5
REGION_CHARS = 120
QUOTE_CHARS = 260
SHORT_TEXT_WORDS = 100
POLISH_LETTERS = frozenset("ąćęłńóśźż")
ENGLISH_STOP = frozenset({"the", "and", "is", "to", "of", "that", "it", "with"})
WARN_STYLE = (  # inline: the shared stylesheet is part of every stored report
    "border-left:4px solid #c60;padding:.3rem 1rem;color:#8a4500;font-weight:600"
)
ENGLISH_MIN_WORDS = 60
ENGLISH_MIN_STOP = 3  # distinct: Polish "to" alone must not look English

DIRECTION = {"more": "więcej", "less": "mniej"}
STATUS = {"deviation": "odchylenie", "in_range": "w normie"}
WHERE = {
    "below": "poniżej typowego zakresu",
    "within": "w typowym zakresie",
    "above": "powyżej typowego zakresu",
}
NOT_CHECKED = {
    "too_short": f"tekst ma mniej niż {NORM_MIN_WORDS} słów",
    "untestable": "licznik nie może spaść poniżej 0, więc fiszka „mniej” nie ma testu",
    "speech_only": "miara dotyczy mowy, nie tekstu pisanego",
    "needs_annotation": "wymaga ręcznej adnotacji",
    "awaiting_llm": "brak funkcji w kodzie dla tej miary",
    "no_match": "karta nie dotyczy tego tekstu",
}
JUDGE = {
    "confirmed": "potwierdzone",
    "rejected": "odrzucone",
    "abstained": "wstrzymane",
}
LLM_STATUS = {
    "deviation": "obecne",
    "in_range": "brak",
    "not_checked": "nie dotyczy",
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


def _threshold(item: CardResult, card: Flashcard) -> str:
    if item.observed is None or item.cutoff is None:
        return "—"
    digits = (0,) if item.basis == "count" else (3, 4, 5, 6)
    if item.reason == "context_only":
        return _fmt(item.observed, digits[0])
    dev = item.status == "deviation"
    if card.direction == "more":
        return _compare(item.observed, item.cutoff, ">" if dev else "≤", digits)
    return _compare(item.observed, item.cutoff, "<" if dev else "≥", digits)


def _fragments(item: CardResult, text: str) -> list[str]:
    out: list[str] = []
    for span in sorted(item.evidence, key=lambda s: (s.kind == "region", s.start)):
        piece = " ".join(text[span.start : span.end].split())
        if span.kind == "region" and len(piece) > REGION_CHARS:
            piece = piece[:REGION_CHARS].rstrip() + "…"
        label = KIND_STYLE.get(span.kind, ("fragment LLM", ""))[0]
        line = f"{label}: «{escape(piece)}»"
        if piece and line not in out:
            out.append(line)
    return out


def _evidence_list(fragments: Sequence[str], empty: str) -> str:
    shown = fragments[:EVIDENCE_LIMIT]
    items = "".join(f"<li>{f}</li>" for f in shown) or f"<li>{empty}</li>"
    more = (
        f"<p><small>pokazano {len(shown)} z {len(fragments)} fragmentów</small></p>"
        if len(fragments) > len(shown)
        else ""
    )
    return f"<ul>{items}</ul>{more}"


def _source(card: Flashcard) -> str:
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


def _summary(rep: AnalysisReport, tested: list[Pair]) -> str:
    head = escape(
        headline(rep.n_words, rep.n_active, rep.n_deviating, rep.n_cards_deviating)
    )
    note = escape(base_rate_note(rep.base_rate, rep.n_deviating)) if tested else ""
    return (
        f'<div class="summary"><p>{head} {note}</p>'
        "<p><small>To nie jest diagnoza ani ocena prawdopodobieństwa ADHD, tylko "
        "sygnał do przeglądu przez klinicystę.</small></p></div>"
    )


def _warnings(text: str, n_words: int) -> str:
    """Visible cautions about text outside the reference; statuses are not changed."""
    lines: list[str] = []
    if n_words > NORM_MAX_WORDS:
        lines.append(
            f"Tekst ma więcej niż {NORM_MAX_WORDS} słów, czyli wychodzi poza zakres "
            f"referencji ({NORM_MIN_WORDS}–{NORM_MAX_WORDS} słów); porównanie z "
            "normą jest mniej wiarygodne."
        )
    words = text.casefold().split()
    english = ENGLISH_STOP & {w.strip(".,;:!?\"'()") for w in words}
    if (
        n_words >= ENGLISH_MIN_WORDS
        and not POLISH_LETTERS & set(text.casefold())
        and len(english) >= ENGLISH_MIN_STOP
    ):
        lines.append(
            "Tekst wygląda na angielski (nie jest po polsku): miary używają "
            "polskich list słów i referencji polskich recenzji, więc wynik "
            "nie jest wiarygodny."
        )
    return "".join(f'<p style="{WARN_STYLE}">⚠ {escape(x)}</p>' for x in lines)


def _provenance(rep: AnalysisReport) -> str:
    prov = rep.provenance
    parts = [
        f"Model: {escape(prov.model)}" if prov.model else "",
        f"prompt modelu oceniającego: {escape(prov.prompt_hash[:12])}"
        if prov.prompt_hash
        else "",
        f"anonimizator: {escape(prov.anonymiser)}" if prov.anonymiser else "",
    ]
    shown = " · ".join(p for p in parts if p)
    return f'<p class="meta">{shown}</p>' if shown else ""


def _version_tag(card: Flashcard, *, show: bool) -> str:
    return f" v{card.version}" if show else ""


def _findings(deviations: list[Pair], text: str, *, show_version: bool) -> str:
    if not deviations:
        return "<p>Brak odchyleń.</p>"
    groups: dict[tuple[str, ...], list[Pair]] = {}
    for item, card in deviations:
        groups.setdefault(tuple(_fragments(item, text)), []).append((item, card))
    parts: list[str] = []
    for fragments, pairs in groups.items():
        listed = "".join(
            f'<p class="dev">{escape(c.measure)}'
            f"{_version_tag(c, show=show_version)} "
            f"<small>({DIRECTION[c.direction]}, {escape(c.population)})"
            f"</small></p>{_source(c)}{_explanation(i)}"
            for i, c in pairs
        )
        parts.append(listed + _evidence_list(fragments, "brak"))
    note = (
        "<p><small>„Okno” to przybliżona atrybucja (najbardziej skrajne okno "
        "miary), a nie przyczyna odchylenia.</small></p>"
        if any(s.kind == "region" for i, _ in deviations for s in i.evidence)
        else ""
    )
    return "".join(parts) + note


def _explanation(item: CardResult) -> str:
    if not item.note:
        return ""
    return (
        "<p><small>Objaśnienie z literatury (model językowy, nie ocena pacjenta): "
        f"{escape(item.note)}</small></p>"
    )


def _judge_cell(item: CardResult) -> str:
    return JUDGE[item.judge] if item.judge else "–"


def _measurements(tested: list[Pair], *, judge_column: bool) -> str:
    if not tested:
        return "<p>Brak testowanych pomiarów.</p>"
    rows = []
    for i, c in tested:
        row = [
            escape(c.measure),
            DIRECTION[c.direction],
            _threshold(i, c),
        ]
        if judge_column:
            row.append(_judge_cell(i))
        row.append(
            f'<span class="{"dev" if i.status == "deviation" else ""}">'
            f"{STATUS[i.status]}</span>"
        )
        rows.append(row)
    head = [
        "Fiszka",
        "Kierunek",
        "Test (obserwowane vs próg)",
    ]
    if judge_column:
        head.append("Model oceniający")
    head.append("Wynik")
    return _table(head, rows)


def _llm_section(pairs: list[Pair], text: str) -> str:
    llm = [(i, c) for i, c in pairs if i.method == "llm"]
    if not llm:
        return ""
    parts: list[str] = []
    for item, card in llm:
        verdict = LLM_STATUS.get(item.status, item.status)
        if item.reason == "no_match":
            verdict = "nie dotyczy"
        note = f"<p><small>{escape(item.note)}</small></p>" if item.note else ""
        parts.append(
            f'<p class="dev">{escape(card.measure)} v{card.version} '
            f"<small>({DIRECTION[card.direction]}, {escape(card.population)})"
            f"</small>: {escape(verdict)}</p>"
            f"{note}{_source(card)}"
            f"{_evidence_list(_fragments(item, text), 'brak cytatu')}"
        )
    return "<h2>Ocena modelu językowego (bez porównania z normą)</h2>" + "".join(parts)


def _not_checked(rep: AnalysisReport, pairs: list[Pair]) -> str:
    parts: list[str] = []
    section = rep.norm_section
    context = section.context if section else ()
    if context:
        shown = "; ".join(
            f"{c.metric_name}: {_fmt(c.value)} ({WHERE[c.where]})" for c in context
        )
        parts.append(f"<p><b>Kontekst (pokazany, nie liczony):</b> {shown}</p>")
    skipped = [
        (i, c) for i, c in pairs if i.reason in NOT_CHECKED and i.method == "norm"
    ]
    if skipped:
        rows = [[escape(c.measure), NOT_CHECKED[i.reason or ""]] for i, c in skipped]
        parts.append(
            "<p><b>Nie sprawdzono:</b></p>" + _table(["Fiszka", "Powód"], rows)
        )
    for u in section.unmatched_deviations if section else ():
        parts.append(
            f"<p>Odchylenie bez fiszki: {u.metric_name} ({u.direction}), "
            f"{_fmt(u.value)}. Żadna aktywna fiszka nie nazywa "
            "tego kierunku, więc nie jest to wynik.</p>"
        )
    return "".join(parts) or "<p>Brak.</p>"


def _spans(report: AnalysisReport) -> list[Span]:
    return [Span(s.start, s.end, s.kind, s.metric_key) for s in report.highlights]


def _names(items: Sequence[CardResult]) -> Mapping[str, str]:
    return {
        i.metric_key: i.metric_name for i in items if i.metric_key and i.metric_name
    }


class HtmlReportRenderer:
    """The clinician's document: a self-contained Polish HTML page."""

    def render(self, report: AnalysisReport) -> str:
        rep, text = report, report.text
        pairs = list(zip(rep.items, rep.card_snapshots, strict=True))
        norm = [(i, c) for i, c in pairs if i.method == "norm"]
        deviations = [(i, c) for i, c in norm if i.status == "deviation"]
        tested = [(i, c) for i, c in norm if i.status in ("deviation", "in_range")]
        judge_column = any(i.judge for i, _ in pairs)
        show_version = rep.provenance.judge_pass is not None
        population = rep.population or (
            rep.card_snapshots[0].population if rep.card_snapshots else "brak fiszek"
        )
        limits = list(LIMITS)
        if NORM_MIN_WORDS <= rep.n_words < SHORT_TEXT_WORDS:
            limits.append(
                f"Tekst ma mniej niż {SHORT_TEXT_WORDS} słów: ogon „mniej” dla LSC "
                "jest w tym zakresie zawyżony, więc pojedyncze odchylenie LSC nie "
                "jest sygnałem."
            )
        highlighted = highlight_html(text, _spans(rep), _names(rep.items))
        marked = (
            f"{legend_html()}<p></p>{highlighted}"
            "<p><small>Zaznaczone są tylko ślady fiszek z odchyleniem.</small></p>"
            if rep.highlights
            else "<p>Brak odchyleń, więc nic nie jest zaznaczone.</p>"
        )
        body = (
            '<div class="rep"><h1>Raport z analizy językowej tekstu</h1>'
            f'<p class="meta">{rep.created_on.isoformat()} · {escape(rep.source)} · '
            f"{rep.n_words} słów · populacja fiszek: {population} · "
            f"referencja PolEmo 2.0, {NORM_MIN_WORDS}–{NORM_MAX_WORDS} słów</p>"
            f"{_summary(rep, tested)}{_warnings(text, rep.n_words)}"
            f"<h2>Tekst z zaznaczonymi fragmentami</h2>{marked}"
            f"<h2>Fiszki z odchyleniem</h2>"
            f"{_findings(deviations, text, show_version=show_version)}"
            f"<h2>Pomiary</h2>{_measurements(tested, judge_column=judge_column)}"
            f"{_llm_section(pairs, text)}"
            f"<h2>Kontekst i fiszki niesprawdzone</h2>{_not_checked(rep, pairs)}"
            "<h2>Ograniczenia</h2><ul>"
            + "".join(f"<li>{escape(x)}</li>" for x in limits)
            + f"</ul>{_provenance(rep)}</div>"
        )
        return (
            '<!doctype html><html lang="pl"><head><meta charset="utf-8">'
            "<title>Raport z analizy językowej tekstu</title>"
            f"<style>{CSS}</style></head><body>{body}</body></html>"
        )

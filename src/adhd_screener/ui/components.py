from html import escape

from adhd_screener.ui.flashcards import (
    STATUS_LABELS,
    Flashcard,
    FlashcardStatus,
    Proposal,
)

ACCENT = "#0E5E6F"

_CHIP_STYLES: dict[FlashcardStatus, str] = {
    "staged": "background:#FFF1CC;color:#5E3A00;border:1px solid #E3BE5C",
    "accepted": "background:#D8F0E2;color:#0B5230;border:1px solid #7CC59B",
    "deleted": "background:#ECEEF0;color:#46515C;border:1px solid #BCC4CC",
    "withdrawn": "background:#F3E8F6;color:#5A2A6B;border:1px solid #C9A3D6",
}

APP_HEADER = f"""
<div class="ds-app-header">
  <svg width="28" height="28" viewBox="0 0 28 28" fill="none" aria-hidden="true">
    <rect x="1" y="1" width="26" height="26" rx="7" fill="{ACCENT}"/>
    <path d="M8 10h12M8 14h8M8 18h10" stroke="#FFFFFF" stroke-width="2"
      stroke-linecap="round"/>
  </svg>
  <span>Konsola kliniczna</span>
</div>
"""


def page_title(title: str, subtitle: str) -> str:
    return (
        f'<div class="ds-title"><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>'
    )


def section_heading(title: str, hint: str = "") -> str:
    hint_html = f'<span class="ds-hint">{escape(hint)}</span>' if hint else ""
    return f'<div class="ds-section-head"><h2>{escape(title)}</h2>{hint_html}</div>'


def status_chip(status: FlashcardStatus) -> str:
    return (
        f'<span class="ds-chip" style="{_CHIP_STYLES[status]}">'
        f"{STATUS_LABELS[status]}</span>"
    )


def file_row(
    name: str, size_mb: float, card_count: int | None, error: str | None
) -> str:
    size = f"{size_mb:.1f}".replace(".", ",")
    if error is not None:
        detail = f"{size} MB · błąd: {error}"
        chip = (
            _CHIP_STYLES["deleted"]
            .replace("#ECEEF0", "#FBE4E4")
            .replace("#46515C", "#8A1F1F")
        )
        label = "Błąd"
    else:
        detail = f"{size} MB · wyodrębniono {card_count} fiszek"
        chip = _CHIP_STYLES["accepted"]
        label = "Gotowe"
    return (
        '<div class="ds-file"><div class="ds-file-main">'
        f'<div class="ds-file-name">{escape(name)}</div>'
        f'<div class="ds-hint">{escape(detail)}</div></div>'
        f'<span class="ds-chip" style="{chip}">{label}</span></div>'
    )


DIRECTION_LABELS = {"more": "↑ więcej", "less": "↓ mniej"}


def _facts(card: Flashcard) -> str:
    facts = [
        DIRECTION_LABELS.get(card.direction, card.direction),
        card.population,
    ]
    return "".join(f'<span class="ds-fact">{escape(f)}</span>' for f in facts if f)


def _quotes(others: list[str]) -> str:
    if not others:
        return ""
    items = "".join(f'<div class="ds-example">„{escape(q)}”</div>' for q in others)
    return (
        f"<details><summary>Inne zdania ze źródła · {len(others)}</summary>"
        f"{items}</details>"
    )


def flashcard_card(card: Flashcard) -> str:
    deleted = card.status == "deleted"
    name_style = "text-decoration:line-through;color:#5B6671" if deleted else ""
    badges = (
        '<span class="ds-badge">Edytowano przez Ciebie</span>' if card.edited else ""
    )
    feature = (
        f'<div class="ds-hint">Zjawisko: {escape(card.feature)}</div>'
        if card.feature
        else ""
    )
    quotes = [q for q in card.quotes if q.strip()]  # an empty quote shows nothing
    source = (
        f'<div class="ds-source"><div class="ds-source-label">Fragment źródła</div>'
        f'<div class="ds-source-text">„{escape(quotes[0])}”</div>'
        f"{_quotes(quotes[1:])}</div>"
        if quotes
        else ""
    )
    return (
        '<div class="ds-card-head"><div class="ds-card-name">'
        f'<span style="{name_style}">{escape(card.title)}</span>{badges}'
        f'<span class="ds-mono">{escape(card.id)} · v{card.version}</span></div>'
        f"{status_chip(card.status)}</div>"
        f'<div class="ds-facts">{_facts(card)}</div>{feature}'
        f'<p class="ds-def">{escape(card.description)}</p>{source}'
    )


def chat_header(selected_title: str | None) -> str:
    if selected_title:
        mode = (
            f'Omawiana fiszka <span class="ds-selected">{escape(selected_title)}</span>'
        )
    else:
        mode = '<span class="ds-selected">Wybierz fiszkę do omówienia</span>'
    return (
        '<div class="ds-section-head"><h2>Asystent fiszek</h2>'
        '<span class="ds-hint">Asystent LLM</span></div>'
        f'<div class="ds-hint" style="margin-top:6px">{mode}</div>'
    )


def chat_bubble(role: str, text: str) -> str:
    return f'<div class="ds-bubble ds-bubble-{role}">{escape(text)}</div>'


def proposal_card(proposal: Proposal) -> str:
    label = "Proponowana nowa wersja" if proposal.new_version else "Proponowana zmiana"
    return (
        '<div class="ds-proposal">'
        f'<div class="ds-source-label">{label} · '
        f'<span class="ds-mono">{escape(proposal.flashcard_id)}</span></div>'
        '<div class="ds-before"><b>Przed</b>'
        f"<div>{escape(proposal.before)}</div></div>"
        '<div class="ds-after"><b>Po</b>'
        f"<div>{escape(proposal.after)}</div></div></div>"
    )


PROPOSAL_OUTCOME = {
    "applied": (
        "Zastosowano. Fiszka ma teraz oznaczenie „Edytowano przez Ciebie” i "
        "pozostaje oczekująca, dopóki jej nie zaakceptujesz.",
        "#0B5230",
    ),
    "discarded": ("Odrzucono. Fiszka nie została zmieniona.", "#47525E"),
    "stale": (
        "Nie zastosowano: fiszka zmieniła się w międzyczasie. Poproś asystenta o "
        "nową propozycję.",
        "#47525E",
    ),
}


def proposal_outcome(proposal: Proposal) -> str:
    if proposal.status == "applied" and proposal.new_version:
        text, color = (
            "Zatwierdzono. Fiszka ma nową wersję; wcześniejsze raporty zachowują "
            "poprzednią.",
            "#0B5230",
        )
    else:
        text, color = PROPOSAL_OUTCOME[proposal.status]
    return f'<div style="font-size:14px;font-weight:600;color:{color}">{text}</div>'


def activation_text(accepted: int, staged: int, deleted: int, activated: bool) -> str:
    if activated:
        title = f"Zindeksowane zaakceptowane fiszki: {accepted}"
    else:
        title = (
            f"Zaakceptowane: {accepted} · oczekujące: {staged} · usunięte: {deleted}"
        )
    return (
        f'<div class="ds-activate-title">{title}</div>'
        '<div class="ds-hint" style="font-size:15px">Do lokalnej bazy wektorowej '
        "trafiają tylko zaakceptowane fiszki. Fiszki oczekujące i usunięte nigdy "
        "nie są używane w analizie.</div>"
    )


def page_head(title: str, text: str) -> str:
    """The centred title and intro paragraph of a tab (same look as the login)."""
    return (
        '<div class="ds-page-head">'
        f'<h2 class="ds-page-title">{escape(title)}</h2>'
        f'<p class="ds-page-text">{escape(text)}</p></div>'
    )

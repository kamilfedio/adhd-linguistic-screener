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
SCOPE_LABELS = {
    "total_symptoms": "nasilenie objawów",
    "clinical_group": "grupa ADHD vs kontrolna",
}


def _facts(card: Flashcard) -> str:
    facts = [
        DIRECTION_LABELS.get(card.direction, card.direction),
        card.population,
        SCOPE_LABELS.get(card.scope, card.scope),
        card.category,
    ]
    return "".join(f'<span class="ds-fact">{escape(f)}</span>' for f in facts if f)


def _quotes(card: Flashcard) -> str:
    others = [q for q in card.quotes if q != card.source_fragment]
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
    badges = "".join(
        f'<span class="ds-badge">{label}</span>'
        for label, on in (
            ("Wymaga uwagi", card.attention_required),
            ("Edytowano przez Ciebie", card.edited),
            ("Dodana ręcznie", card.origin == "manual"),
        )
        if on
    )
    section = (
        f'<div class="ds-hint">— {escape(card.section)}</div>' if card.section else ""
    )
    source_label = "Komentarz lekarza" if card.origin == "manual" else "Fragment źródła"
    feature = (
        f'<div class="ds-hint">Zjawisko: {escape(card.feature)}</div>'
        if card.feature
        else ""
    )
    return (
        '<div class="ds-card-head"><div class="ds-card-name">'
        f'<span style="{name_style}">{escape(card.title)}</span>{badges}'
        f'<span class="ds-mono">{escape(card.id)}</span></div>'
        f"{status_chip(card.status)}</div>"
        f'<div class="ds-facts">{_facts(card)}</div>{feature}'
        f'<p class="ds-def">{escape(card.description)}</p>'
        f'<div class="ds-source"><div class="ds-source-label">{source_label}</div>'
        f'<div class="ds-source-text">„{escape(card.source_fragment)}”</div>'
        f"{section}{_quotes(card)}</div>"
    )


def chat_header(selected_title: str | None) -> str:
    if selected_title:
        mode = (
            f'Omawiana fiszka <span class="ds-selected">{escape(selected_title)}</span>'
        )
    else:
        mode = '<span class="ds-selected">Nowa fiszka lub usunięcie</span>'
    return (
        '<div class="ds-section-head"><h2>Asystent fiszek</h2>'
        '<span class="ds-hint">Asystent LLM</span></div>'
        f'<div class="ds-hint" style="margin-top:6px">{mode}</div>'
    )


def chat_bubble(role: str, text: str) -> str:
    return f'<div class="ds-bubble ds-bubble-{role}">{escape(text)}</div>'


def _new_card(card: Flashcard) -> str:
    fields = (
        ("Miara", card.measure),
        ("Zjawisko", card.feature),
        ("Opis", card.description),
    )
    rows = "".join(
        f'<div class="ds-after"><b>{label}</b><div>{escape(value)}</div></div>'
        for label, value in fields
        if value
    )
    return (
        '<div class="ds-proposal">'
        '<div class="ds-source-label">Proponowana nowa fiszka · '
        f'<span class="ds-mono">{escape(card.id)}</span></div>{rows}</div>'
    )


def _delete_card(proposal: Proposal) -> str:
    rows = "".join(
        f'<div class="ds-change ds-change-del"><b>{escape(card.title)}</b>'
        f'<div class="ds-example">{escape(card.description)}</div></div>'
        for card in proposal.delete_flashcards
    )
    return (
        '<div class="ds-proposal">'
        '<div class="ds-source-label">Proponowane usunięcie fiszek · '
        f"{len(proposal.delete_flashcards)}</div>{rows}</div>"
    )


def proposal_card(proposal: Proposal) -> str:
    if proposal.new_flashcard is not None:
        return _new_card(proposal.new_flashcard)
    if proposal.delete_flashcards:
        return _delete_card(proposal)
    return (
        '<div class="ds-proposal">'
        '<div class="ds-source-label">Proponowana zmiana · '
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
}


def proposal_outcome(proposal: Proposal) -> str:
    changes_list = proposal.new_flashcard is not None or proposal.delete_flashcards
    if proposal.status == "applied" and proposal.new_flashcard is not None:
        text, color = (
            "Dodano. Nowa fiszka jest oczekująca, dopóki jej nie zaakceptujesz.",
            "#0B5230",
        )
    elif proposal.status == "applied" and proposal.delete_flashcards:
        text, color = "Zastosowano. Fiszki zostały usunięte.", "#0B5230"
    elif proposal.status == "discarded" and changes_list:
        text, color = "Odrzucono. Lista fiszek nie została zmieniona.", "#47525E"
    else:
        text, color = PROPOSAL_OUTCOME[proposal.status]
    return f'<div style="font-size:14px;font-weight:600;color:{color}">{text}</div>'


def activation_text(accepted: int, staged: int, deleted: int, activated: bool) -> str:
    if activated:
        title = f"Indeksowanie zaakceptowanych fiszek: {accepted}"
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

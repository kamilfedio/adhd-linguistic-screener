from html import escape

from adhd_screener.ui.rules import STATUS_LABELS, Proposal, RuleStatus, StudioRule

ACCENT = "#0E5E6F"

_CHIP_STYLES: dict[RuleStatus, str] = {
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


def status_chip(status: RuleStatus) -> str:
    return (
        f'<span class="ds-chip" style="{_CHIP_STYLES[status]}">'
        f"{STATUS_LABELS[status]}</span>"
    )


def file_row(
    name: str, size_mb: float, rule_count: int | None, error: str | None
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
        detail = f"{size} MB · wyodrębniono {rule_count} reguł"
        chip = _CHIP_STYLES["accepted"]
        label = "Gotowe"
    return (
        '<div class="ds-file"><div class="ds-file-main">'
        f'<div class="ds-file-name">{escape(name)}</div>'
        f'<div class="ds-hint">{escape(detail)}</div></div>'
        f'<span class="ds-chip" style="{chip}">{label}</span></div>'
    )


def _examples_block(title: str, examples: list[str], tone: str) -> str:
    items = "".join(f'<div class="ds-example">„{escape(e)}”</div>' for e in examples)
    return (
        f'<div class="ds-examples ds-examples-{tone}">'
        f'<div class="ds-examples-title">{title} · łącznie: {len(examples)}</div>'
        f"{items}</div>"
    )


def rule_card(rule: StudioRule) -> str:
    deleted = rule.status == "deleted"
    show_examples = not deleted
    name_style = "text-decoration:line-through;color:#5B6671" if deleted else ""
    edited = (
        '<span class="ds-badge">Edytowano przez Ciebie</span>' if rule.edited else ""
    )
    manual = (
        '<span class="ds-badge">Dodana ręcznie</span>'
        if rule.origin == "manual"
        else ""
    )
    section = (
        f'<div class="ds-hint">— {escape(rule.section)}</div>' if rule.section else ""
    )
    source_label = "Komentarz lekarza" if rule.origin == "manual" else "Fragment źródła"
    examples = ""
    if show_examples:
        examples = (
            '<div class="ds-examples-row">'
            + _examples_block("Przykłady pozytywne", rule.positives, "pos")
            + _examples_block(
                "Przykłady graniczne (nie spełniają reguły)", rule.negatives, "neg"
            )
            + "</div>"
        )
        if rule.origin == "extracted":
            examples += (
                '<div class="ds-hint">Przykłady są syntetyczne, wygenerowane '
                "na podstawie artykułu i podane w języku pacjenta.</div>"
            )
    return (
        '<div class="ds-rule-head"><div class="ds-rule-name">'
        f'<span style="{name_style}">{escape(rule.title)}</span>{edited}{manual}'
        f'<span class="ds-mono">{escape(rule.id)}</span></div>'
        f"{status_chip(rule.status)}</div>"
        f'<p class="ds-def" style="">'
        f"{escape(rule.description)}</p>"
        f'<div class="ds-source"><div class="ds-source-label">{source_label}</div>'
        f'<div class="ds-source-text" style="">'
        f"„{escape(rule.source_fragment)}”</div>{section}</div>"
        f"{examples}"
    )


def chat_header(selected_title: str | None) -> str:
    if selected_title:
        mode = (
            f'Omawiana reguła <span class="ds-selected">{escape(selected_title)}</span>'
        )
    else:
        mode = '<span class="ds-selected">Nowa reguła lub usunięcie</span>'
    return (
        '<div class="ds-section-head"><h2>Asystent reguł</h2>'
        '<span class="ds-hint">Model lokalny · działa na tym komputerze</span></div>'
        f'<div class="ds-hint" style="margin-top:6px">{mode}</div>'
    )


def chat_bubble(role: str, text: str) -> str:
    return f'<div class="ds-bubble ds-bubble-{role}">{escape(text)}</div>'


def _change_list(title: str, items: list[str], tone: str) -> str:
    if not items:
        return ""
    rows = "".join(f'<div class="ds-example">„{escape(i)}”</div>' for i in items)
    return f'<div class="ds-change ds-change-{tone}"><b>{title}</b>{rows}</div>'


def _new_rule_card(rule: StudioRule) -> str:
    return (
        '<div class="ds-proposal">'
        '<div class="ds-source-label">Proponowana nowa reguła · '
        f'<span class="ds-mono">{escape(rule.id)}</span></div>'
        f'<div class="ds-after"><b>Opis</b><div>{escape(rule.description)}</div></div>'
        + _change_list("Przykłady pozytywne", rule.positives, "add")
        + _change_list("Przykłady graniczne", rule.negatives, "add")
        + "</div>"
    )


def _delete_card(proposal: Proposal) -> str:
    rows = "".join(
        f'<div class="ds-change ds-change-del"><b>{escape(rule.title)}</b>'
        f'<div class="ds-example">{escape(rule.description)}</div></div>'
        for rule in proposal.delete_rules
    )
    return (
        '<div class="ds-proposal">'
        '<div class="ds-source-label">Proponowane usunięcie reguł · '
        f"{len(proposal.delete_rules)}</div>{rows}</div>"
    )


def proposal_card(proposal: Proposal) -> str:
    if proposal.new_rule is not None:
        return _new_rule_card(proposal.new_rule)
    if proposal.delete_rules:
        return _delete_card(proposal)
    description = ""
    if proposal.changes_description:
        description = (
            '<div class="ds-before"><b>Przed</b>'
            f"<div>{escape(proposal.before)}</div></div>"
            '<div class="ds-after"><b>Po</b>'
            f"<div>{escape(proposal.after)}</div></div>"
        )
    return (
        '<div class="ds-proposal">'
        '<div class="ds-source-label">Proponowana zmiana · '
        f'<span class="ds-mono">{escape(proposal.rule_id)}</span></div>'
        + description
        + _change_list("Dodaj przykłady pozytywne", proposal.add_positives, "add")
        + _change_list("Dodaj przykłady graniczne", proposal.add_negatives, "add")
        + _change_list("Usuń przykłady pozytywne", proposal.remove_positives, "del")
        + _change_list("Usuń przykłady graniczne", proposal.remove_negatives, "del")
        + "</div>"
    )


PROPOSAL_OUTCOME = {
    "applied": (
        "Zastosowano. Reguła ma teraz oznaczenie „Edytowano przez Ciebie” i "
        "pozostaje oczekująca, dopóki jej nie zaakceptujesz.",
        "#0B5230",
    ),
    "discarded": ("Odrzucono. Reguła nie została zmieniona.", "#47525E"),
}


def proposal_outcome(proposal: Proposal) -> str:
    if proposal.status == "applied" and proposal.new_rule is not None:
        text, color = (
            "Dodano. Nowa reguła jest oczekująca, dopóki jej nie zaakceptujesz.",
            "#0B5230",
        )
    elif proposal.status == "applied" and proposal.delete_rules:
        text, color = "Zastosowano. Reguły zostały usunięte.", "#0B5230"
    elif proposal.status == "discarded" and (
        proposal.new_rule is not None or proposal.delete_rules
    ):
        text, color = "Odrzucono. Lista reguł nie została zmieniona.", "#47525E"
    else:
        text, color = PROPOSAL_OUTCOME[proposal.status]
    return f'<div style="font-size:14px;font-weight:600;color:{color}">{text}</div>'


def activation_text(accepted: int, staged: int, deleted: int, activated: bool) -> str:
    if activated:
        title = f"Indeksowanie zaakceptowanych reguł: {accepted}"
    else:
        title = (
            f"Zaakceptowane: {accepted} · oczekujące: {staged} · usunięte: {deleted}"
        )
    return (
        f'<div class="ds-activate-title">{title}</div>'
        '<div class="ds-hint" style="font-size:15px">Do lokalnej bazy wektorowej '
        "trafiają tylko zaakceptowane reguły. Reguły oczekujące i usunięte nigdy "
        "nie są używane w analizie.</div>"
    )

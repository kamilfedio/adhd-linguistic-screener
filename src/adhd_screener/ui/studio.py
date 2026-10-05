import hashlib
import re
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Protocol

import streamlit as st

from adhd_screener.ui import components as ui
from adhd_screener.ui.assistant import AssistantReply
from adhd_screener.ui.backend import ExtractionResult
from adhd_screener.ui.rules import (
    FILTER_LABELS,
    ChatMessage,
    RuleFilter,
    StudioRule,
    accept_all_staged,
    apply_proposal,
    count_by_status,
    filter_rules,
    initial_messages,
    merge_new_rules,
    set_status,
)


class Extractor(Protocol):
    def extract(self, path: Path) -> ExtractionResult: ...


class Assistant(Protocol):
    def reply(self, rule: StudioRule, request: str) -> AssistantReply: ...

    def reply_detached(
        self, request: str, rules: list[StudioRule]
    ) -> AssistantReply: ...


class StudioBackend(Protocol):
    @property
    def assistant(self) -> Assistant: ...

    def extract(self, path: Path) -> ExtractionResult: ...


@dataclass(frozen=True)
class UploadedFile:
    name: str
    size_mb: float
    rule_count: int | None = None
    error: str | None = None


def init_state() -> None:
    defaults = {
        "rules": [],
        "messages": initial_messages(),
        "files": [],
        "selected": None,
        "filter": "all",
        "activated": False,
        "chat_draft": "",
        "processed": set(),
        "intake_shown": False,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _rules() -> list[StudioRule]:
    return st.session_state.rules


def _selected_rule() -> StudioRule | None:
    """The rule under discussion. Only staged rules can be discussed."""
    return next(
        (
            r
            for r in _rules()
            if r.id == st.session_state.selected and r.status == "staged"
        ),
        None,
    )


def _set_rules(rules: list[StudioRule]) -> None:
    st.session_state.rules = rules
    st.session_state.activated = False


def _on_status(rule_id: str, status: str) -> None:
    _set_rules(set_status(_rules(), rule_id, status))  # type: ignore[arg-type]


def _on_accept_all() -> None:
    _set_rules(accept_all_staged(_rules()))


def _on_select(rule_id: str | None) -> None:
    st.session_state.selected = rule_id


def _on_activate() -> None:
    st.session_state.activated = True


def _resolve_proposal(index: int, apply: bool) -> None:
    message: ChatMessage = st.session_state.messages[index]
    proposal = message.proposal
    if proposal is None:
        return
    target = next((r for r in _rules() if r.id == proposal.rule_id), None)
    if proposal.delete_rules:
        staged = {r.id for r in _rules() if r.status == "staged"}
        apply = apply and any(r.id in staged for r in proposal.delete_rules)
    elif proposal.new_rule is None:
        apply = apply and target is not None and target.status == "staged"
    if apply:
        _set_rules(apply_proposal(_rules(), proposal))
    st.session_state.messages[index] = replace(
        message,
        proposal=replace(proposal, status="applied" if apply else "discarded"),
    )


MIN_TEXT_CHARS = 200
MAX_TEXT_CHARS = 200_000
MAX_UPLOAD_BYTES = 50 * 1_000_000


def text_filename(title: str, now: datetime) -> str:
    """File name for pasted text, so it can go through the file-based pipeline."""
    slug = re.sub(r"[^\w]+", "-", title.strip().lower()).strip("-_")
    return f"{slug or now.strftime('wklejony-tekst-%H%M')}.txt"


def text_issue(text: str) -> str | None:
    """Reason the pasted text cannot be submitted, or None."""
    if not text.strip():
        return "Wklej tekst artykułu lub wytycznych."
    if len(text) > MAX_TEXT_CHARS:
        return f"Tekst jest za długi (limit {MAX_TEXT_CHARS:,} znaków).".replace(
            ",", " "
        )
    return None


def archive_name(name: str, data: bytes) -> str:
    """On-disk name that stays unique when two materials share a title."""
    digest = hashlib.sha256(data).hexdigest()[:12]
    return f"{digest}-{Path(name).name}"


def upload_issue(size: int) -> str | None:
    """Reason the file cannot be submitted, or None."""
    if size > MAX_UPLOAD_BYTES:
        return "Plik jest za duży (limit 50 MB)."
    return None


def _ingest(backend: StudioBackend, name: str, data: bytes) -> UploadedFile | None:
    """Run the pipeline on a document. Returns None if it was already processed."""
    size_mb = len(data) / 1_000_000
    issue = upload_issue(len(data))
    if issue is not None:
        uploaded = UploadedFile(name, size_mb, error=issue)
        st.session_state.files.append(uploaded)
        return uploaded

    key = hashlib.sha256(data).hexdigest()
    if key in st.session_state.processed:
        return None

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / archive_name(name, data)
        path.write_bytes(data)
        try:
            with st.spinner("Wyodrębnianie reguł z dokumentu…"):
                result = backend.extract(path)
        except Exception as error:  # noqa: BLE001
            result = ExtractionResult([], error=str(error))

    if result.error is not None:
        uploaded = UploadedFile(name, size_mb, error=result.error)
        st.session_state.files.append(uploaded)
        return uploaded
    st.session_state.processed.add(key)
    _set_rules(merge_new_rules(_rules(), result.rules))
    uploaded = UploadedFile(name, size_mb, len(result.rules))
    st.session_state.files.append(uploaded)
    if st.session_state.selected is None and result.rules:
        st.session_state.selected = result.rules[0].id
    return uploaded


def _run_intake(backend: StudioBackend, name: str, data: bytes) -> None:
    uploaded = _ingest(backend, name, data)
    if uploaded is None:
        st.info("Ten materiał został już przetworzony.")
    elif uploaded.error is not None:
        st.error(f"Nie udało się przetworzyć materiału: {uploaded.error}")
    else:
        st.rerun()


@st.dialog("Dodaj materiał źródłowy", width="large")
def _intake_dialog(backend: StudioBackend) -> None:
    st.caption(
        "Wklej tekst artykułu albo prześlij plik. Z materiału wyodrębnię "
        "reguły do przeglądu. Możesz też pominąć ten krok i dodać regułę w czacie."
    )
    paste_tab, file_tab = st.tabs(["Wklej tekst", "Prześlij plik"])
    with paste_tab:
        title = st.text_input("Tytuł (opcjonalnie)", key="intake_title")
        text = st.text_area(
            "Tekst artykułu lub wytycznych", key="intake_text", height=240
        )
        issue = text_issue(text)
        if issue is None and len(text.strip()) < MIN_TEXT_CHARS:
            st.warning("Tekst jest bardzo krótki, więc reguł może być niewiele.")
        if st.button(
            "Wyodrębnij reguły",
            key="intake_text_go",
            type="primary",
            disabled=issue is not None,
        ):
            _run_intake(
                backend, text_filename(title, datetime.now()), text.encode("utf-8")
            )
    with file_tab:
        upload = st.file_uploader(
            "Przeciągnij i upuść plik tutaj (do 50 MB)",
            type=["pdf", "docx", "txt", "md"],
            key="intake_file",
        )
        if st.button(
            "Wyodrębnij reguły",
            key="intake_file_go",
            type="primary",
            disabled=upload is None,
        ):
            if upload is not None:
                _run_intake(backend, upload.name, upload.getvalue())
    if st.button("Pomiń", key="intake_skip"):
        st.rerun()


def _render_sources(backend: StudioBackend) -> None:
    with st.container(border=True):
        st.markdown(
            ui.section_heading(
                "1 · Materiał źródłowy",
                "PDF, DOCX, TXT, MD lub wklejony tekst",
            ),
            unsafe_allow_html=True,
        )
        left, right = st.columns([1, 1.6])
        with left:
            if st.button("Dodaj materiał", type="primary", key="open_intake"):
                _intake_dialog(backend)
        with right:
            for file in st.session_state.files:
                st.markdown(
                    ui.file_row(file.name, file.size_mb, file.rule_count, file.error),
                    unsafe_allow_html=True,
                )


def _render_rule_card(rule: StudioRule) -> None:
    is_selected = st.session_state.selected == rule.id
    with st.container(border=True, key=f"rule-{rule.id}"):
        st.markdown(ui.rule_card(rule), unsafe_allow_html=True)
        if rule.status == "deleted":
            return
        if rule.status != "staged":
            return
        cols = st.columns([1, 1, 1, 2])
        cols[0].button(
            "Zaakceptuj",
            key=f"accept-{rule.id}",
            type="primary",
            on_click=_on_status,
            args=(rule.id, "accepted"),
        )
        cols[1].button(
            "Usuń",
            key=f"delete-{rule.id}",
            on_click=_on_status,
            args=(rule.id, "deleted"),
        )
        cols[2].button(
            "Omawiana" if is_selected else "Omów z asystentem",
            key=f"select-{rule.id}",
            disabled=is_selected,
            on_click=_on_select,
            args=(rule.id,),
        )


def _render_rules() -> None:
    counts = count_by_status(_rules())
    head, action = st.columns([3, 1], vertical_alignment="bottom")
    head.markdown(
        ui.section_heading("2 · Przejrzyj reguły z tej sesji")
        + '<div class="ds-hint" style="font-size:15px">'
        f"Reguły: {counts['all']} · zaakceptowane: {counts['accepted']} · "
        f"oczekujące: {counts['staged']} · usunięte: {counts['deleted']}</div>",
        unsafe_allow_html=True,
    )
    action.button(
        "Zaakceptuj wszystkie oczekujące",
        disabled=counts["staged"] == 0,
        on_click=_on_accept_all,
        width="stretch",
    )

    picked = st.pills(
        "Filtruj reguły według stanu",
        options=list(FILTER_LABELS),
        format_func=lambda k: f"{FILTER_LABELS[k]} · {counts[k]}",
        default="all",
        key="filter_pills",
        label_visibility="collapsed",
    )
    flt: RuleFilter = picked or "all"  # type: ignore[assignment]

    visible = filter_rules(_rules(), flt)
    if not visible:
        st.markdown(
            '<div class="ds-hint" style="padding:32px;text-align:center;background:'
            '#FFF;border:1px dashed #A9B6C1;border-radius:12px">'
            "Brak reguł w tym stanie.</div>",
            unsafe_allow_html=True,
        )
    for rule in visible:
        _render_rule_card(rule)


def _send(backend: StudioBackend) -> None:
    text = st.session_state.chat_draft.strip()
    if not text:
        return
    messages: list[ChatMessage] = st.session_state.messages
    messages.append(ChatMessage("user", text))
    rule = _selected_rule()
    if rule is None:
        reply = backend.assistant.reply_detached(text, _rules())
    else:
        reply = backend.assistant.reply(rule, text)
    messages.append(ChatMessage("bot", reply.text, reply.proposal))
    st.session_state.chat_draft = ""


def _render_chat(backend: StudioBackend) -> None:
    rule = _selected_rule()
    with st.container(border=True):
        st.markdown(
            ui.chat_header(rule.title if rule else None), unsafe_allow_html=True
        )
        with st.container(height=440, border=False):
            for index, message in enumerate(st.session_state.messages):
                st.markdown(
                    ui.chat_bubble(message.role, message.text), unsafe_allow_html=True
                )
                proposal = message.proposal
                if proposal is None:
                    continue
                st.markdown(ui.proposal_card(proposal), unsafe_allow_html=True)
                if proposal.status == "pending":
                    apply_col, discard_col = st.columns(2)
                    apply_col.button(
                        "Zastosuj do reguły",
                        key=f"apply-{index}",
                        type="primary",
                        on_click=_resolve_proposal,
                        args=(index, True),
                    )
                    discard_col.button(
                        "Odrzuć",
                        key=f"discard-{index}",
                        on_click=_resolve_proposal,
                        args=(index, False),
                    )
                else:
                    st.markdown(ui.proposal_outcome(proposal), unsafe_allow_html=True)

        st.text_area(
            "Wiadomość do asystenta reguł",
            key="chat_draft",
            height=80,
            placeholder=(
                "Napisz asystentowi, jak zmienić wybraną regułę"
                if rule
                else "Opisz nową regułę albo napisz, którą usunąć"
            ),
            label_visibility="collapsed",
        )
        send_col, detach_col = st.columns([1, 1.4])
        send_col.button(
            "Wyślij",
            type="primary",
            icon=":material/arrow_forward:",
            on_click=_send,
            args=(backend,),
        )
        if rule is not None:
            detach_col.button(
                "Odepnij regułę", key="detach", on_click=_on_select, args=(None,)
            )


def _render_activation() -> None:
    counts = count_by_status(_rules())
    with st.container(border=True):
        text, action = st.columns([3, 1], vertical_alignment="center")
        text.markdown(
            ui.activation_text(
                counts["accepted"],
                counts["staged"],
                counts["deleted"],
                st.session_state.activated,
            ),
            unsafe_allow_html=True,
        )
        label = (
            "Indeksowanie…"
            if st.session_state.activated
            else f"Aktywuj zaakceptowane reguły ({counts['accepted']})"
        )
        action.button(
            label,
            type="primary",
            disabled=counts["accepted"] == 0 or st.session_state.activated,
            on_click=_on_activate,
            width="stretch",
        )


def render_studio(backend: StudioBackend) -> None:
    init_state()
    st.markdown(
        ui.page_title(
            "Studio reguł",
            "Zamień artykuły kliniczne w reguły językowe do weryfikacji. Żadna reguła "
            "nie jest używana do analizy transkrypcji, dopóki jej nie zaakceptujesz.",
        ),
        unsafe_allow_html=True,
    )
    if not st.session_state.intake_shown:
        st.session_state.intake_shown = True
        _intake_dialog(backend)
    main, chat = st.columns([1.6, 1], gap="large")
    with main:
        _render_sources(backend)
        _render_rules()
    with chat:
        _render_chat(backend)
    _render_activation()

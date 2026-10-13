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
from adhd_screener.ui.flashcards import (
    FILTER_LABELS,
    ChatMessage,
    Flashcard,
    FlashcardFilter,
    accept_all_staged,
    apply_proposal,
    count_by_status,
    filter_flashcards,
    initial_messages,
    merge_new_flashcards,
    set_status,
)


class Assistant(Protocol):
    def reply(self, card: Flashcard, request: str) -> AssistantReply: ...

    def reply_detached(
        self, request: str, cards: list[Flashcard]
    ) -> AssistantReply: ...


class StudioBackend(Protocol):
    @property
    def assistant(self) -> Assistant: ...

    def extract(self, path: Path) -> ExtractionResult: ...


@dataclass(frozen=True)
class UploadedFile:
    name: str
    size_mb: float
    card_count: int | None = None
    error: str | None = None


def init_state() -> None:
    defaults = {
        "flashcards": [],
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


def _cards() -> list[Flashcard]:
    return st.session_state.flashcards


def _selected_card() -> Flashcard | None:
    """The flashcard under discussion. Only staged ones can be discussed."""
    return next(
        (
            r
            for r in _cards()
            if r.id == st.session_state.selected and r.status == "staged"
        ),
        None,
    )


def _set_cards(cards: list[Flashcard]) -> None:
    st.session_state.flashcards = cards
    st.session_state.activated = False


def _on_status(card_id: str, status: str) -> None:
    _set_cards(set_status(_cards(), card_id, status))  # type: ignore[arg-type]


def _on_accept_all() -> None:
    _set_cards(accept_all_staged(_cards()))


def _on_select(card_id: str | None) -> None:
    st.session_state.selected = card_id


def _on_activate() -> None:
    st.session_state.activated = True


def _resolve_proposal(index: int, apply: bool) -> None:
    message: ChatMessage = st.session_state.messages[index]
    proposal = message.proposal
    if proposal is None:
        return
    target = next((r for r in _cards() if r.id == proposal.flashcard_id), None)
    if proposal.delete_flashcards:
        staged = {r.id for r in _cards() if r.status == "staged"}
        apply = apply and any(r.id in staged for r in proposal.delete_flashcards)
    elif proposal.new_flashcard is None:
        apply = apply and target is not None and target.status == "staged"
    if apply:
        _set_cards(apply_proposal(_cards(), proposal))
    st.session_state.messages[index] = replace(
        message,
        proposal=replace(proposal, status="applied" if apply else "discarded"),
    )


MIN_TEXT_CHARS = 200
MAX_TEXT_CHARS = 200_000
MAX_UPLOAD_BYTES = 50 * 1_000_000


def text_filename(title: str, now: datetime) -> str:
    slug = re.sub(r"[^\w]+", "-", title.strip().lower()).strip("-_")
    return f"{slug or now.strftime('wklejony-tekst-%H%M')}.txt"


def text_issue(text: str) -> str | None:
    if not text.strip():
        return "Wklej tekst artykułu lub wytycznych."
    if len(text) > MAX_TEXT_CHARS:
        return f"Tekst jest za długi (limit {MAX_TEXT_CHARS:,} znaków).".replace(
            ",", " "
        )
    return None


def archive_name(name: str, data: bytes) -> str:
    digest = hashlib.sha256(data).hexdigest()[:12]
    return f"{digest}-{Path(name).name}"


def upload_issue(size: int) -> str | None:
    if size > MAX_UPLOAD_BYTES:
        return "Plik jest za duży (limit 50 MB)."
    return None


def _ingest(backend: StudioBackend, name: str, data: bytes) -> UploadedFile | None:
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
            with st.spinner("Wyodrębnianie fiszek z dokumentu…"):
                result = backend.extract(path)
        except Exception as error:  # noqa: BLE001
            result = ExtractionResult([], error=str(error))

    if result.error is not None:
        uploaded = UploadedFile(name, size_mb, error=result.error)
        st.session_state.files.append(uploaded)
        return uploaded
    st.session_state.processed.add(key)
    _set_cards(merge_new_flashcards(_cards(), result.flashcards))
    uploaded = UploadedFile(name, size_mb, len(result.flashcards))
    st.session_state.files.append(uploaded)
    if st.session_state.selected is None and result.flashcards:
        st.session_state.selected = result.flashcards[0].id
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
        "fiszki do przeglądu. Możesz też pominąć ten krok i dodać fiszkę w czacie."
    )
    paste_tab, file_tab = st.tabs(["Wklej tekst", "Prześlij plik"])
    with paste_tab:
        title = st.text_input("Tytuł (opcjonalnie)", key="intake_title")
        text = st.text_area(
            "Tekst artykułu lub wytycznych", key="intake_text", height=240
        )
        issue = text_issue(text)
        if issue is None and len(text.strip()) < MIN_TEXT_CHARS:
            st.warning("Tekst jest bardzo krótki, więc fiszek może być niewiele.")
        if st.button(
            "Wyodrębnij fiszki",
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
            "Wyodrębnij fiszki",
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
                    ui.file_row(file.name, file.size_mb, file.card_count, file.error),
                    unsafe_allow_html=True,
                )


def _render_card(card: Flashcard) -> None:
    is_selected = st.session_state.selected == card.id
    with st.container(border=True, key=f"card-{card.id}"):
        st.markdown(ui.flashcard_card(card), unsafe_allow_html=True)
        if card.status == "deleted":
            return
        if card.status != "staged":
            return
        cols = st.columns([1, 1, 1, 2])
        cols[0].button(
            "Zaakceptuj",
            key=f"accept-{card.id}",
            type="primary",
            on_click=_on_status,
            args=(card.id, "accepted"),
        )
        cols[1].button(
            "Usuń",
            key=f"delete-{card.id}",
            on_click=_on_status,
            args=(card.id, "deleted"),
        )
        cols[2].button(
            "Omawiana" if is_selected else "Omów z asystentem",
            key=f"select-{card.id}",
            disabled=is_selected,
            on_click=_on_select,
            args=(card.id,),
        )


def _render_flashcards() -> None:
    counts = count_by_status(_cards())
    head, action = st.columns([3, 1], vertical_alignment="bottom")
    head.markdown(
        ui.section_heading("2 · Przejrzyj fiszki z tej sesji")
        + '<div class="ds-hint" style="font-size:15px">'
        f"Fiszki: {counts['all']} · zaakceptowane: {counts['accepted']} · "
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
        "Filtruj fiszki według stanu",
        options=list(FILTER_LABELS),
        format_func=lambda k: f"{FILTER_LABELS[k]} · {counts[k]}",
        default="all",
        key="filter_pills",
        label_visibility="collapsed",
    )
    flt: FlashcardFilter = picked or "all"  # type: ignore[assignment]

    visible = filter_flashcards(_cards(), flt)
    if not visible:
        st.markdown(
            '<div class="ds-hint" style="padding:32px;text-align:center;background:'
            '#FFF;border:1px dashed #A9B6C1;border-radius:12px">'
            "Brak fiszek w tym stanie.</div>",
            unsafe_allow_html=True,
        )
    for card in visible:
        _render_card(card)


def _send(backend: StudioBackend) -> None:
    text = st.session_state.chat_draft.strip()
    if not text:
        return
    messages: list[ChatMessage] = st.session_state.messages
    messages.append(ChatMessage("user", text))
    card = _selected_card()
    if card is None:
        reply = backend.assistant.reply_detached(text, _cards())
    else:
        reply = backend.assistant.reply(card, text)
    messages.append(ChatMessage("bot", reply.text, reply.proposal))
    st.session_state.chat_draft = ""


def _render_chat(backend: StudioBackend) -> None:
    card = _selected_card()
    with st.container(border=True):
        st.markdown(
            ui.chat_header(card.title if card else None), unsafe_allow_html=True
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
                        "Zastosuj do fiszki",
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
            "Wiadomość do asystenta fiszek",
            key="chat_draft",
            height=80,
            placeholder=(
                "Napisz asystentowi, jak zmienić wybraną fiszkę"
                if card
                else "Opisz nową fiszkę albo napisz, którą usunąć"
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
        if card is not None:
            detach_col.button(
                "Odepnij fiszkę", key="detach", on_click=_on_select, args=(None,)
            )


def _render_activation() -> None:
    counts = count_by_status(_cards())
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
            else f"Aktywuj zaakceptowane fiszki ({counts['accepted']})"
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
            "Studio fiszek",
            "Zamień artykuły kliniczne w fiszki wiedzy do weryfikacji. Żadna fiszka "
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
        _render_flashcards()
    with chat:
        _render_chat(backend)
    _render_activation()

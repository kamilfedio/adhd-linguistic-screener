import hashlib
import re
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Protocol

import streamlit as st

from adhd_screener.knowledge.assistant import AssistantReply, ProposalStatus
from adhd_screener.ui import components as ui
from adhd_screener.ui.backend import ExtractionResult
from adhd_screener.ui.confirm import confirm_button
from adhd_screener.ui.flashcards import (
    FILTER_LABELS,
    ChatMessage,
    Flashcard,
    FlashcardFilter,
    FlashcardStatus,
    Proposal,
    count_by_status,
    filter_flashcards,
    initial_messages,
)

POPULATION_LABELS = {"adult": "dorośli", "kids": "dzieci"}


class StudioBackend(Protocol):
    """Cards come from the repository on every rerun; actions write through it."""

    def cards(self) -> list[Flashcard]: ...
    def extract(self, path: Path) -> ExtractionResult: ...
    def set_status(self, card_id: str, status: FlashcardStatus) -> str | None: ...
    def accept_all(self, ids: Sequence[str]) -> str | None: ...
    def withdraw(self, card_id: str) -> str | None: ...
    def reindex(self) -> int: ...
    def reply(self, card_id: str, request: str) -> AssistantReply: ...
    def apply(self, proposal: Proposal) -> bool: ...


@dataclass(frozen=True)
class UploadedFile:
    name: str
    size_mb: float
    card_count: int | None = None
    error: str | None = None


def init_chat_state(scope: str = "") -> None:
    """The session keys of one chat; `scope` prefixes them (and its widget keys)."""
    st.session_state.setdefault(f"{scope}messages", initial_messages())
    st.session_state.setdefault(f"{scope}selected", None)
    st.session_state.setdefault(f"{scope}chat_draft", "")


def init_state() -> None:
    defaults = {
        "files": [],
        "filter": "all",
        "activated": False,
        "processed": set(),
        "session_cards": [],  # ids of the cards extracted in this session
        "intake_shown": False,
        "notice": None,  # a warning from the last card action, shown once
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    init_chat_state()


DISCUSSABLE = ("staged", "accepted")
SHOW_OLDER = "show_older"


def selected_card(cards: list[Flashcard], scope: str = "") -> Flashcard | None:
    return next(
        (
            r
            for r in cards
            if r.id == st.session_state[f"{scope}selected"] and r.status in DISCUSSABLE
        ),
        None,
    )


def _remember(card_ids: Iterable[str]) -> None:
    """Cards extracted in this session are the ones the Studio shows."""
    session: list[str] = st.session_state.session_cards
    session.extend(i for i in card_ids if i not in session)


def _on_status(backend: StudioBackend, card_id: str, status: FlashcardStatus) -> None:
    st.session_state.notice = backend.set_status(card_id, status)
    st.session_state.activated = False


def _on_accept_all(backend: StudioBackend, ids: Sequence[str]) -> None:
    st.session_state.notice = backend.accept_all(ids)
    st.session_state.activated = False


def _on_withdraw(backend: StudioBackend, card_id: str) -> None:
    st.session_state.notice = backend.withdraw(card_id)
    st.session_state.activated = False


def select_card(card_id: str | None, scope: str = "") -> None:
    st.session_state[f"{scope}selected"] = card_id


def _on_activate(backend: StudioBackend) -> None:
    count = backend.reindex()
    st.session_state.activated = True
    st.session_state.index_notice = f"Zindeksowano zaakceptowane fiszki: {count}."


def _resolve_proposal(
    backend: StudioBackend, index: int, apply: bool, scope: str = ""
) -> None:
    message: ChatMessage = st.session_state[f"{scope}messages"][index]
    proposal = message.proposal
    if proposal is None:
        return
    applied = apply and backend.apply(proposal)
    if applied:
        st.session_state.activated = False
    st.session_state[f"{scope}messages"][index] = replace(
        message, proposal=replace(proposal, status=resolved_status(apply, applied))
    )


def resolved_status(apply: bool, applied: bool) -> ProposalStatus:
    """An approved proposal that did not apply is stale, not discarded."""
    if not apply:
        return "discarded"
    return "applied" if applied else "stale"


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
    st.session_state.activated = False
    _remember(card.id for card in result.flashcards)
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
        "fiszki do przeglądu."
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


def _render_card(backend: StudioBackend, card: Flashcard) -> None:
    is_selected = st.session_state.selected == card.id
    with st.container(border=True, key=f"card-{card.id}"):
        st.markdown(ui.flashcard_card(card), unsafe_allow_html=True)
        if card.status == "withdrawn":
            return
        with st.container(horizontal=True, vertical_alignment="center"):
            if card.status == "deleted":
                st.button(
                    "Przywróć",
                    key=f"restore-{card.id}",
                    on_click=_on_status,
                    args=(backend, card.id, "staged"),
                )
                return
            if card.status == "staged":
                st.button(
                    "Zaakceptuj",
                    key=f"accept-{card.id}",
                    type="primary",
                    on_click=_on_status,
                    args=(backend, card.id, "accepted"),
                )
                st.button(
                    "Usuń",
                    key=f"delete-{card.id}",
                    on_click=_on_status,
                    args=(backend, card.id, "deleted"),
                )
            st.button(
                "Omawiana" if is_selected else "Omów z asystentem",
                key=f"select-{card.id}",
                disabled=is_selected,
                on_click=select_card,
                args=(card.id,),
            )
            if card.status == "accepted":
                confirm_button(
                    "Wycofaj",
                    f"withdraw-card-{card.id}",
                    _on_withdraw,
                    (backend, card.id),
                    question="Wycofać fiszkę z analiz?",
                )


def _render_flashcards(
    backend: StudioBackend, cards: list[Flashcard], older: int
) -> None:
    counts = count_by_status(cards)
    st.markdown(
        ui.section_heading("2 · Przejrzyj fiszki")
        + '<div class="ds-hint" style="font-size:15px">'
        f"Fiszki: {counts['all']} · zaakceptowane: {counts['accepted']} · "
        f"oczekujące: {counts['staged']} · usunięte: {counts['deleted']} · "
        f"wycofane: {counts['withdrawn']}</div>",
        unsafe_allow_html=True,
    )
    st.button(
        "Zaakceptuj wszystkie",
        disabled=counts["staged"] == 0,
        on_click=_on_accept_all,
        args=(backend, [card.id for card in cards]),
    )
    st.checkbox(
        f"Pokaż też oczekujące z wcześniejszych sesji ({older})", key=SHOW_OLDER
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

    visible = filter_flashcards(cards, flt)
    if not visible:
        empty = (
            "Brak fiszek w tym stanie."
            if cards
            else "Nie dodano jeszcze fiszek w tej sesji. Dodaj materiał źródłowy."
        )
        st.markdown(f'<div class="ds-empty">{empty}</div>', unsafe_allow_html=True)
    for card in visible:
        _render_card(backend, card)


def _send(backend: StudioBackend, card: Flashcard, scope: str) -> None:
    text = st.session_state[f"{scope}chat_draft"].strip()
    if not text:
        return
    messages: list[ChatMessage] = st.session_state[f"{scope}messages"]
    messages.append(ChatMessage("user", text))
    reply = backend.reply(card.id, text)
    messages.append(ChatMessage("bot", reply.text, reply.proposal))
    st.session_state[f"{scope}chat_draft"] = ""


def render_chat(
    backend: StudioBackend, card: Flashcard | None, scope: str = ""
) -> None:
    """The assistant chat. `scope` prefixes its session and widget keys, so two
    chats can share a page. It edits the description of the selected card."""
    with st.container(border=True):
        st.markdown(
            ui.chat_header(card.title if card else None), unsafe_allow_html=True
        )
        for index, message in enumerate(st.session_state[f"{scope}messages"]):
            st.markdown(
                ui.chat_bubble(message.role, message.text), unsafe_allow_html=True
            )
            proposal = message.proposal
            if proposal is None:
                continue
            st.markdown(ui.proposal_card(proposal), unsafe_allow_html=True)
            if proposal.status != "pending":
                st.markdown(ui.proposal_outcome(proposal), unsafe_allow_html=True)
                continue
            with st.container(horizontal=True):
                st.button(
                    "Zatwierdź nową wersję"
                    if proposal.new_version
                    else "Zastosuj do fiszki",
                    key=f"{scope}apply-{index}",
                    type="primary",
                    on_click=_resolve_proposal,
                    args=(backend, index, True, scope),
                )
                st.button(
                    "Odrzuć",
                    key=f"{scope}discard-{index}",
                    on_click=_resolve_proposal,
                    args=(backend, index, False, scope),
                )

        if card is None:
            st.info("Wybierz fiszkę („Omów z asystentem”), aby zmienić jej opis.")
            return
        st.text_area(
            "Wiadomość do asystenta fiszek",
            key=f"{scope}chat_draft",
            height=80,
            placeholder="Napisz asystentowi, jak zmienić wybraną fiszkę",
            label_visibility="collapsed",
        )
        st.button(
            "Wyślij",
            type="primary",
            icon=":material/arrow_forward:",
            key=f"{scope}send",
            on_click=_send,
            args=(backend, card, scope),
        )


def _render_activation(backend: StudioBackend, cards: list[Flashcard]) -> None:
    counts = count_by_status(cards)
    with st.container(border=True):
        st.markdown(
            ui.activation_text(
                counts["accepted"],
                counts["staged"],
                counts["deleted"],
                st.session_state.activated,
            ),
            unsafe_allow_html=True,
        )
        notice = st.session_state.pop("index_notice", None)
        if notice:
            st.success(notice)
        label = (
            "Zindeksowano"
            if st.session_state.activated
            else f"Aktywuj zaakceptowane fiszki ({counts['accepted']})"
        )
        st.button(
            label,
            key="activate",
            type="primary",
            disabled=counts["accepted"] == 0 or st.session_state.activated,
            on_click=_on_activate,
            args=(backend,),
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
    if st.session_state.notice:
        st.warning(st.session_state.notice)
        st.session_state.notice = None
    # Only cards from this session; pending ones from earlier sessions on request.
    stored = backend.cards()
    mine = set(st.session_state.session_cards)
    older = [c for c in stored if c.status == "staged" and c.id not in mine]
    show_older = st.session_state.get(SHOW_OLDER, False)
    cards = [c for c in stored if c.id in mine or (show_older and c in older)]
    main, chat = st.columns([1.6, 1], gap="large")
    with main:
        _render_sources(backend)
        _render_flashcards(backend, cards, len(older))
    with chat:
        render_chat(backend, selected_card(cards))
    _render_activation(backend, cards)

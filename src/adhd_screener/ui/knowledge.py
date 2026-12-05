import re
from collections.abc import Mapping, Sequence
from typing import Literal, cast

import streamlit as st

from adhd_screener.app import cards as flows
from adhd_screener.app.bootstrap import Services
from adhd_screener.app.examples import enqueue_missing_examples
from adhd_screener.app.panel import (
    accept_example,
    measure_name,
    reject_example,
)
from adhd_screener.contracts import CardEvent, DocumentInfo, Example, Flashcard
from adhd_screener.ui.backend import ACTOR
from adhd_screener.ui.components import DIRECTION_LABELS, page_head
from adhd_screener.ui.confirm import confirm_button
from adhd_screener.ui.flashcards import STATUS_LABELS, VIEW_STATUS
from adhd_screener.ui.studio import (
    POPULATION_LABELS,
    StudioBackend,
    init_chat_state,
    render_chat,
    render_studio,
    select_card,
    selected_card,
)

DOCUMENT_STATUS = {"active": "aktywny", "withdrawn": "wycofany"}
CardState = Literal["all", "proposed", "accepted", "rejected", "withdrawn"]
CARD_STATE: dict[CardState, str] = {
    "all": "Wszystkie",
    "proposed": "Oczekujące",
    "accepted": "Zaakceptowane",
    "rejected": "Usunięte",
    "withdrawn": "Wycofane",
}
CHAT_SCOPE = "all_"  # session and widget key prefix of this tab's assistant chat
EXAMPLE_STATUS = {
    "proposed": "do przeglądu",
    "accepted": "zaakceptowane",
    "rejected": "odrzucone",
}
EXAMPLE_LABEL = {"present": "z cechą", "absent": "bez cechy"}
HISTORY_KIND = {
    "created": "utworzona",
    "status": "zmiana stanu",
    "edited": "edycja propozycji",
    "new_version": "nowa wersja",
    "source_added": "dodano źródło",
    "source_withdrawn": "wycofano źródło",
}


def plain(text: str) -> str:
    """Escape what `st.table` would read as Markdown (a link or image, emphasis)."""
    return re.sub(r"([\\`*_\[\]<>|~$])", r"\\\1", text)


def _wrapped_table(rows: Sequence[Mapping[str, str | int]], alt: str) -> None:
    """A table whose long text wraps (a dataframe cuts it off)."""
    st.table(
        [
            {k: plain(v) if isinstance(v, str) else v for k, v in row.items()}
            for row in rows
        ],
        hide_index=True,
        alt=alt,
    )


def _withdraw(services: Services, doc_id: str) -> None:
    cards = flows.withdraw_document(services, doc_id, actor=ACTOR)
    st.session_state.knowledge_notice = (
        f"Dokument wycofany. Wycofane fiszki: {len(cards)}."
    )


def _render_document(services: Services, document: DocumentInfo) -> None:
    with st.container(border=True, horizontal=True, vertical_alignment="center"):
        st.text(
            f"{document.title}\n{document.source} · "
            f"{DOCUMENT_STATUS[document.status]} · {document.added_at:%Y-%m-%d}",
            width="stretch",  # pushes the button to the right edge
        )
        if document.status == "active":
            confirm_button(
                "Wycofaj",
                f"withdraw-{document.id}",
                _withdraw,
                (services, document.id),
                question="Wycofać dokument i fiszki, które z niego pochodzą?",
            )


def _render_documents(services: Services) -> None:
    documents = services.documents.list()
    if not documents:
        st.info("Nie dodano jeszcze dokumentów. Dodaj materiał w Studio fiszek.")
    for document in documents:
        _render_document(services, document)


def history_state(event: CardEvent) -> str:
    """A new version shows the version change; other events the status change."""
    if event.kind == "new_version":
        return f"v{event.version - 1} → v{event.version}"
    return f"{event.from_status or '—'} → {event.to_status or '—'}"


def _withdraw_card(backend: StudioBackend, card_id: str) -> None:
    st.session_state.all_notice = backend.withdraw(card_id)
    st.session_state.activated = False


def _render_card_actions(backend: StudioBackend, card: Flashcard) -> None:
    if card.status not in ("proposed", "accepted"):
        return
    chosen = st.session_state[f"{CHAT_SCOPE}selected"] == card.id
    with st.container(horizontal=True, vertical_alignment="center"):
        st.button(
            "Omawiana" if chosen else "Edytuj z asystentem",
            key=f"all-select-{card.id}",
            disabled=chosen,
            on_click=select_card,
            args=(card.id, CHAT_SCOPE),
        )
        if card.status == "accepted":
            confirm_button(
                "Wycofaj",
                f"all-withdraw-{card.id}",
                _withdraw_card,
                (backend, card.id),
                question="Wycofać fiszkę z analiz?",
            )


def _render_card(services: Services, backend: StudioBackend, card: Flashcard) -> None:
    title = f"{card.measure} · v{card.version}"
    if card.status != "accepted":
        title += f" · {STATUS_LABELS[VIEW_STATUS[card.status]]}"
    with st.expander(title, key=f"versions-{card.id}"):
        st.text(
            f"{DIRECTION_LABELS[card.direction]} · "
            f"{POPULATION_LABELS[card.population]}\n{card.description}"
        )
        _render_card_actions(backend, card)
        st.markdown("**Wersje**")
        _wrapped_table(
            [
                {"Wersja": v.version, "Opis": v.description}
                for v in services.cards.versions(card.id)
            ],
            f"Wersje fiszki {card.measure}",
        )
        st.markdown("**Historia**")
        st.dataframe(
            [
                {
                    "Czas": e.at.strftime("%Y-%m-%d %H:%M"),
                    "Wersja": e.version,
                    "Zdarzenie": HISTORY_KIND[e.kind],
                    "Stan": history_state(e),
                    "Kto": e.actor,
                }
                for e in services.cards.history(card.id)
            ],
            hide_index=True,
            alt=f"Historia fiszki {card.measure}",
        )
        st.markdown("**Cytaty źródłowe**")
        for source in services.cards.sources(card.id):
            if not source.quote.strip():
                continue
            state = "" if source.active else " (źródło wycofane)"
            st.text(f"„{source.quote}”{state}")


def _render_all_cards(services: Services, backend: StudioBackend) -> None:
    """Every stored card by state, with its versions; edits go through the assistant."""
    init_chat_state(CHAT_SCOPE)
    notice = st.session_state.pop("all_notice", None)
    if notice:
        st.warning(notice)
    picked = st.segmented_control(
        "Stan fiszek",
        options=list(CARD_STATE),
        format_func=CARD_STATE.__getitem__,
        default="accepted",
        key="all_cards_state",
        label_visibility="collapsed",
    )
    state = cast(CardState, picked or "accepted")
    cards = services.cards.list(None if state == "all" else state)
    listing, chat = st.columns([1.6, 1], gap="large")
    with listing:
        if not cards:
            st.info("Brak fiszek w tym stanie.")
        for card in cards:
            _render_card(services, backend, card)
    with chat:
        chosen = selected_card(backend.cards(), CHAT_SCOPE)
        if chosen is None:
            st.caption(
                "Wybierz „Edytuj z asystentem” przy oczekującej lub "
                "zaakceptowanej fiszce."
            )
        else:
            render_chat(backend, chosen, CHAT_SCOPE)


def _on_example(services: Services, example_id: str, accept: bool) -> None:
    (accept_example if accept else reject_example)(services, example_id)


def _card_title(services: Services, example: Example) -> str:
    if example.card_id is None:
        return measure_name(example.metric_key) if example.metric_key else "miara"
    try:
        card = services.cards.get(example.card_id, example.card_version)
    except KeyError:
        return example.card_id
    return f"{card.measure} · v{card.version}"


def _generate_missing(services: Services) -> None:
    count = enqueue_missing_examples(services)
    st.session_state.knowledge_notice = (
        f"Zlecono generowanie przykładów dla fiszek: {count}. "
        "Zadania wykonuje worker (uvicorn z API albo osobny proces)."
        if count
        else "Każda fiszka, która potrzebuje przykładów, ma je albo czeka w kolejce."
    )


def _render_examples(services: Services) -> None:
    st.caption(
        "Przykłady powstają po zaakceptowaniu fiszki, tylko dla miar ocenianych przez "
        "LLM (powtórzenia, dysfluencje i miary bez licznika w kodzie). Fiszki z "
        "licznikiem w kodzie (np. L1, MATTR) ich nie mają. Generuje je worker."
    )
    st.button(
        "Wygeneruj brakujące przykłady",
        key="generate-examples",
        on_click=_generate_missing,
        args=(services,),
    )
    waiting = sum(
        job.kind == "examples" and job.status in ("queued", "running")
        for job in services.jobs.list()
    )
    if waiting:
        st.caption(
            f"W kolejce: {waiting}. Gdy liczba się nie zmienia, worker nie działa."
        )
    status = st.segmented_control(
        "Stan przykładów",
        options=list(EXAMPLE_STATUS),
        format_func=EXAMPLE_STATUS.__getitem__,
        default="proposed",
        key="examples_status",
        label_visibility="collapsed",
    )
    examples = services.examples.list(status or "proposed")
    if not examples:
        st.info("Brak przykładów w tym stanie.")
    for example in examples:
        with st.container(border=True, key=f"example-{example.id}"):
            st.caption(
                f"{_card_title(services, example)} · {EXAMPLE_LABEL[example.label]}"
            )
            st.text(example.text)
            accept, reject = st.columns(2)
            accept.button(
                "Zaakceptuj",
                key=f"accept-example-{example.id}",
                type="primary",
                disabled=example.status == "accepted",
                on_click=_on_example,
                args=(services, example.id, True),
            )
            reject.button(
                "Odrzuć",
                key=f"reject-example-{example.id}",
                disabled=example.status == "rejected",
                on_click=_on_example,
                args=(services, example.id, False),
            )


def _card_row(card: Flashcard, score: float) -> dict[str, str]:
    return {
        "Miara": f"{card.measure} · v{card.version}",
        "Kierunek": DIRECTION_LABELS[card.direction],
        "Populacja": POPULATION_LABELS[card.population],
        "Opis": card.description,
        "Podobieństwo": f"{score:.2f}",
    }


def _render_search(services: Services) -> None:
    query = st.text_input(
        "Szukaj w zaakceptowanych fiszkach",
        placeholder="np. powtarzanie słów",
        key="kb_query",
    ).strip()
    if query:
        # a zero cosine means no shared terms (TF-IDF): not a hit
        hits = [
            (card, score) for card, score in services.index.search(query) if score > 0
        ]
        if hits:
            _wrapped_table(
                [_card_row(card, score) for card, score in hits],
                "Zaakceptowane fiszki najbliższe zapytaniu",
            )
        else:
            st.info("Brak zaakceptowanych fiszek pasujących do zapytania.")


def render_knowledge(services: Services, backend: StudioBackend) -> None:
    st.markdown(
        page_head(
            "Wiedza",
            "Dokumenty, fiszki i przykłady, na których opiera się analiza. "
            "Tylko zaakceptowane fiszki trafiają do raportów.",
        ),
        unsafe_allow_html=True,
    )
    notice = st.session_state.pop("knowledge_notice", None)
    if notice:
        st.success(notice)
    docs_tab, studio_tab, all_cards_tab, examples_tab, search_tab = st.tabs(
        [
            "Dokumenty",
            "Studio fiszek",
            "Wszystkie fiszki",
            "Przykłady",
            "Wyszukiwarka wiedzy",
        ]
    )
    with docs_tab:
        _render_documents(services)
    with studio_tab:
        # The Studio opens its intake dialog on first render; here it opens
        # only from "Dodaj materiał".
        st.session_state.setdefault("intake_shown", True)
        render_studio(backend)
    with all_cards_tab:
        _render_all_cards(services, backend)
    with examples_tab:
        _render_examples(services)
    with search_tab:
        _render_search(services)

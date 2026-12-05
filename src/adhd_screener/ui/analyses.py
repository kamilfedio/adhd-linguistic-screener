import base64

import streamlit as st

from adhd_screener.app.bootstrap import Services
from adhd_screener.app.panel import is_stuck, judge_label
from adhd_screener.app.sessions import close_session
from adhd_screener.contracts import AnalysisReport, CardResult, PatientSession
from adhd_screener.ui.components import DIRECTION_LABELS, page_head
from adhd_screener.ui.confirm import confirm_button
from adhd_screener.ui.studio import POPULATION_LABELS

STATUS = {
    "deviation": "odchylenie",
    "in_range": "w zakresie",
    "not_checked": "nie sprawdzono",
}
REASONS = {
    "context_only": "tylko kontekst",
    "too_short": "za krótki tekst",
    "untestable": "nietestowalna",
    "speech_only": "tylko mowa",
    "needs_annotation": "oceniana ręcznie w źródle",
    "awaiting_llm": "brak funkcji w kodzie",
    "no_match": "brak dopasowania",
}
METHODS = {"norm": "norma", "llm": "ocena LLM"}
VERDICTS = {
    "confirmed": "potwierdzone",
    "rejected": "odrzucone",
    "abstained": "wstrzymano",
}
ROLES = {"patient": "Pacjent", "assistant": "Asystent"}
REPORT_HEIGHT = 700


def session_state_label(session: PatientSession) -> str:
    if session.status == "closed":
        return "zamknięta"
    return "otwarta, wygasła" if is_stuck(session) else "otwarta"


def _close(services: Services, session_id: str) -> None:
    close_session(services, session_id)
    st.session_state.analyses_notice = "Sesja zamknięta, analiza trafiła do kolejki."


def _erase(services: Services, session_id: str) -> None:
    services.sessions.erase(session_id)
    st.session_state.analyses_notice = "Sesja, transkrypt i raporty zostały usunięte."


def _render_session(services: Services, session: PatientSession) -> None:
    st.badge(
        f"Stan: {session_state_label(session)}",
        color="green" if session.status == "closed" else "orange",
    )
    st.text(
        f"Populacja: {POPULATION_LABELS[session.population]}\n"
        f"Wygasa: {session.expires_at:%Y-%m-%d %H:%M}\n"
        f"Zgoda pacjenta: {'tak' if session.consented else 'nie'}\n"
        f"Notatka: {session.note or '—'}"
    )
    if is_stuck(session):
        st.warning("Sesja wygasła bez zamknięcia, więc nie została przeanalizowana.")
        st.button(
            "Zamknij sesję i uruchom analizę",
            key=f"close-{session.id}",
            on_click=_close,
            args=(services, session.id),
        )
    elif session.status == "open":
        confirm_button(
            "Zamknij sesję i uruchom analizę",
            f"close-{session.id}",
            _close,
            (services, session.id),
            question="Zamknąć trwającą sesję? Pacjent nie będzie mógł pisać dalej.",
        )
    if st.toggle("Pokaż transkrypt", key=f"transcript-{session.id}"):
        turns = services.sessions.transcript(session.id).turns
        if not turns:
            st.info("Pacjent nie napisał jeszcze żadnej wiadomości.")
        for turn in turns:
            with st.chat_message("user" if turn.role == "patient" else "assistant"):
                st.text(f"{ROLES[turn.role]}: {turn.text}")
    with st.expander("Usuń sesję (RODO)"):
        st.caption("Usuwa sesję, transkrypt, raporty i zadania tej sesji bez odzysku.")
        confirmed = st.checkbox("Potwierdzam usunięcie", key=f"confirm-{session.id}")
        st.button(
            "Usuń sesję",
            key=f"erase-{session.id}",
            disabled=not confirmed,
            on_click=_erase,
            args=(services, session.id),
        )


def _cards_table(report: AnalysisReport) -> list[dict[str, str | int]]:
    return [
        {
            "Miara": card.measure,
            "Kierunek": DIRECTION_LABELS[card.direction],
            "Wersja fiszki": card.version,
            "Wynik": STATUS[item.status],
            "Powód": REASONS[item.reason] if item.reason else "",
            "Metoda": METHODS[item.method],
            "Judge": VERDICTS[item.judge] if item.judge else "",
        }
        for card, item in zip(report.card_snapshots, report.items, strict=True)
    ]


def _annotation(report: AnalysisReport, card_index: int, item: CardResult) -> None:
    card = report.card_snapshots[card_index]
    title = f"{card.measure} · v{card.version} · {METHODS[item.method]}"
    with st.expander(title):
        st.text(f"Fiszka: {card.description}")
        fragments = [report.text[e.start : e.end] for e in item.evidence]
        if fragments:
            st.text("Fragmenty tekstu:\n" + "\n".join(f"„{f}”" for f in fragments[:10]))
        if item.judge:
            st.text(f"Judge: {VERDICTS[item.judge]}")
        if item.note:
            st.text(f"Uwaga: {item.note}")
        quotes = [q for q in card.quotes if q.strip()]
        st.text("Cytaty źródłowe:\n" + "\n".join(f"„{q}”" for q in quotes))


def _render_report(services: Services, session_id: str, revision: int) -> None:
    report = services.reports.get(session_id, revision)
    p = report.provenance
    st.text(
        f"Analizator: {p.analyzer} {p.analyzer_version}\n"
        f"Model: {p.model or '—'}\n"
        f"Judge: {judge_label(p.judge_pass) if p.judge_pass else 'jeszcze nie'}\n"
        f"Anonimizator: {p.anonymiser or '—'}\n"
        f"Data: {report.created_on}"
    )
    st.markdown("**Fiszki użyte w analizie**")
    if report.card_snapshots:
        st.dataframe(
            _cards_table(report),
            hide_index=True,
            alt="Fiszki użyte w analizie, ich wersje i wyniki",
        )
    else:
        st.info("Raport nie użył żadnej fiszki.")
    st.markdown("**Adnotacje**")
    found = [
        (i, item) for i, item in enumerate(report.items) if item.status == "deviation"
    ]
    if not found:
        st.caption("Brak adnotacji w tym raporcie.")
    for index, item in found:
        _annotation(report, index, item)
    if st.toggle("Pokaż pełny raport", key=f"html-{session_id}-{revision}"):
        html = services.renderer.render(report)
        data = base64.b64encode(html.encode()).decode()
        st.iframe(
            f"data:text/html;charset=utf-8;base64,{data}",
            height=REPORT_HEIGHT,
            alt="Pełny raport analizy",
        )


def render_analyses(services: Services) -> None:
    st.markdown(
        page_head(
            "Analizy",
            "Sesje pacjentów, transkrypty i raporty z zaznaczonymi fragmentami. "
            "Raport powstaje po zamknięciu sesji.",
        ),
        unsafe_allow_html=True,
    )
    notice = st.session_state.pop("analyses_notice", None)
    if notice:
        st.success(notice)
    sessions = services.sessions.list()
    if not sessions:
        st.info("Brak sesji. Utwórz pierwszy link w zakładce „Nowy link pacjenta”.")
        return
    by_code = {s.code: s for s in sessions}
    code = st.selectbox(
        "Kod pacjenta",
        sorted(by_code),
        key="analyses_code",
        help="Pseudonim nadany przy tworzeniu linku. Jeden kod to jedna sesja.",
    )
    session = by_code[code]
    _render_session(services, session)
    revisions = services.reports.list(session.id)
    if not revisions:
        st.info(
            "Ta sesja nie ma jeszcze raportu. Powstaje po zamknięciu sesji, "
            "gdy analiza wyjdzie z kolejki."
        )
        return
    _render_report(services, session.id, revisions[-1])

import streamlit as st

from adhd_screener.app.bootstrap import Services
from adhd_screener.app.panel import workflow_numbers


def render_panel(services: Services) -> None:
    """The main panel: workflow numbers only, no result statistics (BR1)."""
    numbers = workflow_numbers(services)
    st.markdown('<p class="ds-panel-title">Panel główny</p>', unsafe_allow_html=True)
    st.caption(
        "Liczby opisują przebieg pracy (najedź na wskaźnik, "
        "aby zobaczyć, co oznacza); panel nie podsumowuje wyników analiz i nie "
        "stawia diagnozy."
    )
    with st.container(horizontal=True, gap="small", key="panel_metrics"):
        for label, value, hint in (
            (
                "Linki utworzone",
                numbers.links_created,
                "Wszystkie linki dla pacjentów.",
            ),
            (
                "Linki aktywne",
                numbers.links_active,
                "Link działa: nie wygasł, sesja otwarta.",
            ),
            (
                "Linki wygasłe",
                numbers.links_expired,
                "Wygasły, zanim pacjent zamknął sesję.",
            ),
            ("Sesje otwarte", numbers.sessions_open, "Pacjent może jeszcze pisać."),
            (
                "Sesje zamknięte",
                numbers.sessions_closed,
                "Rozmowa zakończona, analiza w toku lub gotowa.",
            ),
            (
                "Raporty czekające na judge",
                numbers.reports_waiting_for_judge,
                "Analiza w kodzie jest gotowa, brakuje oceny sędziego (modelu).",
            ),
            (
                "Fiszki do przeglądu",
                numbers.cards_to_review,
                "Propozycje czekające na Twoją akceptację lub odrzucenie.",
            ),
            (
                "Nieudane zadania",
                numbers.jobs_failed,
                "Zadania w tle zakończone błędem.",
            ),
        ):
            st.metric(label, value, help=hint, width="content")

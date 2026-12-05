import math
import time

import streamlit as st

from adhd_screener.app.bootstrap import Services
from adhd_screener.app.passwords import verify_password

MAX_FAILED_LOGINS, LOCK_S = 5, 60

INTRO = """
<div class="ds-hero">
  <h1 class="ds-hero-title">Czym jest Studio screeningu ADHD?</h1>
  <p class="ds-hero-text">
    To narzędzie wspiera klinicystę i nie stawia diagnozy. Z artykułów naukowych
    powstają <span class="ds-hero-mark">fiszki wiedzy</span>: jak jedna miara
    językowa zmienia się przy ADHD. Klinicysta je przegląda i zatwierdza. Pacjent
    rozmawia z anonimizującym chatbotem przez jednorazowy link, a system porównuje
    jego tekst z normą i przygotowuje raport z zaznaczonymi fragmentami. Dane są
    wyłącznie syntetyczne lub zanonimizowane.
  </p>
</div>
"""
STEPS = (
    ("1. Artykuł", "Wgrywasz publikację naukową do Studia fiszek."),
    ("2. Fiszki", "Model proponuje fiszki, a Ty je poprawiasz i akceptujesz."),
    ("3. Link dla pacjenta", "Tworzysz jednorazowy link do rozmowy z chatbotem."),
    ("4. Raport", "Po rozmowie dostajesz raport z zaznaczonymi fragmentami."),
)


def _intro() -> None:
    """The public introduction above the form; it shows no data."""
    with st.container(key="intro"):
        st.markdown(INTRO, unsafe_allow_html=True)
        with st.expander("Jak to działa", key="howto"):
            for column, (title, text) in zip(
                st.columns(len(STEPS)), STEPS, strict=True
            ):
                column.markdown(f"**{title}**")
                column.caption(text)


def require_login(services: Services) -> None:
    """Return for a logged-in clinician; otherwise show the form and stop the run."""
    state = st.session_state
    if state.get("clinician_ok"):
        if st.sidebar.button("Wyloguj", key="logout"):
            del state["clinician_ok"]
            st.rerun()
        return

    _intro()
    with st.container(key="login_box"):
        st.subheader("Zaloguj się do konsoli")
        with st.form("login"):
            password = st.text_input(
                "Hasło klinicysty",
                type="password",
                placeholder="Wpisz hasło",
                help="Hasło ustawia administrator w API__CLINICIAN_PASSWORD.",
            )
            submitted = st.form_submit_button(
                "Zaloguj", type="primary", width="stretch"
            )
        wait = state.get("login_locked_until", 0.0) - time.monotonic()
        if wait > 0:
            st.error(f"Zbyt wiele prób. Spróbuj ponownie za {math.ceil(wait)} s.")
        elif submitted:
            stored = services.config.api.clinician_password.get_secret_value()
            if verify_password(password, stored):
                state.clinician_ok = True
                state.login_failures = 0
                st.rerun()
            state.login_failures = state.get("login_failures", 0) + 1
            if state.login_failures >= MAX_FAILED_LOGINS:
                state.login_failures = 0
                state.login_locked_until = time.monotonic() + LOCK_S
                st.error(f"Zbyt wiele prób. Spróbuj ponownie za {LOCK_S} s.")
            else:
                st.error("Nieprawidłowe hasło. Spróbuj ponownie.")
    st.stop()

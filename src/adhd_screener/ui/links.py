from typing import NamedTuple

import streamlit as st

from adhd_screener.app.bootstrap import Services
from adhd_screener.app.panel import MAX_DAYS, DuplicateCodeError, create_link, is_stuck
from adhd_screener.contracts import PatientSession, Population
from adhd_screener.ui.components import page_head
from adhd_screener.ui.studio import POPULATION_LABELS

POPULATIONS: tuple[Population, ...] = ("adult", "kids")
MAX_CODE_CHARS = 40


class CreatedLink(NamedTuple):
    code: str
    url: str


def link_state(session: PatientSession) -> str:
    if session.status == "closed":
        return "zamknięty"
    return "wygasły" if is_stuck(session) else "aktywny"


def _hide_link() -> None:
    st.session_state.pop("created_link", None)


def render_links(services: Services) -> None:
    st.markdown(
        page_head(
            "Nowy link pacjenta",
            "Użyj pseudonimowego kodu. Powiązanie kodu z osobą zostaje poza systemem.",
        ),
        unsafe_allow_html=True,
    )
    with st.form("new_link", clear_on_submit=True):
        code = st.text_input(
            "Kod pacjenta (pseudonim)",
            max_chars=MAX_CODE_CHARS,
            placeholder="np. PAC-017",
            help="Wymyślony kod. Nie wpisuj imienia, nazwiska ani PESEL.",
        )
        population: Population = st.selectbox(
            "Populacja",
            options=POPULATIONS,
            format_func=POPULATION_LABELS.__getitem__,
            help="Tylko fiszki dla tej populacji trafią do analizy.",
        )
        days = st.number_input(
            "Ważność linku (dni)",
            min_value=1,
            max_value=MAX_DAYS,
            value=7,
            help=f"Od 1 do {MAX_DAYS} dni.",
        )
        note = st.text_area(
            "Notatka (opcjonalnie)",
            max_chars=500,
            help="Widoczna tylko dla klinicysty, pacjent jej nie zobaczy.",
        )
        submitted = st.form_submit_button("Utwórz link", type="primary")
    if submitted:
        code = code.strip()
        if not code:
            st.error("Podaj kod pacjenta.")
        else:
            try:
                _, url = create_link(services, code, population, int(days), note)
            except DuplicateCodeError:
                st.error(
                    f"Kod {code} ma już link. Jeden kod to jeden pacjent i jedna sesja."
                )
            except ValueError:
                st.error(f"Ważność linku musi mieścić się w zakresie 1–{MAX_DAYS} dni.")
            else:
                st.session_state.created_link = CreatedLink(code, url)
    if "created_link" in st.session_state:
        _render_new_link(st.session_state.created_link)

    st.subheader("Utworzone linki")
    sessions = sorted(
        services.sessions.list(), key=lambda s: s.created_at, reverse=True
    )
    if not sessions:
        st.info("Brak linków. Wypełnij formularz powyżej, aby utworzyć pierwszy.")
        return
    st.dataframe(
        [
            {
                "Kod": s.code,
                "Populacja": POPULATION_LABELS[s.population],
                "Stan": link_state(s),
                "Wygasa": s.expires_at.strftime("%Y-%m-%d %H:%M"),
                "Notatka": s.note,
            }
            for s in sessions
        ],
        hide_index=True,
        alt="Lista utworzonych linków pacjentów",
    )


def _render_new_link(link: CreatedLink) -> None:
    """The link of the last submit; it stays (in memory only) until hidden."""
    code, url = link
    with st.container(border=True):
        st.success(
            "Link utworzony. Jest widoczny tylko teraz i nie da się go odczytać z bazy."
        )
        st.code(url, language=None)
        st.caption("Przekaż pacjentowi adres serwera razem z tą końcówką.")
        st.button("Ukryj link", key="hide-link", on_click=_hide_link)

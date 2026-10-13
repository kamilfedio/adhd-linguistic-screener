import streamlit as st

from adhd_screener.ui import components as ui
from adhd_screener.ui.backend import Backend
from adhd_screener.ui.studio import StudioBackend, render_studio
from adhd_screener.ui.styles import CSS


@st.cache_resource(show_spinner="Ładowanie modeli…")
def get_backend() -> StudioBackend:
    return Backend()


def main() -> None:
    st.set_page_config(page_title="Studio fiszek", page_icon="🩺", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(ui.APP_HEADER, unsafe_allow_html=True)

    studio_tab, transcripts_tab, knowledge_tab = st.tabs(
        ["Studio fiszek", "Przegląd transkrypcji", "Baza wiedzy"]
    )
    with studio_tab:
        render_studio(get_backend())
    with transcripts_tab:
        st.info("Ta sekcja nie jest jeszcze dostępna.")
    with knowledge_tab:
        st.info("Ta sekcja nie jest jeszcze dostępna.")


main()

import streamlit as st

from adhd_screener.app.bootstrap import Services, build
from adhd_screener.ui import components as ui
from adhd_screener.ui.analyses import render_analyses
from adhd_screener.ui.auth import require_login
from adhd_screener.ui.backend import Backend
from adhd_screener.ui.knowledge import render_knowledge
from adhd_screener.ui.links import render_links
from adhd_screener.ui.panel import render_panel
from adhd_screener.ui.styles import CSS


@st.cache_resource(show_spinner="Ładowanie usług…")
def default_services() -> Services:
    return build()


def get_services() -> Services:
    """The session's services; tests put their own in `st.session_state.services`."""
    if "services" not in st.session_state:
        st.session_state.services = default_services()
    return st.session_state.services


def get_backend(services: Services) -> Backend:
    if "backend" not in st.session_state:
        st.session_state.backend = Backend(services)
    return st.session_state.backend


def main() -> None:
    st.set_page_config(page_title="Konsola kliniczna", page_icon="🩺", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(ui.APP_HEADER, unsafe_allow_html=True)
    services = get_services()
    require_login(services)
    st.sidebar.caption("Zalogowano jako klinicysta.")
    st.markdown(
        '<p class="ds-lead">Zatwierdzaj <span class="ds-hero-mark">fiszki wiedzy'
        "</span> z artykułów, twórz jednorazowe linki dla pacjentów i czytaj "
        "raporty z zaznaczonymi fragmentami.</p>",
        unsafe_allow_html=True,
    )
    panel = st.container()  # filled last, so it shows what the tabs just changed

    analyses_tab, links_tab, knowledge_tab = st.tabs(
        ["Analizy", "Nowy link pacjenta", "Wiedza"]
    )
    with analyses_tab:
        render_analyses(services)
    with links_tab:
        render_links(services)
    with knowledge_tab:
        render_knowledge(services, get_backend(services))
    with panel:
        render_panel(services)


main()

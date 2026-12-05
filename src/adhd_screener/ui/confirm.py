from collections.abc import Callable

import streamlit as st


def _ask(flag: str, value: bool) -> None:
    st.session_state[flag] = value


def _confirmed(
    flag: str, action: Callable[..., None], args: tuple[object, ...]
) -> None:
    st.session_state[flag] = False
    action(*args)


def confirm_button(
    label: str,
    key: str,
    action: Callable[..., None],
    args: tuple[object, ...] = (),
    *,
    question: str = "Na pewno?",
) -> None:
    """A destructive action in two clicks: the first asks, `{key}-confirm` acts."""
    flag = f"asking-{key}"
    if not st.session_state.get(flag):
        st.button(label, key=key, on_click=_ask, args=(flag, True))
        return
    with st.container(horizontal=True, vertical_alignment="center"):
        st.text(question)
        st.button(
            "Potwierdź",
            key=f"{key}-confirm",
            type="primary",
            on_click=_confirmed,
            args=(flag, action, args),
        )
        st.button("Anuluj", key=f"{key}-cancel", on_click=_ask, args=(flag, False))

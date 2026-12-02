"""Zentrale Notification-Helfer: kurze Toast-Popups & wegklickbare Status-Banner."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

_TOAST_ICONS: dict[str, str] = {
    "success": "✅",
    "info": "ℹ️",
    "warning": "⚠️",
    "error": "❌",
}


def emit_toast(level: str, message: str) -> None:
    """Zeigt eine kurze, automatisch verschwindende Notification-Einblendung (`st.toast`)."""
    clean = message.strip()
    if not clean:
        return
    icon = _TOAST_ICONS.get(level, "ℹ️")
    try:
        st.toast(clean, icon=icon, duration="short")
    except TypeError:
        st.toast(clean, icon=icon)


def render_dismissible_alert(
    level: str,
    message: str,
    *,
    key: str,
    on_dismiss: Callable[[], None] | None = None,
) -> None:
    """Rendert eine Status-Meldung mit kompaktem `✕`-Schließen-Button daneben."""
    clean = message.strip()
    if not clean:
        return
    with st.container(key=f"dismissible_alert_{key}"):
        c_msg, c_close = st.columns([24, 1], vertical_alignment="center")
        with c_msg:
            if level == "error":
                st.error(clean)
            elif level == "warning":
                st.warning(clean)
            elif level == "info":
                st.info(clean)
            else:
                st.success(clean)
        with c_close:
            st.button(
                "✕",
                key=f"dismiss_btn_{key}",
                help="Meldung schließen",
                on_click=on_dismiss,
                width="stretch",
            )

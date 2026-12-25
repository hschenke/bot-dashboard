"""Instant text-first navigation shell and accessible semantic loading skeletons."""

from __future__ import annotations

import contextlib
import html
import logging
from dataclasses import dataclass
from typing import Any

import streamlit as st

from src.ui.nav_transition_js import NAV_BRIDGE_CSS, NAV_BRIDGE_HTML, NAV_BRIDGE_JS

logger = logging.getLogger(__name__)

_NAV_COMPONENT_NAME = "bot_dashboard_nav_transition_bridge"
_NAV_MOUNT_KEY = "nav_transition_bridge"
_NAV_COMPONENT: Any = None


@dataclass(frozen=True)
class PageShellMeta:
    """Static heading metadata rendered instantly on sidebar navigation clicks."""

    title: str
    subtitle: str
    variant: str
    is_h1: bool = False


PAGE_SHELL_META: dict[str, PageShellMeta] = {
    "dashboard": PageShellMeta(
        title="Holli Dashboard",
        subtitle="Checking apps, workers, and cloud databases...",
        variant="cards",
        is_h1=True,
    ),
    "alerts": PageShellMeta(
        title="\U0001f514 Alerts",
        subtitle="Monitor weather, prices, web searches, and page changes.",
        variant="alerts",
    ),
    "research": PageShellMeta(
        title="\U0001f52c Research",
        subtitle="3-model parallel research orchestrator with shared search and Chief-Editor merge.",
        variant="research",
    ),
    "db": PageShellMeta(
        title="\U0001f5c4\ufe0f Turso DB",
        subtitle="Live status, tables, storage limits, and recent records for all Turso cloud DBs.",
        variant="table",
    ),
    "ai": PageShellMeta(
        title="\U0001f9e0 AI-Brain",
        subtitle="Loading models, tools, sequences, vault status, and usage...",
        variant="tabs",
    ),
}

_SKELETON_VARIANTS: dict[str, str] = {
    "cards": (
        '<div class="bot-sk-btn-row"><div class="bot-sk-btn"></div><div class="bot-sk-btn"></div></div>'
        '<div class="bot-sk-line bot-sk-line--short"></div>'
        '<div class="bot-sk-card"></div><div class="bot-sk-card"></div><div class="bot-sk-card"></div>'
    ),
    "alerts": (
        '<div class="bot-sk-tab-row">'
        '<div class="bot-sk-tab bot-sk-tab--active"></div>'
        '<div class="bot-sk-tab"></div><div class="bot-sk-tab"></div></div>'
        '<div class="bot-sk-kpi-row">'
        '<div class="bot-sk-kpi"></div><div class="bot-sk-kpi"></div>'
        '<div class="bot-sk-kpi"></div><div class="bot-sk-kpi"></div></div>'
        '<div class="bot-sk-bar"></div><div class="bot-sk-bar"></div><div class="bot-sk-bar"></div>'
    ),
    "research": (
        '<div class="bot-sk-tab-row">'
        '<div class="bot-sk-tab bot-sk-tab--active"></div>'
        '<div class="bot-sk-tab"></div><div class="bot-sk-tab"></div><div class="bot-sk-tab"></div></div>'
        '<div class="bot-sk-panel">'
        '<div class="bot-sk-line"></div><div class="bot-sk-line bot-sk-line--mid"></div>'
        '<div class="bot-sk-line bot-sk-line--short"></div></div>'
        '<div class="bot-sk-card"></div>'
    ),
    "tabs": (
        '<div class="bot-sk-btn"></div>'
        '<div class="bot-sk-tab-row">'
        '<div class="bot-sk-tab bot-sk-tab--active"></div>'
        '<div class="bot-sk-tab"></div><div class="bot-sk-tab"></div><div class="bot-sk-tab"></div></div>'
        '<div class="bot-sk-panel">'
        '<div class="bot-sk-line"></div><div class="bot-sk-line bot-sk-line--mid"></div>'
        '<div class="bot-sk-line bot-sk-line--short"></div></div>'
        '<div class="bot-sk-card"></div>'
    ),
    "table": (
        '<div class="bot-sk-btn"></div>'
        '<div class="bot-sk-line bot-sk-line--short"></div>'
        '<div class="bot-sk-table-head"></div>'
        '<div class="bot-sk-bar"></div><div class="bot-sk-bar"></div><div class="bot-sk-bar"></div>'
    ),
}


def render_page_skeleton_html(variant: str) -> str:
    """Returns accessible skeleton markup with zero dynamic user input."""
    body = _SKELETON_VARIANTS.get(variant, _SKELETON_VARIANTS["tabs"])
    return (
        '<p class="bot-sk-status" role="status"></p>'
        f'<section class="bot-sk-wrap" aria-busy="true" inert aria-hidden="true">{body}</section>'
    )


def render_page_marker(page_key: str) -> None:
    """Emits a hidden page-identity marker used to dismiss the instant transition shell."""
    safe_key = html.escape(page_key, quote=True)
    with contextlib.suppress(TypeError):
        st.html(f'<span class="bot-page-marker" data-page="{safe_key}" hidden></span>')


def _build_bridge_payload(active_page: str) -> dict[str, Any]:
    return {
        "activePage": active_page,
        "meta": {
            key: {
                "title": meta.title,
                "subtitle": meta.subtitle,
                "variant": meta.variant,
                "isH1": meta.is_h1,
            }
            for key, meta in PAGE_SHELL_META.items()
        },
        "skeletons": dict(_SKELETON_VARIANTS),
    }


def _get_nav_bridge_component() -> Any:
    global _NAV_COMPONENT
    if _NAV_COMPONENT is None and hasattr(st, "components") and hasattr(st.components, "v2"):
        _NAV_COMPONENT = st.components.v2.component(
            _NAV_COMPONENT_NAME,
            html=NAV_BRIDGE_HTML,
            css=NAV_BRIDGE_CSS,
            js=NAV_BRIDGE_JS,
            isolate_styles=False,
        )
    return _NAV_COMPONENT


def render_nav_transition_bridge(active_page: str) -> None:
    """Mounts the idempotent Components v2 instant page-shell bridge."""
    component = _get_nav_bridge_component()
    if component is None:
        return
    try:
        component(
            key=_NAV_MOUNT_KEY,
            data=_build_bridge_payload(active_page),
            height="content",
        )
    except Exception as exc:
        logger.debug("Nav transition bridge could not be mounted: %s", exc)

"""Mobile-first Dashboard-Übersicht: Top-Actions, große App-Launch-Buttons & Detail-Expander."""

from __future__ import annotations

import streamlit as st

from src.checks.coordinator import FleetCheckCoordinator
from src.domain.enums import AuthRole
from src.domain.models import AppFleetSnapshot
from src.storage.repository import SqlDashboardRepository
from src.ui.fleet_cache import is_revalidating
from src.ui.formatters import format_freshness_caption, latest_snapshot_checked_at
from src.ui.task_overlay import render_instant_overlay_bridge
from src.ui.views.live_poller import render_live_status_poller
from src.ui.views.overview_actions import (
    run_check_all_action,
    run_wake_all_action,
)
from src.ui.views.overview_card import has_waking_candidate, render_app_card
from src.ui.views.overview_feedback import render_feedback_banner


def _render_action_buttons(snapshots: list[AppFleetSnapshot], role: AuthRole) -> str | None:
    has_sleeping = any(has_waking_candidate(s) for s in snapshots)
    can_wake_all = role == AuthRole.ADMIN and has_sleeping
    clicked: str | None = None
    with st.container(key="overview_action_row"):
        cols = st.columns(2, vertical_alignment="center")
        with cols[0]:
            if st.button("⚡ Check All", key="overview_top_btn_check_all", width="stretch"):
                clicked = "check_all"
        with cols[1]:
            if st.button(
                "☀️ Wake All",
                key="overview_top_btn_wake_all",
                disabled=not can_wake_all,
                width="stretch",
                help=(
                    "Weckt alle schlafenden Streamlit-Apps automatisch auf."
                    if can_wake_all
                    else "Aktuell schlafen keine Apps (wird automatisch aktiv, sobald eine App schläft)."
                ),
            ):
                clicked = "wake_all"
    return clicked


def render_overview_view(
    snapshots: list[AppFleetSnapshot],
    coordinator: FleetCheckCoordinator,
    repository: SqlDashboardRepository,
    role: AuthRole = AuthRole.READONLY,
    *,
    show_header: bool = True,
) -> None:
    """Rendert die mobile-first Dashboard-Übersicht mit Top-Buttons & interaktiven App-Karten."""
    external_snapshots = [s for s in snapshots if not s.spec.is_integrated]
    if show_header:
        st.title("Holli Dashboard")
    action = _render_action_buttons(external_snapshots, role)
    if action == "check_all":
        run_check_all_action(coordinator, repository)
    elif action == "wake_all":
        run_wake_all_action(external_snapshots, coordinator, repository)
    render_feedback_banner()

    if not external_snapshots:
        err_hint = (
            getattr(coordinator, "last_discovery_error", "")
            or str(st.session_state.get("fleet_discovery_error", "") or "")
        )
        msg = (
            f"Aktuell wurden keine Apps über `share.streamlit.io` gefunden ({err_hint})."
            if err_hint
            else "Aktuell wurden keine Apps über `share.streamlit.io` gefunden. Bitte `STREAMLIT_CLOUD_USER` prüfen."
        )
        st.info(msg)
        render_instant_overlay_bridge()
        return

    cache_key = st.session_state.get("_fleet_cache_key")
    swr_active = bool(st.session_state.get("_fleet_swr_pending")) or is_revalidating(
        cache_key if isinstance(cache_key, tuple) else None
    )
    caption_text = format_freshness_caption(
        latest_snapshot_checked_at(external_snapshots),
        is_revalidating=swr_active,
    )
    st.session_state["_fleet_rendered_caption"] = caption_text
    st.session_state["_fleet_caption_external_only"] = True
    st.caption(caption_text)
    for idx, snap in enumerate(external_snapshots):
        render_app_card(snap, coordinator, repository, role, idx)
    render_instant_overlay_bridge()
    render_live_status_poller(snapshots, coordinator, enable_steady=True)

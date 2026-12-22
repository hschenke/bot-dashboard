"""Haupt-Controller der Bot-Dashboard Streamlit Web-App (reine Präsentationsschicht)."""

from __future__ import annotations

import streamlit as st

from src.__version__ import __version__
from src.checks.coordinator import FleetCheckCoordinator
from src.config.settings import AppSettings, load_app_settings
from src.domain.enums import AuthRole
from src.domain.models import AppFleetSnapshot
from src.storage.repository import SqlDashboardRepository, create_dashboard_repository
from src.ui.auth_view import enforce_authentication
from src.ui.branding import get_page_icon, render_sidebar_brand
from src.ui.fleet_cache import (
    build_fleet_cache_key,
    get_cached_fleet_by_key,
    get_cached_fleet_with_status,
    is_cache_entry_expired,
    set_cached_fleet,
    trigger_background_revalidation,
)
from src.ui.styles import inject_global_styles
from src.ui.views.ai_task_overlay import invalidate_ai_ui_cache, mark_ai_ui_cache_stale
from src.ui.views.ai_view import render_ai_view
from src.ui.views.alerts_view import render_alerts_view
from src.ui.views.db_view import render_db_view
from src.ui.views.overview_view import render_overview_view
from src.ui.views.research_view import render_research_view

_NAV_PAGES: tuple[tuple[str, str, str], ...] = (
    ("dashboard", "📡", "Dashboard"),
    ("alerts", "🔔", "Alerts"),
    ("research", "🔬", "Research"),
    ("db", "🗄️", "Turso DB"),
    ("ai", "🧠", "AI-Brain"),
)
_NAV_VALID_KEYS: frozenset[str] = frozenset(k for k, _, _ in _NAV_PAGES)


def _sync_page_query_params(page_key: str) -> None:
    """Synchronisiert die aktuelle Seite mit `?page=...` für F5-Reloads und bereinigt Tab-Parameter."""
    if page_key == "dashboard":
        if "page" in st.query_params:
            del st.query_params["page"]
    elif st.query_params.get("page") != page_key:
        st.query_params["page"] = page_key
    if page_key != "ai":
        for param in ("tab", "ai_brain_tabs"):
            if param in st.query_params:
                del st.query_params[param]
    if page_key != "db":
        for param in ("db_tab", "db_view_tabs"):
            if param in st.query_params:
                del st.query_params[param]
    if page_key != "alerts":
        for param in ("alert_tab", "alerts_view_tabs", "view", "event_id"):
            if param in st.query_params:
                del st.query_params[param]
    if page_key != "research":
        for param in ("research_tab", "research_view_tabs", "job_id", "tbl_sort", "tbl_dir"):
            if param in st.query_params:
                del st.query_params[param]


def _resolve_active_page(role: AuthRole = AuthRole.ADMIN) -> str:
    """Liest die aktive Seite aus `session_state` oder beim F5-Neuladen aus `?page=...`."""
    if role == AuthRole.READONLY:
        tok = str(st.session_state.get("auth_token", "") or st.query_params.get("token", "") or "")
        if tok.startswith("ro:events:") or str(st.query_params.get("event_id", "") or "").strip():
            st.session_state["active_page"] = "alerts"
            return "alerts"
        if tok.startswith("ro:research:") or str(st.query_params.get("job_id", "") or "").strip():
            st.session_state["active_page"] = "research"
            return "research"
    current = st.session_state.get("active_page")
    if current in _NAV_VALID_KEYS:
        return str(current)
    url_page = str(st.query_params.get("page", "") or "").strip().lower()
    if url_page in _NAV_VALID_KEYS:
        resolved = url_page
    elif (
        str(st.query_params.get("view", "") or "").strip().lower() in {"events", "new"}
        or str(st.query_params.get("event_id", "") or "").strip()
    ):
        resolved = "alerts"
    else:
        resolved = "dashboard"
    st.session_state["active_page"] = resolved
    return resolved


def _select_nav_page(page_key: str) -> None:
    """Button-Callback (`on_click`): wechselt die Seite in genau einem Render-Durchlauf."""
    st.session_state["active_page"] = page_key
    if page_key == "ai":
        mark_ai_ui_cache_stale()
    _sync_page_query_params(page_key)


def _ensure_initial_snapshots(
    settings: AppSettings,
    coordinator: FleetCheckCoordinator,
    get_repository: callable,  # type: ignore[valid-type]
) -> list[AppFleetSnapshot]:
    cache_key = build_fleet_cache_key(settings)
    st.session_state["_fleet_cache_key"] = cache_key
    if "fleet_snapshots" not in st.session_state:
        cached = get_cached_fleet_with_status(settings)
        if cached is not None:
            snapshots_cached, err_cached, is_expired, cached_ts = cached
            st.session_state["fleet_snapshots"] = snapshots_cached
            st.session_state["fleet_discovery_error"] = err_cached
            st.session_state["_fleet_cache_ts"] = cached_ts
            if is_expired and snapshots_cached:
                trigger_background_revalidation(
                    cache_key,
                    snapshots_cached,
                    coordinator.refresh_quiet_all,
                    discovery_error=err_cached,
                )
                st.session_state["_fleet_swr_pending"] = True
        else:
            with st.spinner("Checking Apps, Workers & DBs..."):
                fresh = coordinator.check_all_apps(repository=get_repository())
                err = getattr(coordinator, "last_discovery_error", "")
            st.session_state["fleet_snapshots"] = fresh
            st.session_state["fleet_discovery_error"] = err
            set_cached_fleet(settings, fresh, err, cache_key=cache_key)
            entry = get_cached_fleet_by_key(cache_key)
            if entry is not None:
                st.session_state["_fleet_cache_ts"] = entry.cached_at_monotonic
    else:
        entry = get_cached_fleet_by_key(cache_key)
        last_ts = float(st.session_state.get("_fleet_cache_ts", 0.0))
        if entry is not None and entry.cached_at_monotonic > last_ts:
            st.session_state["fleet_snapshots"] = list(entry.snapshots)
            st.session_state["_fleet_cache_ts"] = entry.cached_at_monotonic
        if entry is not None and is_cache_entry_expired(entry) and entry.snapshots:
            trigger_background_revalidation(
                cache_key,
                list(entry.snapshots),
                coordinator.refresh_quiet_all,
                discovery_error=entry.discovery_error,
            )
            st.session_state["_fleet_swr_pending"] = True

    snapshots = list(st.session_state["fleet_snapshots"])
    pending_persist = st.session_state.pop("_persist_snapshot_indices", None)
    if pending_persist:
        repo = get_repository()
        for idx in pending_persist:
            if 0 <= idx < len(snapshots):
                repo.record_snapshot(snapshots[idx])
        set_cached_fleet(
            settings,
            snapshots,
            str(st.session_state.get("fleet_discovery_error", "") or ""),
            cache_key=cache_key,
        )
        entry = get_cached_fleet_by_key(cache_key)
        if entry is not None:
            st.session_state["_fleet_cache_ts"] = entry.cached_at_monotonic
    return snapshots


def run_streamlit_app() -> None:
    """Initialisiert Seite, Authentifizierung, Navigation und die gewählte Dashboard-Ansicht."""
    st.set_page_config(
        page_title="Holli Dashboard",
        page_icon=get_page_icon(),
        layout="wide",
    )
    inject_global_styles()

    settings: AppSettings = load_app_settings()
    role = enforce_authentication(settings)
    repo_holder: dict[str, SqlDashboardRepository | None] = {"repo": None}

    def _get_repository() -> SqlDashboardRepository:
        if repo_holder["repo"] is None:
            repo_holder["repo"] = create_dashboard_repository(settings)
        return repo_holder["repo"]

    try:
        selected_page = _resolve_active_page(role)
        _sync_page_query_params(selected_page)

        with st.sidebar:
            render_sidebar_brand(__version__)

            for page_key, page_icon, page_label in _NAV_PAGES:
                is_active = selected_page == page_key
                st.button(
                    page_label,
                    icon=page_icon,
                    key=f"nav_page_{page_key}",
                    type="primary" if is_active else "secondary",
                    on_click=_select_nav_page,
                    args=(page_key,),
                    width="stretch",
                )

            if role == AuthRole.ADMIN and settings.app_password.strip():
                st.divider()
                if st.button("Abmelden", icon="🚪", key="nav_logout_btn", width="stretch"):
                    from src.ui.auth_view import clear_auth_cookie

                    clear_auth_cookie(settings)
                    invalidate_ai_ui_cache()
                    for param in (
                        "page",
                        "tab",
                        "db_tab",
                        "alert_tab",
                        "research_tab",
                        "view",
                        "event_id",
                        "job_id",
                        "tbl_sort",
                        "tbl_dir",
                        "ai_brain_tabs",
                        "db_view_tabs",
                        "alerts_view_tabs",
                        "research_view_tabs",
                    ):
                        if param in st.query_params:
                            del st.query_params[param]
                    st.session_state.pop("active_page", None)
                    st.session_state["just_logged_out"] = True
                    st.rerun()

        if selected_page == "ai":
            render_ai_view(settings, role=role)
            return

        if selected_page == "alerts":
            render_alerts_view(settings, role=role)
            return

        if selected_page == "research":
            render_research_view(settings, role=role)
            return

        coordinator = FleetCheckCoordinator(settings)
        snapshots = _ensure_initial_snapshots(settings, coordinator, _get_repository)
        if selected_page == "dashboard":
            render_overview_view(snapshots, coordinator, _get_repository(), role)
        else:
            render_db_view(
                snapshots,
                coordinator=coordinator,
                repository=_get_repository(),
                role=role,
                settings=settings,
            )
    finally:
        if repo_holder["repo"] is not None:
            repo_holder["repo"].close()

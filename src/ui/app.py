"""Haupt-Controller der Bot-Dashboard Streamlit Web-App (reine Präsentationsschicht)."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any

import streamlit as st

from src.__version__ import __version__
from src.checks.coordinator import FleetCheckCoordinator
from src.config.settings import AppSettings, load_app_settings
from src.domain.enums import AuthRole
from src.domain.models import AppFleetSnapshot
from src.storage.repository import SqlDashboardRepository, create_dashboard_repository
from src.ui.alerts_cache import invalidate_alerts_ui_cache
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
from src.ui.nav_transition import (
    PAGE_SHELL_META,
    render_nav_transition_bridge,
    render_page_marker,
    render_page_skeleton_html,
)
from src.ui.research_cache import invalidate_research_ui_cache
from src.ui.styles import inject_global_styles
from src.ui.views.ai_task_overlay import invalidate_ai_ui_cache, mark_ai_ui_cache_stale
from src.ui.views.ai_view import render_ai_view
from src.ui.views.alerts_view import render_alerts_view
from src.ui.views.db_view import render_db_view
from src.ui.views.overview_view import render_overview_view
from src.ui.views.research_view import render_research_view

_logger = logging.getLogger(__name__)
_WARMUP_LOCK = threading.Lock()
_WARMED_KEYS: set[str] = set()


class _LazyDashboardRepository:
    """Defers dashboard SQL/Turso repository creation until an actual read or write happens."""

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings
        self._repo: SqlDashboardRepository | None = None

    def resolve(self) -> SqlDashboardRepository:
        if self._repo is None:
            self._repo = create_dashboard_repository(self._settings)
        return self._repo

    def __getattr__(self, name: str) -> Any:
        return getattr(self.resolve(), name)

    def close(self) -> None:
        if self._repo is not None:
            self._repo.close()
            self._repo = None


def trigger_background_page_warmup(settings: AppSettings) -> None:
    """Quietly pre-warms cold AI-Brain, Alerts, and Research caches once per process."""
    if os.getenv("PYTEST_CURRENT_TEST"):
        return
    warmup_key = f"{settings.turso_url.strip()}|{settings.brain_turso_url.strip()}|{__version__}"
    with _WARMUP_LOCK:
        if warmup_key in _WARMED_KEYS:
            return
        _WARMED_KEYS.add(warmup_key)

    def _warm() -> None:
        time.sleep(0.6)
        _warm_ai_cache(settings)
        _warm_alerts_cache(settings)
        _warm_research_cache(settings)

    threading.Thread(target=_warm, name="dashboard-page-warmup", daemon=True).start()


def _warm_ai_cache(settings: AppSettings) -> None:
    try:
        from src.ai.brain_bridge import create_dashboard_brain
        from src.ui.views.ai_live_poller import load_ai_state_isolated
        from src.ui.views.ai_task_overlay import (
            get_process_cached_ai_ui_entry,
            trigger_ai_background_revalidation,
        )

        if get_process_cached_ai_ui_entry(settings) is None:
            trigger_ai_background_revalidation(
                settings,
                lambda: load_ai_state_isolated(settings, brain_factory=create_dashboard_brain),
            )
    except Exception as exc:  # noqa: BLE001
        _logger.debug("AI-Brain warmup skipped: %s", exc)


def _warm_alerts_cache(settings: AppSettings) -> None:
    try:
        from src.alerts.settings import load_alert_settings
        from src.alerts.storage.repository import create_alert_repository
        from src.ui.alerts_cache import trigger_alerts_background_revalidation

        alert_settings = load_alert_settings(dashboard_settings=settings)
        if not alert_settings.has_turso_configured:
            return
        repo = create_alert_repository(alert_settings)
        cache_key = repo.cache_identity
        repo.close()
        if cache_key:
            trigger_alerts_background_revalidation(cache_key, alert_settings)
    except Exception as exc:  # noqa: BLE001
        _logger.debug("Alerts warmup skipped: %s", exc)


def _warm_research_cache(settings: AppSettings) -> None:
    try:
        from src.research.settings import load_research_settings
        from src.research.storage.repository import create_research_repository
        from src.ui.research_cache import trigger_research_background_revalidation

        res_settings = load_research_settings(dashboard_settings=settings)
        if not res_settings.has_turso_configured:
            return
        repo = create_research_repository(res_settings, initialize=False)
        cache_key = repo.cache_identity
        repo.close()
        if cache_key:
            trigger_research_background_revalidation(cache_key, res_settings)
    except Exception as exc:  # noqa: BLE001
        _logger.debug("Research warmup skipped: %s", exc)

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
    lazy_repo = _LazyDashboardRepository(settings)

    def _get_repository() -> Any:
        return lazy_repo.resolve()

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
                    invalidate_alerts_ui_cache()
                    invalidate_research_ui_cache()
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

        render_nav_transition_bridge(selected_page)
        trigger_background_page_warmup(settings)

        page_slot = st.empty()
        with page_slot.container(key=f"bot_page_root_{selected_page}"):
            render_page_marker(selected_page)

            if selected_page == "ai":
                render_ai_view(settings, role=role)
                return

            if selected_page == "alerts":
                render_alerts_view(settings, role=role)
                return

            if selected_page == "research":
                render_research_view(settings, role=role)
                return

            if selected_page == "dashboard":
                st.title(PAGE_SHELL_META["dashboard"].title)
            else:
                st.header(PAGE_SHELL_META["db"].title, help=PAGE_SHELL_META["db"].subtitle)

            coordinator = FleetCheckCoordinator(settings)
            is_cold_fleet = (
                "fleet_snapshots" not in st.session_state
                and get_cached_fleet_with_status(settings) is None
            )
            cold_slot = st.empty() if is_cold_fleet else None
            if cold_slot is not None:
                sk_variant = "cards" if selected_page == "dashboard" else "table"
                cold_slot.markdown(render_page_skeleton_html(sk_variant), unsafe_allow_html=True)
            try:
                snapshots = _ensure_initial_snapshots(settings, coordinator, _get_repository)
            finally:
                if cold_slot is not None:
                    cold_slot.empty()

            if selected_page == "dashboard":
                render_overview_view(snapshots, coordinator, lazy_repo, role, show_header=False)  # type: ignore[arg-type]
            else:
                render_db_view(
                    snapshots,
                    coordinator=coordinator,
                    repository=lazy_repo,  # type: ignore[arg-type]
                    role=role,
                    settings=settings,
                    show_header=False,
                )
    finally:
        lazy_repo.close()

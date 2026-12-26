"""Integrated Alerts page with 3 sub-tabs matching standalone Alert-Bot 1:1."""

from __future__ import annotations

import streamlit as st
from ai_brain import is_decision_api_available

from src.__version__ import __version__
from src.alerts.settings import AlertSettings, load_alert_settings, merge_runtime_settings
from src.alerts.storage.repository import SqlAlertRepository, create_alert_repository
from src.alerts.worker.dispatcher import AlertWorkDispatcher
from src.config.settings import AppSettings
from src.domain.enums import AuthRole
from src.ui.alerts_cache import (
    get_cached_alerts_snapshot,
    load_alerts_ui_snapshot,
    render_alerts_swr_poller,
)
from src.ui.nav_transition import PAGE_SHELL_META, render_page_skeleton_html
from src.ui.task_overlay import render_tab_url_sync_bridge
from src.ui.views.ai_task_overlay import get_cached_ai_ui_entry
from src.ui.views.alerts_active_tab import render_active_alerts_tab
from src.ui.views.alerts_formatters import (
    ALERT_TAB_ACTIVE,
    ALERT_TAB_HISTORY,
    ALERT_TAB_LABELS,
    ALERT_TAB_NEW,
    ALERT_TAB_SLUGS,
)
from src.ui.views.alerts_history_tab import render_alerts_history_tab
from src.ui.views.alerts_new_tab import render_new_alert_tab

_SLUG_TO_LABEL: dict[str, str] = dict(zip(ALERT_TAB_SLUGS, ALERT_TAB_LABELS, strict=True))


@st.cache_resource
def _create_cached_alert_repository(
    app_version: str,  # noqa: ARG001
    alert_settings: AlertSettings,
) -> SqlAlertRepository:
    return create_alert_repository(alert_settings)


@st.cache_resource
def _create_cached_alert_dispatcher(
    app_version: str,  # noqa: ARG001
    alert_settings: AlertSettings,
) -> AlertWorkDispatcher:
    dispatcher = AlertWorkDispatcher(alert_settings)
    dispatcher.ensure_scheduler_active()
    return dispatcher


def _get_shared_alert_repository(alert_settings: AlertSettings) -> SqlAlertRepository:
    repo = _create_cached_alert_repository(__version__, alert_settings)
    if not isinstance(repo, SqlAlertRepository):
        _create_cached_alert_repository.clear()
        repo = _create_cached_alert_repository(__version__, alert_settings)
    return repo


def _get_shared_alert_dispatcher(alert_settings: AlertSettings) -> AlertWorkDispatcher:
    dispatcher = _create_cached_alert_dispatcher(__version__, alert_settings)
    if not isinstance(dispatcher, AlertWorkDispatcher):
        _create_cached_alert_dispatcher.clear()
        dispatcher = _create_cached_alert_dispatcher(__version__, alert_settings)
    return dispatcher


def _resolve_default_alert_tab() -> str:
    forced = str(st.session_state.pop("_alerts_force_tab", "") or "").strip()
    if forced.lower() in _SLUG_TO_LABEL:
        return _SLUG_TO_LABEL[forced.lower()]
    if forced in ALERT_TAB_LABELS:
        return forced
    raw = str(
        st.query_params.get("alert_tab")
        or st.query_params.get("alerts_view_tabs")
        or ""
    ).strip()
    if raw.lower() in _SLUG_TO_LABEL:
        return _SLUG_TO_LABEL[raw.lower()]
    if raw in ALERT_TAB_LABELS:
        return raw
    legacy_view = str(st.query_params.get("view", "") or "").strip().lower()
    if legacy_view == "events" or str(st.query_params.get("event_id", "") or "").strip():
        return ALERT_TAB_HISTORY
    if legacy_view == "new":
        return ALERT_TAB_NEW
    return ALERT_TAB_ACTIVE


def _open_alert_tabs() -> tuple[object, ...]:
    default_tab = _resolve_default_alert_tab()
    nonce = int(st.session_state.get("_alerts_tab_nonce", 0))
    tab_key = f"alerts_view_tabs_{nonce}"
    try:
        return tuple(st.tabs(list(ALERT_TAB_LABELS), default=default_tab, key=tab_key))
    except TypeError:
        try:
            return tuple(st.tabs(list(ALERT_TAB_LABELS), key=tab_key))
        except TypeError:
            return tuple(st.tabs(list(ALERT_TAB_LABELS)))


def _is_readonly_events_link(role: AuthRole) -> bool:
    if role != AuthRole.READONLY:
        return False
    token = str(st.session_state.get("auth_token", "") or st.query_params.get("token", "") or "")
    return token.startswith("ro:events:") or bool(st.query_params.get("event_id"))


_GEMINI_SECRET_ENVS: frozenset[str] = frozenset(
    {"GEMINI_API_KEY", "GEMINI_FREE_API_KEY", "GEMINI_PAID_API_KEY"}
)


def _resolve_decision_api_available(settings: AppSettings, alert_settings: AlertSettings) -> bool:
    cached = get_cached_ai_ui_entry(settings)
    has_key = alert_settings.has_gemini_configured
    if cached is not None:
        _ts, _checked_at, ui_state, secret_statuses = cached
        dc = getattr(getattr(ui_state, "latest_basic_check", None), "decision_check", None)
        if dc is not None:
            return bool(dc.passed and not dc.skipped)
        if any(s.is_configured and s.env_name in _GEMINI_SECRET_ENVS for s in secret_statuses):
            has_key = True
    return is_decision_api_available(api_key=("configured" if has_key else ""), allow_paid=True)


def render_alerts_view(settings: AppSettings, role: AuthRole = AuthRole.ADMIN) -> None:
    """Renders the integrated Alerts page with Active Alerts, New Alert, and Alert History tabs."""
    st.header(PAGE_SHELL_META["alerts"].title, help=PAGE_SHELL_META["alerts"].subtitle)
    base_alert_settings = load_alert_settings(dashboard_settings=settings)
    repository = _get_shared_alert_repository(base_alert_settings)
    dispatcher = _get_shared_alert_dispatcher(base_alert_settings)

    is_cold_remote = bool(
        getattr(repository, "is_remote", False)
        and get_cached_alerts_snapshot(repository) is None
    )
    load_slot = st.empty() if is_cold_remote else None
    if load_slot is not None:
        load_slot.markdown(render_page_skeleton_html("alerts"), unsafe_allow_html=True)
    try:
        snapshot = load_alerts_ui_snapshot(repository, base_alert_settings)
    finally:
        if load_slot is not None:
            load_slot.empty()

    alert_settings = merge_runtime_settings(base_alert_settings, snapshot.runtime_settings)

    if _is_readonly_events_link(role):
        render_alerts_history_tab(repository, role=role, settings=settings, snapshot=snapshot)
        render_alerts_swr_poller(repository)
        return

    tab_active, tab_new, tab_history = _open_alert_tabs()
    with tab_active:
        render_active_alerts_tab(
            repository,
            dispatcher,
            role,
            snapshot=snapshot,
            alert_settings=alert_settings,
            decision_api_available=_resolve_decision_api_available(settings, alert_settings),
        )
    with tab_new:
        render_new_alert_tab(alert_settings, repository, dispatcher, role)
    with tab_history:
        render_alerts_history_tab(repository, role=role, settings=settings, snapshot=snapshot)

    render_tab_url_sync_bridge("alert_tab", list(ALERT_TAB_SLUGS))
    render_alerts_swr_poller(repository)

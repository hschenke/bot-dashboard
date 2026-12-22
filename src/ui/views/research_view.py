"""Integrated Research Orchestrator page with 4 sub-tabs: New, Jobs, Reports, Rules."""

from __future__ import annotations

import os
import threading

import streamlit as st

from src.__version__ import __version__
from src.config.settings import AppSettings
from src.domain.enums import AuthRole
from src.research.domain_config import DomainConfig
from src.research.settings import ResearchSettings, load_research_settings
from src.research.storage.repository import SqlResearchRepository, create_research_repository
from src.ui.auth_view import go_to_start_page, switch_to_admin_login
from src.ui.nav_transition import PAGE_SHELL_META, render_page_skeleton_html
from src.ui.research_cache import (
    get_cached_research_snapshot,
    load_research_ui_snapshot,
    render_research_swr_poller,
)
from src.ui.task_overlay import render_tab_url_sync_bridge
from src.ui.views.research_jobs_tab import render_research_jobs_tab
from src.ui.views.research_new_tab import render_research_new_tab
from src.ui.views.research_reports_tab import render_research_reports_tab
from src.ui.views.research_rules_tab import render_research_rules_tab

RESEARCH_TAB_NEW: str = "🚀 New"
RESEARCH_TAB_JOBS: str = "⏳ Jobs"
RESEARCH_TAB_REPORTS: str = "📚 Reports"
RESEARCH_TAB_RULES: str = "🎛️ Rules"
RESEARCH_TAB_LABELS: tuple[str, ...] = (
    RESEARCH_TAB_NEW,
    RESEARCH_TAB_JOBS,
    RESEARCH_TAB_REPORTS,
    RESEARCH_TAB_RULES,
)
RESEARCH_TAB_SLUGS: tuple[str, ...] = ("new", "jobs", "reports", "rules")
_SLUG_TO_LABEL: dict[str, str] = dict(zip(RESEARCH_TAB_SLUGS, RESEARCH_TAB_LABELS, strict=True))
_DOMAIN_CFG_CACHE_KEY: str = "_cached_research_domain_config"
_DOMAIN_CFG_VER_KEY: str = "_cached_research_domain_config_ver"


@st.cache_resource
def _create_cached_research_repository(
    app_version: str,  # noqa: ARG001
    research_settings: ResearchSettings,
) -> SqlResearchRepository:
    return create_research_repository(research_settings, initialize=True)


def _get_shared_research_repository(research_settings: ResearchSettings) -> SqlResearchRepository:
    repo = _create_cached_research_repository(__version__, research_settings)
    if not isinstance(repo, SqlResearchRepository):
        _create_cached_research_repository.clear()
        repo = _create_cached_research_repository(__version__, research_settings)
    return repo


def _get_session_domain_config(repository: SqlResearchRepository) -> DomainConfig:
    cached = st.session_state.get(_DOMAIN_CFG_CACHE_KEY)
    if isinstance(cached, DomainConfig) and st.session_state.get(_DOMAIN_CFG_VER_KEY) == __version__:
        return cached
    loaded = repository.get_domain_config()
    st.session_state[_DOMAIN_CFG_CACHE_KEY] = loaded
    st.session_state[_DOMAIN_CFG_VER_KEY] = __version__
    return loaded


def _resolve_default_research_tab() -> str:
    forced = str(st.session_state.pop("_research_force_tab", "") or "").strip()
    if forced.lower() in _SLUG_TO_LABEL:
        return _SLUG_TO_LABEL[forced.lower()]
    if forced in RESEARCH_TAB_LABELS:
        return forced
    raw = str(
        st.query_params.get("research_tab")
        or st.query_params.get("research_view_tabs")
        or ""
    ).strip()
    if raw.lower() in _SLUG_TO_LABEL:
        return _SLUG_TO_LABEL[raw.lower()]
    if raw in RESEARCH_TAB_LABELS:
        return raw
    if str(st.query_params.get("job_id", "") or "").strip():
        return RESEARCH_TAB_REPORTS
    return RESEARCH_TAB_NEW


def _open_research_tabs() -> tuple[object, ...]:
    default_tab = _resolve_default_research_tab()
    nonce = int(st.session_state.get("_research_tab_nonce", 0))
    tab_key = f"research_view_tabs_{nonce}"
    try:
        return tuple(st.tabs(list(RESEARCH_TAB_LABELS), default=default_tab, key=tab_key))
    except TypeError:
        try:
            return tuple(st.tabs(list(RESEARCH_TAB_LABELS), key=tab_key))
        except TypeError:
            return tuple(st.tabs(list(RESEARCH_TAB_LABELS)))


def _is_readonly_report_link(role: AuthRole) -> bool:
    if role != AuthRole.READONLY:
        return False
    token = str(st.session_state.get("auth_token", "") or st.query_params.get("token", "") or "")
    return token.startswith("ro:research:") or bool(st.query_params.get("job_id"))


def _cleanup_stuck_async(research_settings: ResearchSettings) -> None:
    def _worker() -> None:
        repo: SqlResearchRepository | None = None
        try:
            repo = create_research_repository(research_settings, initialize=False)
            repo.cleanup_stuck_cancellations()
        except Exception:  # noqa: BLE001
            return
        finally:
            if repo is not None:
                repo.close()

    threading.Thread(target=_worker, name="research-stuck-cleanup", daemon=True).start()


def render_research_view(settings: AppSettings, role: AuthRole = AuthRole.ADMIN) -> None:
    """Renders the integrated 3-model Research Orchestrator page."""
    st.header(PAGE_SHELL_META["research"].title)
    st.caption(PAGE_SHELL_META["research"].subtitle)
    research_settings = load_research_settings(dashboard_settings=settings)
    repository = _get_shared_research_repository(research_settings)
    is_remote = bool(getattr(repository, "is_remote", False))
    if not st.session_state.get("_research_stuck_cleaned"):
        st.session_state["_research_stuck_cleaned"] = True
        if not os.getenv("PYTEST_CURRENT_TEST") and is_remote:
            _cleanup_stuck_async(research_settings)
        else:
            repository.cleanup_stuck_cancellations()

    is_cold_remote = is_remote and get_cached_research_snapshot(repository) is None
    load_slot = st.empty() if is_cold_remote else None
    if load_slot is not None:
        load_slot.markdown(render_page_skeleton_html("tabs"), unsafe_allow_html=True)
    try:
        snapshot = load_research_ui_snapshot(repository, research_settings)
    finally:
        if load_slot is not None:
            load_slot.empty()
    domain_config = snapshot.domain_config
    st.session_state[_DOMAIN_CFG_CACHE_KEY] = domain_config
    st.session_state[_DOMAIN_CFG_VER_KEY] = __version__

    if _is_readonly_report_link(role):
        col_home, col_login = st.columns(2)
        with col_home:
            if st.button("Dashboard", key="res_ro_home", width="stretch"):
                go_to_start_page(settings)
                st.rerun()
        with col_login:
            if st.button("Admin Login", key="res_ro_login", type="primary", width="stretch"):
                switch_to_admin_login(settings)
                st.rerun()
        render_research_reports_tab(
            research_settings, repository, role, domain_config, snapshot=snapshot
        )
        render_research_swr_poller(repository)
        return

    tab_new, tab_jobs, tab_reports, tab_rules = _open_research_tabs()
    with tab_new:
        render_research_new_tab(research_settings, repository, role, domain_config)
    with tab_jobs:
        render_research_jobs_tab(
            research_settings, repository, role, domain_config, snapshot=snapshot
        )
    with tab_reports:
        render_research_reports_tab(
            research_settings, repository, role, domain_config, snapshot=snapshot
        )
    with tab_rules:
        render_research_rules_tab(
            research_settings, repository, role, domain_config, snapshot=snapshot
        )

    render_tab_url_sync_bridge("research_tab", list(RESEARCH_TAB_SLUGS))
    render_research_swr_poller(repository)

"""Thread-safe SWR UI cache and shared model-preview cache for the Research page."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import streamlit as st

from src.config.constants import (
    RESEARCH_PREVIEW_CACHE_TTL_SECONDS,
    RESEARCH_UI_CACHE_TTL_SECONDS,
    UI_SWR_POLL_INTERVAL_SECONDS,
)
from src.research.domain_config import DomainConfig
from src.research.enums import ResearchDepth
from src.research.models import ResearchJob, ResearchReport
from src.research.settings import ResearchSettings
from src.research.storage.repository import SqlResearchRepository, create_research_repository

logger = logging.getLogger(__name__)

_SESSION_CACHE_KEY = "_research_ui_snapshot_cache"
_SWR_PENDING_KEY = "_research_swr_pending"
_DOMAIN_CFG_CACHE_KEY = "_cached_research_domain_config"
_PREVIEW_SESSION_KEY = "_research_orch_preview_cache"

_LOCK = threading.Lock()
_PROCESS_CACHE: dict[str, ResearchUiSnapshot] = {}
_REVALIDATING: set[str] = set()
_PREVIEW_PROCESS_CACHE: dict[str, tuple[float, list[str], str, list[str]]] = {}


@dataclass(frozen=True)
class ResearchUiSnapshot:
    """Immutable snapshot returned by a single batched Research UI read."""

    domain_config: DomainConfig
    has_custom_config: bool
    active_jobs: tuple[ResearchJob, ...]
    recent_jobs: tuple[ResearchJob, ...]
    reports: tuple[ResearchReport, ...]
    report_costs: dict[str, float]
    report_model_counts: dict[str, tuple[int, int]]
    cached_at_monotonic: float


def _resolve_cache_key(repository: SqlResearchRepository) -> str | None:
    key = getattr(repository, "cache_identity", None)
    return key if isinstance(key, str) and key else None


def _build_snapshot(repository: SqlResearchRepository) -> ResearchUiSnapshot:
    cfg, has_custom, active, recent, reports, costs, counts = repository.load_ui_snapshot()
    return ResearchUiSnapshot(
        domain_config=cfg,
        has_custom_config=has_custom,
        active_jobs=tuple(active),
        recent_jobs=tuple(recent),
        reports=tuple(reports),
        report_costs=dict(costs),
        report_model_counts=dict(counts),
        cached_at_monotonic=time.monotonic(),
    )


def _store_snapshot(cache_key: str, snapshot: ResearchUiSnapshot, *, update_session: bool) -> None:
    if update_session:
        st.session_state[_SESSION_CACHE_KEY] = (cache_key, snapshot)
        st.session_state[_DOMAIN_CFG_CACHE_KEY] = snapshot.domain_config
    with _LOCK:
        _PROCESS_CACHE[cache_key] = snapshot


def get_cached_research_snapshot(repository: SqlResearchRepository) -> ResearchUiSnapshot | None:
    """Returns a cached Research snapshot without I/O (used to detect cold loads)."""
    cache_key = _resolve_cache_key(repository)
    if cache_key is None:
        return None
    sess_entry = st.session_state.get(_SESSION_CACHE_KEY)
    if isinstance(sess_entry, tuple) and len(sess_entry) == 2 and sess_entry[0] == cache_key:
        snap = sess_entry[1]
        if isinstance(snap, ResearchUiSnapshot):
            return snap
    with _LOCK:
        return _PROCESS_CACHE.get(cache_key)


def is_research_revalidating(cache_key: str | None) -> bool:
    if not cache_key:
        return False
    with _LOCK:
        return cache_key in _REVALIDATING


def trigger_research_background_revalidation(
    cache_key: str,
    research_settings: ResearchSettings,
) -> bool:
    """Starts one deduplicated daemon thread to refresh the Research process cache."""
    if not cache_key:
        return False
    with _LOCK:
        if cache_key in _REVALIDATING:
            return False
        _REVALIDATING.add(cache_key)

    def _worker() -> None:
        repo: SqlResearchRepository | None = None
        try:
            repo = create_research_repository(research_settings, initialize=True)
            _store_snapshot(cache_key, _build_snapshot(repo), update_session=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Research background SWR refresh failed: %s", exc)
        finally:
            if repo is not None:
                repo.close()
            with _LOCK:
                _REVALIDATING.discard(cache_key)

    threading.Thread(target=_worker, name="research-swr-revalidate", daemon=True).start()
    return True


def load_research_ui_snapshot(
    repository: SqlResearchRepository,
    research_settings: ResearchSettings,
    *,
    ttl_seconds: float = RESEARCH_UI_CACHE_TTL_SECONDS,
) -> ResearchUiSnapshot:
    """Returns cached Research data immediately and revalidates stale entries in background."""
    cache_key = _resolve_cache_key(repository)
    if cache_key is None:
        return _build_snapshot(repository)

    now = time.monotonic()
    cached = get_cached_research_snapshot(repository)
    if cached is not None:
        _store_snapshot(cache_key, cached, update_session=True)
        if (now - cached.cached_at_monotonic) >= ttl_seconds:
            trigger_research_background_revalidation(cache_key, research_settings)
            st.session_state[_SWR_PENDING_KEY] = True
        else:
            st.session_state[_SWR_PENDING_KEY] = False
        return cached

    fresh = _build_snapshot(repository)
    _store_snapshot(cache_key, fresh, update_session=True)
    st.session_state[_SWR_PENDING_KEY] = False
    return fresh


def invalidate_research_ui_cache(cache_key: str | None = None) -> None:
    """Clears Research UI and model-preview caches after mutations or logout."""
    st.session_state.pop(_SESSION_CACHE_KEY, None)
    st.session_state.pop(_SWR_PENDING_KEY, None)
    st.session_state.pop(_DOMAIN_CFG_CACHE_KEY, None)
    st.session_state.pop(_PREVIEW_SESSION_KEY, None)
    with _LOCK:
        if cache_key:
            _PROCESS_CACHE.pop(cache_key, None)
        else:
            _PROCESS_CACHE.clear()
        _PREVIEW_PROCESS_CACHE.clear()


def get_cached_orchestrator_preview(
    depth: ResearchDepth,
    *,
    count: int,
    pinned_model_ids: Sequence[str],
    pinned_merger_id: str,
    preview_fn: Callable[..., tuple[list[str], str, list[str]]],
    ttl_seconds: float = RESEARCH_PREVIEW_CACHE_TTL_SECONDS,
) -> tuple[list[str], str, list[str]]:
    """Shares one orchestrator model-preview result between New and Rules tabs."""
    key = f"{depth.value}|{count}|{','.join(pinned_model_ids)}|{pinned_merger_id}"
    now = time.monotonic()
    sess_map = st.session_state.get(_PREVIEW_SESSION_KEY)
    if isinstance(sess_map, dict) and key in sess_map:
        ts, sel, merger, avail = sess_map[key]
        if (now - ts) < ttl_seconds:
            return list(sel), str(merger), list(avail)
    with _LOCK:
        proc_entry = _PREVIEW_PROCESS_CACHE.get(key)
    if proc_entry is not None and (now - proc_entry[0]) < ttl_seconds:
        _, sel, merger, avail = proc_entry
        if not isinstance(sess_map, dict):
            sess_map = {}
            st.session_state[_PREVIEW_SESSION_KEY] = sess_map
        sess_map[key] = proc_entry
        return list(sel), str(merger), list(avail)

    sel_ids, merger_id, avail_ids = preview_fn(
        depth,
        count=count,
        pinned_model_ids=pinned_model_ids,
        pinned_merger_id=pinned_merger_id,
    )
    entry = (now, list(sel_ids), str(merger_id), list(avail_ids))
    if not isinstance(sess_map, dict):
        sess_map = {}
        st.session_state[_PREVIEW_SESSION_KEY] = sess_map
    sess_map[key] = entry
    with _LOCK:
        _PREVIEW_PROCESS_CACHE[key] = entry
    return list(sel_ids), str(merger_id), list(avail_ids)


@st.fragment(run_every=UI_SWR_POLL_INTERVAL_SECONDS)
def _research_swr_poller_fragment(cache_key: str) -> None:
    if is_research_revalidating(cache_key) or not st.session_state.get(_SWR_PENDING_KEY):
        return
    st.session_state[_SWR_PENDING_KEY] = False
    with _LOCK:
        updated = _PROCESS_CACHE.get(cache_key)
    if updated is not None:
        st.session_state[_SESSION_CACHE_KEY] = (cache_key, updated)
        st.session_state[_DOMAIN_CFG_CACHE_KEY] = updated.domain_config
    st.rerun(scope="app")


def render_research_swr_poller(repository: SqlResearchRepository) -> None:
    """Mounts a lightweight 2s poller only while a Research SWR refresh is pending."""
    cache_key = _resolve_cache_key(repository)
    if cache_key and st.session_state.get(_SWR_PENDING_KEY):
        _research_swr_poller_fragment(cache_key)

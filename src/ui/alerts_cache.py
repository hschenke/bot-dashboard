"""Thread-safe SWR UI cache for the integrated Alerts page."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import streamlit as st

from src.alerts.models import AlertEvent, AlertRule, CheckLogEntry
from src.alerts.settings import AlertSettings
from src.alerts.storage.repository import SqlAlertRepository, create_alert_repository
from src.config.constants import ALERTS_UI_CACHE_TTL_SECONDS, UI_SWR_POLL_INTERVAL_SECONDS

logger = logging.getLogger(__name__)

_SESSION_CACHE_KEY = "_alerts_ui_snapshot_cache"
_SWR_PENDING_KEY = "_alerts_swr_pending"
_LOCK = threading.Lock()
_PROCESS_CACHE: dict[str, AlertsUiSnapshot] = {}
_REVALIDATING: set[str] = set()


@dataclass(frozen=True)
class AlertsUiSnapshot:
    """Immutable snapshot returned by a single batched Alerts UI read."""

    rules: tuple[AlertRule, ...]
    events: tuple[AlertEvent, ...]
    logs_by_rule: dict[str, tuple[CheckLogEntry, ...]]
    cached_at_monotonic: float
    runtime_settings: dict[str, Any] = field(default_factory=dict)


def _resolve_cache_key(repository: SqlAlertRepository) -> str | None:
    key = getattr(repository, "cache_identity", None)
    return key if isinstance(key, str) and key else None


def _build_snapshot(repository: SqlAlertRepository) -> AlertsUiSnapshot:
    rules, events, logs_by_rule = repository.load_ui_snapshot()
    runtime_settings: dict[str, Any] = {}
    getter = getattr(repository, "get_all_settings", None)
    if callable(getter):
        try:
            loaded = getter()
            if isinstance(loaded, dict):
                runtime_settings = dict(loaded)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load alert runtime settings for UI snapshot: %s", exc)
    return AlertsUiSnapshot(
        rules=tuple(rules),
        events=tuple(events),
        logs_by_rule={rid: tuple(entries) for rid, entries in logs_by_rule.items()},
        cached_at_monotonic=time.monotonic(),
        runtime_settings=runtime_settings,
    )


def _store_snapshot(cache_key: str, snapshot: AlertsUiSnapshot, *, update_session: bool) -> None:
    if update_session:
        st.session_state[_SESSION_CACHE_KEY] = (cache_key, snapshot)
    with _LOCK:
        _PROCESS_CACHE[cache_key] = snapshot


def get_cached_alerts_snapshot(repository: SqlAlertRepository) -> AlertsUiSnapshot | None:
    """Returns a cached snapshot without performing I/O (used to detect cold loads)."""
    cache_key = _resolve_cache_key(repository)
    if cache_key is None:
        return None
    sess_entry = st.session_state.get(_SESSION_CACHE_KEY)
    if isinstance(sess_entry, tuple) and len(sess_entry) == 2 and sess_entry[0] == cache_key:
        snap = sess_entry[1]
        if isinstance(snap, AlertsUiSnapshot):
            return snap
    with _LOCK:
        return _PROCESS_CACHE.get(cache_key)


def is_alerts_revalidating(cache_key: str | None) -> bool:
    if not cache_key:
        return False
    with _LOCK:
        return cache_key in _REVALIDATING


def trigger_alerts_background_revalidation(
    cache_key: str,
    alert_settings: AlertSettings,
) -> bool:
    """Starts one deduplicated daemon thread to refresh the Alerts process cache."""
    if not cache_key:
        return False
    with _LOCK:
        if cache_key in _REVALIDATING:
            return False
        _REVALIDATING.add(cache_key)

    def _worker() -> None:
        repo: SqlAlertRepository | None = None
        try:
            repo = create_alert_repository(alert_settings)
            _store_snapshot(cache_key, _build_snapshot(repo), update_session=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Alerts background SWR refresh failed: %s", exc)
        finally:
            if repo is not None:
                repo.close()
            with _LOCK:
                _REVALIDATING.discard(cache_key)

    threading.Thread(target=_worker, name="alerts-swr-revalidate", daemon=True).start()
    return True


def load_alerts_ui_snapshot(
    repository: SqlAlertRepository,
    alert_settings: AlertSettings,
    *,
    ttl_seconds: float = ALERTS_UI_CACHE_TTL_SECONDS,
) -> AlertsUiSnapshot:
    """Returns cached Alerts UI data immediately and revalidates stale entries in background."""
    cache_key = _resolve_cache_key(repository)
    if cache_key is None:
        return _build_snapshot(repository)

    now = time.monotonic()
    cached = get_cached_alerts_snapshot(repository)
    if cached is not None:
        _store_snapshot(cache_key, cached, update_session=True)
        if (now - cached.cached_at_monotonic) >= ttl_seconds:
            trigger_alerts_background_revalidation(cache_key, alert_settings)
            st.session_state[_SWR_PENDING_KEY] = True
        else:
            st.session_state[_SWR_PENDING_KEY] = False
        return cached

    fresh = _build_snapshot(repository)
    _store_snapshot(cache_key, fresh, update_session=True)
    st.session_state[_SWR_PENDING_KEY] = False
    return fresh


def invalidate_alerts_ui_cache(cache_key: str | None = None) -> None:
    """Clears session and process cache after any Alerts mutation or logout."""
    st.session_state.pop(_SESSION_CACHE_KEY, None)
    st.session_state.pop(_SWR_PENDING_KEY, None)
    with _LOCK:
        if cache_key:
            _PROCESS_CACHE.pop(cache_key, None)
        else:
            _PROCESS_CACHE.clear()


@st.fragment(run_every=UI_SWR_POLL_INTERVAL_SECONDS)
def _alerts_swr_poller_fragment(cache_key: str) -> None:
    if is_alerts_revalidating(cache_key) or not st.session_state.get(_SWR_PENDING_KEY):
        return
    st.session_state[_SWR_PENDING_KEY] = False
    with _LOCK:
        updated = _PROCESS_CACHE.get(cache_key)
    if updated is not None:
        st.session_state[_SESSION_CACHE_KEY] = (cache_key, updated)
    st.rerun(scope="app")


def render_alerts_swr_poller(repository: SqlAlertRepository) -> None:
    """Mounts a lightweight 2s poller only while an Alerts SWR refresh is pending."""
    cache_key = _resolve_cache_key(repository)
    if cache_key and st.session_state.get(_SWR_PENDING_KEY):
        _alerts_swr_poller_fragment(cache_key)

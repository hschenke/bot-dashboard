"""Automatisches Hintergrund-Polling für laufende Worker, SWR-Sync & Steady-Refresh."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import streamlit as st

from src.checks.coordinator import FleetCheckCoordinator
from src.config.constants import (
    FAST_POLL_INTERVAL_SECONDS,
    STEADY_POLL_INTERVAL_SECONDS,
    STEADY_RETRY_BACKOFF_SECONDS,
    STEADY_TICK_INTERVAL_SECONDS,
)
from src.domain.enums import WorkflowRunState
from src.domain.models import AppFleetSnapshot
from src.ui.fleet_cache import get_cached_fleet_by_key, is_revalidating, set_cached_fleet
from src.ui.formatters import format_freshness_caption, latest_snapshot_checked_at
from src.ui.views.ai_task_overlay import mark_ai_ui_cache_stale
from src.ui.views.overview_feedback import build_wake_feedback, build_worker_feedback

logger = logging.getLogger(__name__)
_ACTIVE_WORKER_STATES = {WorkflowRunState.QUEUED, WorkflowRunState.RUNNING}
_INLINE_RENDER_GUARD_SECONDS: float = 4.0


def _has_active_worker(snap: AppFleetSnapshot) -> bool:
    return any(wf.state in _ACTIVE_WORKER_STATES for wf in snap.effective_workflows)


def snapshot_fingerprint(snap: AppFleetSnapshot) -> tuple[object, ...]:
    """Erzeugt einen kompakten Vergleichsschlüssel für sichtbare Status-Änderungen."""
    wf_sig = tuple(
        (wf.workflow_file, wf.state, wf.run_url, wf.updated_at) for wf in snap.effective_workflows
    )
    return (
        snap.overall_status,
        snap.url_check.status,
        snap.url_check.is_streamlit_awake,
        snap.url_check.health_endpoint_ok,
        wf_sig,
        snap.db_check.is_configured,
        snap.db_check.status,
        snap.db_check.total_rows,
        snap.db_check.error_count,
        snap.db_check.issues,
    )


def has_pending_activity(snapshots: list[AppFleetSnapshot]) -> bool:
    """Prüft, ob ein Worker (`Queued`/`Running`) oder ein App-Wakeup aktiv ist."""
    if any(_has_active_worker(s) for s in snapshots):
        return True
    feedback = st.session_state.get("overview_feedback")
    if not isinstance(feedback, dict):
        return False
    return bool(feedback.get("wake_titles") or feedback.get("worker_titles"))


def is_swr_pending() -> bool:
    """Prüft, ob eine Stale-While-Revalidate-Aktualisierung läuft oder noch synchronisiert wird."""
    if st.session_state.get("_fleet_swr_pending"):
        return True
    cache_key = st.session_state.get("_fleet_cache_key")
    return isinstance(cache_key, tuple) and is_revalidating(cache_key)


def _is_inline_render_tick(now: float, min_gap: float = _INLINE_RENDER_GUARD_SECONDS) -> bool:
    last_render = float(st.session_state.get("_live_poll_render_ts", 0.0))
    return last_render > 0.0 and (now - last_render) < min_gap


def _sync_fleet_cache_entry(snapshots: list[AppFleetSnapshot]) -> None:
    cache_key = st.session_state.get("_fleet_cache_key")
    if not isinstance(cache_key, tuple):
        return
    disc_err = str(st.session_state.get("fleet_discovery_error", "") or "")
    set_cached_fleet(None, snapshots, disc_err, cache_key=cache_key)
    entry = get_cached_fleet_by_key(cache_key)
    if entry is not None:
        st.session_state["_fleet_cache_ts"] = entry.cached_at_monotonic


def _refresh_feedback_on_change(
    old_snapshots: list[AppFleetSnapshot],
    new_snapshots: list[AppFleetSnapshot],
    changed_indices: list[int],
) -> None:
    raw = st.session_state.get("overview_feedback")
    feedback = dict(raw) if isinstance(raw, dict) else {}
    wake_titles = [str(t) for t in feedback.get("wake_titles", [])]
    worker_titles = [str(t) for t in feedback.get("worker_titles", [])]
    worker_file = str(feedback.get("worker_file", "") or "") or None

    if wake_titles:
        st.session_state["overview_feedback"] = build_wake_feedback(
            [(t, True, "") for t in wake_titles],
            new_snapshots,
            booting_prefix="Booting: ",
        )
        return

    by_title = {s.spec.title: s for s in new_snapshots}
    for title in worker_titles:
        if title in by_title:
            snap = by_title[title]
            target_wf = next(
                (w for w in snap.effective_workflows if worker_file and w.workflow_file == worker_file),
                snap.workflow_check,
            )
            is_still_active = target_wf.state in _ACTIVE_WORKER_STATES
            st.session_state["overview_feedback"] = build_worker_feedback(
                snap, pending=is_still_active, workflow_file=worker_file
            )
            return

    for idx in changed_indices:
        old_s, new_s = old_snapshots[idx], new_snapshots[idx]
        if _has_active_worker(old_s) and not _has_active_worker(new_s):
            st.session_state["overview_feedback"] = build_worker_feedback(new_s, pending=False)
            return


def _apply_snapshot_diff(
    current: list[AppFleetSnapshot],
    fresh: list[AppFleetSnapshot],
) -> list[int]:
    by_id = {snap.spec.app_id: snap for snap in current}
    changed_indices: list[int] = []
    for idx, new_s in enumerate(fresh):
        old_s = by_id.get(new_s.spec.app_id)
        if old_s is None and idx < len(current):
            old_s = current[idx]
        if old_s is None or snapshot_fingerprint(old_s) != snapshot_fingerprint(new_s):
            changed_indices.append(idx)
    if changed_indices and len(fresh) == len(current):
        _refresh_feedback_on_change(current, fresh, changed_indices)
    return changed_indices


def sync_revalidated_cache() -> bool:
    """Übernimmt ein abgeschlossenes SWR-Ergebnis aus dem Prozess-Cache in den Session-State."""
    cache_key = st.session_state.get("_fleet_cache_key")
    if not isinstance(cache_key, tuple) or is_revalidating(cache_key):
        return False
    if not st.session_state.get("_fleet_swr_pending"):
        return False

    st.session_state["_fleet_swr_pending"] = False
    entry = get_cached_fleet_by_key(cache_key)
    if entry is None:
        return True

    current = list(st.session_state.get("fleet_snapshots", []))
    fresh = list(entry.snapshots)
    st.session_state["fleet_snapshots"] = fresh
    st.session_state["_fleet_cache_ts"] = entry.cached_at_monotonic
    changed_indices = _apply_snapshot_diff(current, fresh)
    if changed_indices:
        st.session_state["_persist_snapshot_indices"] = changed_indices
    return True


def sync_newer_fleet_cache() -> bool:
    """Übernimmt einen neueren Flotten-Snapshot aus dem geteilten Prozess-Cache (z. B. anderer Tab)."""
    cache_key = st.session_state.get("_fleet_cache_key")
    if not isinstance(cache_key, tuple) or is_revalidating(cache_key):
        return False
    entry = get_cached_fleet_by_key(cache_key)
    last_ts = float(st.session_state.get("_fleet_cache_ts", 0.0))
    if entry is None or entry.cached_at_monotonic <= last_ts:
        return False

    current = list(st.session_state.get("fleet_snapshots", []))
    fresh = list(entry.snapshots)
    st.session_state["fleet_snapshots"] = fresh
    st.session_state["_fleet_cache_ts"] = entry.cached_at_monotonic
    changed_indices = _apply_snapshot_diff(current, fresh)
    if changed_indices:
        st.session_state["_persist_snapshot_indices"] = changed_indices
    return True


def should_run_steady_refresh(
    snapshots: list[AppFleetSnapshot],
    *,
    now_utc: datetime | None = None,
    now_monotonic: float | None = None,
) -> bool:
    """Prüft anhand des tatsächlichen Snapshot-Alters (mit Backoff), ob ein Steady-Refresh fällig ist."""
    if not snapshots:
        return False
    now_mono = time.monotonic() if now_monotonic is None else now_monotonic
    last_attempt = float(st.session_state.get("_steady_poll_attempt_ts", 0.0))
    if last_attempt > 0.0 and (now_mono - last_attempt) < STEADY_RETRY_BACKOFF_SECONDS:
        return False

    checked_at = latest_snapshot_checked_at(snapshots)
    if checked_at is not None:
        now_u = now_utc or datetime.now(UTC)
        age_seconds = (now_u - checked_at).total_seconds()
    else:
        cache_ts = float(st.session_state.get("_fleet_cache_ts", 0.0))
        age_seconds = (now_mono - cache_ts) if cache_ts > 0.0 else float(STEADY_POLL_INTERVAL_SECONDS)
    return age_seconds >= float(STEADY_POLL_INTERVAL_SECONDS)


def is_freshness_caption_stale(
    snapshots: list[AppFleetSnapshot],
    *,
    now_utc: datetime | None = None,
) -> bool:
    """Prüft, ob die sichtbare `Stand: HH:MM (vor X Min)`-Zeile aktualisiert werden muss."""
    rendered = st.session_state.get("_fleet_rendered_caption")
    if not isinstance(rendered, str) or not rendered:
        return False
    external_only = bool(st.session_state.get("_fleet_caption_external_only"))
    target = [s for s in snapshots if not s.spec.is_integrated] if external_only else snapshots
    expected = format_freshness_caption(
        latest_snapshot_checked_at(target),
        is_revalidating=is_swr_pending(),
        now=now_utc,
    )
    return expected != rendered


def _fetch_fast_updates(
    coordinator: FleetCheckCoordinator,
    current: list[AppFleetSnapshot],
) -> list[AppFleetSnapshot] | None:
    raw_fb = st.session_state.get("overview_feedback")
    wake_titles = set(raw_fb.get("wake_titles", [])) if isinstance(raw_fb, dict) else set()
    worker_titles = set(raw_fb.get("worker_titles", [])) if isinstance(raw_fb, dict) else set()
    pending_indices = [
        idx
        for idx, snap in enumerate(current)
        if _has_active_worker(snap)
        or snap.spec.title in wake_titles
        or snap.spec.title in worker_titles
    ]
    if not pending_indices:
        return None
    try:
        with ThreadPoolExecutor(max_workers=len(pending_indices)) as pool:
            fetched = list(
                pool.map(
                    lambda i: coordinator.check_single_app(current[i].spec, None),
                    pending_indices,
                )
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Fast live poll failed: %s", exc)
        return None
    updated = list(current)
    for idx, snap in zip(pending_indices, fetched, strict=True):
        updated[idx] = snap
    return updated


def poll_live_updates(coordinator: FleetCheckCoordinator, *, fast_only: bool) -> bool:
    """Prüft laufende Worker/Wakeups (fast) oder alle Apps (steady); True bei UI-Update."""
    current = list(st.session_state.get("fleet_snapshots", []))
    if not current:
        return False

    if fast_only:
        new_snapshots = _fetch_fast_updates(coordinator, current)
        if not new_snapshots:
            return False
    else:
        try:
            new_snapshots = coordinator.refresh_quiet_all(current)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Steady live poll failed: %s", exc)
            return False
        if not new_snapshots:
            return False

    changed_indices = _apply_snapshot_diff(current, new_snapshots)
    if fast_only and not changed_indices:
        return False

    st.session_state["fleet_snapshots"] = new_snapshots
    _sync_fleet_cache_entry(new_snapshots)
    if not fast_only:
        st.session_state.pop("_steady_poll_attempt_ts", None)
    if changed_indices:
        st.session_state["_persist_snapshot_indices"] = changed_indices
        mark_ai_ui_cache_stale()
    return True


def run_steady_poller_tick(
    coordinator: FleetCheckCoordinator,
    *,
    now_utc: datetime | None = None,
    now_monotonic: float | None = None,
) -> bool:
    """Führt einen leichten 30s-Tick aus: Cache-Pickup, fälliger Steady-Refresh oder Uhr-Update."""
    now_mono = time.monotonic() if now_monotonic is None else now_monotonic
    if _is_inline_render_tick(now_mono):
        return False
    if sync_revalidated_cache() or sync_newer_fleet_cache():
        return True
    current = list(st.session_state.get("fleet_snapshots", []))
    if should_run_steady_refresh(current, now_utc=now_utc, now_monotonic=now_mono):
        st.session_state["_steady_poll_attempt_ts"] = now_mono
        if poll_live_updates(coordinator, fast_only=False):
            return True
    return is_freshness_caption_stale(current, now_utc=now_utc)


@st.fragment(run_every=FAST_POLL_INTERVAL_SECONDS)
def _fast_live_poller(coordinator: FleetCheckCoordinator) -> None:
    if sync_revalidated_cache():
        st.rerun(scope="app")
        return
    now = time.monotonic()
    if _is_inline_render_tick(now):
        return
    last_fast = float(st.session_state.get("_fast_poll_last_ts", 0.0))
    if now - last_fast < _INLINE_RENDER_GUARD_SECONDS:
        return
    st.session_state["_fast_poll_last_ts"] = now
    if poll_live_updates(coordinator, fast_only=True):
        st.rerun(scope="app")


@st.fragment(run_every=STEADY_TICK_INTERVAL_SECONDS)
def _steady_live_poller(coordinator: FleetCheckCoordinator) -> None:
    if run_steady_poller_tick(coordinator):
        st.rerun(scope="app")


def render_live_status_poller(
    snapshots: list[AppFleetSnapshot],
    coordinator: FleetCheckCoordinator,
    *,
    enable_steady: bool = False,
) -> None:
    """Aktiviert Fast-Polling (6s) bei aktivem Worker/Wakeup/SWR oder Steady-Ticks (30s)."""
    st.session_state["_live_poll_render_ts"] = time.monotonic()
    if has_pending_activity(snapshots) or is_swr_pending():
        _fast_live_poller(coordinator)
    elif enable_steady and snapshots:
        _steady_live_poller(coordinator)

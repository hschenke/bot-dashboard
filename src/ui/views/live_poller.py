"""Automatisches Hintergrund-Polling für laufende Worker, SWR-Sync & Steady-Refresh."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import streamlit as st

from src.checks.coordinator import FleetCheckCoordinator
from src.config.constants import FAST_POLL_INTERVAL_SECONDS, STEADY_POLL_INTERVAL_SECONDS
from src.domain.enums import WorkflowRunState
from src.domain.models import AppFleetSnapshot
from src.ui.fleet_cache import get_cached_fleet_by_key, is_revalidating, set_cached_fleet
from src.ui.views.ai_task_overlay import mark_ai_ui_cache_stale
from src.ui.views.overview_feedback import build_wake_feedback, build_worker_feedback

_ACTIVE_WORKER_STATES = {WorkflowRunState.QUEUED, WorkflowRunState.RUNNING}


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
    if len(fresh) == len(current):
        changed_indices = [
            idx
            for idx, (old_s, new_s) in enumerate(zip(current, fresh, strict=True))
            if snapshot_fingerprint(old_s) != snapshot_fingerprint(new_s)
        ]
        if changed_indices:
            st.session_state["_persist_snapshot_indices"] = changed_indices
            _refresh_feedback_on_change(current, fresh, changed_indices)
    return True


def poll_live_updates(coordinator: FleetCheckCoordinator, *, fast_only: bool) -> bool:
    """Prüft laufende Worker/Wakeups (fast) oder alle Apps (steady); True bei UI-Update."""
    current = list(st.session_state.get("fleet_snapshots", []))
    if not current:
        return False

    raw_fb = st.session_state.get("overview_feedback")
    wake_titles = set(raw_fb.get("wake_titles", [])) if isinstance(raw_fb, dict) else set()
    worker_titles = set(raw_fb.get("worker_titles", [])) if isinstance(raw_fb, dict) else set()

    if fast_only:
        pending_indices = [
            idx
            for idx, snap in enumerate(current)
            if _has_active_worker(snap)
            or snap.spec.title in wake_titles
            or snap.spec.title in worker_titles
        ]
        if not pending_indices:
            return False
        with ThreadPoolExecutor(max_workers=len(pending_indices)) as pool:
            fetched = list(
                pool.map(
                    lambda i: coordinator.check_single_app(current[i].spec, None),
                    pending_indices,
                )
            )
        new_snapshots = list(current)
        for idx, updated in zip(pending_indices, fetched, strict=True):
            new_snapshots[idx] = updated
    else:
        new_snapshots = coordinator.refresh_quiet_all(current)
        if len(new_snapshots) != len(current):
            return False

    changed_indices = [
        idx
        for idx, (old_s, new_s) in enumerate(zip(current, new_snapshots, strict=True))
        if snapshot_fingerprint(old_s) != snapshot_fingerprint(new_s)
    ]
    if fast_only and not changed_indices:
        return False

    st.session_state["fleet_snapshots"] = new_snapshots
    _sync_fleet_cache_entry(new_snapshots)
    if changed_indices:
        st.session_state["_persist_snapshot_indices"] = changed_indices
        _refresh_feedback_on_change(current, new_snapshots, changed_indices)
        mark_ai_ui_cache_stale()
    return True


def _run_poller_tick(
    coordinator: FleetCheckCoordinator,
    *,
    fast_only: bool,
    min_elapsed: float,
) -> None:
    now = time.monotonic()
    last_ts = float(st.session_state.get("_live_poll_last_ts", 0.0))
    if now - last_ts < min_elapsed:
        return
    st.session_state["_live_poll_last_ts"] = now
    if poll_live_updates(coordinator, fast_only=fast_only):
        st.rerun(scope="app")


@st.fragment(run_every=FAST_POLL_INTERVAL_SECONDS)
def _fast_live_poller(coordinator: FleetCheckCoordinator) -> None:
    if sync_revalidated_cache():
        st.rerun(scope="app")
        return
    _run_poller_tick(coordinator, fast_only=True, min_elapsed=4.0)


@st.fragment(run_every=STEADY_POLL_INTERVAL_SECONDS)
def _steady_live_poller(coordinator: FleetCheckCoordinator) -> None:
    _run_poller_tick(
        coordinator,
        fast_only=False,
        min_elapsed=float(STEADY_POLL_INTERVAL_SECONDS - 10),
    )


def render_live_status_poller(
    snapshots: list[AppFleetSnapshot],
    coordinator: FleetCheckCoordinator,
    *,
    enable_steady: bool = False,
) -> None:
    """Aktiviert Fast-Polling (6s) bei aktivem Worker/Wakeup/SWR oder Steady-Refresh (5 Min)."""
    st.session_state["_live_poll_last_ts"] = time.monotonic()
    if has_pending_activity(snapshots) or is_swr_pending():
        _fast_live_poller(coordinator)
    elif enable_steady and snapshots:
        _steady_live_poller(coordinator)

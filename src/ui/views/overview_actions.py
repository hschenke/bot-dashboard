"""Benutzer-Aktionen für die Dashboard-Übersicht (Check All, Wake All & Einzelkarten)."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import streamlit as st

from src.checks.coordinator import FleetCheckCoordinator
from src.domain.enums import HealthStatus, WorkflowRunState
from src.domain.exceptions import ProbeError
from src.domain.models import AppFleetSnapshot
from src.storage.repository import SqlDashboardRepository
from src.ui.fleet_cache import get_cached_fleet_by_key, set_cached_fleet
from src.ui.task_overlay import run_with_task_overlay
from src.ui.views.ai_task_overlay import mark_ai_ui_cache_stale
from src.ui.views.overview_feedback import (
    build_wake_feedback,
    build_worker_feedback,
    update_single_snapshot_state,
)

_ACTIVE_WORKER_STATES = {WorkflowRunState.QUEUED, WorkflowRunState.RUNNING}


def _sync_fleet_cache(snapshots: list[AppFleetSnapshot], discovery_error: str = "") -> None:
    cache_key = st.session_state.get("_fleet_cache_key")
    if isinstance(cache_key, tuple):
        set_cached_fleet(None, snapshots, discovery_error, cache_key=cache_key)
        entry = get_cached_fleet_by_key(cache_key)
        if entry is not None:
            st.session_state["_fleet_cache_ts"] = entry.cached_at_monotonic
    st.session_state.pop("_steady_poll_attempt_ts", None)


def _run_fleet_overlay(
    title: str,
    status_msg: str,
    done_msg: str,
    action_fn: Callable[[Callable[[float, str], None]], object],
) -> object:
    def _task(cb: Callable[[float, str], None]) -> object:
        cb(0.10, status_msg)
        result = action_fn(cb)
        cb(1.0, done_msg)
        return result

    return run_with_task_overlay(title, status_msg, _task)


def run_check_all_action(
    coordinator: FleetCheckCoordinator,
    repository: SqlDashboardRepository,
) -> None:
    """Liest Apps neu aus und prüft sie im Task-Overlay (gibt Hintergrund garantiert frei)."""
    try:
        snapshots = cast(
            list[AppFleetSnapshot],
            _run_fleet_overlay(
                "⚡ Check All",
                "Checking Apps, Workers & DBs...",
                "All checks completed.",
                lambda _cb: coordinator.check_all_apps(repository=repository),
            ),
        )
        disc_err = getattr(coordinator, "last_discovery_error", "")
        st.session_state["fleet_snapshots"] = snapshots
        st.session_state["fleet_discovery_error"] = disc_err
        _sync_fleet_cache(snapshots, disc_err)
        mark_ai_ui_cache_stale()
        st.session_state.pop("overview_feedback", None)
    except Exception as exc:  # noqa: BLE001
        st.session_state["overview_feedback"] = {
            "level": "error",
            "message": f"Check All failed: {exc}",
            "wake_titles": [],
            "worker_titles": [],
        }
    st.rerun()


def run_wake_all_action(
    snapshots: list[AppFleetSnapshot],
    coordinator: FleetCheckCoordinator,
    repository: SqlDashboardRepository,
) -> None:
    """Weckt schlafende Apps im Task-Overlay bis alle wach sind (mit Sicherheits-Timeout)."""
    sleeping = [
        s.spec.title
        for s in snapshots
        if not s.url_check.is_streamlit_awake
        and s.url_check.status in {HealthStatus.ASLEEP, HealthStatus.DEGRADED}
    ]
    status_msg = (
        f"Waking sleeping Apps ({', '.join(sleeping)})..." if sleeping else "Waking sleeping Apps..."
    )
    try:
        wake_results, updated = cast(
            tuple[list[tuple[str, bool, str]], list[AppFleetSnapshot]],
            _run_fleet_overlay(
                "☀️ Wake All",
                status_msg,
                "Wakeup & status refresh completed.",
                lambda cb: coordinator.wake_and_refresh_apps(
                    snapshots, repository=repository, on_progress=cb
                ),
            ),
        )
        st.session_state["fleet_snapshots"] = updated
        _sync_fleet_cache(updated, str(st.session_state.get("fleet_discovery_error", "") or ""))
        st.session_state["overview_feedback"] = build_wake_feedback(wake_results, updated)
    except Exception as exc:  # noqa: BLE001
        st.session_state["overview_feedback"] = {
            "level": "error",
            "message": f"Wake All failed: {exc}",
            "wake_titles": [],
            "worker_titles": [],
        }
    st.rerun()


def run_wake_single_action(
    snap: AppFleetSnapshot,
    idx: int,
    coordinator: FleetCheckCoordinator,
    repository: SqlDashboardRepository,
) -> None:
    """Weckt eine einzelne App auf, aktualisiert ihren Snapshot und setzt Feedback."""
    with st.spinner(f"Waking {snap.spec.title}..."):
        ok, msg, updated = coordinator.wake_and_refresh_single_app(snap.spec, repository=repository)
    update_single_snapshot_state(idx, updated)
    st.session_state["overview_feedback"] = build_wake_feedback([(snap.spec.title, ok, msg)], [updated])
    st.rerun()


def run_worker_trigger_action(
    snap: AppFleetSnapshot,
    idx: int,
    coordinator: FleetCheckCoordinator,
    repository: SqlDashboardRepository,
    *,
    workflow_file: str | None = None,
) -> None:
    """Startet den gewählten GitHub Actions Worker, holt den neuen Run-Status und aktiviert Polling."""
    try:
        with st.spinner(f"Starting Worker for {snap.spec.title}..."):
            _, updated = coordinator.trigger_and_refresh_worker(
                snap, repository=repository, workflow_file=workflow_file
            )
        update_single_snapshot_state(idx, updated)
        prev_wf = next(
            (w for w in snap.effective_workflows if workflow_file and w.workflow_file == workflow_file),
            snap.workflow_check,
        )
        new_wf = next(
            (w for w in updated.effective_workflows if workflow_file and w.workflow_file == workflow_file),
            updated.workflow_check,
        )
        is_new_run = new_wf.run_url != prev_wf.run_url or new_wf.started_at != prev_wf.started_at
        pending = new_wf.state in _ACTIVE_WORKER_STATES or not is_new_run
        st.session_state["overview_feedback"] = build_worker_feedback(
            updated, pending=pending, workflow_file=workflow_file
        )
    except ProbeError as exc:
        st.session_state["overview_feedback"] = {
            "level": "error",
            "message": f"{snap.spec.title}: {exc}",
            "wake_titles": [],
            "worker_titles": [],
        }
    st.rerun()


def run_card_action(
    action: str | None,
    snap: AppFleetSnapshot,
    idx: int,
    coordinator: FleetCheckCoordinator,
    repository: SqlDashboardRepository,
    *,
    workflow_file: str | None = None,
) -> None:
    """Führt Karten-Aktionen außerhalb der Button-Spalten aus, um Verschiebungen zu vermeiden."""
    if action == "check_single":
        with st.spinner(f"Checking {snap.spec.title}..."):
            updated = coordinator.check_single_app(snap.spec, repository=repository)
        update_single_snapshot_state(idx, updated)
        st.rerun()
    elif action == "trigger_worker":
        run_worker_trigger_action(
            snap, idx, coordinator, repository, workflow_file=workflow_file
        )
    elif action == "wake_single":
        run_wake_single_action(snap, idx, coordinator, repository)

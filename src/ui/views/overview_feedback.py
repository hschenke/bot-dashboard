"""Kompakte Status-Rückmeldungen für die Dashboard-Übersicht."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.domain.enums import WorkflowRunState
from src.domain.models import AppFleetSnapshot, WorkflowRunSummary
from src.security.sanitization import sanitize_display_url
from src.ui.formatters import format_workflow_badge
from src.ui.notifications import emit_toast, render_dismissible_alert

_ACTIVE_WORKER_STATES = {WorkflowRunState.QUEUED, WorkflowRunState.RUNNING}


def _select_workflow(
    snap: AppFleetSnapshot, workflow_file: str | None = None
) -> WorkflowRunSummary:
    if workflow_file:
        for wf in snap.effective_workflows:
            if wf.workflow_file == workflow_file:
                return wf
    return snap.workflow_check


def format_worker_status_link(
    snap: AppFleetSnapshot,
    *,
    force_queued: bool = False,
    workflow_file: str | None = None,
) -> str:
    """Erstellt ein kompaktes Status-Badge mit Direktlink zur GitHub Actions Worker-Seite."""
    wf = _select_workflow(snap, workflow_file)
    if force_queued:
        badge = format_workflow_badge(WorkflowRunState.QUEUED)
        raw_url = snap.spec.github_actions_url
    else:
        badge = format_workflow_badge(wf.state)
        raw_url = wf.run_url or snap.spec.github_actions_url
    safe_url = sanitize_display_url(raw_url)
    return f"[{badge}]({safe_url})" if safe_url != "#" else badge


def build_wake_feedback(
    wake_results: list[tuple[str, bool, str]],
    updated: list[AppFleetSnapshot],
    *,
    booting_prefix: str = "Wakeup gesendet (HTTP 204): ",
) -> dict[str, Any]:
    """Erstellt ein einzelnes kompaktes Feedback-Objekt aus Wakeup- und Snapshot-Daten."""
    if not wake_results:
        return {
            "level": "success",
            "message": "Alle geprüften Apps sind Online.",
            "wake_titles": [],
            "worker_titles": [],
        }

    awake_map = {s.spec.title: s.url_check.is_streamlit_awake for s in updated}
    awake_now = [t for t, ok, _ in wake_results if ok and awake_map.get(t, False)]
    booting = [t for t, ok, _ in wake_results if ok and not awake_map.get(t, False)]
    failed = [f"{t} ({msg})" for t, ok, msg in wake_results if not ok]

    parts: list[str] = []
    if awake_now:
        parts.append(f"Online & Awake: {', '.join(awake_now)}")
    if booting:
        verb = "startet (Live-Update aktiv)" if len(booting) == 1 else "starten (Live-Update aktiv)"
        parts.append(f"{booting_prefix}{', '.join(booting)} {verb}")
    if failed:
        parts.append(f"Failed: {', '.join(failed)}")

    return {
        "level": "warning" if failed else "success",
        "message": " · ".join(parts) + ".",
        "wake_titles": booting,
        "worker_titles": [],
    }


def build_worker_feedback(
    snap: AppFleetSnapshot,
    *,
    pending: bool,
    workflow_file: str | None = None,
) -> dict[str, Any]:
    """Erstellt ein einzelnes kompaktes Feedback-Objekt nach Worker-Start oder -Abschluss."""
    wf = _select_workflow(snap, workflow_file)
    force_queued = pending and wf.state not in _ACTIVE_WORKER_STATES
    link = format_worker_status_link(snap, force_queued=force_queued, workflow_file=workflow_file)
    is_failure = not pending and wf.state == WorkflowRunState.FAILURE
    suffix = " · Live-Update aktiv." if pending else "."
    wf_tag = f" (`{wf.workflow_file}`)" if workflow_file and len(snap.effective_workflows) > 1 else ""
    return {
        "level": "warning" if is_failure else "success",
        "message": f"{snap.spec.title}: Worker{wf_tag} {link}{suffix}",
        "wake_titles": [],
        "worker_titles": [snap.spec.title] if pending else [],
        "worker_file": wf.workflow_file if pending else "",
    }


def update_single_snapshot_state(idx: int, updated: AppFleetSnapshot) -> None:
    """Aktualisiert einen Snapshot im Session-State & Prozess-Cache und bereinigt offene Wakeup-Hinweise."""
    from src.ui.fleet_cache import get_cached_fleet_by_key, set_cached_fleet

    current = list(st.session_state.get("fleet_snapshots", []))
    if idx < len(current):
        current[idx] = updated
        st.session_state["fleet_snapshots"] = current
        cache_key = st.session_state.get("_fleet_cache_key")
        if isinstance(cache_key, tuple):
            set_cached_fleet(
                None,
                current,
                str(st.session_state.get("fleet_discovery_error", "") or ""),
                cache_key=cache_key,
            )
            entry = get_cached_fleet_by_key(cache_key)
            if entry is not None:
                st.session_state["_fleet_cache_ts"] = entry.cached_at_monotonic
        st.session_state.pop("_steady_poll_attempt_ts", None)

    raw_feedback = st.session_state.get("overview_feedback")
    if not isinstance(raw_feedback, dict):
        return
    feedback = dict(raw_feedback)
    wake_titles = [str(t) for t in feedback.get("wake_titles", [])]
    if updated.spec.title in wake_titles and updated.url_check.is_streamlit_awake:
        remaining = [t for t in wake_titles if t != updated.spec.title]
        feedback["wake_titles"] = remaining
        feedback.pop("dismissed", None)
        feedback["message"] = (
            f"Online & Awake: {updated.spec.title}."
            if not remaining
            else f"Online & Awake: {updated.spec.title} · Startet noch: {', '.join(remaining)}."
        )
        st.session_state["overview_feedback"] = feedback


def dismiss_overview_feedback() -> None:
    """Schließt das sichtbare Übersichts-Banner (laufendes Hintergrund-Polling bleibt intakt)."""
    raw = st.session_state.get("overview_feedback")
    if isinstance(raw, dict) and (raw.get("wake_titles") or raw.get("worker_titles")):
        st.session_state["overview_feedback"] = {**raw, "dismissed": True}
    else:
        st.session_state.pop("overview_feedback", None)


def render_feedback_banner() -> None:
    """Zeigt Routine-Bestätigungen als kurzes Toast-Popup und wichtige Hinweise wegklickbar an."""
    feedback = st.session_state.get("overview_feedback")
    if not isinstance(feedback, dict) or not feedback.get("message") or feedback.get("dismissed"):
        return
    level = str(feedback.get("level", "success"))
    message = str(feedback["message"])
    has_pending = bool(feedback.get("wake_titles") or feedback.get("worker_titles"))
    if not has_pending and level in {"success", "info"}:
        st.session_state.pop("overview_feedback", None)
        emit_toast(level, message)
        return
    render_dismissible_alert(
        level,
        message,
        key="overview_feedback",
        on_dismiss=dismiss_overview_feedback,
    )

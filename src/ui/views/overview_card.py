"""Mobile-first App-Karten: großer 2-zeiliger Launch-Button & angedockter Detail-Expander."""

from __future__ import annotations

import html

import streamlit as st

from src.checks.coordinator import FleetCheckCoordinator
from src.checks.diagnostics import format_degraded_cause_short, get_issue_diagnostics
from src.domain.enums import AuthRole, HealthStatus, WorkflowRunState
from src.domain.models import AppFleetSnapshot, WorkflowRunSummary
from src.security.sanitization import sanitize_display_url
from src.storage.repository import SqlDashboardRepository
from src.ui.formatters import (
    build_workflow_file_url,
    format_health_badge,
    format_iso_timestamp,
    format_worker_status,
    format_workflow_badge,
)
from src.ui.views.overview_actions import run_card_action

_ACTIVE_WORKER_STATES = {WorkflowRunState.QUEUED, WorkflowRunState.RUNNING}


def has_waking_candidate(snap: AppFleetSnapshot) -> bool:
    """Prüft, ob eine App eine URL hat und aktuell schläft/aufgeweckt werden kann."""
    return (
        bool(snap.spec.streamlit_url.strip())
        and not snap.url_check.is_streamlit_awake
        and snap.url_check.status in {HealthStatus.ASLEEP, HealthStatus.DEGRADED}
    )


def build_launch_fact_pills(snap: AppFleetSnapshot) -> list[str]:
    """Erstellt kompakte Basic-Facts-Pills für die App-Launch-Leiste."""
    pills: list[str] = []
    if snap.url_check.is_streamlit_awake:
        pills.append("✅ Awake")
    elif snap.url_check.status != HealthStatus.ASLEEP:
        pills.append(format_health_badge(snap.url_check.status))

    if snap.url_check.latency_ms > 0:
        pills.append(f"⚡ {snap.url_check.latency_ms} ms")

    workflows = snap.effective_workflows
    if workflows:
        wf_badge = format_workflow_badge(snap.workflow_check.state)
        suffix = f" ({len(workflows)})" if len(workflows) > 1 else ""
        pills.append(f"Worker: {wf_badge}{suffix}")

    if snap.db_check.is_configured:
        pills.append(f"DB: {format_health_badge(snap.db_check.status)}")
    return pills


def render_app_launch_button(snap: AppFleetSnapshot) -> None:
    """Rendert einen kompakten, klickbaren App-Button (öffnet die App im neuen Tab)."""
    safe_url = sanitize_display_url(snap.spec.streamlit_url)
    title_html = html.escape(snap.spec.title)
    cause_short = (
        format_degraded_cause_short(snap) if snap.overall_status == HealthStatus.DEGRADED else ""
    )
    status_text = (
        f"{format_health_badge(snap.overall_status)} ({cause_short})"
        if cause_short
        else format_health_badge(snap.overall_status)
    )
    pills_html = "".join(
        f'<span class="app-fact-pill">{html.escape(pill)}</span>'
        for pill in build_launch_fact_pills(snap)
    )
    status_slug = snap.overall_status.value
    status_mod = f"app-launch-btn--{status_slug}"
    badge_mod = f"app-launch-status--{status_slug}"
    # Ausschließlich <span> innerhalb von <a> in äußerem <div> -> valides HTML5 ohne Markdown-<p>-Umbruch
    inner = (
        '<span class="app-launch-main">'
        f'<span class="app-launch-title">{title_html}</span>'
        f'<span class="app-launch-status {badge_mod}">{html.escape(status_text)}</span>'
        "</span>"
        '<span class="app-launch-meta">'
        f'<span class="app-launch-facts">{pills_html}</span>'
        '<span class="app-launch-ext" aria-hidden="true">↗</span>'
        "</span>"
    )
    if safe_url != "#":
        href_html = html.escape(safe_url, quote=True)
        btn_html = (
            f'<a class="app-launch-btn {status_mod}" href="{href_html}" '
            f'target="_blank" rel="noopener noreferrer">{inner}</a>'
        )
    else:
        btn_html = f'<span class="app-launch-btn {status_mod} app-launch-btn--disabled">{inner}</span>'
    st.markdown(f'<div class="app-launch-wrap">{btn_html}</div>', unsafe_allow_html=True)


def _render_workflow_entry(snap: AppFleetSnapshot, wf: WorkflowRunSummary) -> None:
    safe_status_url = sanitize_display_url(wf.run_url or snap.spec.github_actions_url)
    safe_wf_url = build_workflow_file_url(snap.spec.github_repo_url, wf.workflow_file, wf.branch)
    is_active = wf.state in _ACTIVE_WORKER_STATES
    status_text = format_worker_status(wf.state, wf.status_label)
    wf_link = (
        f"[`{wf.workflow_file}`]({safe_wf_url})" if safe_wf_url != "#" else f"`{wf.workflow_file}`"
    )
    status_link = f"[{status_text}]({safe_status_url})" if safe_status_url != "#" else status_text
    end_text = "⏳ Active" if is_active else format_iso_timestamp(wf.updated_at)

    st.caption(f"⚙️ Workflow: {wf_link}")
    st.markdown(f"**Worker Status:** {status_link}")
    st.markdown(f"**Started:** {format_iso_timestamp(wf.started_at)}")
    st.markdown(f"**Finished:** {end_text}")


def _render_card_health_breakdown(snap: AppFleetSnapshot) -> None:
    parts = [f"Web-App: {format_health_badge(snap.url_check.status)}"]
    if snap.effective_workflows:
        parts.append(f"Worker: {format_workflow_badge(snap.workflow_check.state)}")
    if snap.db_check.is_configured:
        parts.append(f"DB: {format_health_badge(snap.db_check.status)}")
    st.caption(" · ".join(parts))

    if snap.overall_status not in {HealthStatus.DEGRADED, HealthStatus.OFFLINE}:
        return
    issues = get_issue_diagnostics(snap)
    if not issues:
        return
    lines = ["**Aufschlüsselung (wird beim nächsten fehlerfreien Check automatisch zurückgesetzt):**"]
    for diag in issues:
        lines.append(f"- **{diag.component} ({format_health_badge(diag.status)}):** {diag.summary}")
        for detail in diag.details:
            lines.append(f"  - {detail}")
    body = "\n".join(lines)
    if snap.overall_status == HealthStatus.OFFLINE:
        st.error(body)
    else:
        st.warning(body)


def _render_card_actions(
    snap: AppFleetSnapshot,
    coordinator: FleetCheckCoordinator,
    repository: SqlDashboardRepository,
    role: AuthRole,
    idx: int,
) -> None:
    workflows = snap.effective_workflows
    safe_app_url = sanitize_display_url(snap.spec.streamlit_url)
    is_admin = role == AuthRole.ADMIN
    can_wake = is_admin and has_waking_candidate(snap) and safe_app_url != "#"
    app_key = snap.spec.app_id

    selected_wf: WorkflowRunSummary | None = None
    if len(workflows) == 1:
        selected_wf = workflows[0]
    elif len(workflows) > 1:
        wf_files = [wf.workflow_file for wf in workflows]
        chosen = st.selectbox(
            "Workflow auswählen",
            options=wf_files,
            key=f"wf_select_{app_key}",
            label_visibility="collapsed",
        )
        selected_wf = next((wf for wf in workflows if wf.workflow_file == chosen), workflows[0])

    safe_run_url = (
        sanitize_display_url(selected_wf.run_url or snap.spec.github_actions_url)
        if selected_wf is not None
        else "#"
    )
    action_slots: list[str] = []
    if safe_run_url != "#":
        action_slots.append("log")
    action_slots.append("check")
    if is_admin and selected_wf is not None:
        action_slots.append("trigger")
    if can_wake:
        action_slots.append("wake")

    cols = st.columns(len(action_slots))
    clicked: str | None = None
    for col, slot in zip(cols, action_slots, strict=True):
        with col:
            if slot == "log":
                st.link_button("📋 Action Log", safe_run_url, width="stretch")
            elif slot == "check":
                if st.button("🔄 App prüfen", key=f"refresh_single_{app_key}", width="stretch"):
                    clicked = "check_single"
            elif slot == "trigger":
                if st.button("▶️ Worker starten", key=f"trigger_wf_{app_key}", width="stretch"):
                    clicked = "trigger_worker"
            elif slot == "wake" and st.button(
                "☀️ App aufwecken", key=f"wake_app_{app_key}", width="stretch"
            ):
                clicked = "wake_single"

    run_card_action(
        clicked,
        snap,
        idx,
        coordinator,
        repository,
        workflow_file=selected_wf.workflow_file if selected_wf is not None else None,
    )


def render_app_card(
    snap: AppFleetSnapshot,
    coordinator: FleetCheckCoordinator,
    repository: SqlDashboardRepository,
    role: AuthRole,
    idx: int,
) -> None:
    """Rendert eine mobile-first App-Karte aus großem Launch-Button und Detail-Expander."""
    safe_app_url = sanitize_display_url(snap.spec.streamlit_url)
    safe_repo_url = sanitize_display_url(snap.spec.github_repo_url)
    workflows = snap.effective_workflows

    with st.container(key=f"overview_app_card_{snap.spec.app_id}"):
        render_app_launch_button(snap)
        with st.expander("⚙️ Details & Aktionen", expanded=False):
            col_worker, col_urls = st.columns([1.5, 1.5])
            with col_worker:
                if workflows:
                    for wf_idx, wf in enumerate(workflows):
                        if wf_idx > 0:
                            st.divider()
                        _render_workflow_entry(snap, wf)
                else:
                    st.caption("⚙️ Kein GitHub-Actions-Worker vorhanden.")

            with col_urls:
                if safe_app_url != "#":
                    st.markdown(f"**Streamlit URL:** [{snap.spec.streamlit_url}]({safe_app_url})")
                if safe_repo_url != "#":
                    st.markdown(f"**GitHub Repo:** [{snap.spec.github_repo}]({safe_repo_url})")
                health_txt = "✅ OK" if snap.url_check.health_endpoint_ok else "⚠️ Down"
                http_txt = snap.url_check.http_status_code or "–"
                checked_txt = format_iso_timestamp(snap.checked_at)
                st.caption(
                    f"Health: {health_txt} · HTTP {http_txt} · "
                    f"{snap.url_check.latency_ms} ms · Checked: {checked_txt}"
                )

            _render_card_health_breakdown(snap)
            st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
            _render_card_actions(snap, coordinator, repository, role, idx)

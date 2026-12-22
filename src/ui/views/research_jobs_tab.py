"""Tab 2: Live monitoring for active research jobs plus recent finished history."""

from __future__ import annotations

import os
import threading
from datetime import datetime

import streamlit as st

from src.domain.enums import AuthRole
from src.research.constants import UI_LIVE_REFRESH_INTERVAL
from src.research.domain_config import DomainConfig
from src.research.enums import JobStatus, ResearchDepth
from src.research.models import ResearchJob
from src.research.notifications.email_renderer import format_cost_usd, format_duration_human
from src.research.settings import ResearchSettings
from src.research.storage.repository import SqlResearchRepository, create_research_repository
from src.research.worker.dispatcher import JobDispatcher
from src.ui.formatters import format_iso_timestamp
from src.ui.research_cache import ResearchUiSnapshot, invalidate_research_ui_cache

ACTIVE_JOB_STATUSES: tuple[JobStatus, ...] = (JobStatus.RUNNING, JobStatus.QUEUED)
RECENT_FINISHED_LIMIT: int = 10

_STATUS_BADGES: dict[JobStatus, str] = {
    JobStatus.QUEUED: "🕒 Queued",
    JobStatus.RUNNING: "⚡ Running",
    JobStatus.COMPLETED: "✅ Done",
    JobStatus.FAILED: "❌ Failed",
    JobStatus.CANCELLED: "⏹️ Cancelled",
}


def _jump_to_tab(slug: str, *, job_id: str = "") -> None:
    st.session_state["_research_force_tab"] = slug
    st.session_state["_research_tab_nonce"] = int(st.session_state.get("_research_tab_nonce", 0)) + 1
    if job_id:
        st.query_params["job_id"] = job_id
        st.query_params["research_tab"] = slug
    st.rerun()


def _auto_recover_async(settings: ResearchSettings) -> None:
    def _worker() -> None:
        repo: SqlResearchRepository | None = None
        try:
            repo = create_research_repository(settings, initialize=False)
            JobDispatcher(settings).auto_recover_stale_jobs(repo)
        except Exception:  # noqa: BLE001
            return
        finally:
            if repo is not None:
                repo.close()

    threading.Thread(target=_worker, name="research-auto-recover", daemon=True).start()


def render_research_jobs_tab(
    settings: ResearchSettings,
    repository: SqlResearchRepository,
    role: AuthRole,
    cfg: DomainConfig,
    *,
    snapshot: ResearchUiSnapshot | None = None,
) -> None:
    """Shows live jobs (auto-refreshing only when active) and recent finished jobs."""
    flash_msg = st.session_state.pop("_research_jobs_flash", None)
    if flash_msg:
        st.success(str(flash_msg))
    warn_msg = st.session_state.pop("_research_jobs_warning", None)
    if warn_msg:
        st.warning(str(warn_msg))

    has_active = (
        bool(snapshot.active_jobs)
        if snapshot is not None
        else repository.count_jobs(statuses=ACTIVE_JOB_STATUSES) > 0
    )
    if has_active:
        _render_live_jobs_fragment(settings, repository, role, cfg)
    else:
        _render_idle_jobs_view(settings, repository, role, cfg, snapshot=snapshot)


def _render_idle_jobs_view(
    settings: ResearchSettings,
    repository: SqlResearchRepository,
    role: AuthRole,
    cfg: DomainConfig,
    *,
    snapshot: ResearchUiSnapshot | None = None,
) -> None:
    if not os.getenv("PYTEST_CURRENT_TEST") and getattr(repository, "is_remote", False):
        _auto_recover_async(settings)
    else:
        JobDispatcher(settings).auto_recover_stale_jobs(repository)
    col_head, col_btn = st.columns([4, 1], vertical_alignment="center")
    with col_head:
        st.caption("No active jobs · Auto-refresh paused")
    with col_btn:
        if st.button("Refresh", key="res_idle_refresh", width="stretch"):
            invalidate_research_ui_cache()
            st.rerun()
    if snapshot is not None:
        recent = list(snapshot.recent_jobs)
        costs_override: dict[str, float] | None = snapshot.report_costs
        counts_override: dict[str, tuple[int, int]] | None = snapshot.report_model_counts
    else:
        recent = repository.list_jobs(
            statuses=(JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.COMPLETED),
            limit=RECENT_FINISHED_LIMIT,
        )
        costs_override = None
        counts_override = None
    if recent:
        _render_recent_section(
            recent,
            settings,
            repository,
            role,
            cfg,
            has_active=False,
            costs_override=costs_override,
            counts_override=counts_override,
        )
    else:
        st.info("No research jobs yet.")


@st.fragment(run_every=UI_LIVE_REFRESH_INTERVAL)
def _render_live_jobs_fragment(
    settings: ResearchSettings,
    repository: SqlResearchRepository,
    role: AuthRole,
    cfg: DomainConfig,
) -> None:
    dispatcher = JobDispatcher(settings)
    dispatcher.auto_recover_stale_jobs(repository)
    active_jobs = repository.list_jobs(statuses=ACTIVE_JOB_STATUSES, limit=50)
    if not active_jobs:
        st.rerun()
        return

    col_head, col_btn = st.columns([4, 1], vertical_alignment="center")
    with col_head:
        st.caption(f"Live ({len(active_jobs)}) · Auto-refresh ({UI_LIVE_REFRESH_INTERVAL}s)")
    with col_btn:
        if st.button("Refresh", key="res_live_refresh", width="stretch"):
            st.rerun(scope="fragment")

    for job in active_jobs:
        _render_active_job_card(job, repository, dispatcher, role, cfg)

    recent = repository.list_jobs(
        statuses=(JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.COMPLETED),
        limit=RECENT_FINISHED_LIMIT,
    )
    if recent:
        _render_recent_section(recent, settings, repository, role, cfg, has_active=True)


def _compute_duration_label(job: ResearchJob) -> str:
    start_iso = job.started_at or job.created_at
    if start_iso and job.completed_at:
        try:
            s_dt = datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
            e_dt = datetime.fromisoformat(job.completed_at.replace("Z", "+00:00"))
            diff = int((e_dt - s_dt).total_seconds())
            if diff >= 0:
                return format_duration_human(diff)
        except (ValueError, TypeError):
            pass
    return "-"


def _build_caption(
    job: ResearchJob,
    cfg: DomainConfig,
    *,
    include_duration: bool,
    cost_usd: float | None = None,
    model_count: tuple[int, int] | None = None,
) -> str:
    profile = cfg.get_depth_profile(job.depth)
    parts = [_STATUS_BADGES.get(job.status, job.status.value)]
    if include_duration:
        parts.append(f"⏱️ {_compute_duration_label(job)}")
    parts.append(profile.label)
    if model_count is not None:
        parts.append(f"🤖 {model_count[0]}/{model_count[1]}")
    if job.depth == ResearchDepth.PAID and cost_usd is not None and cost_usd > 0:
        parts.append(f"💵 {format_cost_usd(cost_usd)}")
    parts.append(format_iso_timestamp(job.created_at))
    return " · ".join(parts)


def _render_active_job_card(
    job: ResearchJob,
    repository: SqlResearchRepository,
    dispatcher: JobDispatcher,
    role: AuthRole,
    cfg: DomainConfig,
) -> None:
    with st.container(border=True):
        top_l, top_r = st.columns([3.4, 1.6], vertical_alignment="center")
        with top_l:
            st.markdown(f"**{job.topic}**")
            st.caption(_build_caption(job, cfg, include_duration=False))
        with top_r:
            if role == AuthRole.ADMIN:
                c_stop, c_del = st.columns(2)
                is_remote = job.worker_id.startswith("gh-run-")
                with c_stop:
                    if st.button("Stop", key=f"res_stop_{job.id}", width="stretch"):
                        repository.request_cancellation(job.id)
                        invalidate_research_ui_cache()
                        warn = dispatcher.stop_job_execution(
                            job.id, worker_id=job.worker_id, async_remote=not is_remote
                        )
                        if warn:
                            st.session_state["_research_jobs_warning"] = warn
                        _jump_to_tab("jobs")
                with c_del:
                    if st.button("🗑️", key=f"res_del_act_{job.id}", help="Stop & delete", width="stretch"):
                        repository.request_cancellation(job.id)
                        dispatcher.stop_job_execution(
                            job.id, worker_id=job.worker_id, async_remote=not is_remote
                        )
                        repository.delete_job_and_report(job.id)
                        invalidate_research_ui_cache()
                        _jump_to_tab("jobs")
        st.progress(job.progress_percent / 100.0, text=f"{job.progress_percent}% – {job.status_message}")
        if job.progress_log:
            with st.expander("Live Log", expanded=False):
                for entry in reversed(job.progress_log[-15:]):
                    st.text(f"[{format_iso_timestamp(entry.timestamp_iso)}] ({entry.phase.value}) {entry.message}")


def _render_recent_section(
    recent: list[ResearchJob],
    settings: ResearchSettings,
    repository: SqlResearchRepository,
    role: AuthRole,
    cfg: DomainConfig,
    *,
    has_active: bool,
    costs_override: dict[str, float] | None = None,
    counts_override: dict[str, tuple[int, int]] | None = None,
) -> None:
    completed_ids = [j.id for j in recent if j.status == JobStatus.COMPLETED]
    if costs_override is not None:
        costs = costs_override
    else:
        costs = repository.get_report_costs(completed_ids) if completed_ids else {}
    if counts_override is not None:
        model_counts = counts_override
    else:
        model_counts = repository.get_report_model_counts(completed_ids) if completed_ids else {}
    with st.expander(f"History ({len(recent)})", expanded=not has_active):
        if (
            role == AuthRole.ADMIN
            and any(j.status in {JobStatus.FAILED, JobStatus.CANCELLED} for j in recent)
            and st.button("Delete Failed/Cancelled", key="res_purge_failed")
        ):
            repository.delete_jobs_by_status((JobStatus.CANCELLED, JobStatus.FAILED))
            invalidate_research_ui_cache()
            st.rerun()
        for job in recent:
            is_done = job.status == JobStatus.COMPLETED
            with st.container(border=True):
                c_main, c_act = st.columns([3.5, 1.5], vertical_alignment="center")
                with c_main:
                    st.markdown(f"**{job.topic}**")
                    st.caption(
                        _build_caption(
                            job, cfg, include_duration=True,
                            cost_usd=costs.get(job.id),
                            model_count=model_counts.get(job.id),
                        )
                    )
                with c_act:
                    if is_done:
                        cv, cd = st.columns([1.3, 0.9])
                        with cv:
                            if st.button("Report", key=f"res_open_{job.id}", width="stretch"):
                                _jump_to_tab("reports", job_id=job.id)
                        with cd:
                            if role == AuthRole.ADMIN and st.button("🗑️", key=f"res_del_d_{job.id}", width="stretch"):
                                repository.delete_job_and_report(job.id)
                                invalidate_research_ui_cache()
                                st.rerun()
                    elif role == AuthRole.ADMIN:
                        cr, cd = st.columns(2)
                        with cr:
                            if st.button("Retry", key=f"res_retry_{job.id}", width="stretch"):
                                if repository.requeue_job(job.id):
                                    invalidate_research_ui_cache()
                                    JobDispatcher(settings).dispatch(job.id, depth=job.depth)
                                _jump_to_tab("jobs")
                        with cd:
                            if st.button("🗑️", key=f"res_del_f_{job.id}", width="stretch"):
                                repository.delete_job_and_report(job.id)
                                invalidate_research_ui_cache()
                                st.rerun()
                if job.error_message and not is_done:
                    st.error(f"Error: {job.error_message}")

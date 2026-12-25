"""Tab 3: Research reports archive with sortable tables and collapsible 3-model drafts."""

from __future__ import annotations

import html

import streamlit as st

from src.domain.enums import AuthRole
from src.research.domain_config import DomainConfig
from src.research.enums import ResearchDepth
from src.research.models import ModelDraft, ResearchReport
from src.research.notifications.email_renderer import (
    build_report_app_url,
    format_cost_usd,
    format_duration_human,
    render_report_email_html,
)
from src.research.notifications.notifier import EmailNotifier
from src.research.settings import ResearchSettings
from src.research.storage.repository import SqlResearchRepository
from src.ui.formatters import format_iso_timestamp
from src.ui.research_cache import ResearchUiSnapshot, invalidate_research_ui_cache
from src.ui.research_table_renderer import render_markdown_with_interactive_tables

_REPORTS_SELECT_KEY: str = "research_reports_selected_job_id"
_LAST_QP_REPORT_KEY: str = "_research_last_seen_qp_job_id"
_HTML_EXPORT_CACHE_KEY: str = "_research_html_export_cache"
_HTML_EXPORT_CACHE_MAX: int = 10


def _get_cached_html_export(
    report: ResearchReport,
    app_url: str,
    cfg: DomainConfig,
) -> str:
    cache_key = (report.job_id, report.created_at, app_url)
    cache = st.session_state.get(_HTML_EXPORT_CACHE_KEY)
    if not isinstance(cache, dict):
        cache = {}
        st.session_state[_HTML_EXPORT_CACHE_KEY] = cache
    cached = cache.get(cache_key)
    if isinstance(cached, str):
        return cached
    rendered = render_report_email_html(report=report, app_report_url=app_url, domain_config=cfg)
    if len(cache) >= _HTML_EXPORT_CACHE_MAX:
        cache.pop(next(iter(cache)), None)
    cache[cache_key] = rendered
    return rendered


def render_research_reports_tab(
    settings: ResearchSettings,
    repository: SqlResearchRepository,
    role: AuthRole,
    cfg: DomainConfig,
    *,
    snapshot: ResearchUiSnapshot | None = None,
) -> None:
    """Renders searchable reports archive, export actions, and 3-model draft provenance."""
    col_sel, col_search = st.columns([2.2, 1.1], vertical_alignment="bottom")
    with col_search:
        search_query = st.text_input(
            "Filter",
            placeholder="Filter by keyword or topic...",
            label_visibility="collapsed",
            key="res_reports_filter",
        )

    if snapshot is not None and not search_query.strip():
        reports = list(snapshot.reports)
    else:
        reports = repository.list_reports(search_query=search_query, limit=50)
    if not reports:
        st.info("No reports found yet.")
        return

    report_ids = [r.job_id for r in reports]
    report_by_id = {r.job_id: r for r in reports}
    preselected = str(st.query_params.get("job_id", "") or "").strip()
    last_qp = st.session_state.get(_LAST_QP_REPORT_KEY)
    if preselected in report_by_id and preselected != last_qp:
        st.session_state[_REPORTS_SELECT_KEY] = preselected
        st.session_state[_LAST_QP_REPORT_KEY] = preselected
    elif st.session_state.get(_REPORTS_SELECT_KEY) not in report_by_id:
        st.session_state[_REPORTS_SELECT_KEY] = preselected if preselected in report_by_id else report_ids[0]

    with col_sel:
        selected_id = st.selectbox(
            f"Reports ({len(reports)})",
            options=report_ids,
            key=_REPORTS_SELECT_KEY,
            help="Select a report. Click any table column header to sort.",
            format_func=lambda jid: (
                f"{report_by_id[jid].title} · {format_iso_timestamp(report_by_id[jid].created_at)} · "
                f"{cfg.get_depth_profile(report_by_id[jid].depth).label}"
            ),
        )

    selected = report_by_id.get(str(selected_id or ""))
    if selected is None:
        return
    st.session_state[_LAST_QP_REPORT_KEY] = selected.job_id
    if st.query_params.get("job_id") != selected.job_id:
        st.query_params["job_id"] = selected.job_id
    _render_single_report(selected, settings, repository, role, cfg)


def _render_metadata_pills(report: ResearchReport, cfg: DomainConfig) -> None:
    pills = [
        html.escape(cfg.get_depth_profile(report.depth).label),
        f"⏱️ {html.escape(format_duration_human(report.duration_seconds))}",
    ]
    if report.models_attempted > 0:
        pills.append(f"🤖 {report.models_succeeded}/{report.models_attempted} Models")
    if report.depth == ResearchDepth.PAID and report.estimated_cost_usd:
        pills.append(f"💵 {html.escape(format_cost_usd(report.estimated_cost_usd))}")
    pills.append(f"🔗 {len(report.citations)} Sources")
    pills.append(f"🗓️ {html.escape(format_iso_timestamp(report.created_at))}")
    html_pills = "".join(f'<span class="rb-pill">{p}</span>' for p in pills)
    st.markdown(f'<div class="rb-pill-bar">{html_pills}</div>', unsafe_allow_html=True)


def _render_single_report(
    report: ResearchReport,
    settings: ResearchSettings,
    repository: SqlResearchRepository,
    role: AuthRole,
    cfg: DomainConfig,
) -> None:
    app_url = build_report_app_url(settings.streamlit_app_url, report.job_id, settings.app_password)
    html_export = _get_cached_html_export(report, app_url, cfg)
    _render_metadata_pills(report, cfg)

    is_admin = role == AuthRole.ADMIN
    can_mail = is_admin and settings.has_email_configured
    with st.container(key="res_report_actions"):
        btn_cols = st.columns(2 + (1 if can_mail else 0) + (1 if is_admin else 0), gap="small")
        with btn_cols[0]:
            st.download_button(
                ".md", data=report.content_markdown.encode("utf-8"),
                file_name=f"research_{report.job_id}.md", mime="text/markdown", width="stretch",
            )
        with btn_cols[1]:
            st.download_button(
                ".html", data=html_export.encode("utf-8"),
                file_name=f"research_{report.job_id}.html", mime="text/html", width="stretch",
            )
        idx = 2
        if can_mail:
            with btn_cols[idx]:
                if st.button("Email", key=f"res_mail_{report.job_id}", width="stretch"):
                    job = repository.get_job(report.job_id)
                    if job and EmailNotifier(settings).notify_report_ready(job, report):
                        repository.mark_job_email_sent(job.id)
                        st.toast("Email sent.")
                    else:
                        st.toast("Email send failed.")
            idx += 1
        if is_admin:
            with btn_cols[idx]:
                if st.button("🗑️", key=f"res_del_rep_{report.job_id}", help="Delete report", width="stretch"):
                    repository.delete_job_and_report(report.job_id)
                    invalidate_research_ui_cache()
                    st.session_state.pop(_REPORTS_SELECT_KEY, None)
                    st.session_state.pop(_LAST_QP_REPORT_KEY, None)
                    if "job_id" in st.query_params:
                        del st.query_params["job_id"]
                    st.rerun()

    with st.container(border=True):
        render_markdown_with_interactive_tables(report.content_markdown, job_id=report.job_id)

    if report.model_drafts:
        _render_model_drafts_expander(report)


def _render_single_draft_tab(draft: ModelDraft) -> None:
    status_badge = "Success" if draft.status == "ok" else "Failed"
    meta_parts = [f"Status: **{status_badge}**", f"Provider: `{draft.provider or 'ai'}`"]
    if draft.duration_ms > 0:
        meta_parts.append(f"Latency: {draft.duration_ms / 1000:.1f}s")
    if draft.input_tokens or draft.output_tokens:
        meta_parts.append(f"Tokens: {draft.input_tokens}/{draft.output_tokens}")
    if draft.estimated_cost_usd > 0:
        meta_parts.append(f"Cost: {format_cost_usd(draft.estimated_cost_usd)}")
    if draft.used_native_grounding:
        meta_parts.append("Native Grounding: On")
    st.caption(" · ".join(meta_parts))
    if draft.status != "ok":
        st.error(draft.error_message or "Model did not return a valid draft.")
        return
    st.markdown(draft.draft_markdown)


def _render_model_drafts_expander(report: ResearchReport) -> None:
    merge_suffix = f" · Merge: {report.merger_model_id}" if report.merger_model_id else ""
    label = f"🤖 Model Drafts ({report.models_succeeded}/{report.models_attempted}{merge_suffix})"
    with st.expander(label, expanded=False):
        tab_titles = [
            f"{'✅' if d.status == 'ok' else '❌'} {d.model_id}" for d in report.model_drafts
        ]
        tabs = st.tabs(tab_titles)
        for tab, draft in zip(tabs, report.model_drafts, strict=True):
            with tab:
                _render_single_draft_tab(draft)

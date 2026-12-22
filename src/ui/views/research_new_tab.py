"""Tab 1: Launch form for new 3-model orchestrated research jobs."""

from __future__ import annotations

import streamlit as st

from src.domain.enums import AuthRole
from src.research.brain_client import is_research_brain_available, preview_orchestrator_models
from src.research.domain_config import DomainConfig
from src.research.enums import ResearchDepth
from src.research.exceptions import DispatchError, InputValidationError, ResearchBotError
from src.research.sanitization import validate_research_request
from src.research.settings import ResearchSettings
from src.research.storage.repository import SqlResearchRepository
from src.research.worker.dispatcher import JobDispatcher


def _redirect_to_research_tab(slug: str, *, flash_key: str = "", flash_msg: str = "") -> None:
    st.session_state["_research_force_tab"] = slug
    st.session_state["_research_tab_nonce"] = int(st.session_state.get("_research_tab_nonce", 0)) + 1
    for param in ("research_tab", "research_view_tabs"):
        if param in st.query_params:
            del st.query_params[param]
    if flash_key and flash_msg:
        st.session_state[flash_key] = flash_msg
    st.rerun()


def render_research_new_tab(
    settings: ResearchSettings,
    repository: SqlResearchRepository,
    role: AuthRole,
    cfg: DomainConfig,
) -> None:
    """Renders the compact launch form and live 3-model selection preview."""
    if role != AuthRole.ADMIN:
        st.info("Read-Only — Please sign in as Admin in the sidebar to start research jobs.")
        return

    brain_ready = is_research_brain_available()
    if not brain_ready:
        st.warning("AI-Brain is not configured yet. Configure keys in the AI-Brain Vault or secrets.")
    if not settings.has_turso_configured:
        st.caption("Storage: Local SQLite (set `RESEARCH_BOT_TURSO_URL` / `RESEARCH_BOT_TURSO_KEY` for cloud DB).")

    depth_options = list(ResearchDepth)
    default_depth_idx = depth_options.index(cfg.default_depth) if cfg.default_depth in depth_options else 0
    format_keys = list(cfg.report_formats.keys())
    default_fmt_idx = (
        format_keys.index(cfg.default_report_format) if cfg.default_report_format in format_keys else 0
    )

    with st.form("research_new_job_form", clear_on_submit=False):
        topic = st.text_input(
            "Research Topic *",
            placeholder="e.g. Top 7 Vietnamese restaurants in Berlin Mitte with prices & ratings",
            max_chars=300,
        )
        focus_instructions = st.text_area(
            "Focus & Constraints (optional)",
            placeholder="e.g. Include ratings, average price in EUR, real street address, no fluff...",
            height=80,
            max_chars=2000,
        )
        col_fmt, col_depth, col_lang = st.columns([1.3, 1.3, 0.9])
        with col_fmt:
            selected_format = st.selectbox(
                "Format",
                options=format_keys,
                index=default_fmt_idx,
                format_func=lambda k: cfg.report_formats[k].label,
            )
        with col_depth:
            selected_depth = st.selectbox(
                "Mode",
                options=depth_options,
                index=default_depth_idx,
                format_func=lambda d: cfg.get_depth_profile(d).label,
                help="Maps 1:1 to AI-Brain Free or Paid tier.",
            )
        with col_lang:
            selected_lang = st.selectbox(
                "Language",
                options=["de", "en"],
                index=0 if cfg.default_language == "de" else 1,
                format_func=lambda code: "Deutsch" if code == "de" else "English",
            )

        submitted = st.form_submit_button(
            "Start 3-Model Research",
            type="primary",
            width="stretch",
            disabled=not brain_ready,
        )

    if brain_ready:
        _render_model_preview_caption(cfg)

    if not submitted:
        return
    _handle_submission(
        settings=settings,
        repository=repository,
        topic=topic,
        focus_instructions=focus_instructions,
        depth=selected_depth,
        report_format=selected_format,
        language=selected_lang,
        notify_email=settings.email_to,
    )


def _render_model_preview_caption(cfg: DomainConfig) -> None:
    cache_key = (
        f"_research_preview_{cfg.default_depth.value}_{cfg.orchestrator.fanout_model_count}_"
        f"{','.join(cfg.orchestrator.pinned_model_ids)}_{cfg.orchestrator.pinned_merger_model_id}"
    )
    if cache_key not in st.session_state:
        sel_ids, merger_id, _ = preview_orchestrator_models(
            cfg.default_depth,
            count=cfg.orchestrator.fanout_model_count,
            pinned_model_ids=cfg.orchestrator.pinned_model_ids,
            pinned_merger_id=cfg.orchestrator.pinned_merger_model_id,
        )
        st.session_state[cache_key] = (sel_ids, merger_id)
    sel_ids, merger_id = st.session_state[cache_key]
    if sel_ids:
        models_str = " + ".join(f"`{mid}`" for mid in sel_ids)
        merge_str = f" → Merge: `{merger_id}`" if merger_id else ""
        st.caption(f"Orchestrator ({len(sel_ids)} models): {models_str}{merge_str}")


def _handle_submission(
    *,
    settings: ResearchSettings,
    repository: SqlResearchRepository,
    topic: str,
    focus_instructions: str,
    depth: ResearchDepth,
    report_format: str,
    language: str,
    notify_email: str,
) -> None:
    try:
        validated = validate_research_request(
            topic=topic,
            focus_instructions=focus_instructions,
            depth=depth,
            language=language,
            notify_email=notify_email,
            report_format=report_format,
        )
        job = repository.create_job(validated)
        worker_label = JobDispatcher(settings).dispatch(job.id, depth=validated.depth)
        _redirect_to_research_tab(
            "jobs",
            flash_key="_research_jobs_flash",
            flash_msg=f"Job started via {worker_label}.",
        )
    except InputValidationError as exc:
        st.error(f"Validation error: {exc}")
    except DispatchError as exc:
        _redirect_to_research_tab(
            "jobs",
            flash_key="_research_jobs_warning",
            flash_msg=f"Saved in queue (dispatch notice: {exc})",
        )
    except ResearchBotError as exc:
        st.error(f"Could not start research job: {exc}")

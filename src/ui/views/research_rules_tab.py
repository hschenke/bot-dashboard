"""Tab 4: Editable Orchestrator settings, model pinning, style rules, prompts, and Raw YAML."""

from __future__ import annotations

import streamlit as st
import yaml

from src.domain.enums import AuthRole
from src.research.brain_client import preview_orchestrator_models
from src.research.domain_config import (
    DomainConfig,
    OrchestratorConfig,
    ProcessingLimitsConfig,
    PromptTemplatesConfig,
    ReportFormatPreset,
    StyleRulesConfig,
)
from src.research.domain_loader import dump_domain_config_yaml
from src.research.enums import JobStatus, ResearchDepth
from src.research.settings import ResearchSettings
from src.research.storage.repository import SqlResearchRepository
from src.research.worker.dispatcher import JobDispatcher
from src.ui.research_cache import (
    ResearchUiSnapshot,
    get_cached_orchestrator_preview,
    invalidate_research_ui_cache,
)

_AUTO_LABEL = "Auto (Best Diverse)"
_CACHE_KEY = "_cached_research_domain_config"


def _persist_config(repository: SqlResearchRepository, updated: DomainConfig) -> None:
    saved = repository.save_domain_config(updated)
    invalidate_research_ui_cache()
    st.session_state[_CACHE_KEY] = saved
    st.session_state["_research_rules_flash"] = "Research rules saved."
    st.session_state["_research_force_tab"] = "rules"
    st.session_state["_research_tab_nonce"] = int(st.session_state.get("_research_tab_nonce", 0)) + 1
    st.rerun()


def render_research_rules_tab(
    settings: ResearchSettings,
    repository: SqlResearchRepository,
    role: AuthRole,
    cfg: DomainConfig,
    *,
    snapshot: ResearchUiSnapshot | None = None,
) -> None:
    """Renders editable model pinning, style/formats, prompts, defaults, and Raw YAML."""
    is_admin = role == AuthRole.ADMIN
    flash = st.session_state.pop("_research_rules_flash", None)
    if flash:
        st.success(str(flash))

    has_custom = (
        snapshot.has_custom_config
        if snapshot is not None
        else repository.has_custom_domain_config()
    )
    if is_admin and has_custom and st.button(
        "Reset to Defaults",
        key="res_cfg_reset",
        help="Custom DB override active. Reset to config/research_settings.yaml.",
    ):
        reset_cfg = repository.reset_domain_config()
        invalidate_research_ui_cache()
        st.session_state[_CACHE_KEY] = reset_cfg
        st.session_state["_research_rules_flash"] = "Reset to defaults."
        st.session_state["_research_force_tab"] = "rules"
        st.session_state["_research_tab_nonce"] = int(st.session_state.get("_research_tab_nonce", 0)) + 1
        st.rerun()

    t_orch, t_style, t_prompts, t_yaml = st.tabs(
        ["🤖 Models & Limits", "✂️ Style & Formats", "✍️ Prompts", "📄 Raw YAML"]
    )
    with t_orch:
        _render_orchestrator_tab(
            cfg, settings, repository, is_admin, snapshot=snapshot, has_custom=has_custom
        )
    with t_style:
        _render_style_tab(cfg, repository, is_admin)
    with t_prompts:
        _render_prompts_tab(cfg, repository, is_admin)
    with t_yaml:
        _render_yaml_tab(cfg, repository, is_admin)


def _render_orchestrator_tab(
    cfg: DomainConfig,
    settings: ResearchSettings,
    repository: SqlResearchRepository,
    is_admin: bool,
    *,
    snapshot: ResearchUiSnapshot | None = None,
    has_custom: bool = False,
) -> None:
    _, _, available_models = get_cached_orchestrator_preview(
        cfg.default_depth,
        count=cfg.orchestrator.fanout_model_count,
        pinned_model_ids=cfg.orchestrator.pinned_model_ids,
        pinned_merger_id=cfg.orchestrator.pinned_merger_model_id,
        preview_fn=preview_orchestrator_models,
    )
    pin_options = ["", *available_models]
    for existing_pin in [*cfg.orchestrator.pinned_model_ids, cfg.orchestrator.pinned_merger_model_id]:
        if existing_pin and existing_pin not in pin_options:
            pin_options.append(existing_pin)

    cfg_source_help = (
        "Custom DB override active."
        if has_custom
        else "Using default config/research_settings.yaml."
    )
    st.markdown("**Orchestrator & Limits**", help=cfg_source_help)
    with st.form("res_orch_form", clear_on_submit=False):
        c1, c2 = st.columns(2)
        with c1:
            fanout_count = st.number_input(
                "Parallel Draft Models", min_value=1, max_value=5,
                value=cfg.orchestrator.fanout_model_count, disabled=not is_admin,
            )
            search_max = st.number_input(
                "Shared Search Results", min_value=2, max_value=12,
                value=cfg.orchestrator.shared_search_max_results, disabled=not is_admin,
            )
        with c2:
            scrape_max = st.number_input(
                "Pages to Scrape (Shared Pool)", min_value=0, max_value=6,
                value=cfg.orchestrator.shared_scrape_max_pages, disabled=not is_admin,
            )
            timeout_sec = st.number_input(
                "Per-Model Timeout (s)", min_value=20, max_value=240,
                value=cfg.orchestrator.per_model_timeout_seconds, disabled=not is_admin,
            )
        grounding_bonus = st.checkbox(
            "Enable native Google Search/Maps grounding bonus on compatible models",
            value=cfg.orchestrator.enable_native_grounding_bonus, disabled=not is_admin,
        )

        st.markdown(
            "**Optional Model Pin Overrides**",
            help="Leave on Auto for diverse top picks across providers.",
        )
        pinned_curr = list(cfg.orchestrator.pinned_model_ids) + ["", "", ""]
        p_cols = st.columns(3)
        chosen_pins: list[str] = []
        for idx, col in enumerate(p_cols):
            with col:
                val = st.selectbox(
                    f"Model Slot {idx + 1}", options=pin_options,
                    index=pin_options.index(pinned_curr[idx]) if pinned_curr[idx] in pin_options else 0,
                    format_func=lambda mid: mid or _AUTO_LABEL,
                    disabled=not is_admin, key=f"res_pin_slot_{idx}",
                )
                if val:
                    chosen_pins.append(val)
        merger_pin = st.selectbox(
            "Merger Model Override", options=pin_options,
            index=pin_options.index(cfg.orchestrator.pinned_merger_model_id)
            if cfg.orchestrator.pinned_merger_model_id in pin_options else 0,
            format_func=lambda mid: mid or _AUTO_LABEL,
            disabled=not is_admin, key="res_pin_merger",
        )
        col_d1, col_d2, col_d3 = st.columns(3)
        with col_d1:
            def_depth = st.selectbox(
                "Default Mode", options=list(ResearchDepth),
                index=0 if cfg.default_depth == ResearchDepth.FREE else 1,
                format_func=lambda d: cfg.get_depth_profile(d).label, disabled=not is_admin,
            )
        with col_d2:
            def_lang = st.selectbox(
                "Default Language", options=["de", "en"],
                index=0 if cfg.default_language == "de" else 1, disabled=not is_admin,
            )
        with col_d3:
            max_tk = st.number_input(
                "Max Key Takeaways", min_value=1, max_value=12,
                value=cfg.limits.max_takeaways_count, disabled=not is_admin,
            )

        if st.form_submit_button("Save Orchestrator & Limits", type="primary", width="stretch", disabled=not is_admin):
            new_orch = OrchestratorConfig(
                fanout_model_count=int(fanout_count),
                pinned_model_ids=chosen_pins,
                pinned_merger_model_id=merger_pin,
                enable_native_grounding_bonus=grounding_bonus,
                shared_search_max_results=int(search_max),
                shared_scrape_max_pages=int(scrape_max),
                per_model_timeout_seconds=int(timeout_sec),
            )
            new_limits = ProcessingLimitsConfig(
                max_draft_chars_in_merge=cfg.limits.max_draft_chars_in_merge,
                max_evidence_chars_in_context=cfg.limits.max_evidence_chars_in_context,
                max_takeaways_count=int(max_tk),
            )
            _persist_config(
                repository,
                cfg.model_copy(update={
                    "orchestrator": new_orch, "limits": new_limits,
                    "default_depth": def_depth, "default_language": def_lang,
                }),
            )

    if is_admin:
        stale_jobs = (
            list(snapshot.active_jobs)
            if snapshot is not None
            else repository.list_jobs(statuses=(JobStatus.QUEUED, JobStatus.RUNNING), limit=10)
        )
        if stale_jobs and st.button("Re-dispatch Queued/Stale Jobs", key="res_redispatch_btn"):
            JobDispatcher(settings).auto_recover_stale_jobs(repository)
            st.toast("Recovery check triggered.")


def _render_style_tab(cfg: DomainConfig, repository: SqlResearchRepository, is_admin: bool) -> None:
    with st.form("res_style_form", clear_on_submit=False):
        global_rules = st.text_area("Global Style Rules", value=cfg.style.global_style_rules, height=130, disabled=not is_admin)
        override_rules = st.text_area("Format Override Rules", value=cfg.style.format_override_rules, height=120, disabled=not is_admin)
        kw_raw = st.text_area("Compact-List Keywords", value=", ".join(cfg.style.compact_list_keywords), height=68, disabled=not is_admin)
        inc_src = st.checkbox("Append Sources section", value=cfg.style.include_sources_section, disabled=not is_admin)
        updated_formats: dict[str, ReportFormatPreset] = {}
        for fmt_key, preset in cfg.report_formats.items():
            with st.expander(f"`{fmt_key}` – {preset.label}", expanded=False):
                lbl = st.text_input("Label", value=preset.label, disabled=not is_admin, key=f"res_fmt_lbl_{fmt_key}")
                omit = st.checkbox("Direct mode (no wrapper)", value=preset.omit_wrapper_sections, disabled=not is_admin, key=f"res_fmt_omit_{fmt_key}")
                inst = st.text_area("Instructions", value=preset.instructions, height=90, disabled=not is_admin, key=f"res_fmt_inst_{fmt_key}")
                updated_formats[fmt_key] = ReportFormatPreset(label=lbl, instructions=inst, omit_wrapper_sections=omit)
        if st.form_submit_button("Save Style & Formats", type="primary", width="stretch", disabled=not is_admin):
            keywords = [item.strip() for line in kw_raw.splitlines() for item in line.split(",") if item.strip()]
            new_style = StyleRulesConfig(
                global_style_rules=global_rules,
                format_override_rules=override_rules,
                compact_list_keywords=keywords,
                include_sources_section=inc_src,
                sources_heading_de=cfg.style.sources_heading_de,
                sources_heading_en=cfg.style.sources_heading_en,
            )
            _persist_config(repository, cfg.model_copy(update={"style": new_style, "report_formats": updated_formats}))


def _render_prompts_tab(cfg: DomainConfig, repository: SqlResearchRepository, is_admin: bool) -> None:
    with st.form("res_prompts_form", clear_on_submit=False):
        mr_sys = st.text_area("Model Research System Prompt", value=cfg.prompts.model_research_system_prompt, height=110, disabled=not is_admin)
        mr_usr = st.text_area("Model Research User Prompt", value=cfg.prompts.model_research_user_prompt, height=150, disabled=not is_admin)
        mm_sys = st.text_area("Master Merge System Prompt", value=cfg.prompts.master_merge_system_prompt, height=110, disabled=not is_admin)
        mm_usr = st.text_area("Master Merge User Prompt", value=cfg.prompts.master_merge_user_prompt, height=170, disabled=not is_admin)
        if st.form_submit_button("Save Prompts", type="primary", width="stretch", disabled=not is_admin):
            new_prompts = PromptTemplatesConfig(
                model_research_system_prompt=mr_sys,
                model_research_user_prompt=mr_usr,
                master_merge_system_prompt=mm_sys,
                master_merge_user_prompt=mm_usr,
            )
            _persist_config(repository, cfg.model_copy(update={"prompts": new_prompts}))


def _render_yaml_tab(cfg: DomainConfig, repository: SqlResearchRepository, is_admin: bool) -> None:
    with st.form("res_yaml_form", clear_on_submit=False):
        raw_yaml = st.text_area("Effective YAML Config", value=dump_domain_config_yaml(cfg), height=320, disabled=not is_admin)
        if st.form_submit_button("Apply YAML", type="primary", width="stretch", disabled=not is_admin):
            try:
                parsed = yaml.safe_load(raw_yaml)
                validated = DomainConfig.model_validate(parsed)
                _persist_config(repository, validated)
            except Exception as exc:
                st.error(f"Invalid YAML config: {exc}")

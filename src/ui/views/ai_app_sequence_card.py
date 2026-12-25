"""Per-app & per-task sequence card rendering and admin override popovers."""

from __future__ import annotations

import html

import streamlit as st
from ai_brain import (
    BRAIN_VERSION,
    AIModelSpec,
    AIWebsearchBrain,
    AppProfileSpec,
    BrainTier,
    ExecutionMode,
    PaidSearchMode,
    ResolvedTaskPlan,
    ScrapeMode,
    TaskModality,
    TaskOverrideSpec,
    TaskProfileSpec,
    TierSequenceConfig,
    ToolSpec,
    build_stale_version_warning,
    build_version_status,
    format_cost_per_query,
    format_version_caption,
    resolve_task_plan,
)
from ai_brain.tools.registry import is_extractor_capable, is_search_capable

from src.ui.views.ai_task_overlay import invalidate_ai_ui_cache

_MODALITY_LABELS: dict[TaskModality, str] = {
    TaskModality.TEXT: "Text",
    TaskModality.STRUCTURED: "JSON",
    TaskModality.VIDEO: "🎬 Video",
    TaskModality.AUDIO: "🎙️ Audio",
    TaskModality.IMAGE: "🖼️ Image",
}


def render_pills_html(
    items: list[str],
    *,
    primary_cls: str,
    models_map: dict[str, AIModelSpec],
    allow_paid: bool,
    max_items: int = 4,
    all_primary: bool = False,
) -> str:
    """Renders ordered model pills with a collapsible +N overflow toggle."""
    if not items:
        return '<span class="ai-seq-pill">–</span>'

    def _pill(idx: int, item: str, *, show_cost: bool = False) -> str:
        cls = f"ai-seq-pill {primary_cls}" if (idx == 0 or all_primary) else "ai-seq-pill"
        label = f"#{idx + 1} {item}"
        if show_cost and allow_paid and item in models_map:
            label += f" ({format_cost_per_query(models_map[item])})"
        return f'<span class="{cls}">{html.escape(label)}</span>'

    visible = [_pill(idx, item) for idx, item in enumerate(items[:max_items])]
    if len(items) > max_items:
        hidden = items[max_items:]
        extra_pills = "".join(
            _pill(idx, item, show_cost=True) for idx, item in enumerate(hidden, start=max_items)
        )
        visible.append(
            '<details class="ai-seq-more">'
            f'<summary class="ai-seq-pill ai-seq-pill--more" title="Show fallback models">+{len(hidden)} ▾</summary>'
            f'<div class="ai-seq-more-list">{extra_pills}</div>'
            "</details>"
        )
    return "".join(visible)


def render_inline_tool_chain(items: list[str], *, max_visible: int) -> str:
    """Renders a compact inline tool chain with collapsible overflow."""
    if not items:
        return "–"
    head = html.escape(" → ".join(items[:max_visible]))
    if len(items) <= max_visible:
        return head
    rest = items[max_visible:]
    tail = html.escape(" → ".join(rest))
    return (
        f"{head}"
        '<details class="ai-seq-inline">'
        f'<summary title="Show remaining tools">+{len(rest)} ▾</summary>'
        f"<span> → {tail}</span>"
        "</details>"
    )


def render_slot_box(
    title: str,
    model_ids: list[str],
    *,
    uses_paid: bool,
    hint: str,
    models_map: dict[str, AIModelSpec],
    all_primary: bool = False,
) -> str:
    """Renders a Free or Paid model sequence card."""
    box_cls = "ai-seq-box ai-seq-box--paid" if uses_paid else "ai-seq-box"
    pill_cls = "ai-seq-pill--paid" if uses_paid else "ai-seq-pill--primary"
    pills = render_pills_html(
        model_ids,
        primary_cls=pill_cls,
        models_map=models_map,
        allow_paid=uses_paid,
        all_primary=all_primary,
    )
    return (
        f'<div class="{box_cls}">'
        f'<div class="ai-seq-head"><span>{html.escape(title)}</span><span>{html.escape(hint)}</span></div>'
        f'<div class="ai-seq-pills">{pills}</div>'
        "</div>"
    )


def _format_app_badge(profile: AppProfileSpec, latest_ref: str) -> tuple[str, object | None]:
    if profile.is_builtin:
        return "🧩 Built-in", None
    installed_ver = profile.installed_brain_version
    if not (installed_ver or "").strip():
        return "⚪ Version unknown", build_version_status("0.0.0", latest_ref)
    status = build_version_status(installed_ver, latest_ref)
    badge = "🟢 Up to date" if status.status == "Up to date" else "🟠 Update available"
    return badge, status


def _mode_label(task: TaskProfileSpec, paid_plan: ResolvedTaskPlan) -> str:
    if paid_plan.execution_mode == ExecutionMode.FANOUT:
        return f"{task.fanout_count}-Model Fan-Out"
    if paid_plan.execution_mode == ExecutionMode.MASTER_MERGE:
        return "Master Merge"
    if paid_plan.execution_mode == ExecutionMode.DUAL_MERGE:
        return "Dual-Merge"
    return "Single"


def _build_badges_html(
    task: TaskProfileSpec,
    paid_plan: ResolvedTaskPlan,
    *,
    is_customized: bool,
) -> str:
    mod_lbl = _MODALITY_LABELS.get(task.modality, "Text")
    mode_lbl = _mode_label(task, paid_plan)
    pills = [
        f'<span class="ai-seq-pill ai-seq-pill--badge">{html.escape(mod_lbl)}</span>',
        f'<span class="ai-seq-pill ai-seq-pill--badge">{html.escape(mode_lbl)}</span>',
    ]
    if task.native_grounding_bonus:
        pills.append('<span class="ai-seq-pill ai-seq-pill--badge">🌐 Native Grounding</span>')
    if paid_plan.thinking_level:
        pills.append(
            f'<span class="ai-seq-pill ai-seq-pill--badge">{html.escape(f"thinking: {paid_plan.thinking_level}")}</span>'
        )
    if is_customized:
        pills.append('<span class="ai-seq-pill ai-seq-pill--custom">Custom</span>')
    return f'<div class="ai-task-badges">{"".join(pills)}</div>'


def _build_search_bar_html(task: TaskProfileSpec, paid_plan: ResolvedTaskPlan) -> str:
    if paid_plan.execution_mode == ExecutionMode.FANOUT:
        grounding_part = " · <b>🌐 Grounding Bonus:</b> Gemini Search/Maps" if task.native_grounding_bonus else ""
        return (
            '<div class="ai-seq-merge-bar">'
            f"<b>🔀 Fan-Out:</b> {task.fanout_count} diverse providers in parallel (Shared Evidence)"
            f"{grounding_part} · Pin models in <b>🔬 Research → Rules</b>"
            "</div>"
        )
    if paid_plan.execution_mode == ExecutionMode.MASTER_MERGE:
        return (
            '<div class="ai-seq-merge-bar">'
            "<b>🔀 Master Merge:</b> Synthesizes surviving drafts into structured report · "
            "Pin merger in <b>🔬 Research → Rules</b>"
            "</div>"
        )
    policy = paid_plan.effective_search
    if not policy.enabled:
        return '<div class="ai-seq-merge-bar"><b>🔧 Search:</b> Off · <b>Scrape:</b> Off</div>'
    scope_lbl = (
        policy.default_source_scope.value
        if policy.default_source_scope is not None
        else (",".join(c.value for c in policy.allowed_categories) or "all")
    )
    tool_ids = [t.id for t in paid_plan.search_tools]
    tools_html = render_inline_tool_chain(tool_ids, max_visible=4)
    return (
        '<div class="ai-seq-merge-bar">'
        f"<b>🔎 Search (max {policy.max_search_tools} · {html.escape(policy.selection_mode.value)} · "
        f"{html.escape(scope_lbl)}):</b> {tools_html} · "
        f"<b>Maps:</b> {html.escape(policy.maps_mode)} · "
        f"<b>Paid search:</b> {html.escape(policy.paid_search.value)} · "
        f"<b>Scrape:</b> {html.escape(policy.scrape_mode.value)}"
        "</div>"
    )


def _build_task_card_html(
    task: TaskProfileSpec,
    free_plan: ResolvedTaskPlan,
    paid_plan: ResolvedTaskPlan,
    *,
    models_map: dict[str, AIModelSpec],
    is_customized: bool,
) -> str:
    free_ids = [m.id for m in free_plan.slot1_models]
    free_hint = f"thinking: {free_plan.thinking_level}" if free_plan.thinking_level else "$0"
    if free_plan.execution_mode == ExecutionMode.FANOUT:
        free_box = render_slot_box(
            f"🌱 Free · {len(free_ids)} Parallel ($0)",
            free_ids,
            uses_paid=False,
            hint=free_hint,
            models_map=models_map,
            all_primary=True,
        )
    elif free_plan.execution_mode == ExecutionMode.MASTER_MERGE:
        free_box = render_slot_box(
            "🌱 Free · Merger ($0)", free_ids, uses_paid=False, hint=free_hint, models_map=models_map
        )
    else:
        free_box = render_slot_box("🌱 Free ($0)", free_ids, uses_paid=False, hint=free_hint, models_map=models_map)

    if paid_plan.execution_mode == ExecutionMode.FANOUT:
        paid_ids = [m.id for m in paid_plan.slot1_models]
        paid_hint = f"~${paid_plan.estimated_cost_usd:.4f}/run"
        paid_box = render_slot_box(
            f"💰 Paid · {len(paid_ids)} Parallel",
            paid_ids,
            uses_paid=paid_plan.slot1_paid,
            hint=paid_hint,
            models_map=models_map,
            all_primary=True,
        )
    elif paid_plan.execution_mode == ExecutionMode.MASTER_MERGE:
        paid_ids = [m.id for m in paid_plan.slot1_models]
        paid_hint = f"~${paid_plan.estimated_cost_usd:.4f}/call"
        paid_box = render_slot_box(
            "💰 Paid · Master Merger",
            paid_ids,
            uses_paid=paid_plan.slot1_paid,
            hint=paid_hint,
            models_map=models_map,
        )
    elif paid_plan.execution_mode == ExecutionMode.DUAL_MERGE and paid_plan.slot2_models:
        s1_top = paid_plan.slot1_models[0].id if paid_plan.slot1_models else "–"
        s2_ids = [m.id for m in paid_plan.slot2_models]
        mg_top = paid_plan.merge_models[0][0].id if paid_plan.merge_models else s2_ids[0]
        paid_title = f"💰 Paid · Dual-Merge (~${paid_plan.estimated_cost_usd:.4f})"
        paid_hint = f"S1: {s1_top} → Merge: {mg_top}"
        paid_box = render_slot_box(
            paid_title, s2_ids, uses_paid=paid_plan.slot2_paid, hint=paid_hint, models_map=models_map
        )
    else:
        paid_ids = [m.id for m in paid_plan.slot1_models]
        paid_hint = f"~${paid_plan.estimated_cost_usd:.4f}/call"
        paid_box = render_slot_box(
            "💰 Paid (Single)", paid_ids, uses_paid=paid_plan.slot1_paid, hint=paid_hint, models_map=models_map
        )

    desc_html = f'<div class="ai-seq-meta">{html.escape(task.description)}</div>' if task.description else ""
    badges_html = _build_badges_html(task, paid_plan, is_customized=is_customized)
    search_html = _build_search_bar_html(task, paid_plan)
    return (
        '<div class="ai-task-card">'
        f'<div class="ai-task-head"><span>{html.escape(task.display_label)}</span>{badges_html}</div>'
        f"{desc_html}"
        f'<div class="ai-seq-grid">{free_box}{paid_box}</div>'
        f"{search_html}"
        "</div>"
    )


def _render_task_config_popover(
    brain: AIWebsearchBrain,
    app_id: str,
    base_task: TaskProfileSpec,
    eff_task: TaskProfileSpec,
    paid_plan: ResolvedTaskPlan,
    *,
    tools: list[ToolSpec],
    is_customized: bool,
) -> None:
    kp = f"ai_task_cfg_{app_id}_{base_task.task_id}"
    supports_mode_toggle = base_task.paid_execution_mode in {ExecutionMode.SINGLE, ExecutionMode.DUAL_MERGE}
    with st.popover("⚙️ Configure task", width="stretch"):
        mode_val: str | None = None
        think_help: str | None = None
        if supports_mode_toggle:
            s_cost = paid_plan.estimated_cost_usd if paid_plan.execution_mode == ExecutionMode.SINGLE else paid_plan.estimated_alt_mode_cost_usd
            d_cost = paid_plan.estimated_cost_usd if paid_plan.execution_mode == ExecutionMode.DUAL_MERGE else paid_plan.estimated_alt_mode_cost_usd
            same_note = " (Free Slot 1 + Merger)" if abs(d_cost - s_cost) < 1e-6 else " (3 calls: Free+Paid+Merge)"
            mode_val = st.selectbox(
                "Paid execution mode",
                options=[ExecutionMode.SINGLE.value, ExecutionMode.DUAL_MERGE.value],
                index=0 if eff_task.paid_execution_mode == ExecutionMode.SINGLE else 1,
                format_func=lambda v: "Single (Best → Fallback)" if v == "single" else "Dual-Merge (2 Slots + Merge)",
                help=(
                    f"Single: ~${s_cost:.4f} vs. Dual-Merge: ~${d_cost:.4f}{same_note} · "
                    f"Default: {base_task.paid_execution_mode.value}"
                ),
                key=f"{kp}_mode",
            )
        else:
            think_help = "Mode managed by Research Orchestrator · Pin overrides in 🔬 Research → Rules."
        t_opts = ["", "minimal", "low", "medium", "high"]
        cur_t = eff_task.paid_thinking_level or eff_task.thinking_level
        think_val = st.selectbox(
            "Thinking level",
            options=t_opts,
            index=t_opts.index(cur_t) if cur_t in t_opts else 0,
            format_func=lambda v: v if v else "App default",
            help=think_help,
            key=f"{kp}_think",
        )
        max_tools_val: int | None = None
        paid_search_val: PaidSearchMode | None = None
        scrape_val: ScrapeMode | None = None
        excl_val: list[str] | None = None
        if base_task.search.enabled:
            max_tools_val = int(
                st.number_input(
                    "Max search tools", min_value=0, max_value=8,
                    value=int(eff_task.search.max_search_tools), step=1, key=f"{kp}_max_s",
                )
            )
            ps_opts = [m.value for m in PaidSearchMode]
            paid_search_val = PaidSearchMode(
                st.selectbox(
                    "Paid search", options=ps_opts,
                    index=ps_opts.index(eff_task.search.paid_search.value), key=f"{kp}_ps",
                )
            )
            sc_opts = [m.value for m in ScrapeMode]
            scrape_val = ScrapeMode(
                st.selectbox(
                    "Scrape", options=sc_opts,
                    index=sc_opts.index(eff_task.search.scrape_mode.value), key=f"{kp}_scrape",
                )
            )
            all_tool_ids = sorted(t.id for t in tools if is_search_capable(t) or is_extractor_capable(t))
            excl_val = st.multiselect(
                "Excluded tools",
                options=all_tool_ids,
                default=[tid for tid in eff_task.search.excluded_tools if tid in all_tool_ids],
                key=f"{kp}_excl",
            )
        if st.button("Save", type="primary", key=f"{kp}_save", width="stretch"):
            base_think = base_task.paid_thinking_level or base_task.thinking_level
            ovr = TaskOverrideSpec(
                paid_execution_mode=(
                    ExecutionMode(mode_val)
                    if (mode_val is not None and mode_val != base_task.paid_execution_mode.value)
                    else None
                ),
                thinking_level=think_val if think_val != base_think else None,
                max_search_tools=max_tools_val if (max_tools_val is not None and max_tools_val != base_task.search.max_search_tools) else None,
                paid_search=paid_search_val if (paid_search_val is not None and paid_search_val != base_task.search.paid_search) else None,
                scrape_mode=scrape_val if (scrape_val is not None and scrape_val != base_task.search.scrape_mode) else None,
                excluded_tools=excl_val if (excl_val is not None and sorted(excl_val) != sorted(base_task.search.excluded_tools)) else None,
            )
            brain.set_task_override(app_id, base_task.task_id, None if ovr.is_empty() else ovr)
            invalidate_ai_ui_cache()
            st.rerun()
        if is_customized and st.button("Reset to default", key=f"{kp}_reset", width="stretch"):
            brain.set_task_override(app_id, base_task.task_id, None)
            invalidate_ai_ui_cache()
            st.rerun()


def render_app_profile_expander(
    brain: AIWebsearchBrain,
    profile: AppProfileSpec,
    *,
    models: list[AIModelSpec],
    tools: list[ToolSpec],
    sequences: dict[BrainTier, TierSequenceConfig],
    latest_brain_version: str,
    is_admin: bool,
    configured_envs: frozenset[str] | None = None,
) -> None:
    """Renders a registered app's task sequences, version status, and admin overrides."""
    latest_ref = latest_brain_version or BRAIN_VERSION
    badge, v_status = _format_app_badge(profile, latest_ref)
    has_custom = any(not ovr.is_empty() for ovr in profile.overrides.values())
    custom_tag = " · Customized" if has_custom else ""
    app_title = profile.display_name or profile.app_id
    task_word = "Task" if len(profile.tasks) == 1 else "Tasks"
    exp_label = f"{profile.icon or '🤖'} {app_title} · {len(profile.tasks)} {task_word} · {badge}{custom_tag}"
    models_map = {m.id: m for m in models}

    with st.expander(exp_label, expanded=False):
        if profile.is_builtin:
            meta_parts = [p for p in (profile.description, f"Built-in v{profile.app_version or BRAIN_VERSION}") if p]
        else:
            meta_parts = [p for p in (profile.description, f"App v{profile.app_version}" if profile.app_version else "") if p]
            if profile.installed_brain_version and v_status is not None:
                meta_parts.append(format_version_caption(v_status))
        if profile.last_seen_at:
            meta_parts.append(f"Last seen: {profile.last_seen_at}")
        if meta_parts:
            st.caption(" · ".join(meta_parts))
        stale_warn = (
            build_stale_version_warning(v_status)
            if (not profile.is_builtin and profile.installed_brain_version and v_status is not None)
            else None
        )
        if stale_warn:
            st.warning(stale_warn)

        for base_task in profile.tasks:
            eff_task = profile.effective_task(base_task.task_id) or base_task
            is_cust = base_task.task_id in profile.overrides and not profile.overrides[base_task.task_id].is_empty()
            free_plan = resolve_task_plan(
                models,
                tools,
                sequences,
                eff_task,
                BrainTier.FREE,
                paid_allowed=False,
                configured_envs=configured_envs,
            )
            paid_plan = resolve_task_plan(
                models,
                tools,
                sequences,
                eff_task,
                BrainTier.PAID,
                paid_allowed=True,
                configured_envs=configured_envs,
            )
            card_html = _build_task_card_html(
                eff_task, free_plan, paid_plan, models_map=models_map, is_customized=is_cust
            )
            st.markdown(card_html, unsafe_allow_html=True)
            if is_admin:
                _render_task_config_popover(
                    brain, profile.app_id, base_task, eff_task, paid_plan, tools=tools, is_customized=is_cust
                )

        if is_admin and not profile.is_builtin:
            with st.popover("🗑️ Remove app profile", width="stretch"):
                st.caption(f"Remove registered profile for '{app_title}'? It re-registers automatically on next connect.")
                if st.button("Confirm removal", key=f"ai_app_del_{profile.app_id}", width="stretch"):
                    brain.delete_app_profile(profile.app_id)
                    invalidate_ai_ui_cache()
                    st.rerun()

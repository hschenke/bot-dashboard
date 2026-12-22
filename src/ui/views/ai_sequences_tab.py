"""AI-Brain Tab 1 (Sequencing): App-specific task sequences and Default Fallback."""

from __future__ import annotations

import html

import streamlit as st
from ai_brain import (
    BRAIN_VERSION,
    AIModelSpec,
    AIWebsearchBrain,
    AppProfileSpec,
    BrainTier,
    ProbeStatus,
    SecretStatusEntry,
    TierSequenceConfig,
    ToolSpec,
    estimate_dual_query_cost_usd,
    format_cost_per_query,
    resolve_thinking_level,
)

from src.ui.views.ai_app_sequence_card import (
    render_app_profile_expander,
    render_inline_tool_chain,
    render_slot_box,
)

_STATUS_BADGES: dict[ProbeStatus, str] = {
    ProbeStatus.OK: "🟢 OK",
    ProbeStatus.QUOTA_LIMITED: "🟠 Quota 429",
    ProbeStatus.AUTH_MISSING: "🔑 Missing Key",
    ProbeStatus.BLOCKED: "🔴 Blocked",
    ProbeStatus.ERROR: "🔴 Error",
    ProbeStatus.UNTESTED: "⚪ Untested",
}

_TIER_TITLES: dict[BrainTier, tuple[str, str]] = {
    BrainTier.FREE: (
        "🌱 Free",
        "Free-Only ($0) · Best free model first with automatic sequencing fallback",
    ),
    BrainTier.PAID: (
        "💰 Paid",
        "Parallel: Best Free + Best Value Paid → Smart-Merge (Multi-Source Search & Scrape · Fallback: Free)",
    ),
}

_SLOT_TITLES: dict[BrainTier, tuple[str, str]] = {
    BrainTier.FREE: ("🌱 Free-Sequenz ($0 · Best → Fallback)", ""),
    BrainTier.PAID: ("🌱 Slot 1 · Bestes Free ($0)", "💰 Slot 2 · Bestes P/L Paid"),
}


def format_probe_badge(status: ProbeStatus, *, enabled: bool = True) -> str:
    """Returns concise English status badge for models, tools, and benchmark entries."""
    if not enabled:
        return "⛔ Disabled"
    return _STATUS_BADGES.get(status, f"⚪ {status.value}")


def _thinking_hint(
    model_id: str,
    models_map: dict[str, AIModelSpec],
    tier: BrainTier,
    *,
    allow_paid: bool,
    merge: bool = False,
) -> str:
    spec = models_map.get(model_id)
    if spec is None:
        return ""
    parts: list[str] = []
    if allow_paid:
        parts.append(f"{format_cost_per_query(spec)}/Abfrage")
    lvl = resolve_thinking_level(spec, tier, allow_paid=allow_paid, merge=merge)
    if lvl:
        parts.append(f"thinking: {lvl}")
    return " · ".join(parts)


def _render_fallback_tier_card(
    seq: TierSequenceConfig,
    *,
    models_map: dict[str, AIModelSpec],
    valid_model_ids: set[str] | None = None,
    valid_tool_ids: set[str] | None = None,
) -> None:
    title, subtitle = _TIER_TITLES[seq.tier]
    s_ids = [t for t in seq.search_tool_sequence if valid_tool_ids is None or t in valid_tool_ids]
    e_ids = [t for t in seq.extractor_tool_sequence if valid_tool_ids is None or t in valid_tool_ids]
    s1_raw = seq.slot1_model_sequence or seq.model_sequence
    s1_ids = [m for m in s1_raw if valid_model_ids is None or m in valid_model_ids]
    s1_top = s1_ids[0] if s1_ids else "Heuristik"
    scrape_pages = seq.max_pages_to_scrape if seq.enable_page_scraping else 0

    st.markdown(f"**{title}**")
    st.caption(subtitle)
    s1_label, s2_label = _SLOT_TITLES[seq.tier]
    s1_hint = _thinking_hint(s1_top, models_map, seq.tier, allow_paid=False)

    if seq.tier == BrainTier.FREE:
        st.markdown(
            render_slot_box(s1_label, s1_ids, uses_paid=False, hint=s1_hint, models_map=models_map),
            unsafe_allow_html=True,
        )
        tools_bar = (
            '<div class="ai-seq-merge-bar">'
            "<b>🌱 Kosten:</b> $0/Abfrage (strikt Free-Only) · "
            f"<b>🔧 Tools (Free):</b> Suche ({seq.max_search_tools}): "
            f"{render_inline_tool_chain(s_ids, max_visible=4)} · "
            f"Scrape ({scrape_pages}p): {render_inline_tool_chain(e_ids, max_visible=3)}"
            "</div>"
        )
        st.markdown(tools_bar, unsafe_allow_html=True)
    else:
        s2_raw = seq.slot2_model_sequence or seq.paid_model_sequence or seq.model_sequence
        mg_raw = seq.merge_model_sequence or s2_raw or s1_raw
        s2_ids = [m for m in s2_raw if valid_model_ids is None or m in valid_model_ids]
        mg_ids = [m for m in mg_raw if valid_model_ids is None or m in valid_model_ids]
        s2_top = s2_ids[0] if s2_ids else s1_top
        mg_top = mg_ids[0] if mg_ids else s2_top

        s1_spec, s2_spec, mg_spec = models_map.get(s1_top), models_map.get(s2_top), models_map.get(mg_top)
        merge_uses_paid = mg_spec is not None and not mg_spec.is_free
        est_cost = estimate_dual_query_cost_usd(
            s1_spec, s2_spec, mg_spec,
            slot1_paid=seq.slot1_uses_paid, slot2_paid=seq.slot2_uses_paid, merger_paid=merge_uses_paid,
        )
        s2_hint = _thinking_hint(s2_top, models_map, seq.tier, allow_paid=seq.slot2_uses_paid)
        slot1_box = render_slot_box(s1_label, s1_ids, uses_paid=seq.slot1_uses_paid, hint=s1_hint, models_map=models_map)
        slot2_box = render_slot_box(s2_label, s2_ids, uses_paid=seq.slot2_uses_paid, hint=s2_hint, models_map=models_map)
        st.markdown(f'<div class="ai-seq-grid">{slot1_box}{slot2_box}</div>', unsafe_allow_html=True)

        mg_hint = _thinking_hint(mg_top, models_map, seq.tier, allow_paid=merge_uses_paid, merge=True)
        mg_hint_txt = f" ({html.escape(mg_hint)})" if mg_hint else ""
        merge_bar = (
            '<div class="ai-seq-merge-bar">'
            f"<b>🔀 Merge:</b> {html.escape(mg_top)}{mg_hint_txt} · "
            f"~${est_cost:.4f}/Abfrage · "
            "<span>Ohne Paid-Key: nur Slot 1 ($0)</span><br/>"
            f"<b>🔧 Tools (Free-First):</b> Suche ({seq.max_search_tools}): "
            f"{render_inline_tool_chain(s_ids, max_visible=4)} · "
            f"Scrape ({scrape_pages}p): {render_inline_tool_chain(e_ids, max_visible=3)}"
            "</div>"
        )
        st.markdown(merge_bar, unsafe_allow_html=True)

    if seq.optimization_rationale:
        st.caption(seq.optimization_rationale)


def render_sequences_tab(
    brain: AIWebsearchBrain,
    is_admin: bool,
    *,
    models: list[AIModelSpec] | None = None,
    tools: list[ToolSpec] | None = None,
    sequences: dict[BrainTier, TierSequenceConfig] | None = None,
    app_profiles: list[AppProfileSpec] | None = None,
    latest_brain_version: str = "",
    secret_statuses: list[SecretStatusEntry] | None = None,
) -> None:
    """Renders registered per-app task sequences and the global Default Fallback."""
    seqs = sequences if sequences is not None else brain.list_sequences()
    resolved_models = models if models is not None else brain.list_models()
    resolved_tools = tools if tools is not None else brain.list_tools()
    resolved_profiles = app_profiles if app_profiles is not None else brain.list_app_profiles()
    configured_envs: frozenset[str] | None = (
        frozenset(s.env_name for s in secret_statuses if s.is_configured) or None
        if secret_statuses
        else None
    )
    models_map = {m.id: m for m in resolved_models}
    valid_m_ids = set(models_map)
    valid_t_ids = {t.id for t in resolved_tools}

    st.caption(
        f"🤖 Automatisch optimiert via **Sync & Optimize** · AI-Brain `v{latest_brain_version or BRAIN_VERSION}` · "
        "**+N ▾** zeigt weitere Fallbacks."
    )
    if resolved_profiles:
        for profile in resolved_profiles:
            render_app_profile_expander(
                brain,
                profile,
                models=resolved_models,
                tools=resolved_tools,
                sequences=seqs,
                latest_brain_version=latest_brain_version or BRAIN_VERSION,
                is_admin=is_admin,
                configured_envs=configured_envs,
            )
    else:
        st.info(
            "No apps have registered task profiles yet. Apps running AI-Brain v0.45.0+ register automatically on connect."
        )

    with st.expander("⚙️ Default Fallback", expanded=not bool(resolved_profiles)):
        st.caption("Used automatically for calls without a registered app task profile.")
        for tier in (BrainTier.FREE, BrainTier.PAID):
            _render_fallback_tier_card(
                seqs[tier],
                models_map=models_map,
                valid_model_ids=valid_m_ids,
                valid_tool_ids=valid_t_ids,
            )

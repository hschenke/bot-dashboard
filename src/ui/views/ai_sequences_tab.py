"""AI-Brain Tab 1 (Sequencing): Free ($0) vs Paid Power Sequenzen für Fast, Standard & Deep + Editor."""

from __future__ import annotations

import html

import streamlit as st
from ai_brain import (
    AIModelSpec,
    AIWebsearchBrain,
    BrainTier,
    ProbeStatus,
    TierSequenceConfig,
    ToolSpec,
    estimate_blended_cost_per_1m,
    resolve_thinking_level,
)

from src.ui.views.ai_task_overlay import invalidate_ai_ui_cache

_STATUS_BADGES: dict[ProbeStatus, str] = {
    ProbeStatus.OK: "🟢 OK",
    ProbeStatus.QUOTA_LIMITED: "🟠 Quota 429",
    ProbeStatus.AUTH_MISSING: "🔑 Missing Key",
    ProbeStatus.BLOCKED: "🔴 Blocked",
    ProbeStatus.ERROR: "🔴 Error",
    ProbeStatus.UNTESTED: "⚪ Untested",
}

_TIER_TITLES: dict[BrainTier, tuple[str, str]] = {
    BrainTier.FAST: ("⚡ Fast", "Ultra-schnell für Alerts, Checks & Routing"),
    BrainTier.STANDARD: ("⚖️ Standard", "Multi-Source-Suche, Scraping & analytische Synthese"),
    BrainTier.DEEP: ("🔬 Deep", "Maximale Tiefe: Multi-Round-Recherche, Volltext & Frontier-Reasoning"),
}


def format_probe_badge(status: ProbeStatus, *, enabled: bool = True) -> str:
    """Liefert kurzes englisches Status-Badge für Modelle, Tools & Benchmark-Einträge."""
    if not enabled:
        return "⛔ Disabled"
    return _STATUS_BADGES.get(status, f"⚪ {status.value}")


def _set_feedback(level: str, message: str) -> None:
    st.session_state["ai_brain_feedback"] = {"level": level, "message": message}


def _render_pills_html(items: list[str], *, primary_cls: str, max_items: int = 4) -> str:
    if not items:
        return '<span class="ai-seq-pill">–</span>'
    pills = []
    for idx, item in enumerate(items[:max_items]):
        cls = f"ai-seq-pill {primary_cls}" if idx == 0 else "ai-seq-pill"
        prefix = f"#{idx + 1} " if idx < 3 else ""
        pills.append(f'<span class="{cls}">{html.escape(prefix + item)}</span>')
    if len(items) > max_items:
        pills.append(f'<span class="ai-seq-pill">+{len(items) - max_items}</span>')
    return "".join(pills)


def _thinking_hint(model_id: str, models_map: dict[str, AIModelSpec], tier: BrainTier, *, allow_paid: bool) -> str:
    spec = models_map.get(model_id)
    if spec is None:
        return ""
    parts: list[str] = []
    if allow_paid:
        cost = estimate_blended_cost_per_1m(spec)
        parts.append(f"~${cost:.2f}/1M")
    lvl = resolve_thinking_level(spec, tier, allow_paid=allow_paid)
    if lvl:
        parts.append(f"thinking: {lvl}")
    return " · ".join(parts)


def _render_sequence_card(
    seq: TierSequenceConfig,
    *,
    models_map: dict[str, AIModelSpec],
    valid_model_ids: set[str] | None = None,
    valid_tool_ids: set[str] | None = None,
) -> None:
    title, subtitle = _TIER_TITLES[seq.tier]
    lock_badge = " · 🔒 Manual" if seq.manual_override else " · 🤖 Auto"
    s_ids = [t for t in seq.search_tool_sequence if valid_tool_ids is None or t in valid_tool_ids]
    e_ids = [t for t in seq.extractor_tool_sequence if valid_tool_ids is None or t in valid_tool_ids]
    m_ids = [m for m in seq.model_sequence if valid_model_ids is None or m in valid_model_ids]
    ps_ids = [t for t in (seq.paid_search_tool_sequence or seq.search_tool_sequence) if valid_tool_ids is None or t in valid_tool_ids]
    pe_ids = [t for t in (seq.paid_extractor_tool_sequence or seq.extractor_tool_sequence) if valid_tool_ids is None or t in valid_tool_ids]
    pm_ids = [m for m in (seq.paid_model_sequence or seq.model_sequence) if valid_model_ids is None or m in valid_model_ids]

    free_top = m_ids[0] if m_ids else "Heuristik"
    paid_top = pm_ids[0] if pm_ids else free_top
    paid_spec = models_map.get(paid_top)
    paid_cost_tag = f" (~${estimate_blended_cost_per_1m(paid_spec):.2f}/1M)" if paid_spec is not None else ""
    header_preview = (
        f"{free_top} → 💳 {paid_top}{paid_cost_tag}"
        if paid_top != free_top
        else f"{free_top} / 💳{paid_cost_tag}"
    )

    with st.expander(f"{title}{lock_badge} · {header_preview}", expanded=False):
        st.caption(subtitle)
        free_think = _thinking_hint(free_top, models_map, seq.tier, allow_paid=False)
        paid_think = _thinking_hint(paid_top, models_map, seq.tier, allow_paid=True)
        paid_extra = " · Multi-Round + Grounding" if seq.tier == BrainTier.DEEP else (" · +Grounding" if seq.tier == BrainTier.STANDARD else "")

        free_box = (
            '<div class="ai-seq-box">'
            f'<div class="ai-seq-head"><span>🆓 Free ($0)</span><span>{html.escape(free_think)}</span></div>'
            f'<div class="ai-seq-pills">{_render_pills_html(m_ids, primary_cls="ai-seq-pill--primary")}</div>'
            f'<div class="ai-seq-meta"><b>Suche ({seq.max_search_tools}):</b> {html.escape(" → ".join(s_ids[:5]) or "–")}<br/>'
            f'<b>Scrape ({seq.max_pages_to_scrape if seq.enable_page_scraping else 0}p):</b> {html.escape(" → ".join(e_ids[:3]) or "–")}</div>'
            "</div>"
        )
        paid_pages = (seq.max_pages_to_scrape + (1 if seq.tier != BrainTier.FAST else 0)) if seq.enable_page_scraping else 0
        paid_box = (
            '<div class="ai-seq-box ai-seq-box--paid">'
            f'<div class="ai-seq-head"><span>💳 Paid Best-P/L</span><span>{html.escape(paid_think)}</span></div>'
            f'<div class="ai-seq-pills">{_render_pills_html(pm_ids, primary_cls="ai-seq-pill--paid")}</div>'
            f'<div class="ai-seq-meta"><b>Suche ({seq.max_search_tools}):</b> {html.escape(" → ".join(ps_ids[:5]) or "–")}<br/>'
            f'<b>Scrape ({paid_pages}p{html.escape(paid_extra)}):</b> {html.escape(" → ".join(pe_ids[:3]) or "–")}</div>'
            "</div>"
        )
        st.markdown(f'<div class="ai-seq-grid">{free_box}{paid_box}</div>', unsafe_allow_html=True)
        if seq.optimization_rationale:
            st.caption(seq.optimization_rationale)


def _render_sequence_editor(
    brain: AIWebsearchBrain,
    seqs: dict[BrainTier, TierSequenceConfig],
    *,
    models: list[AIModelSpec],
    tools: list[ToolSpec],
) -> None:
    all_tool_ids = [t.id for t in tools]
    all_model_ids = [m.id for m in models]

    with st.expander("✏️ Sequenz manuell anpassen (Free & Paid)", expanded=False):
        tier_choice = st.selectbox(
            "Stufe wählen",
            options=[BrainTier.FAST, BrainTier.STANDARD, BrainTier.DEEP],
            format_func=lambda t: t.value.capitalize(),
            key="ai_seq_editor_tier",
        )
        cur = seqs[tier_choice]
        with st.form(f"ai_sequence_editor_form_{tier_choice.value}"):
            raw_search = st.text_input(
                "Such-Tool-Reihenfolge (kommagetrennt)",
                value=", ".join(cur.search_tool_sequence),
                help=f"Verfügbare Tools: {', '.join(all_tool_ids)}",
            )
            raw_ext = st.text_input(
                "Extraktor-Reihenfolge (kommagetrennt)",
                value=", ".join(cur.extractor_tool_sequence),
            )
            raw_models = st.text_input(
                "Modell-Reihenfolge Free (kommagetrennt)",
                value=", ".join(cur.model_sequence),
                help=f"Verfügbare Modelle: {', '.join(all_model_ids)}",
            )
            raw_paid_models = st.text_input(
                "Modell-Reihenfolge Paid Best-P/L (kommagetrennt)",
                value=", ".join(cur.paid_model_sequence or cur.model_sequence),
                help="Wird bei allow_paid=True nach Preis-Leistungs-Optimum genutzt (z. B. gemini-3.8-flash, gemini-4-hydrogen, gemini-4-neon, gemini-4-carbon).",
            )
            raw_paid_search = st.text_input(
                "Such-Tools Paid Best-P/L (kommagetrennt)",
                value=", ".join(cur.paid_search_tool_sequence or cur.search_tool_sequence),
            )
            c1, c2, c3 = st.columns(3, vertical_alignment="bottom")
            with c1:
                max_tools = st.number_input("Max Such-Tools", min_value=1, max_value=25, value=cur.max_search_tools)
            with c2:
                max_pages = st.number_input("Max Scrape-Seiten", min_value=0, max_value=10, value=cur.max_pages_to_scrape)
            with c3:
                manual_lock = st.checkbox("Manuelle Sperre (Auto überschreibt nicht)", value=cur.manual_override)
            c4, c5 = st.columns(2)
            with c4:
                scrape_on = st.checkbox("Seiten-Scraping aktiv", value=cur.enable_page_scraping)
            with c5:
                deep_agent_on = st.checkbox("Paid Deep Agent aktiv", value=cur.paid_use_deep_agent)
            submitted = st.form_submit_button("💾 Sequenz speichern", width="stretch")

        if submitted:
            s_list = [x.strip() for x in raw_search.split(",") if x.strip() in all_tool_ids]
            e_list = [x.strip() for x in raw_ext.split(",") if x.strip() in all_tool_ids]
            m_list = [x.strip() for x in raw_models.split(",") if x.strip() in all_model_ids]
            pm_list = [x.strip() for x in raw_paid_models.split(",") if x.strip() in all_model_ids]
            ps_list = [x.strip() for x in raw_paid_search.split(",") if x.strip() in all_tool_ids]
            updated = cur.model_copy(
                update={
                    "search_tool_sequence": s_list,
                    "extractor_tool_sequence": e_list,
                    "model_sequence": m_list,
                    "paid_model_sequence": pm_list or m_list,
                    "paid_search_tool_sequence": ps_list or s_list,
                    "max_search_tools": int(max_tools),
                    "enable_page_scraping": bool(scrape_on),
                    "max_pages_to_scrape": int(max_pages),
                    "paid_use_deep_agent": bool(deep_agent_on),
                    "manual_override": bool(manual_lock),
                    "optimization_rationale": "Manuell über AI-Brain angepasst.",
                }
            )
            brain.update_sequence(updated)
            invalidate_ai_ui_cache()
            _set_feedback("success", f"Sequenz für Stufe '{tier_choice.value.capitalize()}' gespeichert.")
            st.rerun()


def render_sequences_tab(
    brain: AIWebsearchBrain,
    is_admin: bool,
    *,
    models: list[AIModelSpec] | None = None,
    tools: list[ToolSpec] | None = None,
    sequences: dict[BrainTier, TierSequenceConfig] | None = None,
) -> None:
    """Rendert Fast/Standard/Deep-Sequenzen mit Free-vs-Paid-Vergleichskarten & Editor."""
    seqs = sequences if sequences is not None else brain.list_sequences()
    resolved_models = models if models is not None else brain.list_models()
    resolved_tools = tools if tools is not None else brain.list_tools()
    models_map = {m.id: m for m in resolved_models}
    valid_m_ids = set(models_map)
    valid_t_ids = {t.id for t in resolved_tools}

    for tier in (BrainTier.FAST, BrainTier.STANDARD, BrainTier.DEEP):
        _render_sequence_card(
            seqs[tier],
            models_map=models_map,
            valid_model_ids=valid_m_ids,
            valid_tool_ids=valid_t_ids,
        )

    if is_admin:
        _render_sequence_editor(
            brain,
            seqs,
            models=resolved_models,
            tools=resolved_tools,
        )

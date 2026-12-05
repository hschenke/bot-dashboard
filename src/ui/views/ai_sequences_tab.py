"""AI-Brain Tab 1 (Sequencing): Automatische Free ($0) vs Paid Best-P/L Sequenzen mit aufklappbaren Details."""

from __future__ import annotations

import html

import streamlit as st
from ai_brain import (
    VIDEO_QUOTA_COOLDOWN_SECONDS,
    AIModelSpec,
    AIWebsearchBrain,
    BrainTier,
    ProbeStatus,
    TierSequenceConfig,
    ToolSpec,
    format_cost_per_query,
    preview_video_sequences,
    resolve_thinking_level,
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
    BrainTier.FAST: ("⚡ Fast", "Ultra-schnell für Alerts, Checks & Routing"),
    BrainTier.STANDARD: ("⚖️ Standard", "Multi-Source-Suche, Scraping & analytische Synthese"),
    BrainTier.DEEP: ("🔬 Deep", "Maximale Tiefe: Multi-Round-Recherche, Volltext & Frontier-Reasoning"),
}


def format_probe_badge(status: ProbeStatus, *, enabled: bool = True) -> str:
    """Liefert kurzes englisches Status-Badge für Modelle, Tools & Benchmark-Einträge."""
    if not enabled:
        return "⛔ Disabled"
    return _STATUS_BADGES.get(status, f"⚪ {status.value}")


def _render_pills_html(
    items: list[str],
    *,
    primary_cls: str,
    models_map: dict[str, AIModelSpec],
    allow_paid: bool,
    max_items: int = 4,
) -> str:
    if not items:
        return '<span class="ai-seq-pill">–</span>'

    def _pill(idx: int, item: str, *, show_cost: bool = False) -> str:
        cls = f"ai-seq-pill {primary_cls}" if idx == 0 else "ai-seq-pill"
        label = f"#{idx + 1} {item}"
        if show_cost and allow_paid and item in models_map:
            label += f" ({format_cost_per_query(models_map[item])})"
        return f'<span class="{cls}">{html.escape(label)}</span>'

    visible = [_pill(idx, item) for idx, item in enumerate(items[:max_items])]
    if len(items) > max_items:
        hidden = items[max_items:]
        extra_pills = "".join(_pill(idx, item, show_cost=True) for idx, item in enumerate(hidden, start=max_items))
        visible.append(
            '<details class="ai-seq-more">'
            f'<summary class="ai-seq-pill ai-seq-pill--more" title="Alle weiteren Fallback-Modelle anzeigen">+{len(hidden)} ▾</summary>'
            f'<div class="ai-seq-more-list">{extra_pills}</div>'
            "</details>"
        )
    return "".join(visible)


def _render_inline_tool_chain(items: list[str], *, max_visible: int) -> str:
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
        f'<summary title="Alle weiteren Tools anzeigen">+{len(rest)} ▾</summary>'
        f"<span> → {tail}</span>"
        "</details>"
    )


def _thinking_hint(
    model_id: str,
    models_map: dict[str, AIModelSpec],
    tier: BrainTier,
    *,
    allow_paid: bool,
    structured: bool = False,
    video: bool = False,
) -> str:
    spec = models_map.get(model_id)
    if spec is None:
        return ""
    parts: list[str] = []
    if allow_paid:
        parts.append(f"{format_cost_per_query(spec)}/Abfrage")
    lvl = resolve_thinking_level(
        spec, tier, allow_paid=allow_paid, structured=structured, video=video
    )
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
    s_ids = [t for t in seq.search_tool_sequence if valid_tool_ids is None or t in valid_tool_ids]
    e_ids = [t for t in seq.extractor_tool_sequence if valid_tool_ids is None or t in valid_tool_ids]
    m_ids = [m for m in seq.model_sequence if valid_model_ids is None or m in valid_model_ids]
    ps_ids = [t for t in (seq.paid_search_tool_sequence or seq.search_tool_sequence) if valid_tool_ids is None or t in valid_tool_ids]
    pe_ids = [t for t in (seq.paid_extractor_tool_sequence or seq.extractor_tool_sequence) if valid_tool_ids is None or t in valid_tool_ids]
    pm_ids = [m for m in (seq.paid_model_sequence or seq.model_sequence) if valid_model_ids is None or m in valid_model_ids]

    free_top = m_ids[0] if m_ids else "Heuristik"
    paid_top = pm_ids[0] if pm_ids else free_top
    paid_spec = models_map.get(paid_top)
    paid_cost_tag = f" ({format_cost_per_query(paid_spec)}/Abfrage)" if paid_spec is not None else ""
    header_preview = (
        f"{free_top} → 💰 {paid_top}{paid_cost_tag}"
        if paid_top != free_top
        else f"{free_top} / 💰{paid_cost_tag}"
    )

    with st.expander(f"{title} · {header_preview}", expanded=False):
        st.caption(subtitle)
        free_think = _thinking_hint(free_top, models_map, seq.tier, allow_paid=False)
        paid_think = _thinking_hint(paid_top, models_map, seq.tier, allow_paid=True)
        paid_extra = " · Multi-Round + Grounding" if seq.tier == BrainTier.DEEP else (" · +Grounding" if seq.tier == BrainTier.STANDARD else "")

        free_box = (
            '<div class="ai-seq-box">'
            f'<div class="ai-seq-head"><span>🌱 Free ($0)</span><span>{html.escape(free_think)}</span></div>'
            f'<div class="ai-seq-pills">{_render_pills_html(m_ids, primary_cls="ai-seq-pill--primary", models_map=models_map, allow_paid=False)}</div>'
            f'<div class="ai-seq-meta"><b>Suche ({seq.max_search_tools}):</b> {_render_inline_tool_chain(s_ids, max_visible=5)}<br/>'
            f'<b>Scrape ({seq.max_pages_to_scrape if seq.enable_page_scraping else 0}p):</b> {_render_inline_tool_chain(e_ids, max_visible=3)}</div>'
            "</div>"
        )
        paid_pages = (seq.max_pages_to_scrape + (1 if seq.tier != BrainTier.FAST else 0)) if seq.enable_page_scraping else 0
        paid_box = (
            '<div class="ai-seq-box ai-seq-box--paid">'
            f'<div class="ai-seq-head"><span>💰 Paid Best-P/L</span><span>{html.escape(paid_think)}</span></div>'
            f'<div class="ai-seq-pills">{_render_pills_html(pm_ids, primary_cls="ai-seq-pill--paid", models_map=models_map, allow_paid=True)}</div>'
            f'<div class="ai-seq-meta"><b>Suche ({seq.max_search_tools}):</b> {_render_inline_tool_chain(ps_ids, max_visible=5)}<br/>'
            f'<b>Scrape ({paid_pages}p{html.escape(paid_extra)}):</b> {_render_inline_tool_chain(pe_ids, max_visible=3)}</div>'
            "</div>"
        )
        st.markdown(f'<div class="ai-seq-grid">{free_box}{paid_box}</div>', unsafe_allow_html=True)
        if seq.optimization_rationale:
            st.caption(seq.optimization_rationale)


def _render_video_sequence_expander(
    models: list[AIModelSpec],
    sequences: dict[BrainTier, TierSequenceConfig],
    models_map: dict[str, AIModelSpec],
) -> None:
    """Rendert die dedizierte Video-Sequencing-Übersicht (Free/Paid-Priorität, Cooldown & Thinking)."""
    video_seqs = preview_video_sequences(models, sequences)
    std_free = [m.id for m in video_seqs[BrainTier.STANDARD][0]]
    deep_paid = [m.id for m in video_seqs[BrainTier.DEEP][1]]
    free_top = std_free[0] if std_free else "–"
    paid_top = deep_paid[0] if deep_paid else free_top
    header_preview = (
        f"{free_top} → 💰 {paid_top} (Deep)"
        if paid_top != free_top
        else f"{free_top}"
    )
    cooldown_min = int(VIDEO_QUOTA_COOLDOWN_SECONDS // 60)

    with st.expander(f"🎬 Video · {header_preview}", expanded=False):
        st.caption(
            f"Multimodale Videoanalyse (Gemini Files API) · {cooldown_min}-Min 429-Cooldown · schlankes Video-Thinking."
        )
        for tier in (BrainTier.FAST, BrainTier.STANDARD, BrainTier.DEEP):
            free_specs, paid_specs = video_seqs[tier]
            free_ids = [m.id for m in free_specs]
            paid_ids = [m.id for m in paid_specs]
            tier_label = _TIER_TITLES[tier][0]
            free_hint = (
                _thinking_hint(free_ids[0], models_map, tier, allow_paid=False, structured=True, video=True)
                if free_ids
                else ""
            )
            paid_hint = (
                _thinking_hint(paid_ids[0], models_map, tier, allow_paid=True, structured=True, video=True)
                if paid_ids
                else ""
            )
            free_box = (
                '<div class="ai-seq-box">'
                f'<div class="ai-seq-head"><span>{html.escape(tier_label)} · 🌱 Free ($0)</span><span>{html.escape(free_hint)}</span></div>'
                f'<div class="ai-seq-pills">{_render_pills_html(free_ids, primary_cls="ai-seq-pill--primary", models_map=models_map, allow_paid=False)}</div>'
                "</div>"
            )
            paid_box = (
                '<div class="ai-seq-box ai-seq-box--paid">'
                f'<div class="ai-seq-head"><span>{html.escape(tier_label)} · 💰 Paid Best-P/L</span><span>{html.escape(paid_hint)}</span></div>'
                f'<div class="ai-seq-pills">{_render_pills_html(paid_ids, primary_cls="ai-seq-pill--paid", models_map=models_map, allow_paid=True)}</div>'
                "</div>"
            )
            st.markdown(f'<div class="ai-seq-grid">{free_box}{paid_box}</div>', unsafe_allow_html=True)


def render_sequences_tab(
    brain: AIWebsearchBrain,
    is_admin: bool,
    *,
    models: list[AIModelSpec] | None = None,
    tools: list[ToolSpec] | None = None,
    sequences: dict[BrainTier, TierSequenceConfig] | None = None,
) -> None:
    """Rendert automatisch optimierte Fast/Standard/Deep-Sequenzen mit aufklappbaren Fallback-Ketten."""
    _ = is_admin
    seqs = sequences if sequences is not None else brain.list_sequences()
    resolved_models = models if models is not None else brain.list_models()
    resolved_tools = tools if tools is not None else brain.list_tools()
    models_map = {m.id: m for m in resolved_models}
    valid_m_ids = set(models_map)
    valid_t_ids = {t.id for t in resolved_tools}

    st.caption("🤖 Automatisch optimiert via **Sync & Optimize** · **+N ▾** zeigt weitere Fallbacks.")
    for tier in (BrainTier.FAST, BrainTier.STANDARD, BrainTier.DEEP):
        _render_sequence_card(
            seqs[tier],
            models_map=models_map,
            valid_model_ids=valid_m_ids,
            valid_tool_ids=valid_t_ids,
        )
    _render_video_sequence_expander(resolved_models, seqs, models_map)

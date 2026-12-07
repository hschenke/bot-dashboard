"""AI-Brain Tab 1 (Sequencing): Hybride Free+Paid Dual-Merge Sequenzen & Multimodale Ketten."""

from __future__ import annotations

import html

import streamlit as st
from ai_brain import (
    VIDEO_QUOTA_COOLDOWN_SECONDS,
    AIModelSpec,
    AIWebsearchBrain,
    BrainTier,
    MediaKind,
    ProbeStatus,
    TierSequenceConfig,
    ToolSpec,
    estimate_dual_query_cost_usd,
    format_cost_per_query,
    preview_media_sequences,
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
    BrainTier.FAST: (
        "⚡ Fast",
        "Parallel: Schnellstes Free + Schnellstes/Günstigstes Paid → Smart-Merge (Fallback: Free)",
    ),
    BrainTier.STANDARD: (
        "⚖️ Standard",
        "Parallel: Bestes Free + Bestes P/L Paid → Smart-Merge (Multi-Source-Suche & Scrape)",
    ),
    BrainTier.DEEP: (
        "🔬 Deep",
        "Parallel: Günstigstes starkes Paid + Bestes Frontier Paid → Smart-Merge (Fallback: 2x Top-Free)",
    ),
}

_SLOT_TITLES: dict[BrainTier, tuple[str, str]] = {
    BrainTier.FAST: ("🌱 Slot 1 · Schnellstes Free ($0)", "💰 Slot 2 · Schnellstes/Günstigstes Paid"),
    BrainTier.STANDARD: ("🌱 Slot 1 · Bestes Free ($0)", "💰 Slot 2 · Bestes P/L Paid"),
    BrainTier.DEEP: ("💰 Slot 1 · Günstigstes starkes Paid", "💰 Slot 2 · Bestes Paid"),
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
        extra_pills = "".join(
            _pill(idx, item, show_cost=True) for idx, item in enumerate(hidden, start=max_items)
        )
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
    media_kind: MediaKind | None = None,
    merge: bool = False,
) -> str:
    spec = models_map.get(model_id)
    if spec is None:
        return ""
    parts: list[str] = []
    if allow_paid:
        parts.append(f"{format_cost_per_query(spec)}/Abfrage")
    lvl = resolve_thinking_level(
        spec,
        tier,
        allow_paid=allow_paid,
        structured=structured,
        video=video,
        media_kind=media_kind,
        merge=merge,
    )
    if lvl:
        parts.append(f"thinking: {lvl}")
    return " · ".join(parts)


def _render_slot_box(
    title: str,
    model_ids: list[str],
    *,
    uses_paid: bool,
    hint: str,
    models_map: dict[str, AIModelSpec],
) -> str:
    box_cls = "ai-seq-box ai-seq-box--paid" if uses_paid else "ai-seq-box"
    pill_cls = "ai-seq-pill--paid" if uses_paid else "ai-seq-pill--primary"
    pills = _render_pills_html(
        model_ids,
        primary_cls=pill_cls,
        models_map=models_map,
        allow_paid=uses_paid,
    )
    return (
        f'<div class="{box_cls}">'
        f'<div class="ai-seq-head"><span>{html.escape(title)}</span><span>{html.escape(hint)}</span></div>'
        f'<div class="ai-seq-pills">{pills}</div>'
        "</div>"
    )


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
    s1_raw = seq.slot1_model_sequence or seq.model_sequence
    s2_raw = seq.slot2_model_sequence or seq.paid_model_sequence or seq.model_sequence
    mg_raw = seq.merge_model_sequence or s2_raw or s1_raw
    s1_ids = [m for m in s1_raw if valid_model_ids is None or m in valid_model_ids]
    s2_ids = [m for m in s2_raw if valid_model_ids is None or m in valid_model_ids]
    mg_ids = [m for m in mg_raw if valid_model_ids is None or m in valid_model_ids]

    s1_top = s1_ids[0] if s1_ids else "Heuristik"
    s2_top = s2_ids[0] if s2_ids else s1_top
    mg_top = mg_ids[0] if mg_ids else s2_top

    s1_spec = models_map.get(s1_top)
    s2_spec = models_map.get(s2_top)
    mg_spec = models_map.get(mg_top)
    merge_uses_paid = seq.tier == BrainTier.DEEP or (mg_spec is not None and not mg_spec.is_free)
    est_cost = estimate_dual_query_cost_usd(
        s1_spec,
        s2_spec,
        mg_spec,
        slot1_paid=seq.slot1_uses_paid,
        slot2_paid=seq.slot2_uses_paid,
        merger_paid=merge_uses_paid,
    )
    header_preview = f"{s1_top} + {s2_top} → 🔀 {mg_top} (~${est_cost:.4f})"

    with st.expander(f"{title} · {header_preview}", expanded=False):
        st.caption(subtitle)
        s1_label, s2_label = _SLOT_TITLES[seq.tier]
        s1_hint = _thinking_hint(s1_top, models_map, seq.tier, allow_paid=seq.slot1_uses_paid)
        s2_hint = _thinking_hint(s2_top, models_map, seq.tier, allow_paid=seq.slot2_uses_paid)
        slot1_box = _render_slot_box(
            s1_label, s1_ids, uses_paid=seq.slot1_uses_paid, hint=s1_hint, models_map=models_map
        )
        slot2_box = _render_slot_box(
            s2_label, s2_ids, uses_paid=seq.slot2_uses_paid, hint=s2_hint, models_map=models_map
        )
        st.markdown(f'<div class="ai-seq-grid">{slot1_box}{slot2_box}</div>', unsafe_allow_html=True)

        mg_hint = _thinking_hint(mg_top, models_map, seq.tier, allow_paid=merge_uses_paid, merge=True)
        mg_hint_txt = f" ({html.escape(mg_hint)})" if mg_hint else ""
        free_fallback_note = (
            "Ohne Paid-Key: 2x Top-Free + Merge ($0)"
            if seq.tier == BrainTier.DEEP
            else "Ohne Paid-Key: nur Slot 1 ($0)"
        )
        scrape_pages = seq.max_pages_to_scrape if seq.enable_page_scraping else 0
        merge_bar = (
            '<div class="ai-seq-merge-bar">'
            f"<b>🔀 Merge:</b> {html.escape(mg_top)}{mg_hint_txt} · "
            f"<span>{html.escape(free_fallback_note)}</span><br/>"
            f"<b>🔧 Tools (Free-First):</b> Suche ({seq.max_search_tools}): "
            f"{_render_inline_tool_chain(s_ids, max_visible=4)} · "
            f"Scrape ({scrape_pages}p): {_render_inline_tool_chain(e_ids, max_visible=3)}"
            "</div>"
        )
        st.markdown(merge_bar, unsafe_allow_html=True)
        if seq.optimization_rationale:
            st.caption(seq.optimization_rationale)


def _render_media_expander(
    *,
    icon: str,
    label: str,
    caption: str,
    media_kind: MediaKind,
    models: list[AIModelSpec],
    sequences: dict[BrainTier, TierSequenceConfig],
    models_map: dict[str, AIModelSpec],
) -> None:
    media_seqs = preview_media_sequences(models, sequences, media_kind=media_kind)
    std_s1 = [m.id for m in media_seqs[BrainTier.STANDARD][0]]
    deep_s2 = [m.id for m in media_seqs[BrainTier.DEEP][1]]
    s1_top = std_s1[0] if std_s1 else "–"
    s2_top = deep_s2[0] if deep_s2 else s1_top
    header_preview = f"{s1_top} + 💰 {s2_top} (Deep)" if s2_top != s1_top else s1_top

    with st.expander(f"{icon} {label} · {header_preview}", expanded=False):
        st.caption(caption)
        for tier in (BrainTier.FAST, BrainTier.STANDARD, BrainTier.DEEP):
            s1_specs, s2_specs = media_seqs[tier]
            s1_ids = [m.id for m in s1_specs]
            s2_ids = [m.id for m in s2_specs]
            s1_paid = tier == BrainTier.DEEP
            s2_paid = True

            if tier == BrainTier.FAST:
                t1_lbl, t2_lbl = "⚡ Fast · 🌱 Free ($0)", "⚡ Fast · 💰 Paid-Fallback"
            elif tier == BrainTier.STANDARD:
                t1_lbl, t2_lbl = "⚖️ Standard · 🌱 Slot 1 Free", "⚖️ Standard · 💰 Slot 2 Paid"
            else:
                t1_lbl, t2_lbl = "🔬 Deep · 💰 Slot 1 Günstiges Paid", "🔬 Deep · 💰 Slot 2 Bestes Paid"

            s1_hint = (
                _thinking_hint(
                    s1_ids[0], models_map, tier, allow_paid=s1_paid, structured=True, media_kind=media_kind
                )
                if s1_ids
                else ""
            )
            s2_hint = (
                _thinking_hint(
                    s2_ids[0], models_map, tier, allow_paid=s2_paid, structured=True, media_kind=media_kind
                )
                if s2_ids
                else ""
            )
            b1 = _render_slot_box(
                t1_lbl, s1_ids, uses_paid=s1_paid, hint=s1_hint, models_map=models_map
            )
            b2 = _render_slot_box(
                t2_lbl, s2_ids, uses_paid=s2_paid, hint=s2_hint, models_map=models_map
            )
            st.markdown(f'<div class="ai-seq-grid">{b1}{b2}</div>', unsafe_allow_html=True)


def _render_media_sequence_expanders(
    models: list[AIModelSpec],
    sequences: dict[BrainTier, TierSequenceConfig],
    models_map: dict[str, AIModelSpec],
) -> None:
    cooldown_min = int(VIDEO_QUOTA_COOLDOWN_SECONDS // 60)
    _render_media_expander(
        icon="🎬",
        label="Video",
        caption=(
            f"Gemini Files API · {cooldown_min}-Min 429-Cooldown · "
            "⚡ Fast: Single Free → Paid-Fallback · ⚖️ Standard & 🔬 Deep: Parallel Dual + Text/JSON-Merge."
        ),
        media_kind=MediaKind.VIDEO,
        models=models,
        sequences=sequences,
        models_map=models_map,
    )
    _render_media_expander(
        icon="🎙️",
        label="Audio",
        caption=(
            "Inline Base64 ≤ 20 MiB / Files API > 20 MiB · ⚡ Fast: Single Free → Paid-Fallback · "
            "⚖️ Standard & 🔬 Deep: Parallel Dual + Text/JSON-Merge · Generierungs-Schnittstelle vorbereitet."
        ),
        media_kind=MediaKind.AUDIO,
        models=models,
        sequences=sequences,
        models_map=models_map,
    )
    _render_media_expander(
        icon="🖼️",
        label="Image",
        caption=(
            "Inline Base64 ≤ 20 MiB / Files API > 20 MiB · ⚡ Fast: Single Free → Paid-Fallback · "
            "⚖️ Standard & 🔬 Deep: Parallel Dual + Text/JSON-Merge · Generierungs-Schnittstelle vorbereitet."
        ),
        media_kind=MediaKind.IMAGE,
        models=models,
        sequences=sequences,
        models_map=models_map,
    )


def render_sequences_tab(
    brain: AIWebsearchBrain,
    is_admin: bool,
    *,
    models: list[AIModelSpec] | None = None,
    tools: list[ToolSpec] | None = None,
    sequences: dict[BrainTier, TierSequenceConfig] | None = None,
) -> None:
    """Rendert automatisch optimierte hybride Fast/Standard/Deep-Sequenzen & Multimodale Ketten."""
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
    _render_media_sequence_expanders(resolved_models, seqs, models_map)

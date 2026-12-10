"""AI-Brain Tab 1 (Sequencing): Free ($0) & Paid (Hybrid Dual-Merge) Sequenzen & Multimodale Ketten."""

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
    BrainTier.FREE: (
        "🌱 Free",
        "Nur kostenfreie Modelle ($0) · Bestes Free-Modell zuerst mit automatischem Sequencing-Fallback",
    ),
    BrainTier.PAID: (
        "💰 Paid",
        "Parallel: Bestes Free + Bestes P/L Paid → Smart-Merge (Multi-Source-Suche & Scrape · Fallback: Free)",
    ),
}

_SLOT_TITLES: dict[BrainTier, tuple[str, str]] = {
    BrainTier.FREE: ("🌱 Free-Sequenz ($0 · Best → Fallback)", ""),
    BrainTier.PAID: ("🌱 Slot 1 · Bestes Free ($0)", "💰 Slot 2 · Bestes P/L Paid"),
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
    s1_ids = [m for m in s1_raw if valid_model_ids is None or m in valid_model_ids]
    s1_top = s1_ids[0] if s1_ids else "Heuristik"
    scrape_pages = seq.max_pages_to_scrape if seq.enable_page_scraping else 0

    with st.expander(title, expanded=False):
        st.caption(subtitle)
        s1_label, s2_label = _SLOT_TITLES[seq.tier]
        s1_hint = _thinking_hint(s1_top, models_map, seq.tier, allow_paid=False)

        if seq.tier == BrainTier.FREE:
            slot1_box = _render_slot_box(
                s1_label, s1_ids, uses_paid=False, hint=s1_hint, models_map=models_map
            )
            st.markdown(slot1_box, unsafe_allow_html=True)
            tools_bar = (
                '<div class="ai-seq-merge-bar">'
                "<b>🌱 Kosten:</b> $0/Abfrage (strikt Free-Only) · "
                f"<b>🔧 Tools (Free):</b> Suche ({seq.max_search_tools}): "
                f"{_render_inline_tool_chain(s_ids, max_visible=4)} · "
                f"Scrape ({scrape_pages}p): {_render_inline_tool_chain(e_ids, max_visible=3)}"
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

            s1_spec = models_map.get(s1_top)
            s2_spec = models_map.get(s2_top)
            mg_spec = models_map.get(mg_top)
            merge_uses_paid = mg_spec is not None and not mg_spec.is_free
            est_cost = estimate_dual_query_cost_usd(
                s1_spec,
                s2_spec,
                mg_spec,
                slot1_paid=seq.slot1_uses_paid,
                slot2_paid=seq.slot2_uses_paid,
                merger_paid=merge_uses_paid,
            )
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
            merge_bar = (
                '<div class="ai-seq-merge-bar">'
                f"<b>🔀 Merge:</b> {html.escape(mg_top)}{mg_hint_txt} · "
                f"~${est_cost:.4f}/Abfrage · "
                "<span>Ohne Paid-Key: nur Slot 1 ($0)</span><br/>"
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

    with st.expander(f"{icon} {label}", expanded=False):
        st.caption(caption)
        free_specs, _ = media_seqs[BrainTier.FREE]
        free_ids = [m.id for m in free_specs]
        free_hint = (
            _thinking_hint(
                free_ids[0],
                models_map,
                BrainTier.FREE,
                allow_paid=False,
                structured=True,
                media_kind=media_kind,
            )
            if free_ids
            else ""
        )
        free_box = _render_slot_box(
            "🌱 Free ($0 · entlang Free-Grundsequenz)",
            free_ids,
            uses_paid=False,
            hint=free_hint,
            models_map=models_map,
        )
        st.markdown(free_box, unsafe_allow_html=True)

        p1_specs, p2_specs = media_seqs[BrainTier.PAID]
        p1_ids = [m.id for m in p1_specs]
        p2_ids = [m.id for m in p2_specs]
        p1_hint = (
            _thinking_hint(
                p1_ids[0],
                models_map,
                BrainTier.PAID,
                allow_paid=False,
                structured=True,
                media_kind=media_kind,
            )
            if p1_ids
            else ""
        )
        p2_hint = (
            _thinking_hint(
                p2_ids[0],
                models_map,
                BrainTier.PAID,
                allow_paid=True,
                structured=True,
                media_kind=media_kind,
            )
            if p2_ids
            else ""
        )
        b1 = _render_slot_box(
            "💰 Paid · 🌱 Slot 1 Free", p1_ids, uses_paid=False, hint=p1_hint, models_map=models_map
        )
        b2 = _render_slot_box(
            "💰 Paid · 💰 Slot 2 Paid", p2_ids, uses_paid=True, hint=p2_hint, models_map=models_map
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
            "🌱 Free: Free-Grundsequenz ($0) · 💰 Paid: Parallel Dual + Text/JSON-Merge."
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
            "Inline Base64 ≤ 20 MiB / Files API > 20 MiB · 🌱 Free: Free-Grundsequenz ($0) · "
            "💰 Paid: Parallel Dual + Text/JSON-Merge · Generierungs-Schnittstelle vorbereitet."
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
            "Inline Base64 ≤ 20 MiB / Files API > 20 MiB · 🌱 Free: Free-Grundsequenz ($0) · "
            "💰 Paid: Parallel Dual + Text/JSON-Merge · Generierungs-Schnittstelle vorbereitet."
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
    """Rendert automatisch optimierte Free- & Paid-Sequenzen sowie multimodale Ketten."""
    _ = is_admin
    seqs = sequences if sequences is not None else brain.list_sequences()
    resolved_models = models if models is not None else brain.list_models()
    resolved_tools = tools if tools is not None else brain.list_tools()
    models_map = {m.id: m for m in resolved_models}
    valid_m_ids = set(models_map)
    valid_t_ids = {t.id for t in resolved_tools}

    st.caption("🤖 Automatisch optimiert via **Sync & Optimize** · **+N ▾** zeigt weitere Fallbacks.")
    for tier in (BrainTier.FREE, BrainTier.PAID):
        _render_sequence_card(
            seqs[tier],
            models_map=models_map,
            valid_model_ids=valid_m_ids,
            valid_tool_ids=valid_t_ids,
        )
    _render_media_sequence_expanders(resolved_models, seqs, models_map)

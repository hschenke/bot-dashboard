"""Stufen-Optimierer: Berechnet die beste Tool- & Modell-Sequenz für Fast, Standard & Deep."""

from __future__ import annotations

import datetime
import math
from collections.abc import Iterable
from typing import Any

from ai_brain.capability import (
    estimate_model_capability,
    is_deliberate_reasoning_model,
    is_fast_class_model,
    is_small_capacity_model,
)
from ai_brain.enums import BrainTier, ProbeStatus, ToolCategory
from ai_brain.models import AIModelSpec, TierSequenceConfig, ToolSpec
from ai_brain.pricing import (
    compute_deep_best_paid_score,
    compute_deep_cheap_paid_score,
    compute_fast_paid_score,
    compute_paid_value_score,
)
from ai_brain.quotas import evaluate_model_quota, evaluate_tool_quota
from ai_brain.tools.registry import is_extractor_capable, is_search_capable

DEFAULT_TEST_QUERY = "Python AI"
DEFAULT_TEST_URL = "https://de.wikipedia.org/wiki/Python_(Programmiersprache)"

_MODEL_SPEED_WEIGHTS: dict[BrainTier, float] = {
    BrainTier.FAST: 0.08,
    BrainTier.STANDARD: 0.04,
    BrainTier.DEEP: 0.02,
}
_PAID_HIGH_PRECISION_SEARCH: frozenset[str] = frozenset(
    {"gemini_google_search", "tavily_search", "serper_search", "firecrawl_search", "gemini_google_maps"}
)
_PAID_HIGH_PRECISION_EXTRACTORS: frozenset[str] = frozenset(
    {"firecrawl_scrape", "jina_reader", "browserbase_fetch"}
)


def compute_speed_score(latency_ms: int, max_ms: int = 6000) -> float:
    """Normiert Antwortzeit auf 0..100 Punkte (schneller = höher)."""
    if latency_ms <= 0:
        return 75.0
    clamped = min(max_ms, max(100, latency_ms))
    return round(100.0 * (1.0 - (clamped - 100) / max(1, max_ms - 100)), 1)


def compute_tool_quality(status: ProbeStatus, latency_ms: int, result_count: int, text_chars: int = 0) -> float:
    """Berechnet einen Gesamt-Qualitätsscore (0..100) aus Speed, Verlässlichkeit & Ertrag."""
    if status == ProbeStatus.AUTH_MISSING:
        return 0.0
    if status in {ProbeStatus.BLOCKED, ProbeStatus.ERROR}:
        return 5.0
    if status == ProbeStatus.QUOTA_LIMITED:
        return 12.0
    if status == ProbeStatus.UNTESTED:
        return 50.0
    speed = compute_speed_score(latency_ms)
    output_pts = min(100.0, (result_count * 18.0) + (min(text_chars, 4000) / 40.0))
    return round(0.45 * speed + 0.55 * max(20.0, output_pts), 1)


def compute_model_quality(model: AIModelSpec, status: ProbeStatus, latency_ms: int) -> float:
    """Berechnet den Modell-Qualitätsscore (0..100) primär aus Modellstärke & Status (+ leichtem Speed-Anteil)."""
    if status == ProbeStatus.AUTH_MISSING:
        return 0.0
    if status in {ProbeStatus.BLOCKED, ProbeStatus.ERROR}:
        return 5.0
    if status == ProbeStatus.QUOTA_LIMITED:
        return 12.0
    cap = estimate_model_capability(model)
    if status == ProbeStatus.UNTESTED:
        return round(max(15.0, min(96.0, cap * 0.85)), 1)
    speed = compute_speed_score(latency_ms, max_ms=8000)
    struct_bonus = 2.0 if model.supports_structured_output else -2.0
    return round(max(15.0, min(100.0, 0.92 * cap + 0.08 * speed + struct_bonus)), 1)


def _is_usable_status(status: ProbeStatus) -> bool:
    return status in {ProbeStatus.OK, ProbeStatus.UNTESTED}


def _score_tool_for_tier(
    tool: ToolSpec,
    tier: BrainTier,
    *,
    usage_state: dict[str, Any] | None = None,
    allow_paid: bool = False,
) -> tuple[int, float]:
    snap = evaluate_tool_quota(tool, usage_state)
    speed = compute_speed_score(tool.last_latency_ms or 1200)
    qual = tool.quality_score or 55.0
    rel = tool.reliability_score or 60.0

    if allow_paid:
        # Paid-Opt-In mit Preis-Leistungs-Blick: Free-Kontingent kostet $0; darüber greift klare Kostenbremse!
        is_precision = tool.id in _PAID_HIGH_PRECISION_SEARCH or tool.id in _PAID_HIGH_PRECISION_EXTRACTORS
        status_rank = 2 if (tool.last_status == ProbeStatus.OK or (is_precision and tool.last_status == ProbeStatus.UNTESTED)) else (
            1 if tool.last_status == ProbeStatus.UNTESTED else 0
        )
        effective_cost_per_1k = 0.0 if snap.is_free_available else max(0.0, float(tool.paid_cost_per_1k or 0.0))
        cost_penalty = min(30.0, 7.0 * math.log2(1.0 + effective_cost_per_1k / 1.5))
        precision_bonus = 22.0 if is_precision else 0.0
        if tool.id == "gemini_google_search":
            precision_bonus += 6.0 if snap.is_free_available else 2.0
        elif tool.id == "serper_search":
            precision_bonus += 5.0
        elif tool.id == "jina_reader":
            precision_bonus += 8.0
        elif tool.id == "firecrawl_scrape":
            precision_bonus += 5.0
        if tier == BrainTier.FAST:
            val = 0.42 * speed + 0.30 * qual + 0.28 * rel + precision_bonus - cost_penalty
        elif tier == BrainTier.STANDARD:
            val = 0.25 * speed + 0.45 * qual + 0.30 * rel + precision_bonus - cost_penalty
        else:
            rich_cat = 8.0 if tool.category in {ToolCategory.ACADEMIC_SEARCH, ToolCategory.COMMUNITY_SEARCH} else 4.0
            val = 0.50 * qual + 0.30 * rel + 0.20 * speed + precision_bonus + rich_cat - (cost_penalty * 0.85)
        return status_rank, val

    budget_score = 100.0 if (snap.is_free and snap.limit == 0) else (20.0 + 80.0 * snap.budget_ratio if snap.is_free_available else 0.0)
    free_pref = 15.0 if snap.is_free_available else 0.0
    status_rank = 2 if tool.last_status == ProbeStatus.OK else 1
    keyfree_bonus = 10.0 if not tool.requires_api_key else 0.0
    if tier == BrainTier.FAST:
        val = 0.48 * speed + 0.22 * rel + 0.15 * qual + 0.15 * budget_score + keyfree_bonus + free_pref
    elif tier == BrainTier.STANDARD:
        val = 0.28 * speed + 0.30 * qual + 0.27 * rel + 0.15 * budget_score + free_pref
    else:
        rich_cat = 10.0 if tool.category in {ToolCategory.ACADEMIC_SEARCH, ToolCategory.COMMUNITY_SEARCH} else 5.0
        val = 0.45 * qual + 0.30 * rel + 0.15 * speed + 0.10 * budget_score + rich_cat + free_pref
    return status_rank, val


def _rank_tools_for_tier(
    tools: list[ToolSpec],
    tier: BrainTier,
    *,
    usage_state: dict[str, Any] | None = None,
    allow_paid: bool = False,
) -> list[ToolSpec]:
    enabled = [t for t in tools if t.enabled]
    if not allow_paid:
        enabled = [t for t in enabled if evaluate_tool_quota(t, usage_state).is_free_available]
    usable = [t for t in enabled if _is_usable_status(t.last_status)]
    if not usable:
        usable = [t for t in enabled if t.last_status != ProbeStatus.AUTH_MISSING]

    sorted_tools = sorted(
        usable,
        key=lambda t: _score_tool_for_tier(t, tier, usage_state=usage_state, allow_paid=allow_paid),
        reverse=True,
    )
    if tier == BrainTier.FAST:
        return sorted_tools

    # Für Standard/Deep zuerst besten Vertreter jeder Kategorie wählen (Paid: nur bei freiem Kontingent AI_GROUNDING zuerst)
    gs_free = any(
        t.id == "gemini_google_search" and evaluate_tool_quota(t, usage_state).is_free_available
        for t in sorted_tools
    )
    cat_order = (
        (
            ToolCategory.AI_GROUNDING,
            ToolCategory.WEB_SEARCH,
            ToolCategory.ACADEMIC_SEARCH,
            ToolCategory.NEWS_SEARCH,
            ToolCategory.COMMUNITY_SEARCH,
        )
        if (allow_paid and gs_free)
        else (
            ToolCategory.WEB_SEARCH,
            ToolCategory.NEWS_SEARCH,
            ToolCategory.ACADEMIC_SEARCH,
            ToolCategory.COMMUNITY_SEARCH,
            ToolCategory.AI_GROUNDING,
        )
    )
    picked: list[ToolSpec] = []
    seen_ids: set[str] = set()
    for cat in cat_order:
        for t in sorted_tools:
            if t.category == cat and t.id not in seen_ids:
                picked.append(t)
                seen_ids.add(t.id)
                break
    for t in sorted_tools:
        if t.id not in seen_ids:
            picked.append(t)
    return picked


def _is_transient_free_error(model: AIModelSpec) -> bool:
    from ai_brain.llm_runner import is_transient_error_text

    return (
        model.is_free
        and model.last_status == ProbeStatus.ERROR
        and is_transient_error_text(model.last_error)
    )


def _is_paid_eligible_model(model: AIModelSpec) -> bool:
    if model.paid_status == ProbeStatus.OK:
        return True
    if _is_usable_status(model.last_status):
        return True
    if model.is_free and model.paid_status != ProbeStatus.ERROR:
        return model.last_status == ProbeStatus.QUOTA_LIMITED or _is_transient_free_error(model)
    return False


def _score_model_for_tier(
    model: AIModelSpec,
    tier: BrainTier,
    *,
    allow_paid: bool,
) -> tuple[int, int, float, float, float]:
    """Ranking: Free = Best→Worst ($0), Paid = Bestes Preis-Leistungs-Verhältnis je Tier."""
    if model.is_deep_agent and tier != BrainTier.DEEP:
        return 0, -1, -10.0, 0.0, 0.0

    cap = estimate_model_capability(model)
    small = is_small_capacity_model(model)

    if allow_paid:
        # Im 0%-Standard-Benchmark geschonte Paid-Modelle, Free-429/503-Spikes oder Paid-OK-Modelle bleiben oben
        status_rank = 2 if _is_paid_eligible_model(model) else 0
        paid_lat = model.paid_latency_ms or model.last_latency_ms or 1500
        speed = compute_speed_score(paid_lat, max_ms=8000)

        if tier == BrainTier.FAST:
            tier_bucket = 0 if small else (1 if is_deliberate_reasoning_model(model) else 2)
        else:
            tier_bucket = 1 if not small else 0

        value_score = compute_paid_value_score(model, tier)
        verified_nudge = 0.25 if (model.last_status == ProbeStatus.OK or model.paid_status == ProbeStatus.OK) else 0.0
        speed_w = _MODEL_SPEED_WEIGHTS[tier]
        primary = (1.0 - speed_w) * value_score + speed_w * speed + verified_nudge
        return status_rank, tier_bucket, primary, cap, speed

    speed = compute_speed_score(model.last_latency_ms or 1500, max_ms=8000)
    if model.last_status == ProbeStatus.OK:
        status_rank = 3
    elif model.last_status == ProbeStatus.UNTESTED:
        status_rank = 2
    elif _is_transient_free_error(model):
        status_rank = 1
    else:
        status_rank = 0
    if tier == BrainTier.FAST:
        tier_bucket = 2 if (is_fast_class_model(model) and not small) else (1 if not small else 0)
    else:
        tier_bucket = 1 if not small else 0

    speed_w = _MODEL_SPEED_WEIGHTS[tier]
    primary = (1.0 - speed_w) * cap + speed_w * speed
    return status_rank, tier_bucket, primary, cap, speed


def _rank_models_for_tier(
    models: list[AIModelSpec],
    tier: BrainTier,
    *,
    usage_state: dict[str, Any] | None = None,
    allow_paid: bool = False,
) -> list[AIModelSpec]:
    enabled = [m for m in models if m.enabled]
    if not allow_paid:
        enabled = [m for m in enabled if evaluate_model_quota(m, usage_state).is_free_available]
        usable = [m for m in enabled if _is_usable_status(m.last_status) or _is_transient_free_error(m)]
    else:
        usable = [m for m in enabled if _is_paid_eligible_model(m)]
    if not usable:
        usable = [m for m in enabled if m.last_status != ProbeStatus.AUTH_MISSING]

    ranked = sorted(
        usable,
        key=lambda m: _score_model_for_tier(m, tier, allow_paid=allow_paid),
        reverse=True,
    )
    if tier != BrainTier.DEEP:
        ranked = [m for m in ranked if not m.is_deep_agent] or ranked
    return ranked


def _demote_duplicate_model(
    models: list[AIModelSpec],
    avoid_model: AIModelSpec | None,
) -> list[AIModelSpec]:
    """Verschiebt ein mit Slot 1 identisches Modell ans Listenende, falls Alternativen existieren."""
    if avoid_model is None or len(models) <= 1:
        return models
    avoid_id = avoid_model.id.strip().lower()
    avoid_slug = avoid_model.model_id.strip().lower()
    distinct: list[AIModelSpec] = []
    same: list[AIModelSpec] = []
    for m in models:
        if m.id.strip().lower() == avoid_id or m.model_id.strip().lower() == avoid_slug:
            same.append(m)
        else:
            distinct.append(m)
    if not distinct:
        return models
    return distinct + same


def _free_status_rank(model: AIModelSpec) -> int:
    if model.last_status == ProbeStatus.OK:
        return 3
    if model.last_status == ProbeStatus.UNTESTED:
        return 2
    if _is_transient_free_error(model):
        return 1
    return 0


def _score_fast_slot1_free(model: AIModelSpec) -> tuple[int, int, float, float, float]:
    """Fast Slot 1: schnellstes gesundes Free-Modell (Speed-Priorität vor reiner Modellgröße)."""
    cap = estimate_model_capability(model)
    small = is_small_capacity_model(model)
    speed = compute_speed_score(model.last_latency_ms or 1200, max_ms=6000)
    fast_fit = 2 if (is_fast_class_model(model) and not small) else (1 if not small else 0)
    delib_pen = 12.0 if is_deliberate_reasoning_model(model) else 0.0
    primary = 0.55 * speed + 0.45 * min(cap, 88.0) - delib_pen
    return _free_status_rank(model), fast_fit, primary, speed, cap


def _score_paid_slot_with_metric(
    model: AIModelSpec,
    tier: BrainTier,
    metric_fn: Any,
) -> tuple[int, int, float, float]:
    status_rank = 2 if _is_paid_eligible_model(model) else 0
    if model.is_deep_agent and tier != BrainTier.DEEP:
        return 0, -1, -10.0, 0.0
    tier_bucket = 1 if not is_small_capacity_model(model) else 0
    verified_nudge = 0.25 if (model.last_status == ProbeStatus.OK or model.paid_status == ProbeStatus.OK) else 0.0
    return status_rank, tier_bucket, float(metric_fn(model)) + verified_nudge, estimate_model_capability(model)


def _rank_slot_models(
    models: list[AIModelSpec],
    tier: BrainTier,
    *,
    usage_state: dict[str, Any] | None,
    free_m_objs: list[AIModelSpec],
    paid_m_objs: list[AIModelSpec],
) -> tuple[list[AIModelSpec], list[AIModelSpec], list[AIModelSpec], bool, bool]:
    """Berechnet `(slot1, slot2, merge, slot1_uses_paid, slot2_uses_paid)` für den gewählten Modus."""
    enabled_paid_pool = [
        m for m in models if m.enabled and _is_paid_eligible_model(m) and (tier == BrainTier.DEEP or not m.is_deep_agent)
    ]
    if not enabled_paid_pool:
        enabled_paid_pool = [
            m for m in models if m.enabled and m.last_status != ProbeStatus.AUTH_MISSING and (tier == BrainTier.DEEP or not m.is_deep_agent)
        ]

    if tier == BrainTier.FAST:
        slot1 = sorted(free_m_objs, key=_score_fast_slot1_free, reverse=True)
        slot2_raw = sorted(
            enabled_paid_pool,
            key=lambda m: _score_paid_slot_with_metric(m, tier, compute_fast_paid_score),
            reverse=True,
        )
        slot2 = _demote_duplicate_model(slot2_raw, slot1[0] if slot1 else None)
        merge_pool = _dedupe_models([*slot1, *slot2])
        return slot1, slot2, merge_pool, False, True

    if tier == BrainTier.STANDARD:
        slot1 = list(free_m_objs)
        slot2 = _demote_duplicate_model(list(paid_m_objs), slot1[0] if slot1 else None)
        merge_pool = _dedupe_models([*slot1[:2], *slot2[:3], *slot1[2:], *slot2[3:]])
        return slot1, slot2, merge_pool, False, True

    slot1_raw = sorted(
        enabled_paid_pool,
        key=lambda m: _score_paid_slot_with_metric(m, tier, compute_deep_cheap_paid_score),
        reverse=True,
    )
    slot2_raw = sorted(
        enabled_paid_pool,
        key=lambda m: _score_paid_slot_with_metric(m, tier, compute_deep_best_paid_score),
        reverse=True,
    )
    slot2 = _demote_duplicate_model(slot2_raw, slot1_raw[0] if slot1_raw else None)
    merge_pool = _dedupe_models([*slot2, *free_m_objs])
    return slot1_raw, slot2, merge_pool, True, True


def _dedupe_models(items: list[AIModelSpec]) -> list[AIModelSpec]:
    out: list[AIModelSpec] = []
    seen: set[str] = set()
    for m in items:
        if m.id not in seen:
            seen.add(m.id)
            out.append(m)
    return out


def _format_rationale(
    tier: BrainTier,
    search_ids: list[str],
    model_ids: list[str],
    tools: Iterable[ToolSpec],
    models: Iterable[AIModelSpec],
    usage_state: dict[str, Any] | None = None,
    *,
    paid_model_ids: list[str] | None = None,
    slot1_ids: list[str] | None = None,
    slot2_ids: list[str] | None = None,
    merge_ids: list[str] | None = None,
) -> str:
    skipped = [
        f"{t.id} ({t.last_status.value})"
        for t in tools
        if t.enabled and t.last_status in {ProbeStatus.QUOTA_LIMITED, ProbeStatus.AUTH_MISSING, ProbeStatus.BLOCKED, ProbeStatus.ERROR}
    ]
    top_s = " → ".join(search_ids[:4]) or "–"
    s1 = (slot1_ids[0] if slot1_ids else (model_ids[0] if model_ids else "Heuristik"))
    s2 = (slot2_ids[0] if slot2_ids else (paid_model_ids[0] if paid_model_ids else "–"))
    mg = (merge_ids[0] if merge_ids else s2)
    skip_note = f" | Übersprungen: {', '.join(skipped[:3])}" if skipped else ""
    return f"[{tier.value.upper()}] Slot 1: {s1} + Slot 2: {s2} → Merge: {mg} (Suche: {top_s}){skip_note}"[:1150]


def optimize_tier_sequences(
    models: list[AIModelSpec],
    tools: list[ToolSpec],
    existing_sequences: dict[BrainTier, TierSequenceConfig],
    *,
    force_overwrite: bool = False,
    usage_state: dict[str, Any] | None = None,
) -> dict[BrainTier, TierSequenceConfig]:
    """Berechnet Dual-Slot- & Merge-Sequenzen (Fast/Standard/Deep) sowie Free-Fallbacks."""
    search_tools = [t for t in tools if is_search_capable(t)]
    extractors = [t for t in tools if is_extractor_capable(t)]
    now = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    result: dict[BrainTier, TierSequenceConfig] = {}

    for tier in (BrainTier.FAST, BrainTier.STANDARD, BrainTier.DEEP):
        prev = existing_sequences.get(tier)
        if prev is not None and prev.manual_override and not force_overwrite:
            result[tier] = prev
            continue
        free_s = [t.id for t in _rank_tools_for_tier(search_tools, tier, usage_state=usage_state, allow_paid=False)]
        free_e = [t.id for t in _rank_tools_for_tier(extractors, tier, usage_state=usage_state, allow_paid=False)]
        free_m_objs = _rank_models_for_tier(models, tier, usage_state=usage_state, allow_paid=False)
        free_m = [m.id for m in free_m_objs]

        paid_s = [t.id for t in _rank_tools_for_tier(search_tools, tier, usage_state=usage_state, allow_paid=True)]
        paid_e = [t.id for t in _rank_tools_for_tier(extractors, tier, usage_state=usage_state, allow_paid=True)]
        paid_m_objs = _rank_models_for_tier(models, tier, usage_state=usage_state, allow_paid=True)
        paid_m = [m.id for m in paid_m_objs]

        slot1_objs, slot2_objs, merge_objs, s1_paid, s2_paid = _rank_slot_models(
            models,
            tier,
            usage_state=usage_state,
            free_m_objs=free_m_objs,
            paid_m_objs=paid_m_objs,
        )
        slot1_ids = [m.id for m in slot1_objs]
        slot2_ids = [m.id for m in slot2_objs]
        merge_ids = [m.id for m in merge_objs]

        has_free_deep = any(m.is_deep_agent and _is_usable_status(m.last_status) for m in free_m_objs)
        has_paid_deep = any(m.is_deep_agent and _is_usable_status(m.last_status) for m in paid_m_objs)
        rationale = _format_rationale(
            tier,
            free_s,
            free_m,
            tools,
            models,
            usage_state,
            paid_model_ids=paid_m,
            slot1_ids=slot1_ids,
            slot2_ids=slot2_ids,
            merge_ids=merge_ids,
        )

        common = {
            "tier": tier,
            "search_tool_sequence": free_s,
            "extractor_tool_sequence": free_e,
            "model_sequence": free_m,
            "paid_search_tool_sequence": paid_s,
            "paid_extractor_tool_sequence": paid_e,
            "paid_model_sequence": paid_m,
            "slot1_model_sequence": slot1_ids,
            "slot2_model_sequence": slot2_ids,
            "merge_model_sequence": merge_ids,
            "slot1_uses_paid": s1_paid,
            "slot2_uses_paid": s2_paid,
            "optimization_rationale": rationale,
            "updated_at": now,
        }
        if tier == BrainTier.FAST:
            cfg = TierSequenceConfig(
                **common,
                max_search_tools=2,
                enable_page_scraping=False,
                max_pages_to_scrape=0,
                max_followup_rounds=0,
                single_pass=True,
                use_deep_agent=False,
                paid_use_deep_agent=False,
            )
        elif tier == BrainTier.STANDARD:
            has_ext = bool(free_e or paid_e)
            cfg = TierSequenceConfig(
                **common,
                max_search_tools=4,
                enable_page_scraping=has_ext,
                max_pages_to_scrape=2 if has_ext else 0,
                max_followup_rounds=1,
                single_pass=False,
                use_deep_agent=False,
                paid_use_deep_agent=False,
            )
        else:
            has_ext = bool(free_e or paid_e)
            cfg = TierSequenceConfig(
                **common,
                max_search_tools=max(6, len(free_s), len(paid_s)),
                enable_page_scraping=has_ext,
                max_pages_to_scrape=5 if has_ext else 0,
                max_followup_rounds=2,
                single_pass=False,
                use_deep_agent=has_free_deep,
                paid_use_deep_agent=has_paid_deep,
            )
        result[tier] = cfg
    return result

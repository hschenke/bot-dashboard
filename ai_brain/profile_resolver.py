"""Pure, DB-free resolver turning TaskProfileSpec + catalog into concrete execution plans."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ai_brain.capability import is_media_capable_model
from ai_brain.enums import (
    BrainTier,
    ExecutionMode,
    MediaKind,
    ModelPreference,
    PaidSearchMode,
    ProbeStatus,
    SourceScope,
    TaskModality,
    ToolSelectionMode,
)
from ai_brain.fanout import select_diverse_models
from ai_brain.models import AIModelSpec, BrainSecrets, TierSequenceConfig, ToolSpec
from ai_brain.optimizer import _demote_duplicate_model
from ai_brain.pricing import estimate_cost_per_query_usd, estimate_dual_query_cost_usd
from ai_brain.profiles import SOURCE_SCOPE_RULES, SearchPolicySpec, TaskProfileSpec
from ai_brain.quotas import evaluate_model_quota, evaluate_tool_quota
from ai_brain.tools.registry import is_extractor_capable, is_search_capable

_MODALITY_MEDIA_KIND: dict[TaskModality, MediaKind] = {
    TaskModality.VIDEO: MediaKind.VIDEO,
    TaskModality.AUDIO: MediaKind.AUDIO,
    TaskModality.IMAGE: MediaKind.IMAGE,
}


@dataclass(frozen=True)
class ResolvedTaskPlan:
    """Concrete slot, search, thinking, and cost plan for a task and tier."""

    task: TaskProfileSpec
    tier: BrainTier
    execution_mode: ExecutionMode
    slot1_models: tuple[AIModelSpec, ...]
    slot1_paid: bool
    slot2_models: tuple[AIModelSpec, ...]
    slot2_paid: bool
    merge_models: tuple[tuple[AIModelSpec, bool], ...]
    search_tools: tuple[ToolSpec, ...]
    extractor_tools: tuple[ToolSpec, ...]
    thinking_level: str
    effective_search: SearchPolicySpec
    estimated_cost_usd: float
    estimated_alt_mode_cost_usd: float


def normalize_source_scope(scope: SourceScope | str | None) -> SourceScope | None:
    """Safely normalizes a SourceScope enum or string; returns None on unknown values."""
    if scope is None:
        return None
    if isinstance(scope, SourceScope):
        return scope
    clean = str(scope).strip().lower()
    if not clean:
        return None
    try:
        return SourceScope(clean)
    except ValueError:
        return None


def apply_source_scope(search: SearchPolicySpec, scope: SourceScope | str | None) -> SearchPolicySpec:
    """Applies SourceScope category/tool/maps rules onto a SearchPolicySpec."""
    resolved = normalize_source_scope(scope) or search.default_source_scope
    if resolved is None:
        return search
    rule = SOURCE_SCOPE_RULES[resolved]
    allowed_cats = [c for c in rule["allowed_categories"] if c not in search.excluded_categories]
    pref: list[str] = []
    for tid in (*rule["preferred_tools"], *search.preferred_tools):
        if tid not in search.excluded_tools and tid not in pref:
            pref.append(tid)
    extra = list(dict.fromkeys((*search.extra_allowed_tools, *rule["extra_allowed_tools"])))
    return search.model_copy(
        update={
            "allowed_categories": allowed_cats,
            "preferred_tools": pref,
            "extra_allowed_tools": extra,
            "maps_mode": rule["maps_mode"],
            "default_source_scope": resolved,
        }
    )


def resolve_task_thinking_level(task: TaskProfileSpec, tier: BrainTier) -> str:
    """Determines desired thinking level from task overrides or model_preference."""
    explicit = task.paid_thinking_level if (tier == BrainTier.PAID and task.paid_thinking_level) else task.thinking_level
    if explicit:
        return explicit
    if task.model_preference == ModelPreference.FAST_CHEAP:
        return "low"
    if task.model_preference == ModelPreference.BALANCED:
        is_media = task.modality in _MODALITY_MEDIA_KIND
        return "low" if (task.is_structured or is_media) else "medium"
    return "medium" if tier == BrainTier.FREE else "high"


def _health_rank(status: ProbeStatus) -> int:
    if status == ProbeStatus.OK:
        return 4
    if status == ProbeStatus.UNTESTED:
        return 3
    if status == ProbeStatus.QUOTA_LIMITED:
        return 2
    if status in {ProbeStatus.BLOCKED, ProbeStatus.ERROR}:
        return 1
    return 0


def _is_fast_cheap_model(model: AIModelSpec) -> bool:
    slug = f"{model.id} {model.model_id}".lower()
    return any(tok in slug for tok in ("lite", "flash", "26b"))


def select_models_for_task(
    models: list[AIModelSpec],
    seq_ids: list[str],
    task: TaskProfileSpec,
    *,
    allow_paid: bool,
    secrets: BrainSecrets | None = None,
    usage_state: dict[str, Any] | None = None,
    require_structured: bool = False,
) -> list[AIModelSpec]:
    """Filters and orders models for a task's modality, schema need, and speed preference."""
    need_struct = require_structured or task.is_structured
    media_kind = _MODALITY_MEDIA_KIND.get(task.modality)
    allowed: dict[str, AIModelSpec] = {}
    for m in models:
        if not m.enabled or m.is_deep_agent:
            continue
        if need_struct and not m.supports_structured_output:
            continue
        if media_kind is not None and not is_media_capable_model(m, media_kind, require_structured=need_struct):
            continue
        if allow_paid:
            if secrets is not None and not secrets.has_paid_only_key(m):
                continue
        else:
            if not m.is_free or not evaluate_model_quota(m, usage_state).is_free_available:
                continue
            if secrets is not None and not secrets.has_model_key(m, allow_paid=False):
                continue
        allowed[m.id] = m

    ordered = [allowed[mid] for mid in seq_ids if mid in allowed]
    seen = {m.id for m in ordered}
    trailing = sorted(
        (m for m in allowed.values() if m.id not in seen),
        key=lambda m: (_health_rank(m.last_status), m.quality_score),
        reverse=True,
    )
    ordered.extend(trailing)
    if task.model_preference == ModelPreference.FAST_CHEAP and len(ordered) > 1:
        ordered = [
            pair[1]
            for pair in sorted(
                enumerate(ordered),
                key=lambda pair: (
                    0 if _health_rank(pair[1].last_status) >= 3 else 1,
                    0 if _is_fast_cheap_model(pair[1]) else 1,
                    pair[0],
                ),
            )
        ]
    return ordered


_AI_GROUNDING_TOOL_IDS: frozenset[str] = frozenset({"gemini_google_search", "gemini_google_maps"})
_UNHEALTHY_TOOL_STATUSES: frozenset[ProbeStatus] = frozenset(
    {ProbeStatus.QUOTA_LIMITED, ProbeStatus.BLOCKED, ProbeStatus.ERROR}
)


def _is_tool_healthy_for_tier(tool: ToolSpec, *, allow_paid: bool) -> bool:
    if allow_paid and tool.id in _AI_GROUNDING_TOOL_IDS:
        return True
    return tool.last_status not in _UNHEALTHY_TOOL_STATUSES


def _order_tool_pool(
    pool: dict[str, ToolSpec],
    seq_ids: list[str],
    policy: SearchPolicySpec,
    *,
    allow_paid: bool = False,
) -> list[ToolSpec]:
    healthy_out: list[ToolSpec] = []
    unhealthy_out: list[ToolSpec] = []
    seen: set[str] = set()

    def _append(tool: ToolSpec) -> None:
        seen.add(tool.id)
        if _is_tool_healthy_for_tier(tool, allow_paid=allow_paid):
            healthy_out.append(tool)
        else:
            unhealthy_out.append(tool)

    for tid in policy.preferred_tools:
        if tid in pool and tid not in seen:
            _append(pool[tid])
    seq_cands = [pool[tid] for tid in seq_ids if tid in pool and tid not in seen]
    if policy.selection_mode == ToolSelectionMode.PRIORITY:
        seq_cands.sort(key=lambda t: (_health_rank(t.last_status), t.quality_score), reverse=True)
    for t in seq_cands:
        _append(t)
    if policy.allow_trailing_tools:
        rest = sorted(
            (t for t in pool.values() if t.id not in seen),
            key=lambda t: (_health_rank(t.last_status), t.quality_score),
            reverse=True,
        )
        for t in rest:
            _append(t)
    return [*healthy_out, *unhealthy_out]


def select_tools_for_search_policy(
    tools: list[ToolSpec],
    seq: TierSequenceConfig,
    policy: SearchPolicySpec,
    *,
    allow_paid: bool = False,
    usage_state: dict[str, Any] | None = None,
) -> list[ToolSpec]:
    """Selects and orders search tools strictly honoring category allowlists and trailing rules."""
    if not policy.enabled or policy.max_search_tools <= 0:
        return []
    excl_cats = set(policy.excluded_categories)
    excl_ids = set(policy.excluded_tools)
    allow_cats = set(policy.allowed_categories)
    extra_ids = set(policy.extra_allowed_tools)
    filtered = [
        t
        for t in tools
        if t.enabled
        and is_search_capable(t)
        and t.id not in excl_ids
        and t.category not in excl_cats
        and (not allow_cats or t.category in allow_cats or t.id in extra_ids)
    ]
    free_pool = {
        t.id: t for t in filtered if t.is_free and evaluate_tool_quota(t, usage_state).is_free_available
    }
    if not allow_paid or policy.paid_search == PaidSearchMode.OFF:
        return _order_tool_pool(free_pool, seq.search_tool_sequence, policy, allow_paid=False)
    all_pool = {t.id: t for t in filtered}
    if policy.paid_search == PaidSearchMode.FREE_FIRST:
        free_ordered = _order_tool_pool(free_pool, seq.search_tool_sequence, policy, allow_paid=True)
        seen = {t.id for t in free_ordered}
        paid_only_pool = {tid: t for tid, t in all_pool.items() if tid not in seen}
        paid_ordered = _order_tool_pool(
            paid_only_pool, seq.paid_search_tool_sequence or seq.search_tool_sequence, policy, allow_paid=True
        )
        return [*free_ordered, *paid_ordered]
    return _order_tool_pool(
        all_pool, seq.paid_search_tool_sequence or seq.search_tool_sequence, policy, allow_paid=True
    )


def _select_extractors(
    tools: list[ToolSpec],
    seq: TierSequenceConfig,
    policy: SearchPolicySpec,
    *,
    allow_paid: bool,
    usage_state: dict[str, Any] | None,
) -> list[ToolSpec]:
    excl_ids = set(policy.excluded_tools)
    pool = {
        t.id: t
        for t in tools
        if t.enabled
        and is_extractor_capable(t)
        and t.id not in excl_ids
        and (allow_paid or (t.is_free and evaluate_tool_quota(t, usage_state).is_free_available))
    }
    seq_ids = seq.paid_extractor_tool_sequence if (allow_paid and seq.paid_extractor_tool_sequence) else seq.extractor_tool_sequence
    ordered = [pool[tid] for tid in seq_ids if tid in pool]
    seen = {t.id for t in ordered}
    ordered.extend(t for t in pool.values() if t.id not in seen)
    return ordered


def _resolve_merge_candidates(
    models: list[AIModelSpec],
    seq: TierSequenceConfig,
    task: TaskProfileSpec,
    slot1_for_dual: list[AIModelSpec],
    slot2_for_dual: list[AIModelSpec],
    *,
    secrets: BrainSecrets | None,
    usage_state: dict[str, Any] | None,
    require_structured: bool,
) -> list[tuple[AIModelSpec, bool]]:
    merge_ids = seq.merge_model_sequence or [*(m.id for m in slot2_for_dual), *(m.id for m in slot1_for_dual)]
    free_merge = select_models_for_task(
        models, merge_ids, task,
        allow_paid=False, secrets=secrets, usage_state=usage_state, require_structured=require_structured,
    )
    paid_merge = select_models_for_task(
        models, merge_ids, task,
        allow_paid=True, secrets=secrets, usage_state=usage_state, require_structured=require_structured,
    )
    out: list[tuple[AIModelSpec, bool]] = []
    if task.model_preference == ModelPreference.QUALITY and paid_merge:
        out.extend((m, True) for m in paid_merge)
        out.extend((m, False) for m in free_merge)
        return out
    if free_merge:
        out.append((free_merge[0], False))
    out.extend((m, True) for m in paid_merge)
    out.extend((m, False) for m in free_merge[1:])
    return out


def resolve_task_plan(
    models: list[AIModelSpec],
    tools: list[ToolSpec],
    sequences: dict[BrainTier, TierSequenceConfig],
    task: TaskProfileSpec,
    tier: BrainTier,
    *,
    paid_allowed: bool,
    source_scope: SourceScope | str | None = None,
    usage_state: dict[str, Any] | None = None,
    secrets: BrainSecrets | None = None,
    configured_envs: frozenset[str] | None = None,
    require_structured: bool = False,
) -> ResolvedTaskPlan:
    """Resolves a complete execution plan (slots, merge, tools, thinking, cost) for a task."""
    eff_paid = bool(tier == BrainTier.PAID and paid_allowed)
    seq = sequences.get(tier) or TierSequenceConfig(tier=tier)
    eff_search = apply_source_scope(task.search.resolve_for_tier(allow_paid=eff_paid), source_scope)
    mode = task.paid_execution_mode if eff_paid else task.free_execution_mode
    thinking = resolve_task_thinking_level(task, BrainTier.PAID if eff_paid else BrainTier.FREE)

    if mode in {ExecutionMode.FANOUT, ExecutionMode.MASTER_MERGE}:
        target_tier = BrainTier.PAID if eff_paid else BrainTier.FREE
        selected, mergers, _warns = select_diverse_models(
            models,
            seq,
            secrets,
            tier=target_tier,
            count=task.fanout_count if mode == ExecutionMode.FANOUT else 1,
            configured_envs=configured_envs,
        )
        if mode == ExecutionMode.FANOUT:
            slot1 = [m for m, _ in selected]
            slot1_paid = any(is_paid for _, is_paid in selected)
            merge_cands: list[tuple[AIModelSpec, bool]] = []
            est_cost = (
                round(sum(estimate_cost_per_query_usd(m) for m, is_paid in selected if is_paid), 6)
                if eff_paid
                else 0.0
            )
        else:
            slot1 = [m for m, _ in mergers]
            slot1_paid = bool(mergers and mergers[0][1])
            merge_cands = list(mergers)
            est_cost = (
                estimate_cost_per_query_usd(mergers[0][0])
                if (eff_paid and mergers and mergers[0][1])
                else 0.0
            )
        search_paid_ok = eff_paid and eff_search.paid_search in {PaidSearchMode.FREE_FIRST, PaidSearchMode.ON}
        search_tools = select_tools_for_search_policy(
            tools, seq, eff_search, allow_paid=search_paid_ok, usage_state=usage_state
        )
        extractors = _select_extractors(tools, seq, eff_search, allow_paid=eff_paid, usage_state=usage_state)
        return ResolvedTaskPlan(
            task=task,
            tier=tier,
            execution_mode=mode,
            slot1_models=tuple(slot1),
            slot1_paid=slot1_paid,
            slot2_models=(),
            slot2_paid=False,
            merge_models=tuple(merge_cands),
            search_tools=tuple(search_tools),
            extractor_tools=tuple(extractors),
            thinking_level=thinking,
            effective_search=eff_search,
            estimated_cost_usd=est_cost,
            estimated_alt_mode_cost_usd=est_cost,
        )

    free_cands = select_models_for_task(
        models, seq.slot1_model_sequence or seq.model_sequence, task,
        allow_paid=False, secrets=secrets, usage_state=usage_state, require_structured=require_structured,
    )
    paid_cands = (
        select_models_for_task(
            models, seq.slot2_model_sequence or seq.paid_model_sequence, task,
            allow_paid=True, secrets=secrets, usage_state=usage_state, require_structured=require_structured,
        )
        if eff_paid
        else []
    )
    dual_s1 = free_cands
    dual_s2 = _demote_duplicate_model(paid_cands, dual_s1[0] if dual_s1 else None) if eff_paid else []
    if eff_paid and not dual_s1 and dual_s2:
        dual_s1, dual_s1_paid, dual_s2, dual_s2_paid = dual_s2, True, [], False
    else:
        dual_s1_paid, dual_s2_paid = False, bool(dual_s2)

    dual_merge_cands = (
        _resolve_merge_candidates(
            models, seq, task, dual_s1, dual_s2,
            secrets=secrets, usage_state=usage_state, require_structured=require_structured,
        )
        if eff_paid
        else []
    )

    if not eff_paid:
        slot1, slot1_paid, slot2, slot2_paid, merge_cands = free_cands, False, [], False, []
    elif mode == ExecutionMode.SINGLE:
        slot1 = paid_cands or free_cands
        slot1_paid = bool(paid_cands)
        slot2, slot2_paid, merge_cands = [], False, []
    else:
        slot1, slot1_paid, slot2, slot2_paid = dual_s1, dual_s1_paid, dual_s2, dual_s2_paid
        merge_cands = dual_merge_cands

    search_paid_ok = eff_paid and eff_search.paid_search in {PaidSearchMode.FREE_FIRST, PaidSearchMode.ON}
    search_tools = select_tools_for_search_policy(
        tools, seq, eff_search, allow_paid=search_paid_ok, usage_state=usage_state
    )
    extractors = _select_extractors(tools, seq, eff_search, allow_paid=eff_paid, usage_state=usage_state)

    mg_top = dual_merge_cands[0] if dual_merge_cands else (None, False)
    single_cost = estimate_cost_per_query_usd(paid_cands[0]) if (eff_paid and paid_cands) else 0.0
    dual_cost = (
        estimate_dual_query_cost_usd(
            dual_s1[0] if dual_s1 else None,
            dual_s2[0] if dual_s2 else None,
            mg_top[0],
            slot1_paid=dual_s1_paid,
            slot2_paid=dual_s2_paid,
            merger_paid=mg_top[1],
        )
        if eff_paid
        else 0.0
    )
    est_cost = 0.0 if not eff_paid else (single_cost if mode == ExecutionMode.SINGLE else dual_cost)
    alt_cost = dual_cost if mode == ExecutionMode.SINGLE else single_cost

    return ResolvedTaskPlan(
        task=task,
        tier=tier,
        execution_mode=mode,
        slot1_models=tuple(slot1),
        slot1_paid=slot1_paid,
        slot2_models=tuple(slot2),
        slot2_paid=slot2_paid,
        merge_models=tuple(merge_cands),
        search_tools=tuple(search_tools),
        extractor_tools=tuple(extractors),
        thinking_level=thinking,
        effective_search=eff_search,
        estimated_cost_usd=est_cost,
        estimated_alt_mode_cost_usd=alt_cost,
    )

"""Diverse multi-model selection and native grounding tool helpers for fan-out research."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from ai_brain.enums import BrainTier, ModelProvider, ProbeStatus
from ai_brain.llm_runner import infer_usage_provider
from ai_brain.models import AIModelSpec, BrainSecrets, TierSequenceConfig
from ai_brain.pricing import exceeds_query_cost_limit

_PERMANENT_BAD_STATUSES: frozenset[ProbeStatus] = frozenset(
    {ProbeStatus.AUTH_MISSING, ProbeStatus.BLOCKED}
)


def _env_has_lane(model: AIModelSpec, configured_envs: frozenset[str], *, use_paid: bool) -> bool:
    if use_paid:
        if model.paid_api_key_env and model.paid_api_key_env in configured_envs:
            return True
        if model.api_key_env and model.api_key_env in configured_envs:
            return True
        return model.provider == ModelProvider.GOOGLE_GEMINI and (
            "GEMINI_PAID_API_KEY" in configured_envs or "GEMINI_API_KEY" in configured_envs
        )
    if model.api_key_env and model.api_key_env in configured_envs:
        return True
    return model.provider == ModelProvider.GOOGLE_GEMINI and (
        "GEMINI_FREE_API_KEY" in configured_envs or "GEMINI_API_KEY" in configured_envs
    )


def _has_key_for_lane(
    model: AIModelSpec,
    secrets: BrainSecrets | None,
    *,
    use_paid: bool,
    configured_envs: frozenset[str] | None = None,
) -> bool:
    if not model.requires_api_key:
        return True
    if secrets is not None:
        if use_paid:
            key, _ = secrets.resolve_paid_only_key_with_env(model)
            if key:
                return True
            fallback_key, _ = secrets.resolve_model_key_with_env(model, allow_paid=True)
            return bool(fallback_key)
        key, _ = secrets.resolve_model_key_with_env(model, allow_paid=False)
        return bool(key)
    if configured_envs is None:
        return True
    return _env_has_lane(model, configured_envs, use_paid=use_paid)


def _is_healthy_for_lane(model: AIModelSpec, *, use_paid: bool) -> bool:
    if not model.enabled or model.is_deep_agent:
        return False
    status = model.paid_status if use_paid else model.last_status
    if status in _PERMANENT_BAD_STATUSES:
        return False
    if status == ProbeStatus.ERROR and model.last_error:
        low = model.last_error.lower()
        if any(tok in low for tok in ("404", "not_found", "deprecated", "decommissioned", "retired")):
            return False
    return True


def _model_family_key(model: AIModelSpec) -> str:
    """Groups models by provider and major series so Gemini-only setups still diversify."""
    provider = infer_usage_provider(model)
    low = model.model_id.lower()
    if provider != "gemini":
        return provider
    if "gemma-" in low:
        return "gemini:gemma"
    if "gemini-4-neon" in low:
        return "gemini:4-neon"
    if "gemini-4-hydrogen" in low:
        return "gemini:4-hydrogen"
    if "flash-lite" in low:
        return "gemini:flash-lite"
    if "flash" in low:
        return "gemini:flash"
    return "gemini:other"


def _build_ranked_candidates(
    models: Sequence[AIModelSpec],
    seq: TierSequenceConfig,
    secrets: BrainSecrets | None = None,
    *,
    tier: BrainTier,
    max_cost_per_query_usd: float | None = None,
    configured_envs: frozenset[str] | None = None,
) -> list[tuple[AIModelSpec, bool]]:
    by_id = {m.id: m for m in models}
    allow_paid = tier == BrainTier.PAID
    ordered_ids: list[str] = []
    if allow_paid:
        for group in (
            seq.paid_model_sequence,
            seq.slot2_model_sequence,
            seq.slot1_model_sequence,
            seq.model_sequence,
        ):
            ordered_ids.extend(group)
    else:
        for group in (seq.slot1_model_sequence, seq.model_sequence):
            ordered_ids.extend(group)
    ordered_ids.extend(m.id for m in models)

    candidates: list[tuple[AIModelSpec, bool]] = []
    seen_ids: set[str] = set()
    for mid in ordered_ids:
        clean_id = (mid or "").strip()
        if not clean_id or clean_id in seen_ids:
            continue
        model = by_id.get(clean_id)
        if model is None:
            continue
        if allow_paid:
            use_paid = (not model.is_free) or (
                model.id in seq.paid_model_sequence
                and _has_key_for_lane(model, secrets, use_paid=True, configured_envs=configured_envs)
            )
            if use_paid and max_cost_per_query_usd is not None and exceeds_query_cost_limit(
                model, max_cost_per_query_usd
            ):
                continue
            if not _has_key_for_lane(model, secrets, use_paid=use_paid, configured_envs=configured_envs):
                if (
                    use_paid
                    and model.is_free
                    and _has_key_for_lane(model, secrets, use_paid=False, configured_envs=configured_envs)
                ):
                    use_paid = False
                else:
                    continue
        else:
            if not model.is_free:
                continue
            use_paid = False
            if not _has_key_for_lane(model, secrets, use_paid=False, configured_envs=configured_envs):
                continue
        if not _is_healthy_for_lane(model, use_paid=use_paid):
            continue
        seen_ids.add(clean_id)
        candidates.append((model, use_paid))
    return candidates


def _round_robin_diverse_pick(
    pool: Sequence[tuple[AIModelSpec, bool]],
    already_picked_ids: set[str],
    target_count: int,
) -> list[tuple[AIModelSpec, bool]]:
    picked: list[tuple[AIModelSpec, bool]] = []
    remaining = [item for item in pool if item[0].id not in already_picked_ids]
    if not remaining or target_count <= 0:
        return picked

    # Pass 1: distinct providers first, then distinct model families.
    by_provider: dict[str, list[tuple[AIModelSpec, bool]]] = defaultdict(list)
    for item in remaining:
        by_provider[infer_usage_provider(item[0])].append(item)
    for bucket in by_provider.values():
        if len(picked) >= target_count:
            break
        picked.append(bucket.pop(0))
        already_picked_ids.add(picked[-1][0].id)

    if len(picked) >= target_count:
        return picked

    seen_families = {_model_family_key(item[0]) for item in picked}
    leftovers = [item for item in remaining if item[0].id not in already_picked_ids]
    for item in leftovers:
        if len(picked) >= target_count:
            break
        fam = _model_family_key(item[0])
        if fam not in seen_families:
            picked.append(item)
            already_picked_ids.add(item[0].id)
            seen_families.add(fam)

    for item in leftovers:
        if len(picked) >= target_count:
            break
        if item[0].id not in already_picked_ids:
            picked.append(item)
            already_picked_ids.add(item[0].id)
    return picked


def select_diverse_models(
    models: Sequence[AIModelSpec],
    seq: TierSequenceConfig,
    secrets: BrainSecrets | None = None,
    *,
    tier: BrainTier,
    count: int = 3,
    pinned_model_ids: Sequence[str] = (),
    pinned_merger_id: str = "",
    max_cost_per_query_usd: float | None = None,
    configured_envs: frozenset[str] | None = None,
) -> tuple[list[tuple[AIModelSpec, bool]], list[tuple[AIModelSpec, bool]], list[str]]:
    """Selects up to `count` diverse healthy models plus ordered structured-output merger candidates."""
    target = max(1, min(int(count), 6))
    warnings: list[str] = []
    candidates = _build_ranked_candidates(
        models,
        seq,
        secrets,
        tier=tier,
        max_cost_per_query_usd=max_cost_per_query_usd,
        configured_envs=configured_envs,
    )
    cand_by_id = {m.id: (m, paid) for m, paid in candidates}

    selected: list[tuple[AIModelSpec, bool]] = []
    selected_ids: set[str] = set()
    for raw_pin in pinned_model_ids:
        pin = (raw_pin or "").strip()
        if not pin or pin in selected_ids:
            continue
        if pin in cand_by_id:
            selected.append(cand_by_id[pin])
            selected_ids.add(pin)
        else:
            warnings.append(f"Pinned model '{pin}' is unavailable for tier '{tier.value}' and was skipped.")
        if len(selected) >= target:
            break

    if len(selected) < target:
        selected.extend(_round_robin_diverse_pick(candidates, selected_ids, target - len(selected)))

    merger_candidates: list[tuple[AIModelSpec, bool]] = []
    merger_seen: set[str] = set()
    clean_merger_pin = (pinned_merger_id or "").strip()
    if clean_merger_pin:
        entry = cand_by_id.get(clean_merger_pin)
        if entry and entry[0].supports_structured_output:
            merger_candidates.append(entry)
            merger_seen.add(clean_merger_pin)
        else:
            warnings.append(
                f"Pinned merger model '{clean_merger_pin}' is unavailable for structured output and was skipped."
            )

    preferred_merge_ids = list(seq.merge_model_sequence) + [m.id for m, _ in candidates]
    for mid in preferred_merge_ids:
        if mid in merger_seen:
            continue
        entry = cand_by_id.get(mid)
        if entry and entry[0].supports_structured_output:
            merger_candidates.append(entry)
            merger_seen.add(mid)

    return selected, merger_candidates, warnings


def build_native_grounding_tools(
    model: AIModelSpec,
    *,
    prefer_maps: bool = False,
) -> list[dict[str, Any]] | None:
    """Returns native Gemini Google Search/Maps tool specs when supported by `model`."""
    if model.provider != ModelProvider.GOOGLE_GEMINI or model.is_deep_agent:
        return None
    if not model.supports_google_search:
        return None
    tools: list[dict[str, Any]] = [{"type": "google_search"}]
    if prefer_maps and "gemma-" not in model.model_id.lower():
        tools.append({"type": "google_maps"})
    return tools

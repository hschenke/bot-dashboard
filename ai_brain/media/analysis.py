"""Multimodale Analyse-Pipeline für Video, Audio & Bilder mit Tier-Dual-Merge."""

from __future__ import annotations

import datetime
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from ai_brain.capability import is_media_capable_model
from ai_brain.enums import BrainTier, ExecutionMode, MediaKind, ProbeStatus
from ai_brain.exceptions import BrainProviderError
from ai_brain.execution import resolve_tier_slot_plans
from ai_brain.llm_runner import (
    UnifiedLLMRunner,
    extract_json_object,
    is_quota_error,
    peek_usage_snapshot,
)
from ai_brain.media.transport import (
    MediaUploadSession,
    build_media_interaction_input,
    validate_media_input,
)
from ai_brain.media.types import MediaInput
from ai_brain.merger import (
    SlotOutcome,
    compute_budget_mode,
    merge_structured_outcomes,
    merge_text_outcomes,
    run_parallel_slots,
)
from ai_brain.models import (
    AIModelSpec,
    BrainGenerationResult,
    BrainMediaResult,
    BrainSecrets,
    BrainVideoResult,
    TierSequenceConfig,
)
from ai_brain.optimizer import _demote_duplicate_model
from ai_brain.profile_resolver import resolve_task_plan
from ai_brain.profiles import TaskProfileSpec
from ai_brain.quotas import record_quota_usage
from ai_brain.storage import BrainRepository
from ai_brain.thinking import build_inference_generation_config

ModelT = TypeVar("ModelT", bound=BaseModel)

MEDIA_INTERACTION_TIMEOUT_SECONDS: float = 120.0
MEDIA_QUOTA_COOLDOWN_SECONDS: float = 900.0  # 15 Min Cooldown bei temporärem 429

_MEDIA_PERMANENT_ERROR_MARKERS: tuple[str, ...] = (
    "400",
    "401",
    "403",
    "404",
    "410",
    "not_found",
    "not found",
    "gone",
    "deprecated",
    "decommissioned",
    "retired",
    "invalid_argument",
    "permission_denied",
    "unauthenticated",
    "api_key",
)

_MEDIA_LABELS: dict[MediaKind, tuple[str, str]] = {
    MediaKind.VIDEO: ("🎬", "Videoanalyse"),
    MediaKind.AUDIO: ("🎙️", "Audioanalyse"),
    MediaKind.IMAGE: ("🖼️", "Bildanalyse"),
}


def _is_quota_cooldown_active(
    model: AIModelSpec, *, now: datetime.datetime | None = None
) -> bool:
    if model.last_status != ProbeStatus.QUOTA_LIMITED:
        return False
    raw_ts = (model.last_tested_at or "").strip()
    if not raw_ts:
        return False
    try:
        tested_dt = datetime.datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
    except ValueError:
        return False
    if tested_dt.tzinfo is None:
        tested_dt = tested_dt.replace(tzinfo=datetime.UTC)
    ref_now = now or datetime.datetime.now(datetime.UTC)
    return (ref_now - tested_dt).total_seconds() < MEDIA_QUOTA_COOLDOWN_SECONDS


def _is_permanent_media_error(last_error: str) -> bool:
    low = (last_error or "").lower()
    return any(tok in low for tok in _MEDIA_PERMANENT_ERROR_MARKERS)


def _media_health_bucket(
    model: AIModelSpec,
    secrets: BrainSecrets | None,
    *,
    allow_paid: bool,
    now: datetime.datetime | None = None,
) -> int:
    if model.last_status == ProbeStatus.ERROR and _is_permanent_media_error(model.last_error):
        return 3
    if (
        allow_paid
        and (secrets is None or secrets.has_distinct_paid_key(model))
        and model.paid_status in {ProbeStatus.OK, ProbeStatus.UNTESTED}
    ):
        return 0
    if model.last_status in {ProbeStatus.OK, ProbeStatus.UNTESTED}:
        return 0
    if model.last_status == ProbeStatus.QUOTA_LIMITED:
        return 1 if _is_quota_cooldown_active(model, now=now) else 0
    if model.last_status == ProbeStatus.ERROR:
        return 1
    return 3


def rank_media_models(
    models: list[AIModelSpec],
    tier: BrainTier,
    *,
    media_kind: MediaKind = MediaKind.VIDEO,
    allow_paid: bool,
    secrets: BrainSecrets | None = None,
    strict_paid_key: bool = False,
    require_structured: bool = True,
    now: datetime.datetime | None = None,
) -> list[AIModelSpec]:
    """Filtert & sortiert medienfähige Gemini-Modelle strikt entlang der gewählten Grundmodell-Sequenz + Health/Cooldown."""
    eff_paid = bool(allow_paid and tier == BrainTier.PAID)

    def _has_key(m: AIModelSpec) -> bool:
        if secrets is None:
            return True
        if eff_paid and strict_paid_key:
            return secrets.has_paid_only_key(m)
        return secrets.has_model_key(m, allow_paid=eff_paid)

    candidates = [
        m
        for m in models
        if m.enabled
        and is_media_capable_model(m, media_kind, require_structured=require_structured)
        and (eff_paid or m.is_free)
        and _has_key(m)
    ]

    ranked = sorted(
        enumerate(candidates),
        key=lambda pair: (
            _media_health_bucket(pair[1], secrets, allow_paid=eff_paid, now=now),
            pair[0],
        ),
    )
    return [pair[1] for pair in ranked]


def _order_models_for_preview(
    models: list[AIModelSpec],
    seq_ids: list[str],
    *,
    allow_paid: bool,
) -> list[AIModelSpec]:
    allowed = {m.id: m for m in models if m.enabled and not m.is_deep_agent and (allow_paid or m.is_free)}
    ordered = [allowed[mid] for mid in seq_ids if mid in allowed]
    seen = {m.id for m in ordered}
    ordered.extend(m for m in allowed.values() if m.id not in seen)
    return ordered


def preview_media_sequences(
    models: list[AIModelSpec],
    sequences: dict[BrainTier, TierSequenceConfig],
    *,
    media_kind: MediaKind = MediaKind.VIDEO,
    now: datetime.datetime | None = None,
) -> dict[BrainTier, tuple[list[AIModelSpec], list[AIModelSpec]]]:
    """Berechnet die Medienmodellreihenfolge je Modus (`FREE` Single-Sequenz, `PAID` Dual-Slot) entlang der Grundsequenz."""
    result: dict[BrainTier, tuple[list[AIModelSpec], list[AIModelSpec]]] = {}
    for tier in (BrainTier.FREE, BrainTier.PAID):
        seq = sequences.get(tier)
        if tier == BrainTier.FREE:
            free_ids = (seq.slot1_model_sequence or seq.model_sequence) if seq is not None else []
            free_base = _order_models_for_preview(models, free_ids, allow_paid=False)
            s1 = rank_media_models(free_base, BrainTier.FREE, media_kind=media_kind, allow_paid=False, now=now)
            result[tier] = (s1, [])
        else:
            s1_ids = (seq.slot1_model_sequence or seq.model_sequence) if seq is not None else []
            s2_ids = (seq.slot2_model_sequence or seq.paid_model_sequence or seq.model_sequence) if seq is not None else []
            free_base = _order_models_for_preview(models, s1_ids, allow_paid=False)
            paid_base = _order_models_for_preview(models, s2_ids, allow_paid=True)
            s1 = rank_media_models(free_base, BrainTier.PAID, media_kind=media_kind, allow_paid=False, now=now)
            s2_raw = rank_media_models(paid_base, BrainTier.PAID, media_kind=media_kind, allow_paid=True, now=now)
            s2 = _demote_duplicate_model(s2_raw, s1[0] if s1 else None)
            result[tier] = (s1, s2)
    return result


def _run_media_attempt(
    runner: UnifiedLLMRunner,
    model: AIModelSpec,
    media: MediaInput,
    prompt: str,
    *,
    schema_cls: type[ModelT] | None,
    system_instruction: str,
    effective_paid: bool,
    strict_paid_key: bool,
    generation_config: dict[str, Any] | None,
    upload_session: MediaUploadSession,
    max_attempts: int,
) -> Any:
    client = runner.get_genai_client(
        timeout_seconds=MEDIA_INTERACTION_TIMEOUT_SECONDS,
        model=model,
        allow_paid=effective_paid,
        strict_paid_key=strict_paid_key,
    )
    interaction_input = build_media_interaction_input(
        media, prompt, client=client, upload_session=upload_session
    )
    response_format: dict[str, Any] | None = (
        {
            "type": "text",
            "mime_type": "application/json",
            "schema": schema_cls.model_json_schema(),
        }
        if schema_cls is not None
        else None
    )
    eff_sys = system_instruction or (
        "Liefere präzises JSON entsprechend dem Schema." if schema_cls is not None else ""
    )
    raw = runner.run_gemini_input(
        model,
        interaction_input,
        system_instruction=eff_sys,
        response_format=response_format,
        timeout_seconds=MEDIA_INTERACTION_TIMEOUT_SECONDS,
        allow_paid=effective_paid,
        strict_paid_key=strict_paid_key,
        generation_config=generation_config,
        max_attempts=max_attempts,
        fallback_prompt_text=prompt,
    )
    if schema_cls is None:
        return raw
    raw_json = extract_json_object(raw)
    if not raw_json:
        raise BrainProviderError(f"Leere JSON-Antwort von '{model.model_id}'.")
    return schema_cls.model_validate_json(raw_json)


def _execute_media_slot_chain(
    repo: BrainRepository,
    runner: UnifiedLLMRunner,
    candidates: list[AIModelSpec],
    media: MediaInput,
    prompt: str,
    *,
    slot_name: str,
    use_paid: bool,
    strict_paid_key: bool,
    schema_cls: type[ModelT] | None,
    tier: BrainTier,
    system_instruction: str,
    upload_session: MediaUploadSession,
    max_attempts: int = 2,
    thinking_override: str = "",
    on_action: Callable[[str], None] | None = None,
) -> SlotOutcome:
    icon, label = _MEDIA_LABELS[media.kind]
    warnings: list[str] = []
    for model in candidates:
        gen_cfg = build_inference_generation_config(
            model,
            tier,
            allow_paid=use_paid,
            structured=(schema_cls is not None),
            media_kind=media.kind,
            override_level=thinking_override,
        )
        thinking = str((gen_cfg or {}).get("thinking_level") or "")
        if on_action:
            b_lbl = "Paid" if use_paid else "Free"
            on_action(f"{icon} {label} ({slot_name} · {b_lbl}) via {model.name}...")
        t_start = time.monotonic()
        try:
            val = _run_media_attempt(
                runner,
                model,
                media,
                prompt,
                schema_cls=schema_cls,
                system_instruction=system_instruction,
                effective_paid=use_paid,
                strict_paid_key=strict_paid_key,
                generation_config=gen_cfg,
                upload_session=upload_session,
                max_attempts=max_attempts,
            )
            if model.free_quota_limit > 0:
                record_quota_usage(repo, model_counts={model.id: 1})
            return SlotOutcome(
                slot_name=slot_name,
                value=val,
                model_id=model.id,
                model_name=model.name,
                used_paid=use_paid,
                thinking_level=thinking,
                latency_ms=int((time.monotonic() - t_start) * 1000),
                warnings=tuple(warnings),
            )
        except Exception as exc:  # noqa: BLE001
            kind = "Quota 429" if is_quota_error(exc) else "Fehler"
            warnings.append(f"{model.id}: {kind} ({str(exc)[:120]})")
    raise BrainProviderError(f"{slot_name} ({label}) fehlgeschlagen: {'; '.join(warnings)}")


def _resolve_media_slot_plans(
    repo: BrainRepository,
    secrets: BrainSecrets,
    tier: BrainTier,
    *,
    media_kind: MediaKind,
    paid_allowed: bool,
    require_structured: bool,
    usage_state: dict[str, Any] | None,
    task_profile: TaskProfileSpec | None = None,
) -> tuple[list[AIModelSpec], bool, list[AIModelSpec], bool, list[tuple[AIModelSpec, bool]], str]:
    """Leitet die Medien-Slots aus dem Task-Profil oder den optimierten Grundmodell-Sequenzen ab."""
    eff_paid = bool(paid_allowed and tier == BrainTier.PAID)
    if task_profile is not None:
        plan = resolve_task_plan(
            repo.list_models(),
            repo.list_tools(),
            repo.list_sequences(),
            task_profile,
            tier,
            paid_allowed=eff_paid,
            usage_state=usage_state,
            secrets=secrets,
            require_structured=require_structured,
        )
        s1 = rank_media_models(
            list(plan.slot1_models),
            tier,
            media_kind=media_kind,
            allow_paid=plan.slot1_paid,
            secrets=secrets,
            strict_paid_key=plan.slot1_paid,
            require_structured=require_structured,
        )
        if plan.execution_mode == ExecutionMode.SINGLE or not eff_paid:
            return s1, plan.slot1_paid, [], False, [], plan.thinking_level
        s2_raw = rank_media_models(
            list(plan.slot2_models),
            tier,
            media_kind=media_kind,
            allow_paid=plan.slot2_paid,
            secrets=secrets,
            strict_paid_key=plan.slot2_paid,
            require_structured=require_structured,
        )
        s2 = _demote_duplicate_model(s2_raw, s1[0] if s1 else None)
        if not s1 and s2:
            return s2, plan.slot2_paid, [], False, [], plan.thinking_level
        return s1, plan.slot1_paid, s2, (plan.slot2_paid and bool(s2)), list(plan.merge_models), plan.thinking_level

    s1_base, s1_paid, s2_base, s2_paid, merge_cands = resolve_tier_slot_plans(
        repo,
        secrets,
        tier,
        paid_allowed=eff_paid,
        require_structured=require_structured,
        usage_state=usage_state,
    )
    slot1_cands = rank_media_models(
        s1_base,
        tier,
        media_kind=media_kind,
        allow_paid=s1_paid,
        secrets=secrets,
        strict_paid_key=s1_paid,
        require_structured=require_structured,
    )
    if tier == BrainTier.FREE or not eff_paid:
        return slot1_cands, False, [], False, [], ""

    slot2_raw = rank_media_models(
        s2_base,
        tier,
        media_kind=media_kind,
        allow_paid=s2_paid,
        secrets=secrets,
        strict_paid_key=s2_paid,
        require_structured=require_structured,
    )
    slot2_cands = _demote_duplicate_model(slot2_raw, slot1_cands[0] if slot1_cands else None)
    if not slot1_cands and slot2_cands:
        return slot2_cands, s2_paid, [], False, merge_cands, ""
    return slot1_cands, s1_paid, slot2_cands, (s2_paid and bool(slot2_cands)), merge_cands, ""


def execute_tiered_media_structured_with_details(
    repo: BrainRepository,
    secrets: BrainSecrets,
    runner: UnifiedLLMRunner,
    source: str | Path | bytes,
    prompt: str,
    schema_cls: type[ModelT],
    *,
    media_kind: MediaKind = MediaKind.VIDEO,
    mime_type: str = "",
    tier: BrainTier = BrainTier.FREE,
    system_instruction: str = "",
    allow_paid: bool = False,
    paid_allowed: bool | None = None,
    task_profile: TaskProfileSpec | None = None,
    on_action: Callable[[str], None] | None = None,
) -> BrainMediaResult[ModelT]:
    """Analysiert Video/Audio/Bild strukturiert (`FREE`=Free-Sequencing, `PAID`=Single/Dual-Merge)."""
    t0 = time.monotonic()
    eff_paid = bool((allow_paid if paid_allowed is None else paid_allowed) and tier == BrainTier.PAID)
    media = validate_media_input(source, media_kind, mime_type)
    usage_state = repo.load_usage_quotas()
    slot1_cands, slot1_paid, slot2_cands, slot2_paid, merge_cands, thinking_override = _resolve_media_slot_plans(
        repo,
        secrets,
        tier,
        media_kind=media_kind,
        paid_allowed=eff_paid,
        require_structured=True,
        usage_state=usage_state,
        task_profile=task_profile,
    )
    if not slot1_cands and not slot2_cands:
        raise BrainProviderError(
            f"Kein {media_kind.value}-fähiges Gemini-Modell mit gültigem API-Key für Modus '{tier.value}' verfügbar."
        )

    result_cls = BrainVideoResult if media_kind == MediaKind.VIDEO else BrainMediaResult
    with MediaUploadSession() as upload_session:
        s1_fn = lambda: _execute_media_slot_chain(  # noqa: E731
            repo,
            runner,
            slot1_cands,
            media,
            prompt,
            slot_name="Free" if tier == BrainTier.FREE else "Slot 1",
            use_paid=slot1_paid,
            strict_paid_key=slot1_paid,
            schema_cls=schema_cls,
            tier=tier,
            system_instruction=system_instruction,
            upload_session=upload_session,
            thinking_override=thinking_override,
            on_action=on_action,
        )
        s2_fn = (
            lambda: _execute_media_slot_chain(  # noqa: E731
                repo,
                runner,
                slot2_cands,
                media,
                prompt,
                slot_name="Slot 2",
                use_paid=slot2_paid,
                strict_paid_key=slot2_paid,
                schema_cls=schema_cls,
                tier=tier,
                system_instruction=system_instruction,
                upload_session=upload_session,
                thinking_override=thinking_override,
                on_action=on_action,
            )
        ) if slot2_cands else None
        out1, out2, prior_warn = run_parallel_slots(s1_fn, s2_fn)

    merged = merge_structured_outcomes(
        out1,
        out2,
        original_prompt=prompt,
        schema_cls=schema_cls,
        runner=runner,
        tier=tier,
        merge_candidates=merge_cands if slot2_cands else [],
        system_instruction=system_instruction,
        timeout_seconds=MEDIA_INTERACTION_TIMEOUT_SECONDS,
        prior_warnings=prior_warn,
    )
    snap = peek_usage_snapshot()
    return result_cls(
        parsed=merged.parsed,
        model_used=merged.model_used,
        models_used=merged.models_used,
        merge_strategy=merged.merge_strategy,
        slot_results_count=merged.slot_results_count,
        media_kind=media_kind,
        tier=tier,
        budget_mode=compute_budget_mode(snap.events, snap.cost_usd),
        thinking_level=merged.thinking_level,
        input_tokens=snap.input_tokens,
        output_tokens=snap.output_tokens,
        thought_tokens=snap.thought_tokens,
        estimated_cost_usd=snap.cost_usd,
        latency_ms=int((time.monotonic() - t0) * 1000),
        warnings=merged.warnings,
    )


def execute_tiered_media_text(
    repo: BrainRepository,
    secrets: BrainSecrets,
    runner: UnifiedLLMRunner,
    source: str | Path | bytes,
    prompt: str,
    *,
    media_kind: MediaKind = MediaKind.VIDEO,
    mime_type: str = "",
    tier: BrainTier = BrainTier.FREE,
    system_instruction: str = "",
    allow_paid: bool = False,
    paid_allowed: bool | None = None,
    task_profile: TaskProfileSpec | None = None,
    on_action: Callable[[str], None] | None = None,
) -> BrainGenerationResult:
    """Analysiert Video/Audio/Bild als freien Text (`FREE`=Free-Sequencing, `PAID`=Single/Dual-Merge)."""
    t0 = time.monotonic()
    eff_paid = bool((allow_paid if paid_allowed is None else paid_allowed) and tier == BrainTier.PAID)
    media = validate_media_input(source, media_kind, mime_type)
    usage_state = repo.load_usage_quotas()
    slot1_cands, slot1_paid, slot2_cands, slot2_paid, merge_cands, thinking_override = _resolve_media_slot_plans(
        repo,
        secrets,
        tier,
        media_kind=media_kind,
        paid_allowed=eff_paid,
        require_structured=False,
        usage_state=usage_state,
        task_profile=task_profile,
    )
    if not slot1_cands and not slot2_cands:
        raise BrainProviderError(
            f"Kein {media_kind.value}-fähiges Gemini-Modell mit gültigem API-Key für Modus '{tier.value}' verfügbar."
        )

    with MediaUploadSession() as upload_session:
        s1_fn = lambda: _execute_media_slot_chain(  # noqa: E731
            repo,
            runner,
            slot1_cands,
            media,
            prompt,
            slot_name="Free" if tier == BrainTier.FREE else "Slot 1",
            use_paid=slot1_paid,
            strict_paid_key=slot1_paid,
            schema_cls=None,
            tier=tier,
            system_instruction=system_instruction,
            upload_session=upload_session,
            thinking_override=thinking_override,
            on_action=on_action,
        )
        s2_fn = (
            lambda: _execute_media_slot_chain(  # noqa: E731
                repo,
                runner,
                slot2_cands,
                media,
                prompt,
                slot_name="Slot 2",
                use_paid=slot2_paid,
                strict_paid_key=slot2_paid,
                schema_cls=None,
                tier=tier,
                system_instruction=system_instruction,
                upload_session=upload_session,
                thinking_override=thinking_override,
                on_action=on_action,
            )
        ) if slot2_cands else None
        out1, out2, prior_warn = run_parallel_slots(s1_fn, s2_fn)

    merged = merge_text_outcomes(
        out1,
        out2,
        original_prompt=prompt,
        runner=runner,
        tier=tier,
        merge_candidates=merge_cands if slot2_cands else [],
        system_instruction=system_instruction,
        timeout_seconds=MEDIA_INTERACTION_TIMEOUT_SECONDS,
        prior_warnings=prior_warn,
        on_action=on_action,
    )
    snap = peek_usage_snapshot()
    return BrainGenerationResult(
        text=merged.text,
        tier=tier,
        model_used=merged.model_used,
        models_used=merged.models_used,
        merge_strategy=merged.merge_strategy,
        slot_results_count=merged.slot_results_count,
        latency_ms=int((time.monotonic() - t0) * 1000),
        thinking_level=merged.thinking_level,
        budget_mode=compute_budget_mode(snap.events, snap.cost_usd),
        input_tokens=snap.input_tokens,
        output_tokens=snap.output_tokens,
        thought_tokens=snap.thought_tokens,
        estimated_cost_usd=snap.cost_usd,
        warnings=merged.warnings,
    )

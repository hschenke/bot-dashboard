"""Multimodale Analyse-Pipeline für Video, Audio & Bilder mit Tier-Dual-Merge."""

from __future__ import annotations

import datetime
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from ai_brain.enums import BrainTier, MediaKind, ModelProvider, ProbeStatus
from ai_brain.exceptions import BrainProviderError
from ai_brain.execution import _ordered_models, resolve_tier_slot_plans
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
from ai_brain.quotas import record_quota_usage
from ai_brain.storage import BrainRepository
from ai_brain.thinking import build_inference_generation_config

ModelT = TypeVar("ModelT", bound=BaseModel)

MEDIA_INTERACTION_TIMEOUT_SECONDS: float = 120.0
MEDIA_QUOTA_COOLDOWN_SECONDS: float = 900.0  # 15 Min Cooldown bei temporärem 429

_MEDIA_DEEP_ONLY_PREFIXES: tuple[str, ...] = (
    "gemini-4-neon",
    "gemini-4-argon",
    "gemini-4-carbon",
)
_MEDIA_SKIP_MODEL_MARKERS: tuple[str, ...] = (
    "tts",
    "embedding",
    "imagen",
    "veo",
    "transcribe",
    "aqa",
)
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

_VIDEO_FREE_PRIORITY: dict[BrainTier, tuple[str, ...]] = {
    BrainTier.FAST: (
        "gemini-3.8-flash",
        "gemini-4-hydrogen",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash-lite",
    ),
    BrainTier.STANDARD: (
        "gemini-3.8-flash",
        "gemini-4-hydrogen",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash-lite",
    ),
    BrainTier.DEEP: (
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash-lite",
    ),
}
_VIDEO_PAID_PRIORITY: dict[BrainTier, tuple[str, ...]] = {
    BrainTier.FAST: (
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash-lite",
    ),
    BrainTier.STANDARD: (
        "gemini-3.8-flash",
        "gemini-4-hydrogen",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash-lite",
    ),
    BrainTier.DEEP: (
        "gemini-4-neon",
        "gemini-4-argon",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-4-carbon",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
    ),
}
_IMAGE_AUDIO_FREE_PRIORITY: dict[BrainTier, tuple[str, ...]] = {
    BrainTier.FAST: (
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-4-hydrogen",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash-lite",
    ),
    BrainTier.STANDARD: (
        "gemini-3.8-flash",
        "gemini-4-hydrogen",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ),
    BrainTier.DEEP: (
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
    ),
}
_IMAGE_AUDIO_PAID_PRIORITY: dict[BrainTier, tuple[str, ...]] = {
    BrainTier.FAST: (
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-4-hydrogen",
    ),
    BrainTier.STANDARD: (
        "gemini-3.8-flash",
        "gemini-4-hydrogen",
        "gemini-4-neon",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
    ),
    BrainTier.DEEP: (
        "gemini-4-carbon",
        "gemini-4-neon",
        "gemini-4-argon",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
    ),
}
_DEEP_CHEAP_MEDIA_PRIORITY: tuple[str, ...] = (
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3.6-flash",
    "gemini-4-argon",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.5-flash-lite",
)

_MEDIA_LABELS: dict[MediaKind, tuple[str, str]] = {
    MediaKind.VIDEO: ("🎬", "Videoanalyse"),
    MediaKind.AUDIO: ("🎙️", "Audioanalyse"),
    MediaKind.IMAGE: ("🖼️", "Bildanalyse"),
}


def is_media_capable_model(
    model: AIModelSpec,
    media_kind: MediaKind = MediaKind.VIDEO,  # noqa: ARG001
    *,
    require_structured: bool = False,
) -> bool:
    """Prüft, ob ein Brain-Modell natives multimodales Gemini-Understanding unterstützt."""
    if model.provider != ModelProvider.GOOGLE_GEMINI or model.is_deep_agent:
        return False
    low = model.model_id.strip().lower()
    if not low.startswith("gemini-") or any(tok in low for tok in _MEDIA_SKIP_MODEL_MARKERS):
        return False
    return not require_structured or model.supports_structured_output


def _is_deep_only_media_model(model: AIModelSpec) -> bool:
    low = model.model_id.strip().lower()
    return any(low.startswith(prefix) for prefix in _MEDIA_DEEP_ONLY_PREFIXES)


def _media_priority_rank(
    model: AIModelSpec,
    tier: BrainTier,
    *,
    allow_paid: bool,
    media_kind: MediaKind,
    deep_cheap_slot: bool = False,
) -> int:
    if deep_cheap_slot:
        prefixes = _DEEP_CHEAP_MEDIA_PRIORITY
    elif media_kind == MediaKind.VIDEO:
        prefixes = (_VIDEO_PAID_PRIORITY if allow_paid else _VIDEO_FREE_PRIORITY).get(tier, ())
    else:
        prefixes = (_IMAGE_AUDIO_PAID_PRIORITY if allow_paid else _IMAGE_AUDIO_FREE_PRIORITY).get(tier, ())
    low = model.model_id.strip().lower()
    for idx, prefix in enumerate(prefixes):
        if low.startswith(prefix):
            return idx
    return len(prefixes)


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
    deep_cheap_slot: bool = False,
    now: datetime.datetime | None = None,
) -> list[AIModelSpec]:
    """Sortiert medienfähige Gemini-Modelle nach Health/Cooldown, Tier-Priorität & Kosten."""

    def _has_key(m: AIModelSpec) -> bool:
        if secrets is None:
            return True
        if allow_paid and strict_paid_key:
            return secrets.has_paid_only_key(m)
        return secrets.has_model_key(m, allow_paid=allow_paid)

    candidates = [
        m
        for m in models
        if m.enabled
        and is_media_capable_model(m, media_kind, require_structured=require_structured)
        and (allow_paid or m.is_free)
        and _has_key(m)
    ]
    if tier != BrainTier.DEEP:
        non_deep = [m for m in candidates if not _is_deep_only_media_model(m)]
        if non_deep:
            candidates = non_deep

    ranked = sorted(
        enumerate(candidates),
        key=lambda pair: (
            _media_health_bucket(pair[1], secrets, allow_paid=allow_paid, now=now),
            _media_priority_rank(
                pair[1], tier, allow_paid=allow_paid, media_kind=media_kind, deep_cheap_slot=deep_cheap_slot
            ),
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
    allowed = {m.id: m for m in models if m.enabled and (allow_paid or m.is_free)}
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
    """Berechnet die Slot-1- & Slot-2-Medienmodellreihenfolge je Tier für das Dashboard."""
    result: dict[BrainTier, tuple[list[AIModelSpec], list[AIModelSpec]]] = {}
    for tier in (BrainTier.FAST, BrainTier.STANDARD, BrainTier.DEEP):
        seq = sequences.get(tier)
        free_ids = seq.model_sequence if seq is not None else []
        paid_ids = (seq.paid_model_sequence or seq.model_sequence) if seq is not None else []
        free_base = _order_models_for_preview(models, free_ids, allow_paid=False)
        paid_base = _order_models_for_preview(models, paid_ids, allow_paid=True)
        if tier == BrainTier.FAST:
            s1 = rank_media_models(free_base, tier, media_kind=media_kind, allow_paid=False, now=now)
            s2 = rank_media_models(paid_base, tier, media_kind=media_kind, allow_paid=True, now=now)
        elif tier == BrainTier.STANDARD:
            s1 = rank_media_models(free_base, tier, media_kind=media_kind, allow_paid=False, now=now)
            s2_raw = rank_media_models(paid_base, tier, media_kind=media_kind, allow_paid=True, now=now)
            s2 = _demote_duplicate_model(s2_raw, s1[0] if s1 else None)
        else:
            s1 = rank_media_models(
                paid_base, tier, media_kind=media_kind, allow_paid=True, deep_cheap_slot=True, now=now
            )
            s2_raw = rank_media_models(paid_base, tier, media_kind=media_kind, allow_paid=True, now=now)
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
) -> tuple[list[AIModelSpec], bool, list[AIModelSpec], bool]:
    free_ordered = _ordered_models(repo, tier, allow_paid=False, usage_state=usage_state)
    free_cands = rank_media_models(
        free_ordered,
        tier,
        media_kind=media_kind,
        allow_paid=False,
        secrets=secrets,
        require_structured=require_structured,
    )
    if tier == BrainTier.FAST:
        paid_cands = (
            rank_media_models(
                _ordered_models(repo, tier, allow_paid=True, usage_state=usage_state),
                tier,
                media_kind=media_kind,
                allow_paid=True,
                secrets=secrets,
                strict_paid_key=True,
                require_structured=require_structured,
            )
            if paid_allowed
            else []
        )
        return free_cands, False, paid_cands, bool(paid_cands)

    if tier == BrainTier.STANDARD:
        if not paid_allowed:
            return free_cands, False, [], False
        paid_ordered = _ordered_models(repo, tier, allow_paid=True, usage_state=usage_state)
        paid_raw = rank_media_models(
            paid_ordered,
            tier,
            media_kind=media_kind,
            allow_paid=True,
            secrets=secrets,
            strict_paid_key=True,
            require_structured=require_structured,
        )
        paid_cands = _demote_duplicate_model(paid_raw, free_cands[0] if free_cands else None)
        if not free_cands and paid_cands:
            return paid_cands, True, [], False
        return free_cands, False, paid_cands, bool(paid_cands)

    # DEEP
    if paid_allowed:
        paid_ordered = _ordered_models(repo, tier, allow_paid=True, usage_state=usage_state)
        slot1_paid = rank_media_models(
            paid_ordered,
            tier,
            media_kind=media_kind,
            allow_paid=True,
            secrets=secrets,
            strict_paid_key=True,
            require_structured=require_structured,
            deep_cheap_slot=True,
        )
        slot2_raw = rank_media_models(
            paid_ordered,
            tier,
            media_kind=media_kind,
            allow_paid=True,
            secrets=secrets,
            strict_paid_key=True,
            require_structured=require_structured,
        )
        if slot1_paid:
            slot2_paid = _demote_duplicate_model(slot2_raw, slot1_paid[0])
            if len(slot2_paid) == 1 and slot2_paid[0].id == slot1_paid[0].id:
                slot2_paid = []
            return slot1_paid, True, slot2_paid, bool(slot2_paid)

    if len(free_cands) >= 2:
        slot2_free = _demote_duplicate_model(list(free_cands), free_cands[0])
        if slot2_free and slot2_free[0].id != free_cands[0].id:
            return free_cands, False, slot2_free, False
    return free_cands, False, [], False


def _run_fast_single_media(
    repo: BrainRepository,
    runner: UnifiedLLMRunner,
    free_cands: list[AIModelSpec],
    paid_cands: list[AIModelSpec],
    media: MediaInput,
    prompt: str,
    *,
    schema_cls: type[ModelT] | None,
    system_instruction: str,
    upload_session: MediaUploadSession,
    on_action: Callable[[str], None] | None = None,
) -> tuple[SlotOutcome, list[str]]:
    warnings: list[str] = []
    if free_cands:
        try:
            out = _execute_media_slot_chain(
                repo,
                runner,
                free_cands,
                media,
                prompt,
                slot_name="Fast",
                use_paid=False,
                strict_paid_key=False,
                schema_cls=schema_cls,
                tier=BrainTier.FAST,
                system_instruction=system_instruction,
                upload_session=upload_session,
                max_attempts=1 if paid_cands else 3,
                on_action=on_action,
            )
            warnings.extend(out.warnings)
            return out, warnings
        except BrainProviderError as exc:
            warnings.append(str(exc))
            if not paid_cands:
                raise
            if on_action:
                on_action("💰 Free-Tier ausgelastet — wechsle auf Paid-Fallback...")

    if paid_cands:
        out = _execute_media_slot_chain(
            repo,
            runner,
            paid_cands,
            media,
            prompt,
            slot_name="Fast Paid-Fallback",
            use_paid=True,
            strict_paid_key=True,
            schema_cls=schema_cls,
            tier=BrainTier.FAST,
            system_instruction=system_instruction,
            upload_session=upload_session,
            max_attempts=3,
            on_action=on_action,
        )
        warnings.extend(out.warnings)
        return out, warnings
    raise BrainProviderError(f"{_MEDIA_LABELS[media.kind][1]} fehlgeschlagen: {'; '.join(warnings)}")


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
    tier: BrainTier = BrainTier.FAST,
    system_instruction: str = "",
    allow_paid: bool = False,
    paid_allowed: bool | None = None,
    on_action: Callable[[str], None] | None = None,
) -> BrainMediaResult[ModelT]:
    """Analysiert Video/Audio/Bild strukturiert (Fast=Single Free->Paid, Standard/Deep=Dual+Text/JSON-Merge)."""
    t0 = time.monotonic()
    eff_paid = bool(allow_paid if paid_allowed is None else paid_allowed)
    media = validate_media_input(source, media_kind, mime_type)
    usage_state = repo.load_usage_quotas()
    slot1_cands, slot1_paid, slot2_cands, slot2_paid = _resolve_media_slot_plans(
        repo,
        secrets,
        tier,
        media_kind=media_kind,
        paid_allowed=eff_paid,
        require_structured=True,
        usage_state=usage_state,
    )
    if not slot1_cands and not slot2_cands:
        raise BrainProviderError(
            f"Kein {media_kind.value}-fähiges Gemini-Modell mit gültigem API-Key für Tier '{tier.value}' verfügbar."
        )

    result_cls = BrainVideoResult if media_kind == MediaKind.VIDEO else BrainMediaResult
    with MediaUploadSession() as upload_session:
        if tier == BrainTier.FAST:
            out, warn = _run_fast_single_media(
                repo,
                runner,
                slot1_cands,
                slot2_cands,
                media,
                prompt,
                schema_cls=schema_cls,
                system_instruction=system_instruction,
                upload_session=upload_session,
                on_action=on_action,
            )
            snap = peek_usage_snapshot()
            return result_cls(
                parsed=out.value,
                model_used=out.model_id,
                models_used=[out.model_id],
                merge_strategy="single",
                slot_results_count=1,
                media_kind=media_kind,
                tier=tier,
                budget_mode=compute_budget_mode(snap.events, snap.cost_usd),
                thinking_level=out.thinking_level,
                input_tokens=snap.input_tokens,
                output_tokens=snap.output_tokens,
                thought_tokens=snap.thought_tokens,
                estimated_cost_usd=snap.cost_usd,
                latency_ms=int((time.monotonic() - t0) * 1000),
                warnings=warn,
            )

        s1_fn = lambda: _execute_media_slot_chain(  # noqa: E731
            repo,
            runner,
            slot1_cands,
            media,
            prompt,
            slot_name="Slot 1",
            use_paid=slot1_paid,
            strict_paid_key=slot1_paid,
            schema_cls=schema_cls,
            tier=tier,
            system_instruction=system_instruction,
            upload_session=upload_session,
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
                on_action=on_action,
            )
        ) if slot2_cands else None
        out1, out2, prior_warn = run_parallel_slots(s1_fn, s2_fn)

    _, _, _, _, merge_cands = resolve_tier_slot_plans(
        repo, secrets, tier, paid_allowed=eff_paid, require_structured=True, usage_state=usage_state
    )
    merged = merge_structured_outcomes(
        out1,
        out2,
        original_prompt=prompt,
        schema_cls=schema_cls,
        runner=runner,
        tier=tier,
        merge_candidates=merge_cands,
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
    tier: BrainTier = BrainTier.FAST,
    system_instruction: str = "",
    allow_paid: bool = False,
    paid_allowed: bool | None = None,
    on_action: Callable[[str], None] | None = None,
) -> BrainGenerationResult:
    """Analysiert Video/Audio/Bild als freien Text (Fast=Single Free->Paid, Standard/Deep=Dual+Text-Merge)."""
    t0 = time.monotonic()
    eff_paid = bool(allow_paid if paid_allowed is None else paid_allowed)
    media = validate_media_input(source, media_kind, mime_type)
    usage_state = repo.load_usage_quotas()
    slot1_cands, slot1_paid, slot2_cands, slot2_paid = _resolve_media_slot_plans(
        repo,
        secrets,
        tier,
        media_kind=media_kind,
        paid_allowed=eff_paid,
        require_structured=False,
        usage_state=usage_state,
    )
    if not slot1_cands and not slot2_cands:
        raise BrainProviderError(
            f"Kein {media_kind.value}-fähiges Gemini-Modell mit gültigem API-Key für Tier '{tier.value}' verfügbar."
        )

    with MediaUploadSession() as upload_session:
        if tier == BrainTier.FAST:
            out, warn = _run_fast_single_media(
                repo,
                runner,
                slot1_cands,
                slot2_cands,
                media,
                prompt,
                schema_cls=None,
                system_instruction=system_instruction,
                upload_session=upload_session,
                on_action=on_action,
            )
            snap = peek_usage_snapshot()
            return BrainGenerationResult(
                text=str(out.value),
                tier=tier,
                model_used=out.model_id,
                models_used=[out.model_id],
                merge_strategy="single",
                slot_results_count=1,
                latency_ms=int((time.monotonic() - t0) * 1000),
                thinking_level=out.thinking_level,
                budget_mode=compute_budget_mode(snap.events, snap.cost_usd),
                input_tokens=snap.input_tokens,
                output_tokens=snap.output_tokens,
                thought_tokens=snap.thought_tokens,
                estimated_cost_usd=snap.cost_usd,
                warnings=warn,
            )

        s1_fn = lambda: _execute_media_slot_chain(  # noqa: E731
            repo,
            runner,
            slot1_cands,
            media,
            prompt,
            slot_name="Slot 1",
            use_paid=slot1_paid,
            strict_paid_key=slot1_paid,
            schema_cls=None,
            tier=tier,
            system_instruction=system_instruction,
            upload_session=upload_session,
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
                on_action=on_action,
            )
        ) if slot2_cands else None
        out1, out2, prior_warn = run_parallel_slots(s1_fn, s2_fn)

    _, _, _, _, merge_cands = resolve_tier_slot_plans(
        repo, secrets, tier, paid_allowed=eff_paid, require_structured=False, usage_state=usage_state
    )
    merged = merge_text_outcomes(
        out1,
        out2,
        original_prompt=prompt,
        runner=runner,
        tier=tier,
        merge_candidates=merge_cands,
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

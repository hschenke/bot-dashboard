"""Abwärtskompatible Video-Fassade auf Basis des multimodalen `ai_brain.media`-Pakets."""

from __future__ import annotations

import datetime
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from ai_brain.enums import BrainTier, MediaKind
from ai_brain.exceptions import BrainValidationError
from ai_brain.execution import _ordered_models
from ai_brain.llm_runner import UnifiedLLMRunner
from ai_brain.media import (
    ALLOWED_VIDEO_MIME_TYPES,
    DEFAULT_VIDEO_MIME_TYPE,
    MAX_VIDEO_FILE_BYTES,
    MEDIA_INTERACTION_TIMEOUT_SECONDS,
    MEDIA_QUOTA_COOLDOWN_SECONDS,
    execute_tiered_media_structured_with_details,
    execute_tiered_media_text,
    is_media_capable_model,
    preview_media_sequences,
    rank_media_models,
    validate_media_input,
)
from ai_brain.media.transport import (
    MEDIA_FILE_MAX_WAIT_SECONDS,
    MEDIA_FILE_POLL_INTERVAL_SECONDS,
)
from ai_brain.models import (
    AIModelSpec,
    BrainGenerationResult,
    BrainSecrets,
    BrainVideoResult,
    TierSequenceConfig,
)
from ai_brain.profiles import TaskProfileSpec
from ai_brain.storage import BrainRepository

ModelT = TypeVar("ModelT", bound=BaseModel)

VIDEO_FILE_MAX_WAIT_SECONDS = MEDIA_FILE_MAX_WAIT_SECONDS
VIDEO_FILE_POLL_INTERVAL_SECONDS = MEDIA_FILE_POLL_INTERVAL_SECONDS
VIDEO_INTERACTION_TIMEOUT_SECONDS = MEDIA_INTERACTION_TIMEOUT_SECONDS
VIDEO_QUOTA_COOLDOWN_SECONDS = MEDIA_QUOTA_COOLDOWN_SECONDS

__all__ = [
    "ALLOWED_VIDEO_MIME_TYPES",
    "DEFAULT_VIDEO_MIME_TYPE",
    "MAX_VIDEO_FILE_BYTES",
    "VIDEO_FILE_MAX_WAIT_SECONDS",
    "VIDEO_FILE_POLL_INTERVAL_SECONDS",
    "VIDEO_INTERACTION_TIMEOUT_SECONDS",
    "VIDEO_QUOTA_COOLDOWN_SECONDS",
    "_select_video_candidates",
    "_validate_video_input",
    "execute_tiered_video_structured",
    "execute_tiered_video_structured_with_details",
    "execute_tiered_video_text",
    "is_video_capable_model",
    "preview_video_sequences",
    "rank_video_models",
]


def is_video_capable_model(model: AIModelSpec, *, require_structured: bool = False) -> bool:
    """Prüft, ob ein Brain-Modell natives Gemini-Video-Input über die Files API unterstützt."""
    return is_media_capable_model(model, MediaKind.VIDEO, require_structured=require_structured)


def _validate_video_input(video_path: str | Path, mime_type: str) -> tuple[Path, str]:
    media = validate_media_input(video_path, MediaKind.VIDEO, mime_type)
    if media.path is None:
        raise BrainValidationError("Ungültiger Videopfad.")
    return media.path, media.mime_type


def rank_video_models(
    models: list[AIModelSpec],
    tier: BrainTier,
    *,
    allow_paid: bool,
    secrets: BrainSecrets | None = None,
    require_structured: bool = True,
    now: datetime.datetime | None = None,
) -> list[AIModelSpec]:
    """Sortiert videofähige Gemini-Modelle nach Health/Cooldown, Tier-Priorität und Kosten."""
    return rank_media_models(
        models,
        tier,
        media_kind=MediaKind.VIDEO,
        allow_paid=allow_paid,
        secrets=secrets,
        require_structured=require_structured,
        now=now,
    )


def _select_video_candidates(
    repo: BrainRepository,
    secrets: BrainSecrets,
    tier: BrainTier,
    *,
    allow_paid: bool,
    require_structured: bool,
    usage_state: dict[str, Any] | None,
    now: datetime.datetime | None = None,
) -> list[AIModelSpec]:
    ordered = _ordered_models(repo, tier, allow_paid=allow_paid, usage_state=usage_state)
    return rank_video_models(
        ordered,
        tier,
        allow_paid=allow_paid,
        secrets=secrets,
        require_structured=require_structured,
        now=now,
    )


def preview_video_sequences(
    models: list[AIModelSpec],
    sequences: dict[BrainTier, TierSequenceConfig],
    *,
    now: datetime.datetime | None = None,
) -> dict[BrainTier, tuple[list[AIModelSpec], list[AIModelSpec]]]:
    """Berechnet die aktuelle Video-Modellreihenfolge je Tier für das Dashboard."""
    return preview_media_sequences(models, sequences, media_kind=MediaKind.VIDEO, now=now)


def execute_tiered_video_structured_with_details(
    repo: BrainRepository,
    secrets: BrainSecrets,
    runner: UnifiedLLMRunner,
    video_path: str | Path,
    prompt: str,
    schema_cls: type[ModelT],
    *,
    mime_type: str = DEFAULT_VIDEO_MIME_TYPE,
    tier: BrainTier = BrainTier.FREE,
    system_instruction: str = "",
    allow_paid: bool = False,
    paid_allowed: bool | None = None,
    task_profile: TaskProfileSpec | None = None,
    on_action: Callable[[str], None] | None = None,
) -> BrainVideoResult[ModelT]:
    """Analysiert ein Video multimodal via Gemini Files API und liefert Schema + Telemetrie."""
    res = execute_tiered_media_structured_with_details(
        repo,
        secrets,
        runner,
        video_path,
        prompt,
        schema_cls,
        media_kind=MediaKind.VIDEO,
        mime_type=mime_type,
        tier=tier,
        system_instruction=system_instruction,
        allow_paid=allow_paid,
        paid_allowed=paid_allowed,
        task_profile=task_profile,
        on_action=on_action,
    )
    if isinstance(res, BrainVideoResult):
        return res
    return BrainVideoResult(**{**res.model_dump(exclude={"parsed"}), "parsed": res.parsed})


def execute_tiered_video_structured(
    repo: BrainRepository,
    secrets: BrainSecrets,
    runner: UnifiedLLMRunner,
    video_path: str | Path,
    prompt: str,
    schema_cls: type[ModelT],
    *,
    mime_type: str = DEFAULT_VIDEO_MIME_TYPE,
    tier: BrainTier = BrainTier.FREE,
    system_instruction: str = "",
    allow_paid: bool = False,
    paid_allowed: bool | None = None,
    task_profile: TaskProfileSpec | None = None,
    on_action: Callable[[str], None] | None = None,
) -> tuple[ModelT, str]:
    """Analysiert ein Video multimodal via Gemini Files API und liefert strukturiertes JSON."""
    res = execute_tiered_video_structured_with_details(
        repo,
        secrets,
        runner,
        video_path,
        prompt,
        schema_cls,
        mime_type=mime_type,
        tier=tier,
        system_instruction=system_instruction,
        allow_paid=allow_paid,
        paid_allowed=paid_allowed,
        task_profile=task_profile,
        on_action=on_action,
    )
    return res.parsed, res.model_used


def execute_tiered_video_text(
    repo: BrainRepository,
    secrets: BrainSecrets,
    runner: UnifiedLLMRunner,
    video_path: str | Path,
    prompt: str,
    *,
    mime_type: str = DEFAULT_VIDEO_MIME_TYPE,
    tier: BrainTier = BrainTier.FREE,
    system_instruction: str = "",
    allow_paid: bool = False,
    paid_allowed: bool | None = None,
    task_profile: TaskProfileSpec | None = None,
    on_action: Callable[[str], None] | None = None,
) -> BrainGenerationResult:
    """Analysiert ein Video multimodal via Gemini Files API und liefert freien Text."""
    return execute_tiered_media_text(
        repo,
        secrets,
        runner,
        video_path,
        prompt,
        media_kind=MediaKind.VIDEO,
        mime_type=mime_type,
        tier=tier,
        system_instruction=system_instruction,
        allow_paid=allow_paid,
        paid_allowed=paid_allowed,
        task_profile=task_profile,
        on_action=on_action,
    )

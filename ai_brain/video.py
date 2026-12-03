"""Multimodale Gemini-Videoanalyse über Files API + Interactions API mit Free/Paid-Failover."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from ai_brain.enums import BrainTier, ModelProvider
from ai_brain.exceptions import BrainProviderError, BrainValidationError
from ai_brain.execution import _can_try_free_first, _ordered_models
from ai_brain.llm_runner import (
    UnifiedLLMRunner,
    extract_json_object,
    is_quota_error,
    is_transient_llm_error,
    peek_accumulated_usage,
)
from ai_brain.models import AIModelSpec, BrainGenerationResult, BrainSecrets
from ai_brain.quotas import record_quota_usage
from ai_brain.storage import BrainRepository
from ai_brain.thinking import build_inference_generation_config

logger = logging.getLogger(__name__)
ModelT = TypeVar("ModelT", bound=BaseModel)

DEFAULT_VIDEO_MIME_TYPE: str = "video/mp4"
ALLOWED_VIDEO_MIME_TYPES: frozenset[str] = frozenset(
    {
        "video/mp4",
        "video/mpeg",
        "video/mov",
        "video/quicktime",
        "video/avi",
        "video/x-msvideo",
        "video/x-flv",
        "video/mpg",
        "video/webm",
        "video/wmv",
        "video/3gpp",
        "video/x-matroska",
    }
)
MAX_VIDEO_FILE_BYTES: int = 2 * 1024 * 1024 * 1024  # Gemini Files API Limit: 2 GiB
VIDEO_FILE_MAX_WAIT_SECONDS: float = 180.0
VIDEO_FILE_POLL_INTERVAL_SECONDS: float = 2.0
VIDEO_INTERACTION_TIMEOUT_SECONDS: float = 120.0


def is_video_capable_model(model: AIModelSpec, *, require_structured: bool = False) -> bool:
    """Prüft, ob ein Brain-Modell natives Gemini-Video-Input über die Files API unterstützt."""
    if model.provider != ModelProvider.GOOGLE_GEMINI or model.is_deep_agent:
        return False
    if not model.model_id.strip().lower().startswith("gemini-"):
        return False
    return not require_structured or model.supports_structured_output


def _validate_video_input(video_path: str | Path, mime_type: str) -> tuple[Path, str]:
    clean_mime = (mime_type or DEFAULT_VIDEO_MIME_TYPE).strip().lower()
    if clean_mime not in ALLOWED_VIDEO_MIME_TYPES:
        raise BrainValidationError(f"Nicht unterstützter Video-MIME-Type: '{clean_mime}'.")
    try:
        resolved = Path(video_path).expanduser().resolve()
    except OSError as exc:
        raise BrainValidationError(f"Ungültiger Videopfad: {exc}") from exc
    if not resolved.is_file():
        raise BrainValidationError(f"Videodatei '{resolved.name}' existiert nicht.")
    size_bytes = resolved.stat().st_size
    if size_bytes <= 0:
        raise BrainValidationError(f"Videodatei '{resolved.name}' ist leer (0 Bytes).")
    if size_bytes > MAX_VIDEO_FILE_BYTES:
        raise BrainValidationError(
            f"Videodatei '{resolved.name}' überschreitet das Limit von 2 GiB."
        )
    return resolved, clean_mime


def _extract_file_state(file_obj: Any) -> str:
    state = getattr(file_obj, "state", None)
    if state is None:
        return ""
    name = getattr(state, "name", None)
    return str(name if name is not None else state).upper()


def _safe_delete_uploaded_file(client: Any, uploaded: Any) -> None:
    file_name = getattr(uploaded, "name", None)
    if not file_name:
        return
    try:
        client.files.delete(name=file_name)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Gemini Video-Temp-Datei '%s' nicht gelöscht: %s", file_name, exc)


def _upload_and_wait_active(
    client: Any,
    path: Path,
    mime_type: str,
    *,
    max_wait_seconds: float = VIDEO_FILE_MAX_WAIT_SECONDS,
    poll_interval_seconds: float = VIDEO_FILE_POLL_INTERVAL_SECONDS,
) -> Any:
    uploaded = client.files.upload(file=str(path), config={"mime_type": mime_type})
    sleep_s = 0.0 if "PYTEST_CURRENT_TEST" in os.environ else poll_interval_seconds
    deadline = time.monotonic() + max_wait_seconds
    try:
        while True:
            state_name = _extract_file_state(uploaded)
            if state_name in {"ACTIVE", ""}:
                return uploaded
            if state_name == "FAILED":
                raise BrainProviderError(
                    f"Gemini File-Processing fehlgeschlagen für '{path.name}'."
                )
            if time.monotonic() >= deadline:
                raise BrainProviderError(
                    f"Timeout beim Gemini Video-Processing nach {max_wait_seconds:.0f}s."
                )
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            uploaded = client.files.get(name=uploaded.name)
    except Exception:
        _safe_delete_uploaded_file(client, uploaded)
        raise


def _ensure_uploaded(
    uploaded_by_client: dict[int, tuple[Any, Any]],
    client: Any,
    path: Path,
    mime_type: str,
) -> Any:
    key = id(client)
    if key in uploaded_by_client:
        cached = uploaded_by_client[key][1]
        if cached is None:
            raise BrainProviderError("Video-Upload/Processing für diesen Key fehlgeschlagen.")
        return cached
    try:
        uploaded = _upload_and_wait_active(client, path, mime_type)
    except Exception:
        uploaded_by_client[key] = (client, None)
        raise
    uploaded_by_client[key] = (client, uploaded)
    return uploaded


def _cleanup_uploaded_files(uploaded_by_client: dict[int, tuple[Any, Any]]) -> None:
    for client, uploaded in uploaded_by_client.values():
        if uploaded is not None:
            _safe_delete_uploaded_file(client, uploaded)


def _build_video_interaction_input(
    uploaded: Any,
    mime_type: str,
    prompt: str,
) -> list[dict[str, Any]]:
    eff_mime = getattr(uploaded, "mime_type", None) or mime_type
    return [
        {"type": "video", "uri": uploaded.uri, "mime_type": eff_mime},
        {"type": "text", "text": prompt},
    ]


def _run_video_attempt(
    runner: UnifiedLLMRunner,
    model: AIModelSpec,
    path: Path,
    mime_type: str,
    prompt: str,
    *,
    schema_cls: type[ModelT] | None,
    system_instruction: str,
    effective_paid: bool,
    generation_config: dict[str, Any] | None,
    uploaded_by_client: dict[int, tuple[Any, Any]],
    max_attempts: int,
) -> Any:
    client = runner.get_genai_client(
        timeout_seconds=VIDEO_INTERACTION_TIMEOUT_SECONDS,
        model=model,
        allow_paid=effective_paid,
    )
    uploaded = _ensure_uploaded(uploaded_by_client, client, path, mime_type)
    interaction_input = _build_video_interaction_input(uploaded, mime_type, prompt)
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
        timeout_seconds=VIDEO_INTERACTION_TIMEOUT_SECONDS,
        allow_paid=effective_paid,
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


def _run_video_free_first(
    runner: UnifiedLLMRunner,
    secrets: BrainSecrets,
    model: AIModelSpec,
    path: Path,
    mime_type: str,
    prompt: str,
    *,
    schema_cls: type[ModelT] | None,
    system_instruction: str,
    allow_paid: bool,
    generation_config: dict[str, Any] | None,
    usage_state: dict[str, Any] | None,
    uploaded_by_client: dict[int, tuple[Any, Any]],
    on_action: Callable[[str], None] | None = None,
) -> Any:
    """Probiert Videoanalyse bei Free/Paid-Modellen erst über Free ($0), bei 503/429 über Paid."""
    if not _can_try_free_first(model, secrets, allow_paid=allow_paid, usage_state=usage_state):
        return _run_video_attempt(
            runner,
            model,
            path,
            mime_type,
            prompt,
            schema_cls=schema_cls,
            system_instruction=system_instruction,
            effective_paid=bool(allow_paid or not model.is_free),
            generation_config=generation_config,
            uploaded_by_client=uploaded_by_client,
            max_attempts=3,
        )
    has_paid_fallback = secrets.has_distinct_paid_key(model)
    try:
        return _run_video_attempt(
            runner,
            model,
            path,
            mime_type,
            prompt,
            schema_cls=schema_cls,
            system_instruction=system_instruction,
            effective_paid=False,
            generation_config=generation_config,
            uploaded_by_client=uploaded_by_client,
            max_attempts=1 if has_paid_fallback else 3,
        )
    except Exception as exc:
        if not has_paid_fallback or not (is_quota_error(exc) or is_transient_llm_error(exc)):
            raise
        if on_action:
            on_action(f"💰 Free-Tier ausgelastet — wechsle auf Paid-Key für {model.name}...")
        return _run_video_attempt(
            runner,
            model,
            path,
            mime_type,
            prompt,
            schema_cls=schema_cls,
            system_instruction=system_instruction,
            effective_paid=True,
            generation_config=generation_config,
            uploaded_by_client=uploaded_by_client,
            max_attempts=3,
        )


def _select_video_candidates(
    repo: BrainRepository,
    secrets: BrainSecrets,
    tier: BrainTier,
    *,
    allow_paid: bool,
    require_structured: bool,
    usage_state: dict[str, Any] | None,
) -> list[AIModelSpec]:
    ordered = _ordered_models(repo, tier, allow_paid=allow_paid, usage_state=usage_state)
    return [
        m
        for m in ordered
        if is_video_capable_model(m, require_structured=require_structured)
        and secrets.has_model_key(m, allow_paid=allow_paid)
    ]


def execute_tiered_video_structured(
    repo: BrainRepository,
    secrets: BrainSecrets,
    runner: UnifiedLLMRunner,
    video_path: str | Path,
    prompt: str,
    schema_cls: type[ModelT],
    *,
    mime_type: str = DEFAULT_VIDEO_MIME_TYPE,
    tier: BrainTier = BrainTier.FAST,
    system_instruction: str = "",
    allow_paid: bool = False,
    on_action: Callable[[str], None] | None = None,
) -> tuple[ModelT, str]:
    """Analysiert ein Video multimodal via Gemini Files API und liefert strukturiertes JSON."""
    path, clean_mime = _validate_video_input(video_path, mime_type)
    usage_state = repo.load_usage_quotas()
    candidates = _select_video_candidates(
        repo,
        secrets,
        tier,
        allow_paid=allow_paid,
        require_structured=True,
        usage_state=usage_state,
    )
    if not candidates:
        raise BrainProviderError(
            f"Kein videofähiges Gemini-Modell mit gültigem API-Key für Tier '{tier.value}' verfügbar."
        )

    uploaded_by_client: dict[int, tuple[Any, Any]] = {}
    warnings: list[str] = []
    try:
        for model in candidates:
            gen_cfg = build_inference_generation_config(
                model, tier, allow_paid=allow_paid, structured=True
            )
            if on_action:
                on_action(f"🎬 Videoanalyse via {model.name}...")
            try:
                parsed = _run_video_free_first(
                    runner,
                    secrets,
                    model,
                    path,
                    clean_mime,
                    prompt,
                    schema_cls=schema_cls,
                    system_instruction=system_instruction,
                    allow_paid=allow_paid,
                    generation_config=gen_cfg,
                    usage_state=usage_state,
                    uploaded_by_client=uploaded_by_client,
                    on_action=on_action,
                )
                if model.free_quota_limit > 0:
                    record_quota_usage(repo, model_counts={model.id: 1})
                return parsed, model.id
            except Exception as exc:  # noqa: BLE001
                kind = "Quota 429" if is_quota_error(exc) else "Fehler"
                warnings.append(f"{model.id}: {kind} ({str(exc)[:120]})")
        raise BrainProviderError(f"Videoanalyse (Structured) fehlgeschlagen: {'; '.join(warnings)}")
    finally:
        _cleanup_uploaded_files(uploaded_by_client)


def execute_tiered_video_text(
    repo: BrainRepository,
    secrets: BrainSecrets,
    runner: UnifiedLLMRunner,
    video_path: str | Path,
    prompt: str,
    *,
    mime_type: str = DEFAULT_VIDEO_MIME_TYPE,
    tier: BrainTier = BrainTier.FAST,
    system_instruction: str = "",
    allow_paid: bool = False,
    on_action: Callable[[str], None] | None = None,
) -> BrainGenerationResult:
    """Analysiert ein Video multimodal via Gemini Files API und liefert freien Text."""
    t0 = time.monotonic()
    path, clean_mime = _validate_video_input(video_path, mime_type)
    usage_state = repo.load_usage_quotas()
    candidates = _select_video_candidates(
        repo,
        secrets,
        tier,
        allow_paid=allow_paid,
        require_structured=False,
        usage_state=usage_state,
    )
    if not candidates:
        raise BrainProviderError(
            f"Kein videofähiges Gemini-Modell mit gültigem API-Key für Tier '{tier.value}' verfügbar."
        )

    uploaded_by_client: dict[int, tuple[Any, Any]] = {}
    warnings: list[str] = []
    try:
        for model in candidates:
            gen_cfg = build_inference_generation_config(model, tier, allow_paid=allow_paid)
            thinking = str((gen_cfg or {}).get("thinking_level") or "")
            if on_action:
                on_action(f"🎬 Videoanalyse via {model.name}...")
            try:
                text = _run_video_free_first(
                    runner,
                    secrets,
                    model,
                    path,
                    clean_mime,
                    prompt,
                    schema_cls=None,
                    system_instruction=system_instruction,
                    allow_paid=allow_paid,
                    generation_config=gen_cfg,
                    usage_state=usage_state,
                    uploaded_by_client=uploaded_by_client,
                    on_action=on_action,
                )
                if model.free_quota_limit > 0:
                    record_quota_usage(repo, model_counts={model.id: 1})
                in_tok, out_tok, est_cost = peek_accumulated_usage()
                return BrainGenerationResult(
                    text=text,
                    tier=tier,
                    model_used=model.id,
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    thinking_level=thinking,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    estimated_cost_usd=est_cost if allow_paid else 0.0,
                    warnings=warnings,
                )
            except Exception as exc:  # noqa: BLE001
                kind = "Quota 429" if is_quota_error(exc) else "Fehler"
                warnings.append(f"{model.id}: {kind} ({str(exc)[:120]})")
        raise BrainProviderError(f"Videoanalyse fehlgeschlagen: {'; '.join(warnings)}")
    finally:
        _cleanup_uploaded_files(uploaded_by_client)

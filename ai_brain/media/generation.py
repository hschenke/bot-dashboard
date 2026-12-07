"""Erweiterbare Generator-Registry für künftige Bild-, Audio- & Video-Generierung."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ai_brain.enums import MediaKind
from ai_brain.exceptions import BrainProviderError
from ai_brain.llm_runner import UnifiedLLMRunner
from ai_brain.media.types import BrainMediaGenerationResult, MediaGenerationRequest
from ai_brain.models import BrainSecrets
from ai_brain.storage import BrainRepository

MediaGeneratorHandler = Callable[
    [BrainRepository, BrainSecrets, UnifiedLLMRunner, MediaGenerationRequest],
    BrainMediaGenerationResult,
]

MEDIA_GENERATION_MODEL_HINTS: dict[MediaKind, tuple[str, ...]] = {
    MediaKind.IMAGE: (
        "gemini-nano-banana-2.1",
        "gemini-3-pro-image",
        "gemini-3.1-flash-lite-image",
    ),
    MediaKind.AUDIO: (
        "gemini-3.8-flash-tts",
        "gemini-3.8-flash-lite-tts",
    ),
    MediaKind.VIDEO: ("gemini-omni-1.1-flash",),
}

_GENERATOR_REGISTRY: dict[MediaKind, MediaGeneratorHandler] = {}


def register_media_generator(kind: MediaKind, handler: MediaGeneratorHandler) -> None:
    """Registriert einen Generator-Handler für einen Medientyp (`IMAGE`, `AUDIO`, `VIDEO`)."""
    _GENERATOR_REGISTRY[kind] = handler


def get_media_generator(kind: MediaKind) -> MediaGeneratorHandler | None:
    """Liefert den registrierten Generator-Handler für `kind` (oder `None`)."""
    return _GENERATOR_REGISTRY.get(kind)


def list_supported_generation_kinds() -> tuple[MediaKind, ...]:
    """Listet aktuell registrierte Medien-Generierungstypen auf."""
    return tuple(_GENERATOR_REGISTRY.keys())


def execute_media_generation(
    repo: BrainRepository,
    secrets: BrainSecrets,
    runner: UnifiedLLMRunner,
    request: MediaGenerationRequest,
    **_extra: Any,
) -> BrainMediaGenerationResult:
    """Delegiert eine vorbereitete Medien-Generierung an den registrierten Handler."""
    handler = get_media_generator(request.kind)
    if handler is None:
        hints = ", ".join(MEDIA_GENERATION_MODEL_HINTS.get(request.kind, ()))
        raise BrainProviderError(
            f"Medien-Generierung für '{request.kind.value}' ist vorbereitet, aber noch nicht aktiviert "
            f"(geplante Modelle: {hints})."
        )
    return handler(repo, secrets, runner, request)

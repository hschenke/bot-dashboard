"""Typen, Konstanten, MIME-Whitelists & Eingabe-/Ausgabe-Modelle für multimodale Medien."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ai_brain.enums import BrainTier, MediaKind

DEFAULT_VIDEO_MIME_TYPE: str = "video/mp4"
DEFAULT_AUDIO_MIME_TYPE: str = "audio/mpeg"
DEFAULT_IMAGE_MIME_TYPE: str = "image/jpeg"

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
ALLOWED_AUDIO_MIME_TYPES: frozenset[str] = frozenset(
    {
        "audio/wav",
        "audio/x-wav",
        "audio/mp3",
        "audio/mpeg",
        "audio/aiff",
        "audio/aac",
        "audio/ogg",
        "audio/flac",
        "audio/mp4",
        "audio/m4a",
        "audio/x-m4a",
        "audio/webm",
    }
)
ALLOWED_IMAGE_MIME_TYPES: frozenset[str] = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/heic",
        "image/heif",
        "image/gif",
    }
)

INLINE_MEDIA_MAX_BYTES: int = 20 * 1024 * 1024  # 20 MiB Inline-Limit für Audio & Bilder
MAX_VIDEO_FILE_BYTES: int = 2 * 1024 * 1024 * 1024  # Gemini Files API Limit: 2 GiB
MAX_AUDIO_FILE_BYTES: int = 2 * 1024 * 1024 * 1024  # Gemini Files API Limit: 2 GiB
MAX_IMAGE_FILE_BYTES: int = 100 * 1024 * 1024  # 100 MiB


@dataclass(frozen=True)
class MediaInput:
    """Validierte, unveränderliche Medienquelle (Pfad oder Rohbytes) für Analyse-Calls."""

    kind: MediaKind
    mime_type: str
    label: str
    size_bytes: int
    path: Path | None = None
    data: bytes | None = None


class MediaGenerationRequest(BaseModel):
    """Vorbereitete Anfrage-Spezifikation für künftige Bild-, Audio- und Video-Generierung."""

    model_config = ConfigDict(frozen=True)

    kind: MediaKind
    prompt: str = Field(min_length=1, max_length=4000)
    tier: BrainTier = BrainTier.STANDARD
    mime_type: str = Field(default="", max_length=80)
    aspect_ratio: str = Field(default="", max_length=24)
    duration_seconds: int | None = Field(default=None, ge=1, le=120)
    extra: dict[str, Any] = Field(default_factory=dict)


class BrainMediaGenerationResult(BaseModel):
    """Vorbereitetes Ergebnismodell für künftige Bild-, Audio- und Video-Generierung."""

    model_config = ConfigDict(frozen=True)

    kind: MediaKind
    model_used: str
    mime_type: str
    data: bytes = Field(default=b"", repr=False)
    uri: str = ""
    tier: BrainTier = BrainTier.STANDARD
    budget_mode: str = "free"
    estimated_cost_usd: float = 0.0
    latency_ms: int = 0
    warnings: list[str] = Field(default_factory=list)

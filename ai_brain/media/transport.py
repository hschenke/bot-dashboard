"""Medien-Validierung, Inline-Base64-Encoding (<=20 MiB) & thread-sicherer Files-API-Upload."""

from __future__ import annotations

import base64
import contextlib
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from ai_brain.enums import MediaKind
from ai_brain.exceptions import BrainProviderError, BrainValidationError
from ai_brain.media.types import (
    ALLOWED_AUDIO_MIME_TYPES,
    ALLOWED_IMAGE_MIME_TYPES,
    ALLOWED_VIDEO_MIME_TYPES,
    DEFAULT_AUDIO_MIME_TYPE,
    DEFAULT_IMAGE_MIME_TYPE,
    DEFAULT_VIDEO_MIME_TYPE,
    INLINE_MEDIA_MAX_BYTES,
    MAX_AUDIO_FILE_BYTES,
    MAX_IMAGE_FILE_BYTES,
    MAX_VIDEO_FILE_BYTES,
    MediaInput,
)

logger = logging.getLogger(__name__)

MEDIA_FILE_MAX_WAIT_SECONDS: float = 180.0
MEDIA_FILE_POLL_INTERVAL_SECONDS: float = 2.0

_ALLOWED_BY_KIND: dict[MediaKind, frozenset[str]] = {
    MediaKind.VIDEO: ALLOWED_VIDEO_MIME_TYPES,
    MediaKind.AUDIO: ALLOWED_AUDIO_MIME_TYPES,
    MediaKind.IMAGE: ALLOWED_IMAGE_MIME_TYPES,
}
_DEFAULT_MIME_BY_KIND: dict[MediaKind, str] = {
    MediaKind.VIDEO: DEFAULT_VIDEO_MIME_TYPE,
    MediaKind.AUDIO: DEFAULT_AUDIO_MIME_TYPE,
    MediaKind.IMAGE: DEFAULT_IMAGE_MIME_TYPE,
}
_MAX_BYTES_BY_KIND: dict[MediaKind, int] = {
    MediaKind.VIDEO: MAX_VIDEO_FILE_BYTES,
    MediaKind.AUDIO: MAX_AUDIO_FILE_BYTES,
    MediaKind.IMAGE: MAX_IMAGE_FILE_BYTES,
}
_EXT_MIME_MAP: dict[MediaKind, dict[str, str]] = {
    MediaKind.VIDEO: {
        ".mp4": "video/mp4",
        ".mpeg": "video/mpeg",
        ".mpg": "video/mpg",
        ".mov": "video/quicktime",
        ".avi": "video/avi",
        ".flv": "video/x-flv",
        ".webm": "video/webm",
        ".wmv": "video/wmv",
        ".3gp": "video/3gpp",
        ".mkv": "video/x-matroska",
    },
    MediaKind.AUDIO: {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".aiff": "audio/aiff",
        ".aac": "audio/aac",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
        ".m4a": "audio/mp4",
        ".webm": "audio/webm",
    },
    MediaKind.IMAGE: {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".heic": "image/heic",
        ".heif": "image/heif",
        ".gif": "image/gif",
    },
}


def validate_media_input(
    source: str | Path | bytes,
    kind: MediaKind,
    mime_type: str = "",
) -> MediaInput:
    """Validiert Dateipfad oder Rohbytes strikt gegen Größen-Limits und MIME-Whitelists."""
    allowed_mimes = _ALLOWED_BY_KIND[kind]
    max_bytes = _MAX_BYTES_BY_KIND[kind]
    default_mime = _DEFAULT_MIME_BY_KIND[kind]

    if isinstance(source, (bytes, bytearray)):
        if kind == MediaKind.VIDEO:
            raise BrainValidationError("Videoanalyse benötigt einen gültigen Dateipfad.")
        raw = bytes(source)
        size_bytes = len(raw)
        if size_bytes <= 0:
            raise BrainValidationError(f"{kind.value.capitalize()}-Bytes sind leer (0 Bytes).")
        if size_bytes > max_bytes:
            raise BrainValidationError(
                f"{kind.value.capitalize()}-Payload überschreitet das Größenlimit."
            )
        clean_mime = (mime_type or default_mime).strip().lower()
        if clean_mime == "image/jpg":
            clean_mime = "image/jpeg"
        if clean_mime not in allowed_mimes:
            raise BrainValidationError(f"Nicht unterstützter {kind.value}-MIME-Type: '{clean_mime}'.")
        return MediaInput(
            kind=kind,
            mime_type=clean_mime,
            label=f"{kind.value}_bytes",
            size_bytes=size_bytes,
            data=raw,
        )

    raw_str = str(source or "").strip() if isinstance(source, str) else str(source)
    if not raw_str:
        raise BrainValidationError(f"Ungültiger {kind.value}-Pfad (leer).")
    try:
        resolved = Path(source).expanduser().resolve()
    except OSError as exc:
        raise BrainValidationError(f"Ungültiger {kind.value}-Pfad: {exc}") from exc
    if not resolved.is_file():
        raise BrainValidationError(f"{kind.value.capitalize()}-Datei '{resolved.name}' existiert nicht.")
    size_bytes = resolved.stat().st_size
    if size_bytes <= 0:
        raise BrainValidationError(f"{kind.value.capitalize()}-Datei '{resolved.name}' ist leer (0 Bytes).")
    if size_bytes > max_bytes:
        raise BrainValidationError(
            f"{kind.value.capitalize()}-Datei '{resolved.name}' überschreitet das Limit."
        )

    inferred = _EXT_MIME_MAP[kind].get(resolved.suffix.lower(), default_mime)
    clean_mime = (mime_type or inferred).strip().lower()
    if clean_mime == "image/jpg":
        clean_mime = "image/jpeg"
    if clean_mime not in allowed_mimes:
        raise BrainValidationError(f"Nicht unterstützter {kind.value}-MIME-Type: '{clean_mime}'.")
    return MediaInput(
        kind=kind,
        mime_type=clean_mime,
        label=resolved.name[:40] or kind.value,
        size_bytes=size_bytes,
        path=resolved,
    )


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
        logger.warning("Gemini Temp-Datei '%s' nicht gelöscht: %s", file_name, exc)


def _upload_and_wait_active(
    client: Any,
    media: MediaInput,
    *,
    max_wait_seconds: float = MEDIA_FILE_MAX_WAIT_SECONDS,
    poll_interval_seconds: float = MEDIA_FILE_POLL_INTERVAL_SECONDS,
) -> Any:
    temp_path: Path | None = None
    try:
        if media.path is not None:
            upload_file = str(media.path)
        else:
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{media.kind.value}") as tmp:
                tmp.write(media.data or b"")
                temp_path = Path(tmp.name)
            upload_file = str(temp_path)
        uploaded = client.files.upload(file=upload_file, config={"mime_type": media.mime_type})
    finally:
        if temp_path is not None:
            with contextlib.suppress(OSError):
                temp_path.unlink(missing_ok=True)

    sleep_s = 0.0 if "PYTEST_CURRENT_TEST" in os.environ else poll_interval_seconds
    deadline = time.monotonic() + max_wait_seconds
    try:
        while True:
            state_name = _extract_file_state(uploaded)
            if state_name in {"ACTIVE", ""}:
                return uploaded
            if state_name == "FAILED":
                raise BrainProviderError(
                    f"Gemini File-Processing fehlgeschlagen für '{media.label}'."
                )
            if time.monotonic() >= deadline:
                raise BrainProviderError(
                    f"Timeout beim Gemini Media-Processing nach {max_wait_seconds:.0f}s."
                )
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            uploaded = client.files.get(name=uploaded.name)
    except Exception:
        _safe_delete_uploaded_file(client, uploaded)
        raise


class MediaUploadSession:
    """Thread-sicherer Upload-Cache pro `genai.Client` inkl. garantierter Bereinigung."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_client: dict[int, tuple[Any, Any]] = {}

    def ensure_uploaded(self, client: Any, media: MediaInput) -> Any:
        key = id(client)
        with self._lock:
            if key in self._by_client:
                cached = self._by_client[key][1]
                if cached is None:
                    raise BrainProviderError("Media-Upload/Processing für diesen Key fehlgeschlagen.")
                return cached
            try:
                uploaded = _upload_and_wait_active(client, media)
            except Exception:
                self._by_client[key] = (client, None)
                raise
            self._by_client[key] = (client, uploaded)
            return uploaded

    def cleanup(self) -> None:
        with self._lock:
            items = list(self._by_client.values())
            self._by_client.clear()
        for client, uploaded in items:
            if uploaded is not None:
                _safe_delete_uploaded_file(client, uploaded)

    def __enter__(self) -> MediaUploadSession:
        return self

    def __exit__(self, *args: object) -> None:
        self.cleanup()


def build_media_interaction_input(
    media: MediaInput,
    prompt: str,
    *,
    client: Any,
    upload_session: MediaUploadSession,
) -> list[dict[str, Any]]:
    """Erstellt Interactions-Input: Audio/Image <= 20 MiB inline per Base64, sonst Files API."""
    if media.kind in {MediaKind.IMAGE, MediaKind.AUDIO} and media.size_bytes <= INLINE_MEDIA_MAX_BYTES:
        raw = media.data if media.data is not None else (media.path.read_bytes() if media.path else b"")
        b64_str = base64.b64encode(raw).decode("ascii")
        return [
            {"type": media.kind.value, "data": b64_str, "mime_type": media.mime_type},
            {"type": "text", "text": prompt},
        ]

    uploaded = upload_session.ensure_uploaded(client, media)
    eff_mime = getattr(uploaded, "mime_type", None) or media.mime_type
    return [
        {"type": media.kind.value, "uri": uploaded.uri, "mime_type": eff_mime},
        {"type": "text", "text": prompt},
    ]

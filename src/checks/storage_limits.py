"""Auswertung des aggregierten Turso-Speicherverbrauchs gegen konfigurierbare Warnschwellen."""

from __future__ import annotations

from src.domain.models import (
    AppFleetSnapshot,
    DbStorageLimitPolicy,
    StorageLimitEvaluation,
)


def format_bytes_compact(num_bytes: int | None) -> str:
    """Formatiert eine Byte-Größe kompakt als B, KB, MB oder GB."""
    if num_bytes is None or num_bytes <= 0:
        return "0 B"
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024**2:
        return f"{num_bytes / 1024:.1f} KB"
    if num_bytes < 1024**3:
        return f"{num_bytes / (1024**2):.2f} MB"
    return f"{num_bytes / (1024**3):.2f} GB"


def format_storage_limit_mb(limit_mb: float) -> str:
    """Formatiert ein MB-Speicherlimit kompakt als MB oder GB."""
    if limit_mb <= 0:
        return "Off"
    if limit_mb >= 1024.0:
        gb = limit_mb / 1024.0
        return f"{gb:.1f} GB" if abs(gb - round(gb, 1)) < 0.01 else f"{gb:.2f} GB"
    return f"{round(limit_mb)} MB" if limit_mb.is_integer() else f"{limit_mb:.1f} MB"


def evaluate_storage_limit(
    snapshots: list[AppFleetSnapshot],
    policy: DbStorageLimitPolicy,
) -> StorageLimitEvaluation:
    """Summiert den Turso-Speicher aller konfigurierten Apps und bewertet die Auslastung."""
    total_bytes = 0
    top_app_title = ""
    top_app_bytes = 0

    for snap in snapshots:
        if not snap.db_check.is_configured:
            continue
        db_bytes = max(0, int(snap.db_check.storage_bytes))
        total_bytes += db_bytes
        if db_bytes > top_app_bytes:
            top_app_bytes = db_bytes
            top_app_title = snap.spec.title

    if not policy.warnings_enabled or policy.limit_mb <= 0.0:
        return StorageLimitEvaluation(
            total_bytes=total_bytes,
            limit_bytes=0,
            usage_pct=0.0,
            level="disabled",
            top_app_title=top_app_title,
            top_app_bytes=top_app_bytes,
        )

    limit_bytes = max(1, int(round(policy.limit_mb * 1024.0 * 1024.0)))
    usage_pct = (total_bytes / limit_bytes) * 100.0
    if usage_pct >= 100.0:
        level = "critical"
    elif usage_pct >= float(policy.warning_threshold_pct):
        level = "warning"
    else:
        level = "ok"

    return StorageLimitEvaluation(
        total_bytes=total_bytes,
        limit_bytes=limit_bytes,
        usage_pct=usage_pct,
        level=level,
        top_app_title=top_app_title,
        top_app_bytes=top_app_bytes,
    )

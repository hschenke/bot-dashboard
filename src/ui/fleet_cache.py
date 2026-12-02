"""Prozessweiter Snapshot-Cache für Dashboard- & DB-Ansichten (verhindert Checks bei F5-Reload)."""

from __future__ import annotations

import threading

from src.config.settings import AppSettings
from src.domain.models import AppFleetSnapshot

_CACHE_LOCK = threading.Lock()
_CACHE_ENTRIES: dict[tuple[object, ...], tuple[list[AppFleetSnapshot], str]] = {}


def build_fleet_cache_key(settings: AppSettings) -> tuple[object, ...] | None:
    """Erzeugt einen stabilen Prozess-Cache-Key (deaktiviert für isolierte `:memory:`-Tests)."""
    if settings.sqlite_path.strip() == ":memory:" and not settings.has_turso_configured:
        return None
    app_ids = tuple(a.app_id for a in settings.managed_apps)
    return (
        settings.streamlit_cloud_user.strip().lower(),
        settings.turso_url.strip(),
        settings.sqlite_path.strip(),
        app_ids,
    )


def get_cached_fleet(settings: AppSettings) -> tuple[list[AppFleetSnapshot], str] | None:
    """Liefert zuletzt ermittelte App-Snapshots aus dem Prozess-Cache (oder `None` beim Kaltstart)."""
    key = build_fleet_cache_key(settings)
    if key is None:
        return None
    with _CACHE_LOCK:
        entry = _CACHE_ENTRIES.get(key)
        if entry is None:
            return None
        snapshots, discovery_error = entry
        return list(snapshots), discovery_error


def set_cached_fleet(
    settings: AppSettings | None,
    snapshots: list[AppFleetSnapshot],
    discovery_error: str = "",
    *,
    cache_key: tuple[object, ...] | None = None,
) -> None:
    """Aktualisiert den Prozess-Cache nach dem initialen Start-Check oder manuellen Aktionen."""
    key = cache_key if cache_key is not None else (build_fleet_cache_key(settings) if settings is not None else None)
    if key is None:
        return
    with _CACHE_LOCK:
        _CACHE_ENTRIES[key] = (list(snapshots), str(discovery_error or ""))


def clear_fleet_cache() -> None:
    """Leert den Prozess-Cache (für Tests)."""
    with _CACHE_LOCK:
        _CACHE_ENTRIES.clear()

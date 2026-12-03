"""Prozessweiter Snapshot-Cache mit TTL & Stale-While-Revalidate (verhindert Blocker bei F5)."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from src.config.constants import FLEET_CACHE_TTL_SECONDS
from src.config.settings import AppSettings
from src.domain.models import AppFleetSnapshot

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FleetCacheEntry:
    """Zwischengespeicherter Flotten-Snapshot inklusive Zeitstempel."""

    snapshots: tuple[AppFleetSnapshot, ...]
    discovery_error: str
    cached_at_monotonic: float
    cached_at_utc: datetime


_CACHE_LOCK = threading.Lock()
_CACHE_ENTRIES: dict[tuple[object, ...], FleetCacheEntry] = {}
_REVALIDATING_KEYS: set[tuple[object, ...]] = set()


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


def get_cached_fleet_by_key(cache_key: tuple[object, ...] | None) -> FleetCacheEntry | None:
    """Liefert den Cache-Eintrag direkt per Key (oder `None`)."""
    if cache_key is None:
        return None
    with _CACHE_LOCK:
        return _CACHE_ENTRIES.get(cache_key)


def get_cached_fleet_entry(settings: AppSettings) -> FleetCacheEntry | None:
    """Liefert den vollständigen Cache-Eintrag inklusive Zeitstempel."""
    return get_cached_fleet_by_key(build_fleet_cache_key(settings))


def is_cache_entry_expired(
    entry: FleetCacheEntry,
    ttl_seconds: float = FLEET_CACHE_TTL_SECONDS,
    *,
    now_monotonic: float | None = None,
) -> bool:
    """Prüft, ob ein Cache-Eintrag älter als die konfigurierte TTL ist."""
    now = time.monotonic() if now_monotonic is None else now_monotonic
    return (now - entry.cached_at_monotonic) >= ttl_seconds


def get_cached_fleet(settings: AppSettings) -> tuple[list[AppFleetSnapshot], str] | None:
    """Liefert zuletzt ermittelte App-Snapshots aus dem Prozess-Cache (oder `None` beim Kaltstart)."""
    entry = get_cached_fleet_entry(settings)
    if entry is None:
        return None
    return list(entry.snapshots), entry.discovery_error


def get_cached_fleet_with_status(
    settings: AppSettings,
    *,
    ttl_seconds: float = FLEET_CACHE_TTL_SECONDS,
) -> tuple[list[AppFleetSnapshot], str, bool, float] | None:
    """Liefert `(snapshots, discovery_error, is_expired, cached_at_monotonic)` oder `None`."""
    entry = get_cached_fleet_entry(settings)
    if entry is None:
        return None
    expired = is_cache_entry_expired(entry, ttl_seconds=ttl_seconds)
    return list(entry.snapshots), entry.discovery_error, expired, entry.cached_at_monotonic


def set_cached_fleet(
    settings: AppSettings | None,
    snapshots: list[AppFleetSnapshot],
    discovery_error: str = "",
    *,
    cache_key: tuple[object, ...] | None = None,
) -> None:
    """Aktualisiert den Prozess-Cache nach Start-Check, SWR oder manuellen Aktionen."""
    key = (
        cache_key
        if cache_key is not None
        else (build_fleet_cache_key(settings) if settings is not None else None)
    )
    if key is None:
        return
    entry = FleetCacheEntry(
        snapshots=tuple(snapshots),
        discovery_error=str(discovery_error or ""),
        cached_at_monotonic=time.monotonic(),
        cached_at_utc=datetime.now(UTC),
    )
    with _CACHE_LOCK:
        _CACHE_ENTRIES[key] = entry


def is_revalidating(cache_key: tuple[object, ...] | None) -> bool:
    """Prüft, ob für `cache_key` aktuell ein Hintergrund-Refresh läuft."""
    if cache_key is None:
        return False
    with _CACHE_LOCK:
        return cache_key in _REVALIDATING_KEYS


def trigger_background_revalidation(
    cache_key: tuple[object, ...] | None,
    current_snapshots: list[AppFleetSnapshot],
    refresh_fn: Callable[[list[AppFleetSnapshot]], list[AppFleetSnapshot]],
    *,
    discovery_error: str = "",
) -> bool:
    """Startet genau einen Hintergrund-Thread zur stillen Aktualisierung (SWR), falls nicht aktiv."""
    if cache_key is None or not current_snapshots:
        return False
    with _CACHE_LOCK:
        if cache_key in _REVALIDATING_KEYS:
            return False
        _REVALIDATING_KEYS.add(cache_key)

    snapshot_copy = list(current_snapshots)

    def _worker() -> None:
        try:
            fresh = refresh_fn(snapshot_copy)
            if fresh:
                set_cached_fleet(None, fresh, discovery_error, cache_key=cache_key)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Hintergrund-Revalidierung (SWR) fehlgeschlagen: %s", exc)
        finally:
            with _CACHE_LOCK:
                _REVALIDATING_KEYS.discard(cache_key)

    threading.Thread(target=_worker, name="fleet-swr-revalidate", daemon=True).start()
    return True


def clear_fleet_cache() -> None:
    """Leert Prozess-Cache und aktive SWR-Locks (für Tests)."""
    with _CACHE_LOCK:
        _CACHE_ENTRIES.clear()
        _REVALIDATING_KEYS.clear()

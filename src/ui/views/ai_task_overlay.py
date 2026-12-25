"""AI-Brain: UI-State-Cache, Frische-Status, Formatierung & Task-Overlay-Integration."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime

import streamlit as st
from ai_brain import (
    AIModelSpec,
    AIWebsearchBrain,
    AppProfileSpec,
    BrainDashboardState,
    BrainTier,
    DiscoverySummary,
    PaidBudgetPolicy,
    PaidUsageRow,
    PipelineSummary,
    ProbeStatus,
    SecretStatusEntry,
    UnblockSummary,
)

from src.config.constants import (
    AI_STALE_BADGE_SECONDS,
    AI_UI_CACHE_TTL_SECONDS,
)
from src.config.settings import AppSettings
from src.ui.formatters import format_freshness_caption
from src.ui.task_overlay import (
    INSTANT_OVERLAY_HTML,
    render_instant_overlay_bridge,
    run_with_task_overlay,
)

logger = logging.getLogger(__name__)

__all__ = [
    "INSTANT_OVERLAY_HTML",
    "format_ai_freshness_caption",
    "format_cleanup_message",
    "format_discover_feedback",
    "format_pipeline_feedback",
    "format_unblock_feedback",
    "get_ai_ui_checked_at",
    "get_cached_ai_ui_entry",
    "get_process_cached_ai_ui_entry",
    "invalidate_ai_ui_cache",
    "is_ai_revalidating",
    "load_cached_ui_state",
    "load_cached_ui_state_for_settings",
    "mark_ai_ui_cache_stale",
    "render_instant_overlay_bridge",
    "resolve_ai_cache_target",
    "run_with_task_overlay",
    "store_cached_ui_state_for_settings",
    "trigger_ai_background_revalidation",
]

_AI_UI_CACHE_KEY = "_ai_ui_state_cache"
_PROCESS_CACHE_LOCK = threading.Lock()
_PROCESS_AI_UI_CACHE: dict[
    str,
    tuple[float, datetime, BrainDashboardState, list[SecretStatusEntry]],
] = {}
_REVALIDATING_AI_TARGETS: set[str] = set()


def resolve_ai_cache_target(settings: AppSettings) -> tuple[str, bool]:
    """Bestimmt den eindeutigen Cache-Key für das AI-Brain-Backend sowie ob es Remote-Turso nutzt."""
    if settings.brain_turso_url.strip() and settings.brain_turso_auth_token.strip():
        return f"turso:{settings.brain_turso_url.strip()}", True
    if settings.has_turso_configured:
        return f"turso:{settings.turso_url.strip()}", True
    return f"sqlite:{settings.brain_sqlite_path}", False


def _supports_process_swr(settings: AppSettings) -> bool:
    _, is_remote = resolve_ai_cache_target(settings)
    return is_remote or settings.brain_sqlite_path.strip() != ":memory:"


def _is_compatible_cached_state(ui_state: object, secret_statuses: object) -> bool:
    """Verhindert veraltete Pydantic-Klassenidentitäten aus dem Cache nach Streamlit-Hot-Reloads."""
    if not isinstance(ui_state, BrainDashboardState) or not isinstance(secret_statuses, list):
        return False
    if not isinstance(ui_state.paid_budget_policy, PaidBudgetPolicy):
        return False
    if ui_state.usage_daily and not isinstance(ui_state.usage_daily[0], PaidUsageRow):
        return False
    if ui_state.models and not isinstance(ui_state.models[0], AIModelSpec):
        return False
    if ui_state.app_profiles and not isinstance(ui_state.app_profiles[0], AppProfileSpec):
        return False
    return not secret_statuses or isinstance(secret_statuses[0], SecretStatusEntry)


def invalidate_ai_ui_cache() -> None:
    """Verwirft Session- & Prozess-Cache vollständig nach Schreibaktionen oder manuellem Refresh."""
    st.session_state.pop(_AI_UI_CACHE_KEY, None)
    st.session_state.pop("_ai_swr_pending", None)
    with _PROCESS_CACHE_LOCK:
        _PROCESS_AI_UI_CACHE.clear()
        _REVALIDATING_AI_TARGETS.clear()


def mark_ai_ui_cache_stale() -> None:
    """Markiert den Cache als veraltet ohne ihn zu löschen (0-ms-Render + stilles SWR im Hintergrund)."""
    cached = st.session_state.get(_AI_UI_CACHE_KEY)
    if isinstance(cached, dict):
        st.session_state[_AI_UI_CACHE_KEY] = {**cached, "ts": 0.0}
    with _PROCESS_CACHE_LOCK:
        for key, entry in list(_PROCESS_AI_UI_CACHE.items()):
            _PROCESS_AI_UI_CACHE[key] = (0.0, entry[1], entry[2], entry[3])


def is_ai_revalidating(target_key: str | None) -> bool:
    """Prüft, ob für `target_key` aktuell eine stille Hintergrund-Aktualisierung (SWR) läuft."""
    if not target_key:
        return False
    with _PROCESS_CACHE_LOCK:
        return target_key in _REVALIDATING_AI_TARGETS


def get_process_cached_ai_ui_entry(
    settings: AppSettings,
) -> tuple[float, datetime, BrainDashboardState, list[SecretStatusEntry]] | None:
    """Liefert den Prozess-Cache-Eintrag `(ts, checked_at_utc, ui_state, secret_statuses)`."""
    if not _supports_process_swr(settings):
        return None
    target_key, _ = resolve_ai_cache_target(settings)
    with _PROCESS_CACHE_LOCK:
        proc_hit = _PROCESS_AI_UI_CACHE.get(target_key)
    if proc_hit is not None and _is_compatible_cached_state(proc_hit[2], proc_hit[3]):
        return proc_hit
    return None


def get_cached_ai_ui_entry(
    settings: AppSettings,
) -> tuple[float, datetime, BrainDashboardState, list[SecretStatusEntry]] | None:
    """Liefert den aktuellen Cache-Eintrag `(ts, checked_at_utc, ui_state, secret_statuses)`."""
    target_key, _ = resolve_ai_cache_target(settings)
    cached = st.session_state.get(_AI_UI_CACHE_KEY)
    if (
        isinstance(cached, dict)
        and cached.get("target") == target_key
        and _is_compatible_cached_state(cached.get("ui_state"), cached.get("secret_statuses"))
    ):
        checked_at = cached.get("checked_at_utc")
        return (
            float(cached.get("ts", 0.0)),
            checked_at if isinstance(checked_at, datetime) else datetime.now(UTC),
            cached["ui_state"],
            cached["secret_statuses"],
        )
    return get_process_cached_ai_ui_entry(settings)


def get_ai_ui_checked_at(settings: AppSettings) -> datetime | None:
    """Liefert den UTC-Zeitstempel des zuletzt geladenen AI-Brain-Zustands."""
    entry = get_cached_ai_ui_entry(settings)
    return entry[1] if entry is not None else None


def store_cached_ui_state_for_settings(
    settings: AppSettings,
    ui_state: BrainDashboardState,
    secret_statuses: list[SecretStatusEntry],
    *,
    ts: float | None = None,
    checked_at_utc: datetime | None = None,
    update_session: bool = True,
) -> None:
    """Speichert einen frisch geladenen AI-Brain-Zustand im Session- und ggf. Prozess-Cache."""
    now_mono = time.monotonic() if ts is None else ts
    now_utc = datetime.now(UTC) if checked_at_utc is None else checked_at_utc
    target_key, _ = resolve_ai_cache_target(settings)
    if update_session:
        st.session_state[_AI_UI_CACHE_KEY] = {
            "target": target_key,
            "ts": now_mono,
            "checked_at_utc": now_utc,
            "ui_state": ui_state,
            "secret_statuses": secret_statuses,
        }
    if _supports_process_swr(settings):
        with _PROCESS_CACHE_LOCK:
            _PROCESS_AI_UI_CACHE[target_key] = (now_mono, now_utc, ui_state, secret_statuses)


def trigger_ai_background_revalidation(
    settings: AppSettings,
    loader_fn: Callable[[], tuple[BrainDashboardState, list[SecretStatusEntry]]],
) -> bool:
    """Startet genau einen Hintergrund-Thread zur stillen Aktualisierung (SWR) für Turso & SQLite."""
    if not _supports_process_swr(settings):
        return False
    target_key, _ = resolve_ai_cache_target(settings)
    with _PROCESS_CACHE_LOCK:
        if target_key in _REVALIDATING_AI_TARGETS:
            return False
        _REVALIDATING_AI_TARGETS.add(target_key)

    def _worker() -> None:
        try:
            fresh_state, fresh_statuses = loader_fn()
            store_cached_ui_state_for_settings(
                settings,
                fresh_state,
                fresh_statuses,
                update_session=False,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("AI-Brain Hintergrund-Revalidierung (SWR) fehlgeschlagen: %s", exc)
        finally:
            with _PROCESS_CACHE_LOCK:
                _REVALIDATING_AI_TARGETS.discard(target_key)

    threading.Thread(target=_worker, name="ai-brain-swr-revalidate", daemon=True).start()
    return True


def load_cached_ui_state_for_settings(
    settings: AppSettings,
    loader_fn: Callable[[], tuple[BrainDashboardState, list[SecretStatusEntry]]],
    *,
    background_loader_fn: Callable[[], tuple[BrainDashboardState, list[SecretStatusEntry]]] | None = None,
) -> tuple[BrainDashboardState, list[SecretStatusEntry]]:
    """Lädt den AI-Brain-State aus Cache (0 ms Render + stilles SWR bei Ablauf) ohne UI-Blockade."""
    now = time.monotonic()
    target_key, _ = resolve_ai_cache_target(settings)
    can_swr = _supports_process_swr(settings)
    bg_loader = background_loader_fn or loader_fn

    cached = st.session_state.get(_AI_UI_CACHE_KEY)
    if (
        isinstance(cached, dict)
        and cached.get("target") == target_key
        and _is_compatible_cached_state(cached.get("ui_state"), cached.get("secret_statuses"))
    ):
        is_fresh = (now - float(cached.get("ts", 0.0))) < AI_UI_CACHE_TTL_SECONDS
        if is_fresh:
            return cached["ui_state"], cached["secret_statuses"]
        if can_swr:
            trigger_ai_background_revalidation(settings, bg_loader)
            st.session_state["_ai_swr_pending"] = True
            return cached["ui_state"], cached["secret_statuses"]

    proc_hit = get_process_cached_ai_ui_entry(settings)
    if proc_hit is not None:
        ts_hit, checked_utc, ui_state, secret_statuses = proc_hit
        store_cached_ui_state_for_settings(
            settings,
            ui_state,
            secret_statuses,
            ts=ts_hit,
            checked_at_utc=checked_utc,
        )
        if (now - ts_hit) >= AI_UI_CACHE_TTL_SECONDS:
            trigger_ai_background_revalidation(settings, bg_loader)
            st.session_state["_ai_swr_pending"] = True
        else:
            st.session_state["_ai_swr_pending"] = False
        return ui_state, secret_statuses

    ui_state, secret_statuses = loader_fn()
    store_cached_ui_state_for_settings(settings, ui_state, secret_statuses, ts=now)
    st.session_state["_ai_swr_pending"] = False
    return ui_state, secret_statuses


def load_cached_ui_state(
    brain: AIWebsearchBrain,
) -> tuple[BrainDashboardState, list[SecretStatusEntry]]:
    """Lädt den gebündelten AI-Brain-State kurzzeitig aus `session_state` für Dialog-/Widget-Reruns."""
    now = time.monotonic()
    backend = brain.backend_name
    cached = st.session_state.get(_AI_UI_CACHE_KEY)
    if (
        isinstance(cached, dict)
        and cached.get("backend") == backend
        and (now - float(cached.get("ts", 0.0))) < AI_UI_CACHE_TTL_SECONDS
        and _is_compatible_cached_state(cached.get("ui_state"), cached.get("secret_statuses"))
    ):
        return cached["ui_state"], cached["secret_statuses"]
    ui_state, secret_statuses = brain.load_ui_state()
    st.session_state[_AI_UI_CACHE_KEY] = {
        "backend": backend,
        "ts": now,
        "checked_at_utc": datetime.now(UTC),
        "ui_state": ui_state,
        "secret_statuses": secret_statuses,
    }
    return ui_state, secret_statuses


def format_ai_freshness_caption(
    checked_at: datetime | str | None,
    *,
    is_revalidating: bool = False,
    now: datetime | None = None,
) -> str:
    """Erstellt die schlichte Frische-Zeile analog zur Dashboard-Startseite (`🕒 Stand: ...`)."""
    return format_freshness_caption(
        checked_at,
        is_revalidating=is_revalidating,
        now=now,
        stale_threshold_seconds=AI_STALE_BADGE_SECONDS,
    )


def format_unblock_feedback(summary: UnblockSummary) -> tuple[str, str]:
    """Formatiert das Ergebnis von `Unblock Tools` inkl. konkreter Hilfe bei DuckDuckGo HTTP 202."""
    if not summary.checked_blocked and not summary.activated_alternatives:
        return "info", "Keine Blocked-Tools gefunden — alle Such-Tools sind bereits einsatzbereit oder per API-Key aktivierbar."
    parts = [f"Unblock Tools: {len(summary.unblocked_ids)}/{len(summary.checked_blocked)} entsperrt"]
    if summary.unblocked_ids:
        parts.append(f"OK: {', '.join(summary.unblocked_ids)}")
    if summary.activated_alternatives:
        parts.append(f"Pool aktiviert: {', '.join(summary.activated_alternatives)}")
    if summary.rules_applied:
        parts.append(f"{len(summary.rules_applied)} Regel(n) angewendet")
    ddg_blocked = False
    if summary.still_blocked:
        formatted = []
        for tid, raw in list(summary.still_blocked.items())[:3]:
            reason = raw if len(raw) <= 115 else f"{raw[:112].rstrip()}…"
            formatted.append(f"{tid} ({reason})")
            if "duckduckgo" in tid or "202" in raw or "anti-bot" in raw.lower():
                ddg_blocked = True
        parts.append(f"Weiterhin Blocked: {', '.join(formatted)}")
    text = " · ".join(parts) + "."
    if ddg_blocked:
        text += (
            "\n\n💡 **Was du bei DuckDuckGo `HTTP 202` tun kannst:** Cloud-Datacenter-IPs erhalten von DuckDuckGo oft eine "
            "serverseitige Anti-Bot-Leerantwort (nicht per Code umgehbar). Hinterlege unter **🔐 Vault** einen "
            "kostenfreien Key (`TAVILY_API_KEY`, `SERPER_API_KEY` oder `FIRECRAWL_API_KEY`) oder nutze key-frei "
            "`yahoo_search` + `searxng_public`."
        )
    level = "success" if (summary.unblocked_ids or summary.activated_alternatives) and not summary.still_blocked else "warning"
    return level, text


def format_cleanup_message(brain: AIWebsearchBrain) -> tuple[str, str]:
    """Führt fehlertolerantes `Prune Failing` aus (nur dauerhaft defekte / HTTP-202-Einträge)."""
    rem_m, rem_t = brain.cleanup_unhealthy_items_with_status()
    if not rem_m and not rem_t:
        return "info", "Prune Failing: Keine dauerhaft defekten oder HTTP-202-Elemente gefunden (Kern-Modelle & temporäre 429/5xx bleiben geschützt)."

    def _lbl(status: ProbeStatus) -> str:
        if status == ProbeStatus.QUOTA_LIMITED:
            return "Quota 429"
        if status == ProbeStatus.BLOCKED:
            return "HTTP 202"
        return "Error"

    m_txt = ", ".join(f"{mid} [{_lbl(sv)}]" for mid, sv in rem_m) or "–"
    t_txt = ", ".join(f"{tid} [{_lbl(sv)}]" for tid, sv in rem_t) or "–"
    return (
        "success",
        f"Prune Failing: {len(rem_m)} dauerhaft defekte Modelle ({m_txt}) & {len(rem_t)} Tools ({t_txt}) entfernt (Kern-Modelle & temporäre 429/5xx geschützt).",
    )


def format_discover_feedback(summary: DiscoverySummary, *, prefix: str = "Discover fertig") -> tuple[str, str]:
    """Formatiert eine verständliche Zusammenfassung für `Discover`."""
    parts = [f"+{len(summary.added_models)} Modelle", f"+{len(summary.added_tools)} Tools"]
    if summary.recovered_models:
        parts.append(f"{len(summary.recovered_models)} von Quota/Error auf OK")
    skipped = len(summary.skipped_excluded) + len(summary.skipped_unhealthy)
    too_exp = len(summary.skipped_too_expensive)
    notes = [
        n
        for n in (
            f"{skipped} defekte/ausgeschlossene" if skipped else "",
            f"{too_exp} zu teure" if too_exp else "",
            f"{len(summary.skipped_previews)} Preview-Modelle" if summary.skipped_previews else "",
        )
        if n
    ]
    note_txt = f" ({', '.join(notes)} übersprungen)" if notes else ""
    warn_txt = f" · Hinweise: {'; '.join(summary.warnings[:2])}" if summary.warnings else ""
    level = "warning" if summary.warnings else "success"
    return level, f"{prefix} ({', '.join(summary.checked_sources)}): {', '.join(parts)}{note_txt}.{warn_txt}"


def format_pipeline_feedback(summary: PipelineSummary) -> tuple[str, str]:
    """Formatiert das Gesamtergebnis des kombinierten AI-Brain-Ablaufs übersichtlich und gut lesbar."""
    if not summary.executed_steps:
        return "warning", "Kein Ablauf-Schritt ausgewählt — bitte mindestens eine Option unter 'Ablauf-Optionen' aktivieren."

    lines: list[str] = ["**🚀 Sync & Optimize abgeschlossen**"]
    if summary.discovery is not None:
        d = summary.discovery
        rec = f", {len(d.recovered_models)} recovered" if d.recovered_models else ""
        lines.append(f"- **Discover:** +{len(d.added_models)}M / +{len(d.added_tools)}T{rec}")
    if summary.benchmark is not None:
        b = summary.benchmark
        free_seq = b.sequences.get(BrainTier.FREE.value)
        free_top = " → ".join(free_seq.search_tool_sequence[:3]) if free_seq else "–"
        lines.append(
            f"- **Benchmark** `{b.run_id}`: **{b.healthy_tools_count}T / {b.healthy_models_count}M OK** (Free: `{free_top or '–'}`)"
        )
    maint_parts: list[str] = []
    if summary.unblock is not None and (summary.unblock.checked_blocked or summary.unblock.activated_alternatives):
        u = summary.unblock
        maint_parts.append(f"**Unblock:** {len(u.unblocked_ids)}/{len(u.checked_blocked)} entsperrt")
    if "prune" in summary.executed_steps:
        maint_parts.append(f"**Prune:** -{len(summary.pruned_models)}M / -{len(summary.pruned_tools)}T")
    if maint_parts:
        lines.append("- " + " · ".join(maint_parts))
    if summary.basic_check is not None:
        bc = summary.basic_check
        exec_cnt = bc.passed_count + bc.failed_count
        scope_txt = "Hybrid" if bc.include_paid else "Free"
        cost_txt = f" · ~${bc.total_cost_usd:.4f}" if (bc.include_paid and bc.total_cost_usd > 0.0) else ""
        skip_txt = f", {bc.skipped_count} übersprungen" if bc.skipped_count else ""
        lines.append(f"- **Basic Check ({scope_txt}): {bc.passed_count}/{exec_cnt} OK**{skip_txt}{cost_txt}")
        if bc.decision_check is not None:
            dc = bc.decision_check
            d_model = dc.model_used or "gemini-decision-2"
            if dc.skipped:
                lines.append(f"- **Decision Pre-Filter:** `{d_model}` Skipped")
            elif dc.passed:
                lines.append(f"- **Decision Pre-Filter:** `{d_model}` Online ({dc.latency_ms} ms)")
            else:
                lines.append(f"- **Decision Pre-Filter:** `{d_model}` Offline (fallback active)")
    if summary.warnings:
        lines.append(f"- **Hinweise:** {'; '.join(summary.warnings[:3])}")

    has_warn = (
        bool(summary.warnings)
        or bool(summary.unblock and summary.unblock.still_blocked)
        or bool(summary.basic_check and summary.basic_check.failed_count > 0)
    )
    return ("warning" if has_warn else "success"), "\n".join(lines)

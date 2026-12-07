"""AI-Brain: UI-State-Cache, Formatierung & Task-Overlay-Integration."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import streamlit as st
from ai_brain import (
    AIModelSpec,
    AIWebsearchBrain,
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

from src.config.settings import AppSettings
from src.ui.task_overlay import (
    INSTANT_OVERLAY_HTML,
    render_instant_overlay_bridge,
    run_with_task_overlay,
)

__all__ = [
    "INSTANT_OVERLAY_HTML",
    "format_cleanup_message",
    "format_discover_feedback",
    "format_pipeline_feedback",
    "format_unblock_feedback",
    "invalidate_ai_ui_cache",
    "load_cached_ui_state",
    "load_cached_ui_state_for_settings",
    "render_instant_overlay_bridge",
    "run_with_task_overlay",
]

_AI_UI_CACHE_KEY = "_ai_ui_state_cache"
_AI_UI_CACHE_TTL_SECONDS = 300.0
_PROCESS_CACHE_LOCK = threading.Lock()
_PROCESS_AI_UI_CACHE: dict[str, tuple[float, BrainDashboardState, list[SecretStatusEntry]]] = {}


def resolve_ai_cache_target(settings: AppSettings) -> tuple[str, bool]:
    """Bestimmt den eindeutigen Cache-Key für das AI-Brain-Backend sowie ob es Remote-Turso nutzt."""
    if settings.brain_turso_url.strip() and settings.brain_turso_auth_token.strip():
        return f"turso:{settings.brain_turso_url.strip()}", True
    if settings.has_turso_configured:
        return f"turso:{settings.turso_url.strip()}", True
    return f"sqlite:{settings.brain_sqlite_path}", False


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
    return not secret_statuses or isinstance(secret_statuses[0], SecretStatusEntry)


def invalidate_ai_ui_cache() -> None:
    """Verwirft Session- & Prozess-Cache nach Schreibaktionen oder manuellem Refresh."""
    st.session_state.pop(_AI_UI_CACHE_KEY, None)
    with _PROCESS_CACHE_LOCK:
        _PROCESS_AI_UI_CACHE.clear()


def load_cached_ui_state_for_settings(
    settings: AppSettings,
    loader_fn: Callable[[], tuple[BrainDashboardState, list[SecretStatusEntry]]],
) -> tuple[BrainDashboardState, list[SecretStatusEntry]]:
    """Lädt den AI-Brain-State aus Cache, ohne bei Cache-Hit Brain/Turso/Vault zu instanziieren."""
    now = time.monotonic()
    target_key, is_remote = resolve_ai_cache_target(settings)
    cached = st.session_state.get(_AI_UI_CACHE_KEY)
    if (
        isinstance(cached, dict)
        and cached.get("target") == target_key
        and (now - float(cached.get("ts", 0.0))) < _AI_UI_CACHE_TTL_SECONDS
        and _is_compatible_cached_state(cached.get("ui_state"), cached.get("secret_statuses"))
    ):
        return cached["ui_state"], cached["secret_statuses"]

    if is_remote:
        with _PROCESS_CACHE_LOCK:
            proc_hit = _PROCESS_AI_UI_CACHE.get(target_key)
        if (
            proc_hit is not None
            and (now - proc_hit[0]) < _AI_UI_CACHE_TTL_SECONDS
            and _is_compatible_cached_state(proc_hit[1], proc_hit[2])
        ):
            ts_hit, ui_state, secret_statuses = proc_hit
            st.session_state[_AI_UI_CACHE_KEY] = {
                "target": target_key,
                "ts": ts_hit,
                "ui_state": ui_state,
                "secret_statuses": secret_statuses,
            }
            return ui_state, secret_statuses

    ui_state, secret_statuses = loader_fn()
    st.session_state[_AI_UI_CACHE_KEY] = {
        "target": target_key,
        "ts": now,
        "ui_state": ui_state,
        "secret_statuses": secret_statuses,
    }
    if is_remote:
        with _PROCESS_CACHE_LOCK:
            _PROCESS_AI_UI_CACHE[target_key] = (now, ui_state, secret_statuses)
    return ui_state, secret_statuses


def load_cached_ui_state(
    brain: AIWebsearchBrain,
) -> tuple[BrainDashboardState, list[SecretStatusEntry]]:
    """Lädt den gebündelten AI-Brain-State kurzzeitig aus `session_state`, um Dialog-/Widget-Reruns ohne DB-Latenz zu bedienen."""
    now = time.monotonic()
    backend = brain.backend_name
    cached = st.session_state.get(_AI_UI_CACHE_KEY)
    if (
        isinstance(cached, dict)
        and cached.get("backend") == backend
        and (now - float(cached.get("ts", 0.0))) < _AI_UI_CACHE_TTL_SECONDS
        and _is_compatible_cached_state(cached.get("ui_state"), cached.get("secret_statuses"))
    ):
        return cached["ui_state"], cached["secret_statuses"]
    ui_state, secret_statuses = brain.load_ui_state()
    st.session_state[_AI_UI_CACHE_KEY] = {
        "backend": backend,
        "ts": now,
        "ui_state": ui_state,
        "secret_statuses": secret_statuses,
    }
    return ui_state, secret_statuses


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
    notes = [
        n
        for n in (
            f"{skipped} defekte/ausgeschlossene" if skipped else "",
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
        fast_seq = b.sequences.get(BrainTier.FAST.value)
        fast_top = " → ".join(fast_seq.search_tool_sequence[:3]) if fast_seq else "–"
        lines.append(
            f"- **Benchmark** `{b.run_id}`: **{b.healthy_tools_count}T / {b.healthy_models_count}M OK** (Fast: `{fast_top or '–'}`)"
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
    if summary.warnings:
        lines.append(f"- **Hinweise:** {'; '.join(summary.warnings[:3])}")

    has_warn = (
        bool(summary.warnings)
        or bool(summary.unblock and summary.unblock.still_blocked)
        or bool(summary.basic_check and summary.basic_check.failed_count > 0)
    )
    return ("warning" if has_warn else "success"), "\n".join(lines)

"""Automatisches Hintergrund-Polling & SWR-Synchronisation für AI-Brain (Verbrauch & Logs)."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime

import streamlit as st
from ai_brain import AIWebsearchBrain, BrainDashboardState, SecretStatusEntry

from src.ai.brain_bridge import create_dashboard_brain
from src.config.constants import (
    AI_FRESHNESS_RERUN_SECONDS,
    AI_LIVE_POLL_INTERVAL_SECONDS,
    AI_SWR_POLL_INTERVAL_SECONDS,
)
from src.config.settings import AppSettings
from src.ui.views.ai_task_overlay import (
    get_cached_ai_ui_entry,
    get_process_cached_ai_ui_entry,
    is_ai_revalidating,
    resolve_ai_cache_target,
    store_cached_ui_state_for_settings,
)

logger = logging.getLogger(__name__)
_STEADY_TICK_GUARD_MARGIN_SECONDS: float = 5.0


def load_ai_state_isolated(
    settings: AppSettings,
    *,
    brain_factory: Callable[[AppSettings], AIWebsearchBrain] = create_dashboard_brain,
) -> tuple[BrainDashboardState, list[SecretStatusEntry]]:
    """Lädt den AI-Brain-State über eine isolierte Verbindung (sicher für Hintergrund-SWR-Threads)."""
    brain = brain_factory(settings)
    try:
        return brain.load_ui_state()
    finally:
        brain.close()


def ai_state_fingerprint(
    ui_state: BrainDashboardState,
    secret_statuses: list[SecretStatusEntry],
) -> tuple[object, ...]:
    """Erzeugt einen kompakten Vergleichsschlüssel für Verbrauchs-, Log- & Konfigurations-Änderungen."""
    usage_sig = tuple(
        (
            r.usage_date,
            r.caller_app,
            r.provider,
            r.model_id,
            r.tier,
            r.action,
            r.budget_kind,
            r.call_count,
            r.input_tokens,
            r.output_tokens,
            r.thought_tokens,
            round(r.estimated_cost_usd, 6),
        )
        for r in ui_state.usage_daily
    )
    latest_log = ui_state.access_logs[0] if ui_state.access_logs else None
    logs_sig = (
        len(ui_state.access_logs),
        latest_log.id if latest_log is not None else "",
        latest_log.created_at if latest_log is not None else "",
    )
    pol = ui_state.paid_budget_policy
    policy_sig = (
        pol.paid_enabled,
        round(pol.monthly_limit_usd, 4),
        pol.warning_threshold_pct,
        pol.email_enabled,
    )
    models_sig = tuple((m.id, m.last_status, m.paid_status, m.enabled) for m in ui_state.models)
    tools_sig = tuple((t.id, t.last_status, t.enabled) for t in ui_state.tools)
    secrets_sig = tuple((s.env_name, s.is_configured, s.updated_at) for s in secret_statuses)
    return (
        usage_sig,
        logs_sig,
        policy_sig,
        str(ui_state.usage_quotas),
        models_sig,
        tools_sig,
        secrets_sig,
    )


def is_ai_swr_pending(settings: AppSettings) -> bool:
    """Prüft, ob aktuell eine Hintergrund-Revalidierung (SWR) für das AI-Brain aktiv ist."""
    if st.session_state.get("_ai_swr_pending"):
        return True
    target_key, _ = resolve_ai_cache_target(settings)
    return is_ai_revalidating(target_key)


def sync_revalidated_ai_cache(settings: AppSettings) -> bool:
    """Übernimmt ein abgeschlossenes SWR-Ergebnis aus dem Prozess-Cache in den Session-State."""
    target_key, _ = resolve_ai_cache_target(settings)
    if is_ai_revalidating(target_key):
        return False
    if not st.session_state.get("_ai_swr_pending"):
        return False

    st.session_state["_ai_swr_pending"] = False
    entry = get_process_cached_ai_ui_entry(settings)
    if entry is None:
        return True
    ts_hit, checked_utc, ui_state, secret_statuses = entry
    store_cached_ui_state_for_settings(
        settings,
        ui_state,
        secret_statuses,
        ts=ts_hit,
        checked_at_utc=checked_utc,
    )
    return True


def poll_ai_live_updates(
    settings: AppSettings,
    *,
    brain_factory: Callable[[AppSettings], AIWebsearchBrain] = create_dashboard_brain,
) -> bool:
    """Lädt den aktuellen AI-Brain-Zustand im Hintergrund; liefert `True`, wenn ein UI-Rerun nötig ist."""
    if st.session_state.get("ai_active_dialog_env"):
        return False

    prev_entry = get_cached_ai_ui_entry(settings)
    try:
        fresh_state, fresh_statuses = load_ai_state_isolated(
            settings,
            brain_factory=brain_factory,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("AI-Brain Live-Polling fehlgeschlagen: %s", exc)
        return False

    now_utc = datetime.now(UTC)
    store_cached_ui_state_for_settings(
        settings,
        fresh_state,
        fresh_statuses,
        checked_at_utc=now_utc,
    )
    data_changed = prev_entry is None or (
        ai_state_fingerprint(prev_entry[2], prev_entry[3])
        != ai_state_fingerprint(fresh_state, fresh_statuses)
    )
    rendered_at = st.session_state.get("_ai_rendered_checked_at")
    clock_stale = (
        not isinstance(rendered_at, datetime)
        or (now_utc - rendered_at).total_seconds() >= AI_FRESHNESS_RERUN_SECONDS
    )
    return data_changed or clock_stale


def _run_ai_poller_tick(settings: AppSettings, *, min_elapsed: float) -> None:
    if st.session_state.get("ai_active_dialog_env"):
        return
    now = time.monotonic()
    last_ts = float(st.session_state.get("_ai_poll_last_ts", 0.0))
    if now - last_ts < min_elapsed:
        return
    st.session_state["_ai_poll_last_ts"] = now
    if poll_ai_live_updates(settings):
        st.rerun(scope="app")


@st.fragment(run_every=AI_SWR_POLL_INTERVAL_SECONDS)
def _fast_ai_live_poller(settings: AppSettings) -> None:
    if sync_revalidated_ai_cache(settings):
        st.rerun(scope="app")


@st.fragment(run_every=AI_LIVE_POLL_INTERVAL_SECONDS)
def _steady_ai_live_poller(settings: AppSettings) -> None:
    min_wait = max(1.0, float(AI_LIVE_POLL_INTERVAL_SECONDS) - _STEADY_TICK_GUARD_MARGIN_SECONDS)
    _run_ai_poller_tick(settings, min_elapsed=min_wait)


def render_ai_live_poller(settings: AppSettings) -> None:
    """Aktiviert schnellen SWR-Pickup (2s) während Revalidierung oder Steady-Polling (30s)."""
    st.session_state["_ai_poll_last_ts"] = time.monotonic()
    if is_ai_swr_pending(settings):
        _fast_ai_live_poller(settings)
    else:
        _steady_ai_live_poller(settings)

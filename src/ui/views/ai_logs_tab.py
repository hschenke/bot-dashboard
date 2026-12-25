"""AI-Brain Tab 6 (Logs): Zugriffsprotokoll inkl. Paid-Verbrauch & automatischer 90-Tage-Bereinigung."""

from __future__ import annotations

import datetime
from zoneinfo import ZoneInfo

import streamlit as st
from ai_brain import ACCESS_LOG_RETENTION_DAYS, AIWebsearchBrain, BrainAccessLogEntry

from src.ui.formatters import format_iso_timestamp
from src.ui.views.ai_task_overlay import invalidate_ai_ui_cache

_BERLIN_TZ = ZoneInfo("Europe/Berlin")
_STATUS_BADGES: dict[str, str] = {
    "Success": "🟢 Success",
    "Failed": "🔴 Failed",
}
_BUDGET_BADGES: dict[str, str] = {
    "free": "🌱 Free",
    "hybrid": "⚡ Hybrid",
    "paid": "💰 Paid",
}


def _format_engine_col(entry: BrainAccessLogEntry) -> str:
    parts: list[str] = []
    if entry.model_used:
        parts.append(entry.model_used)
    if entry.tools_used:
        parts.append(", ".join(entry.tools_used[:3]))
    return " · ".join(parts) if parts else "–"


def _format_tokens_compact(total_tokens: int) -> str:
    if total_tokens >= 1_000_000:
        return f"{total_tokens / 1_000_000:.2f}M Tok"
    if total_tokens >= 1_000:
        return f"{total_tokens / 1_000:.1f}k Tok"
    return f"{total_tokens} Tok"


def _format_usd_compact(cost_usd: float) -> str:
    if cost_usd <= 0.0:
        return "$0"
    if cost_usd < 0.0001:
        return "<$0.0001"
    if cost_usd < 0.01:
        return f"${cost_usd:.4f}"
    if cost_usd < 1.0:
        return f"${cost_usd:.3f}"
    return f"${cost_usd:.2f}"


def _format_usage_col(entry: BrainAccessLogEntry) -> str:
    total_tok = entry.input_tokens + entry.output_tokens
    if entry.budget_mode not in {"paid", "hybrid"} and entry.estimated_cost_usd <= 0.0:
        return f"$0 · {_format_tokens_compact(total_tok)}" if total_tok > 0 else "$0"
    parts: list[str] = []
    if entry.estimated_cost_usd > 0.0:
        parts.append(_format_usd_compact(entry.estimated_cost_usd))
    if total_tok > 0:
        parts.append(_format_tokens_compact(total_tok))
    elif entry.estimated_cost_usd > 0.0:
        parts.append("Tool")
    return " · ".join(parts) if parts else "–"


def _format_compact_ts(iso_str: str) -> str:
    try:
        dt = datetime.datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.UTC)
        return dt.astimezone(_BERLIN_TZ).strftime("%d.%m. %H:%M")
    except ValueError:
        return format_iso_timestamp(iso_str)


def _render_log_kpis(logs: list[BrainAccessLogEntry]) -> None:
    total = len(logs)
    ok_count = sum(1 for row in logs if row.status == "Success")
    paid_logs = [
        row
        for row in logs
        if row.budget_mode in {"paid", "hybrid"} or row.estimated_cost_usd > 0.0
    ]
    paid_count = len(paid_logs)
    paid_usd = sum(row.estimated_cost_usd for row in paid_logs)
    rate_txt = f"{round((ok_count / total) * 100)}%" if total else "–"
    paid_txt = f"{paid_count} · {_format_usd_compact(paid_usd)}" if paid_usd > 0.0 else str(paid_count)
    latest_txt = (
        f"{logs[0].caller_app} · {_format_compact_ts(logs[0].created_at)}"
        if logs
        else "Noch kein Zugriff"
    )
    with st.container(key="ai_logs_kpi_row"):
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.metric("Zugriffe", str(total))
        with k2:
            st.metric("Success-Rate", rate_txt)
        with k3:
            st.metric("Paid-Calls", paid_txt, help="Anzahl Paid-Anfragen und geschätzter Token-/Tool-Verbrauch.")
        with k4:
            st.metric("Letzter Zugriff", latest_txt)


def _filter_logs(
    logs: list[BrainAccessLogEntry],
    *,
    caller_filter: str,
    status_filter: str,
    action_filter: str,
) -> list[BrainAccessLogEntry]:
    return [
        entry
        for entry in logs
        if (caller_filter == "Alle" or entry.caller_app == caller_filter)
        and (status_filter == "Alle" or entry.status == status_filter)
        and (action_filter == "Alle" or entry.action == action_filter)
    ]


def render_logs_tab(
    brain: AIWebsearchBrain,
    *,
    is_admin: bool,
    access_logs: list[BrainAccessLogEntry] | None = None,
) -> None:
    """Rendert das Live-Zugriffsprotokoll inkl. Paid-Verbrauch (auto-Bereinigung nach 90 Tagen)."""
    _ = is_admin
    st.subheader(
        "📜 AI-Brain Zugriffs-Logs",
        help=(
            f"Protokolliert automatisch jeden Zugriff über ai_brain inkl. Herkunft, Free/Paid-Verbrauch & Latenz "
            f"(Einträge älter als {ACCESS_LOG_RETENTION_DAYS} Tage werden automatisch gelöscht)."
        ),
    )

    logs = access_logs if access_logs is not None else brain.list_access_logs(limit=500)
    _render_log_kpis(logs)

    known_callers = sorted({entry.caller_app for entry in logs if entry.caller_app})
    known_actions = sorted({entry.action for entry in logs if entry.action})

    f1, f2, f3 = st.columns(3, vertical_alignment="bottom")
    with f1:
        caller_filter = st.selectbox("Wer (App)", options=["Alle", *known_callers], key="ai_logs_filter_caller")
    with f2:
        status_filter = st.selectbox("Status", options=["Alle", "Success", "Failed"], key="ai_logs_filter_status")
    with f3:
        action_filter = st.selectbox("Aktion", options=["Alle", *known_actions], key="ai_logs_filter_action")

    if st.button("🔄 Aktualisieren", key="ai_logs_refresh_btn", width="stretch"):
        invalidate_ai_ui_cache()
        st.rerun()

    filtered = _filter_logs(
        logs,
        caller_filter=caller_filter,
        status_filter=status_filter,
        action_filter=action_filter,
    )
    if not filtered:
        st.info(
            "Noch keine passenden Zugriffs-Logs vorhanden. Sobald eine angeschlossene App oder der "
            "automatische Basic-Check nach **Sync & Optimize** eine Anfrage über `ai_brain` ausführen, erscheinen alle Details automatisch hier."
        )
        return

    rows = [
        {
            "Wann": format_iso_timestamp(entry.created_at),
            "Wer": entry.caller_app,
            "Wo": entry.environment,
            "Aktion": entry.action,
            "Tier": entry.tier.capitalize() if entry.tier else "–",
            "Budget": _BUDGET_BADGES.get(entry.budget_mode, entry.budget_mode),
            "Verbrauch": _format_usage_col(entry),
            "Status": _STATUS_BADGES.get(entry.status, entry.status),
            "Latenz (ms)": entry.latency_ms,
            "Modell / Tools": _format_engine_col(entry),
            "Details": entry.summary or "–",
        }
        for entry in filtered
    ]
    st.dataframe(rows, width="stretch", hide_index=True)

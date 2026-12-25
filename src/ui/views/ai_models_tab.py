"""AI-Brain Tab 2 (AI): Schlanke Verwaltung aller Free- & Paid-Tier AI-Modelle inkl. Einzel-Test."""

from __future__ import annotations

from collections.abc import Sequence

import streamlit as st
from ai_brain import (
    DEFAULT_DECISION_MODEL,
    AIModelSpec,
    AIWebsearchBrain,
    BasicCheckReport,
    BrainError,
    BrainTier,
    ProbeStatus,
    SecretStatusEntry,
    compute_model_power_score,
    compute_paid_value_score,
    estimate_cost_per_query_usd,
    format_model_budget_label,
    is_decision_api_available,
)

from src.ui.views.ai_sequences_tab import format_probe_badge
from src.ui.views.ai_task_overlay import invalidate_ai_ui_cache

_FILTER_ALL = "Alle"
_FILTER_FREE = "🌱 Free"
_FILTER_PAID = "💰 Paid"


def _set_feedback(level: str, message: str) -> None:
    st.session_state["ai_brain_feedback"] = {"level": level, "message": message}


def format_model_status_badge(model: AIModelSpec) -> str:
    """Liefert ein klares Status-Badge inkl. Free-503/429 + Paid-OK Hybrid-Zustand."""
    from ai_brain.llm_runner import is_transient_error_text

    if not model.enabled:
        return "⛔ Disabled"
    if model.last_status == ProbeStatus.OK:
        return "🟢 OK"
    is_503 = model.last_status == ProbeStatus.ERROR and is_transient_error_text(model.last_error)
    if model.is_free and model.paid_status == ProbeStatus.OK:
        if model.last_status == ProbeStatus.QUOTA_LIMITED:
            return "🟠 Free 429 · 🟢 Paid OK"
        if is_503:
            return "🟡 Free 503 · 🟢 Paid OK"
        return "🟡 Free Err · 🟢 Paid OK"
    if is_503:
        return "🟡 Free 503" if model.is_free else "🟡 503 Busy"
    return format_probe_badge(model.last_status, enabled=model.enabled)


_GEMINI_SECRET_ENVS: frozenset[str] = frozenset(
    {"GEMINI_API_KEY", "GEMINI_FREE_API_KEY", "GEMINI_PAID_API_KEY"}
)


def _has_configured_gemini_secret(secret_statuses: Sequence[SecretStatusEntry] | None) -> bool:
    return any(s.is_configured and s.env_name in _GEMINI_SECRET_ENVS for s in (secret_statuses or ()))


def format_decision_status_caption(
    latest_basic_check: BasicCheckReport | None = None,
    *,
    is_available: bool | None = None,
    secret_statuses: Sequence[SecretStatusEntry] | None = None,
) -> str:
    """Formats a compact single-line status caption for `gemini-decision-2`."""
    dc = latest_basic_check.decision_check if latest_basic_check is not None else None
    model_name = (dc.model_used if dc is not None and dc.model_used else DEFAULT_DECISION_MODEL)
    if dc is not None:
        if dc.skipped:
            state = "Unavailable · no Gemini key"
        elif dc.passed:
            state = f"Online · {dc.latency_ms} ms"
        else:
            state = "Offline · fallback active"
    else:
        if is_available is not None:
            avail = is_available
        else:
            api_key_hint = "vault" if _has_configured_gemini_secret(secret_statuses) else ""
            avail = is_decision_api_available(api_key=api_key_hint, allow_paid=True)
        state = "Ready (run Sync & Optimize to test)" if avail else "Unavailable"
    return f"⚡ Decision Pre-Filter: {model_name} ({state}) · $0.10/1M in, $0 out"


def _render_model_controls(brain: AIWebsearchBrain, resolved: list[AIModelSpec]) -> None:
    model_ids = [m.id for m in resolved]
    if not model_ids:
        return
    st.subheader("⚙️ Modell testen, aktivieren oder entfernen")
    selected_id = st.selectbox("Modell wählen", options=model_ids, key="ai_model_quick_sel")
    selected_obj = next(m for m in resolved if m.id == selected_id)
    probe_help = (
        f"Testet `{selected_id}` live über den Paid-Key (minimale Token-Kosten)."
        if not selected_obj.is_free
        else f"Testet `{selected_id}` zuerst über Free-Tier ($0); bei 503/429 automatischer Paid-Fallback-Check."
    )

    with st.container(key="ai_model_actions"):
        c_probe, c_toggle, c_del = st.columns(3)
        with c_probe:
            do_probe = st.button("🧪 Testen", key="ai_model_probe_btn", help=probe_help, width="stretch")
        with c_toggle:
            do_toggle = st.button(
                "⛔ Aus" if selected_obj.enabled else "✅ An",
                key="ai_model_toggle_btn",
                width="stretch",
            )
        with c_del:
            do_delete = st.button("🗑️ Löschen", key="ai_model_delete_btn", width="stretch")

    # Spinner & Feedback strikt außerhalb schmaler Spalten rendern
    if do_probe:
        try:
            with st.spinner(f"Teste Modell `{selected_id}` live..."):
                entry = brain.probe_single_model(selected_id)
            invalidate_ai_ui_cache()
            badge = format_probe_badge(entry.status)
            lvl = (
                "success"
                if entry.status == ProbeStatus.OK
                else ("warning" if entry.status in {ProbeStatus.QUOTA_LIMITED, ProbeStatus.AUTH_MISSING} else "error")
            )
            _set_feedback(lvl, f"Modell `{selected_id}` getestet: {badge} ({entry.latency_ms} ms) — {entry.details}")
        except (BrainError, Exception) as exc:  # noqa: BLE001
            _set_feedback("error", f"Einzel-Test für `{selected_id}` fehlgeschlagen: {exc}")
        st.rerun()
    if do_toggle:
        brain.set_model_enabled(selected_id, not selected_obj.enabled)
        invalidate_ai_ui_cache()
        _set_feedback("success", f"Modell '{selected_id}' aktualisiert.")
        st.rerun()
    if do_delete:
        brain.remove_model(selected_id)
        invalidate_ai_ui_cache()
        _set_feedback("success", f"Modell '{selected_id}' aus dem Katalog entfernt.")
        st.rerun()


def render_models_tab(
    brain: AIWebsearchBrain,
    is_admin: bool,
    *,
    models: list[AIModelSpec] | None = None,
    latest_basic_check: BasicCheckReport | None = None,
    secret_statuses: Sequence[SecretStatusEntry] | None = None,
) -> None:
    """Zeigt alle registrierten Free- & Paid-Frontier AI-Modelle (Power-sortiert) inkl. Einzel-Test."""
    resolved = models if models is not None else brain.list_models()
    sorted_models = sorted(resolved, key=lambda m: (compute_model_power_score(m), m.is_free, m.id), reverse=True)

    free_cnt = sum(1 for m in sorted_models if m.is_free)
    paid_cnt = sum(1 for m in sorted_models if not m.is_free)
    filt = st.radio(
        "Filter",
        options=[_FILTER_ALL, _FILTER_FREE, _FILTER_PAID],
        format_func=lambda x: (
            f"{x} ({len(sorted_models)})"
            if x == _FILTER_ALL
            else (f"{x} ({free_cnt})" if x == _FILTER_FREE else f"{x} ({paid_cnt})")
        ),
        horizontal=True,
        label_visibility="collapsed",
        key="ai_models_budget_filter",
    )
    visible = [
        m
        for m in sorted_models
        if filt == _FILTER_ALL or (filt == _FILTER_FREE and m.is_free) or (filt == _FILTER_PAID and not m.is_free)
    ]

    rows = [
        {
            "Name": m.name,
            "Budget": format_model_budget_label(m),
            "Status": format_model_status_badge(m),
            "Power": compute_model_power_score(m),
            "P/L": compute_paid_value_score(m, BrainTier.PAID),
            "Kosten/Abfrage": estimate_cost_per_query_usd(m),
            "Diagnose": m.last_error or "–",
        }
        for m in visible
    ]
    models_help_parts = [
        format_decision_status_caption(latest_basic_check, secret_statuses=secret_statuses)
    ]
    if any(m.last_status == ProbeStatus.AUTH_MISSING for m in resolved):
        models_help_parts.append(
            "Fehlende API-Keys (Free- & Paid-Tier) werden im Tab Vault verwaltet."
        )
    st.markdown("**AI Models**", help="\n\n".join(models_help_parts))
    st.dataframe(
        rows,
        width="stretch",
        hide_index=True,
        column_config={
            "Power": st.column_config.NumberColumn(
                "Power",
                format="%.1f",
                width="small",
                help="Effektive Modellstärke 0–100 (Basis-Stärke inkl. gemessener Latenz).",
            ),
            "P/L": st.column_config.NumberColumn(
                "P/L",
                format="%.1f",
                width="small",
                help="Preis-Leistungs-Score im Paid-Betrieb (Stärke, Latenz & Kosten je Abfrage).",
            ),
            "Kosten/Abfrage": st.column_config.NumberColumn(
                "Paid $/Abfrage",
                format="$%.3f",
                width="small",
                help=(
                    "Paid-Schätzkosten in USD pro Standard-Abfrage (3.000 Input + 1.000 Output inkl. Thinking) "
                    "— z. B. $0.012 (~83 Abfragen pro $1). Free-Tier: $0."
                ),
            ),
            "Budget": st.column_config.TextColumn("Budget", width="small"),
        },
    )

    if not is_admin:
        return

    _render_model_controls(brain, visible or sorted_models)

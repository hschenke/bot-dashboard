"""AI-Brain Tab 2 (AI): Schlanke Verwaltung aller Free- & Paid-Tier AI-Modelle inkl. Einzel-Test."""

from __future__ import annotations

import streamlit as st
from ai_brain import (
    AIModelSpec,
    AIWebsearchBrain,
    BrainError,
    BrainTier,
    ModelProvider,
    ProbeStatus,
    compute_model_power_score,
    compute_paid_value_score,
    estimate_cost_per_query_cents,
    format_model_budget_label,
)

from src.ui.views.ai_sequences_tab import format_probe_badge
from src.ui.views.ai_task_overlay import invalidate_ai_ui_cache

_FILTER_ALL = "Alle"
_FILTER_FREE = "🆓 Free"
_FILTER_PAID = "💳 Paid"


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


def _render_model_form(brain: AIWebsearchBrain, resolved: list[AIModelSpec]) -> None:
    model_ids = [m.id for m in resolved]
    with st.expander("➕ Neues AI-Modell manuell eintragen oder bearbeiten", expanded=False):
        edit_options = ["➕ Neues Modell hinzufügen", *model_ids]
        target_mode = st.selectbox("Vorlage / Bearbeitung", options=edit_options, key="ai_model_edit_target")
        existing = next((m for m in resolved if m.id == target_mode), None)

        with st.form(f"ai_model_crud_form_{target_mode}"):
            c1, c2 = st.columns(2)
            with c1:
                m_id = st.text_input("Modell-ID (eindeutig)", value=existing.id if existing else "", placeholder="z. B. gemini-4-carbon")
                m_name = st.text_input("Anzeigename", value=existing.name if existing else "", placeholder="z. B. Gemini 4 Carbon")
                m_provider = st.selectbox("Provider", options=list(ModelProvider), index=list(ModelProvider).index(existing.provider) if existing else 0, format_func=lambda p: p.value)
                m_model_id = st.text_input("API Model-Slug", value=existing.model_id if existing else "", placeholder="gemini-4-carbon")
            with c2:
                m_tier = st.selectbox("Ziel-Stufe (Tier Hint)", options=[BrainTier.FAST, BrainTier.STANDARD, BrainTier.DEEP], index=[BrainTier.FAST, BrainTier.STANDARD, BrainTier.DEEP].index(existing.tier_hint) if existing else 0, format_func=lambda t: t.value.capitalize())
                m_key_env = st.text_input("Free-Tier API-Key Env", value=existing.api_key_env if existing else "GEMINI_FREE_API_KEY")
                m_paid_key_env = st.text_input("Paid-Tier API-Key Env (optional)", value=existing.paid_api_key_env if existing else "GEMINI_PAID_API_KEY")
                m_base_url = st.text_input("Base-URL (für OpenAI-Compat)", value=existing.base_url if existing else "", placeholder="https://api.groq.com/openai/v1")
            c_rpm, c_notes = st.columns([1, 2])
            with c_rpm:
                m_rpm = st.number_input("Max RPM", min_value=1, max_value=240, value=existing.max_rpm if existing else 15)
            with c_notes:
                m_notes = st.text_input("Notiz", value=existing.notes if existing else "")
            c3, c4, c5 = st.columns(3)
            with c3:
                m_struct = st.checkbox("Structured JSON Output", value=existing.supports_structured_output if existing else True)
            with c4:
                m_is_free = st.checkbox("Kostenlos im Free-Tier (ohne allow_paid)", value=existing.is_free if existing else True)
            with c5:
                m_enabled = st.checkbox("Aktiviert", value=existing.enabled if existing else True)
            submitted = st.form_submit_button("💾 Modell speichern", width="stretch")

        if submitted:
            try:
                spec = AIModelSpec(
                    id=m_id.strip().lower(),
                    name=m_name.strip() or m_id.strip(),
                    provider=m_provider,
                    model_id=m_model_id.strip() or m_id.strip(),
                    tier_hint=m_tier,
                    is_free=bool(m_is_free),
                    free_quota_limit=existing.free_quota_limit if existing else 0,
                    free_quota_period="unlimited" if m_is_free else "none",
                    free_quota_unit=existing.free_quota_unit if existing else "requests",
                    requires_api_key=bool(m_key_env.strip() or m_paid_key_env.strip()),
                    api_key_env=m_key_env.strip(),
                    paid_api_key_env=m_paid_key_env.strip(),
                    base_url=m_base_url.strip(),
                    supports_structured_output=bool(m_struct),
                    supports_google_search=(m_provider == ModelProvider.GOOGLE_GEMINI and not m_model_id.lower().startswith("gemma-")),
                    supports_url_context=(m_provider == ModelProvider.GOOGLE_GEMINI and not m_model_id.lower().startswith("gemma-")),
                    is_deep_agent=(m_provider == ModelProvider.GEMINI_DEEP_AGENT),
                    max_rpm=int(m_rpm),
                    enabled=bool(m_enabled),
                    source="custom" if existing is None else existing.source,
                    origin_apps=existing.origin_apps if existing else ["manual"],
                    notes=m_notes.strip(),
                    input_cost_per_1m=existing.input_cost_per_1m if existing else None,
                    output_cost_per_1m=existing.output_cost_per_1m if existing else None,
                )
                saved = brain.add_or_update_model(spec)
                invalidate_ai_ui_cache()
                _set_feedback("success", f"Modell '{saved.id}' gespeichert.")
                st.rerun()
            except (BrainError, ValueError) as exc:
                _set_feedback("error", f"Ungültiges Modell: {exc}")
                st.rerun()


def render_models_tab(
    brain: AIWebsearchBrain,
    is_admin: bool,
    *,
    models: list[AIModelSpec] | None = None,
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
            "Tier": m.tier_hint.value.capitalize(),
            "Status": format_model_status_badge(m),
            "Power": compute_model_power_score(m),
            "P/L": compute_paid_value_score(m, BrainTier.STANDARD),
            "Kosten/Abfrage": estimate_cost_per_query_cents(m),
            "Diagnose": m.last_error or "–",
        }
        for m in visible
    ]
    st.dataframe(
        rows,
        width="stretch",
        hide_index=True,
        column_config={
            "Tier": st.column_config.TextColumn("Tier", width="small"),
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
                "Paid ¢/Abfrage",
                format="%.2f ¢",
                width="small",
                help=(
                    "Paid-Schätzkosten in US-Cent pro typischer Standard-Abfrage (3.000 Input + 1.000 Output inkl. Thinking) "
                    "— z. B. 1.20 ¢ = $0.012 (~83 Abfragen pro $1). Im Free-Tier immer $0."
                ),
            ),
            "Budget": st.column_config.TextColumn("Budget", width="small"),
        },
    )

    if any(m.last_status == ProbeStatus.AUTH_MISSING for m in resolved):
        st.caption("ℹ️ Fehlende API-Keys (Free- & Paid-Tier) werden im Tab **🔐 Vault** verwaltet.")

    if not is_admin:
        return

    _render_model_controls(brain, visible or sorted_models)
    _render_model_form(brain, sorted_models)

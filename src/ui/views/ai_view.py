"""AI-Brain: Zentrales AI & Websearch Brain Control Center."""

from __future__ import annotations

import streamlit as st
from ai_brain import AIWebsearchBrain, BasicCheckReport, BrainError

from src.ai.brain_bridge import create_dashboard_brain
from src.config.settings import AppSettings
from src.domain.enums import AuthRole
from src.ui.views.ai_logs_tab import render_logs_tab
from src.ui.views.ai_models_tab import render_models_tab
from src.ui.views.ai_secret_dialog import render_active_secret_dialog
from src.ui.views.ai_sequences_tab import render_sequences_tab
from src.ui.views.ai_task_overlay import (
    format_pipeline_feedback,
    invalidate_ai_ui_cache,
    load_cached_ui_state,
    render_instant_overlay_bridge,
    run_with_task_overlay,
)
from src.ui.views.ai_tools_tab import render_tools_tab
from src.ui.views.ai_vault_tab import render_vault_tab

AI_TAB_SEQ = "🎯 Sequencing"
AI_TAB_MODELS = "🧩 AI"
AI_TAB_TOOLS = "🔧 Tools"
AI_TAB_VAULT = "🔐 Vault"
AI_TAB_LOGS = "📜 Logs"
AI_TAB_LABELS: tuple[str, ...] = (
    AI_TAB_SEQ,
    AI_TAB_MODELS,
    AI_TAB_TOOLS,
    AI_TAB_VAULT,
    AI_TAB_LOGS,
)


def _open_ai_tabs() -> tuple[object, ...]:
    """Rendert die 5 AI-Brain-Tabs mit stabiler Client-ID ohne Server-Reload beim Wechsel."""
    try:
        return tuple(st.tabs(list(AI_TAB_LABELS), key="ai_brain_tabs"))
    except TypeError:
        return tuple(st.tabs(list(AI_TAB_LABELS)))


def _flash(level: str, message: str) -> None:
    st.session_state["ai_brain_feedback"] = {"level": level, "message": message}


def _render_feedback_banner() -> None:
    feedback = st.session_state.pop("ai_brain_feedback", None)
    if not isinstance(feedback, dict):
        return
    level, msg = str(feedback.get("level") or "info"), str(feedback.get("message") or "").strip()
    if msg:
        getattr(st, level if level in {"success", "warning", "error"} else "info")(msg)


def _format_basic_check_caption(report: BasicCheckReport | None) -> str:
    if report is None:
        return "Basic-Check: ⚪ Ausstehend"
    executed = report.passed_count + report.failed_count
    scope_lbl = "Free+Paid" if report.include_paid else "Free"
    if report.failed_count == 0:
        return f"Basic-Check: 🟢 {report.passed_count}/{executed} {scope_lbl} OK"
    return f"Basic-Check: 🔴 {report.passed_count}/{executed} {scope_lbl} ({report.failed_count} Fehler)"


def _run_pipeline_action(
    brain: AIWebsearchBrain,
    *,
    run_discover: bool,
    run_benchmark: bool,
    run_unblock: bool,
    run_prune: bool,
    include_paid: bool,
    include_quota_tools: bool,
) -> None:
    if not any((run_discover, run_benchmark, run_unblock, run_prune)):
        _flash("warning", "Kein Ablauf-Schritt ausgewählt — bitte unter 'Ablauf-Optionen' mindestens einen Schritt aktivieren.")
        st.rerun()
    try:
        summary = run_with_task_overlay(
            "🚀 Sync & Optimize",
            "Starte kombinierten AI-Brain-Ablauf (Discover → Benchmark → Unblock → Prune → Basic Check)...",
            lambda cb: brain.run_full_pipeline(
                run_discover=run_discover,
                run_benchmark=run_benchmark,
                run_unblock=run_unblock,
                run_prune=run_prune,
                run_basic_check=True,
                include_paid=include_paid,
                include_quota_tools=include_quota_tools,
                on_progress=cb,
            ),
        )
        _flash(*format_pipeline_feedback(summary))
    except (BrainError, Exception) as exc:  # noqa: BLE001
        _flash("error", f"Sync & Optimize fehlgeschlagen: {exc}")
    invalidate_ai_ui_cache()
    st.rerun()


def render_ai_view(settings: AppSettings, role: AuthRole = AuthRole.ADMIN) -> None:
    """Rendert das zentrale AI-Brain zur Modell-, Tool-, Vault- & Sequenz-Steuerung."""
    st.header("🧠 AI-Brain")
    is_admin = role == AuthRole.ADMIN
    brain = create_dashboard_brain(settings)
    try:
        ui_state, secret_statuses = load_cached_ui_state(brain)
        models, tools, seqs, latest_bench, latest_basic = (
            ui_state.models,
            ui_state.tools,
            ui_state.sequences,
            ui_state.latest_benchmark,
            ui_state.latest_basic_check,
        )
        paid_ready = any(s.is_configured and s.key_tier == "paid" for s in secret_statuses)
        free_ready = any(s.is_configured and s.key_tier in {"free", "legacy"} for s in secret_statuses)
        paid_count = sum(1 for m in models if m.enabled and not m.is_free)
        st.caption(
            f"Free: {'🟢 Ready' if free_ready else '⚪ Key missing'} · "
            f"Paid Frontier: {'🟢 Ready' if paid_ready else '⚪ Opt-In Key missing'} ({paid_count} Paid-Modelle) · "
            f"{_format_basic_check_caption(latest_basic)}"
        )

        with st.container(key="ai_kpi_row"):
            k1, k2, k3 = st.columns(3)
            with k1:
                st.metric("AI-Modelle", f"{sum(1 for m in models if m.enabled)} / {len(models)}")
            with k2:
                st.metric("Tools", f"{sum(1 for t in tools if t.enabled)} / {len(tools)}")
            with k3:
                bench_txt = (
                    f"{latest_bench.healthy_tools_count}T / {latest_bench.healthy_models_count}M OK"
                    if latest_bench
                    else "Kein Testlauf"
                )
                st.metric("Letzter Testlauf", bench_txt, help="Letztes Benchmark-Ergebnis (gesunde Tools / Modelle).")

        run_pipeline = st.button(
            "🚀 Sync & Optimize",
            key="ai_top_btn_pipeline",
            disabled=not is_admin,
            width="stretch",
            help=(
                "Führt Discover → Benchmark & Optimize (Free + Paid Best-P/L Sequenzen) → Unblock → Prune "
                "und abschließend automatisch den Basic Check aller Funktionen aus."
            ),
        )

        with st.expander("⚙️ Ablauf-Optionen (Schritte, Kontingent & Paid-Option)", expanded=False):
            with st.container(key="ai_opt_steps_row"):
                s1, s2, s3, s4 = st.columns(4)
                with s1:
                    step_discover = st.checkbox("🔎 Discover", value=True, key="ai_opt_discover", disabled=not is_admin)
                with s2:
                    step_bench = st.checkbox("🚀 Benchmark", value=True, key="ai_opt_benchmark", disabled=not is_admin)
                with s3:
                    step_unblock = st.checkbox("🔓 Unblock", value=True, key="ai_opt_unblock", disabled=not is_admin)
                with s4:
                    step_prune = st.checkbox("🧹 Prune Failing", value=True, key="ai_opt_prune", disabled=not is_admin)
            include_quota_tools = st.checkbox(
                "🎟️ Kontingent-Tools im Benchmark mittesten (verbraucht 1 Query/Session)",
                value=False,
                key="ai_opt_include_quota_tools",
                disabled=not is_admin,
                help="Standardmäßig AUS zum Schonen begrenzter Free-Kontingente (Tavily, Serper, Firecrawl, Browserbase, Grounding).",
            )
            include_paid = st.checkbox(
                "💳 Paid-Konstrukte in Discover, Benchmark & Basic Check einbeziehen (Best-P/L · minimale Kosten)",
                value=False,
                key="ai_opt_include_paid",
                disabled=not is_admin,
                help=(
                    "Standardmäßig strikt $0 (nur Free-Tier-Key & Free Basic Check). Aktiviert werden auch Paid-Modelle "
                    "(Gemini 4 Neon/Carbon/Argon & OpenRouter-Paid) sowie alle Paid-Best-P/L-Konstrukte im Basic Check geprüft."
                ),
            )

        if is_admin:
            render_instant_overlay_bridge()

        # Overlay, Spinner & Alerts strikt außerhalb schmaler Spalten rendern
        if run_pipeline:
            _run_pipeline_action(
                brain,
                run_discover=step_discover,
                run_benchmark=step_bench,
                run_unblock=step_unblock,
                run_prune=step_prune,
                include_paid=include_paid,
                include_quota_tools=include_quota_tools,
            )

        _render_feedback_banner()
        if not is_admin:
            st.caption("Modus: Read-Only")

        tab_seq, tab_mod, tab_tool, tab_vault, tab_logs = _open_ai_tabs()
        with tab_seq:
            render_sequences_tab(brain, is_admin=is_admin, models=models, tools=tools, sequences=seqs)
        with tab_mod:
            render_models_tab(brain, is_admin=is_admin, models=models)
        with tab_tool:
            render_tools_tab(
                brain,
                is_admin=is_admin,
                tools=tools,
                usage_quotas=ui_state.usage_quotas,
            )
        with tab_vault:
            render_vault_tab(
                brain,
                is_admin=is_admin,
                statuses=secret_statuses,
                fleet_client_record=ui_state.fleet_client,
            )
        with tab_logs:
            render_logs_tab(brain, is_admin=is_admin, access_logs=ui_state.access_logs)
    finally:
        brain.close()

    render_active_secret_dialog(settings, is_admin=is_admin, secret_statuses=secret_statuses)

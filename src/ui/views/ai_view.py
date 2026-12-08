"""AI-Brain: Zentrales AI & Websearch Brain Control Center."""

from __future__ import annotations

from typing import Any

import streamlit as st
from ai_brain import AIWebsearchBrain, BrainError

from src.ai.brain_bridge import create_dashboard_brain
from src.config.settings import AppSettings
from src.domain.enums import AuthRole
from src.ui.notifications import emit_toast, render_dismissible_alert
from src.ui.task_overlay import render_tab_url_sync_bridge
from src.ui.views.ai_live_poller import is_ai_swr_pending, render_ai_live_poller
from src.ui.views.ai_logs_tab import render_logs_tab
from src.ui.views.ai_models_tab import render_models_tab
from src.ui.views.ai_secret_dialog import render_active_secret_dialog
from src.ui.views.ai_sequences_tab import render_sequences_tab
from src.ui.views.ai_task_overlay import (
    format_ai_freshness_caption,
    format_pipeline_feedback,
    get_ai_ui_checked_at,
    invalidate_ai_ui_cache,
    load_cached_ui_state_for_settings,
    render_instant_overlay_bridge,
    run_with_task_overlay,
)
from src.ui.views.ai_tools_tab import render_tools_tab
from src.ui.views.ai_usage_tab import render_usage_tab
from src.ui.views.ai_vault_tab import render_vault_tab

AI_TAB_SEQ = "🎯 Sequencing"
AI_TAB_MODELS = "🧩 AI"
AI_TAB_TOOLS = "🔧 Tools"
AI_TAB_VAULT = "🔐 Vault"
AI_TAB_USAGE = "💰 Verbrauch"
AI_TAB_LOGS = "📜 Logs"
AI_TAB_LABELS: tuple[str, ...] = (
    AI_TAB_SEQ,
    AI_TAB_MODELS,
    AI_TAB_TOOLS,
    AI_TAB_VAULT,
    AI_TAB_USAGE,
    AI_TAB_LOGS,
)
AI_TAB_SLUGS: tuple[str, ...] = ("seq", "ai", "tools", "vault", "usage", "logs")
_AI_SLUG_TO_LABEL: dict[str, str] = dict(zip(AI_TAB_SLUGS, AI_TAB_LABELS, strict=True))
_AI_LABEL_TO_SLUG: dict[str, str] = dict(zip(AI_TAB_LABELS, AI_TAB_SLUGS, strict=True))


class _LazyDashboardBrain:
    """Instanziiert `AIWebsearchBrain` (inkl. Turso-/Vault-Decrypt) erst bei echtem DB- oder Schreibzugriff."""

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings
        self._brain: AIWebsearchBrain | None = None

    def resolve(self) -> AIWebsearchBrain:
        if self._brain is None:
            self._brain = create_dashboard_brain(self._settings)
        return self._brain

    def __getattr__(self, name: str) -> Any:
        return getattr(self.resolve(), name)

    def close(self) -> None:
        if self._brain is not None:
            self._brain.close()
            self._brain = None


def _sync_ai_tab_query_param(tab_label: str) -> None:
    """Synchronisiert den aktiven AI-Tab serverseitig mit `?tab=<slug>` für F5-Reloads."""
    slug = _AI_LABEL_TO_SLUG.get(tab_label, "")
    if not slug or slug == AI_TAB_SLUGS[0]:
        if "tab" in st.query_params:
            del st.query_params["tab"]
    elif st.query_params.get("tab") != slug:
        st.query_params["tab"] = slug
    if "ai_brain_tabs" in st.query_params:
        del st.query_params["ai_brain_tabs"]


def _on_ai_tab_change() -> None:
    """Verwirft den UI-Cache sofort beim Klick auf ein AI-Brain-Tab für Live-Daten-Aktualität."""
    invalidate_ai_ui_cache()
    selected = str(st.session_state.get("ai_brain_tabs") or "")
    if selected:
        st.session_state["_ai_last_active_tab"] = selected
        _sync_ai_tab_query_param(selected)


def _resolve_default_ai_tab() -> str:
    """Liest den gewünschten AI-Tab beim F5-Neuladen aus `?tab=<slug>` (oder Legacy `?ai_brain_tabs=...`)."""
    raw = str(st.query_params.get("tab") or st.query_params.get("ai_brain_tabs") or "").strip()
    if raw.lower() in _AI_SLUG_TO_LABEL:
        return _AI_SLUG_TO_LABEL[raw.lower()]
    if raw in AI_TAB_LABELS:
        return raw
    return AI_TAB_SEQ


def _open_ai_tabs() -> tuple[object, ...]:
    """Rendert die 6 AI-Brain-Tabs mit sofortigem Daten-Refresh beim Tab-Klick & F5-Persistenz."""
    default_tab = _resolve_default_ai_tab()
    try:
        tabs = tuple(
            st.tabs(
                list(AI_TAB_LABELS),
                default=default_tab,
                key="ai_brain_tabs",
                on_change=_on_ai_tab_change,
            )
        )
    except TypeError:
        try:
            tabs = tuple(st.tabs(list(AI_TAB_LABELS), default=default_tab, key="ai_brain_tabs"))
        except TypeError:
            try:
                tabs = tuple(st.tabs(list(AI_TAB_LABELS), key="ai_brain_tabs"))
            except TypeError:
                tabs = tuple(st.tabs(list(AI_TAB_LABELS)))
    current = str(st.session_state.get("ai_brain_tabs") or "")
    if current:
        st.session_state["_ai_last_active_tab"] = current
    return tabs


def _flash(level: str, message: str, *, persistent: bool = False) -> None:
    st.session_state["ai_brain_feedback"] = {
        "level": level,
        "message": message,
        "persistent": persistent,
    }


def _dismiss_ai_feedback() -> None:
    st.session_state.pop("ai_brain_feedback", None)


def _render_feedback_banner() -> None:
    feedback = st.session_state.get("ai_brain_feedback")
    if not isinstance(feedback, dict):
        return
    level = str(feedback.get("level") or "info")
    msg = str(feedback.get("message") or "").strip()
    is_persistent = bool(feedback.get("persistent", False))
    if not msg:
        st.session_state.pop("ai_brain_feedback", None)
        return
    if not is_persistent and level in {"success", "info"}:
        st.session_state.pop("ai_brain_feedback", None)
        emit_toast(level, msg)
        return
    render_dismissible_alert(
        level,
        msg,
        key="ai_brain_feedback",
        on_dismiss=_dismiss_ai_feedback,
    )


def _run_pipeline_action(
    brain: AIWebsearchBrain,
    *,
    run_discover: bool,
    run_benchmark: bool,
    run_unblock: bool,
    run_prune: bool,
    include_paid: bool | None,
    include_quota_tools: bool,
) -> None:
    if not any((run_discover, run_benchmark, run_unblock, run_prune)):
        _flash(
            "warning",
            "Kein Ablauf-Schritt ausgewählt — bitte unter 'Ablauf-Optionen' mindestens einen Schritt aktivieren.",
            persistent=True,
        )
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
        lvl, msg = format_pipeline_feedback(summary)
        _flash(lvl, msg, persistent=True)
    except (BrainError, Exception) as exc:  # noqa: BLE001
        _flash("error", f"Sync & Optimize fehlgeschlagen: {exc}", persistent=True)
    invalidate_ai_ui_cache()
    st.rerun()


def render_ai_view(settings: AppSettings, role: AuthRole = AuthRole.ADMIN) -> None:
    """Rendert das zentrale AI-Brain zur Modell-, Tool-, Vault-, Verbrauchs- & Log-Steuerung."""
    st.header("🧠 AI-Brain")
    is_admin = role == AuthRole.ADMIN
    active_tab = str(st.session_state.get("ai_brain_tabs") or "")
    prev_tab = str(st.session_state.get("_ai_last_active_tab") or "")
    if active_tab and prev_tab and active_tab != prev_tab:
        invalidate_ai_ui_cache()
        st.session_state["_ai_last_active_tab"] = active_tab
        _sync_ai_tab_query_param(active_tab)

    lazy_brain = _LazyDashboardBrain(settings)
    brain: Any = lazy_brain
    try:
        ui_state, secret_statuses = load_cached_ui_state_for_settings(
            settings,
            lambda: lazy_brain.resolve().load_ui_state(),
        )
        models, tools, seqs = ui_state.models, ui_state.tools, ui_state.sequences

        run_pipeline = st.button(
            "🚀 Sync & Optimize",
            key="ai_top_btn_pipeline",
            disabled=not is_admin,
            width="stretch",
            help=(
                "Führt Discover → Benchmark & Optimize (hybride Free+Paid Dual-Merge-Sequenzen) → Unblock → Prune "
                "und abschließend automatisch den Basic Check aller Funktionen aus. Paid wird automatisch einbezogen, "
                "sobald Paid-Keys konfiguriert und aktiv sind."
            ),
        )

        with st.expander("⚙️ Ablauf-Optionen", expanded=False):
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
                "🎟️ Kontingent-Tools mittesten",
                value=False,
                key="ai_opt_include_quota_tools",
                disabled=not is_admin,
                help="Standardmäßig AUS zum Schonen begrenzter Free-Kontingente (Tavily, Serper, Firecrawl, Browserbase, Grounding).",
            )
            free_only_sync = st.checkbox(
                "🌱 Nur Free testen (Paid-Probes überspringen)",
                value=False,
                key="ai_opt_free_only_sync",
                disabled=not is_admin,
                help=(
                    "Standardmäßig werden konfigurierte Paid-Keys automatisch in Benchmark & Basic Check einbezogen "
                    "(Fast/Standard/Deep Dual-Merge). Aktivieren für reine $0-Probes."
                ),
            )

        if is_admin:
            render_instant_overlay_bridge()

        # Overlay, Spinner & Alerts außerhalb schmaler Spalten rendern
        if run_pipeline:
            _run_pipeline_action(
                brain,
                run_discover=step_discover,
                run_benchmark=step_bench,
                run_unblock=step_unblock,
                run_prune=step_prune,
                include_paid=(False if free_only_sync else None),
                include_quota_tools=include_quota_tools,
            )

        _render_feedback_banner()
        checked_at = get_ai_ui_checked_at(settings)
        st.session_state["_ai_rendered_checked_at"] = checked_at
        st.caption(
            format_ai_freshness_caption(
                checked_at,
                is_revalidating=is_ai_swr_pending(settings),
            )
        )
        if not is_admin:
            st.caption("Modus: Read-Only")

        tab_seq, tab_mod, tab_tool, tab_vault, tab_usage, tab_logs = _open_ai_tabs()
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
        with tab_usage:
            render_usage_tab(
                brain,
                is_admin=is_admin,
                usage_daily=ui_state.usage_daily,
                budget_policy=ui_state.paid_budget_policy,
                secret_statuses=secret_statuses,
            )
        with tab_logs:
            render_logs_tab(brain, is_admin=is_admin, access_logs=ui_state.access_logs)

        render_tab_url_sync_bridge("tab", list(AI_TAB_SLUGS))
    finally:
        lazy_brain.close()

    render_active_secret_dialog(settings, is_admin=is_admin, secret_statuses=secret_statuses)
    render_ai_live_poller(settings)

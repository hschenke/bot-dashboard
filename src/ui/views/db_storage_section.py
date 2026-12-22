"""Speicher-Quota-Anzeige und konfigurierbarer Limit-Warn-Expander für Turso DB."""

from __future__ import annotations

import html
import time

import streamlit as st

from src.checks.storage_limits import evaluate_storage_limit, format_storage_limit_mb
from src.config.constants import DB_STORAGE_POLICY_CACHE_TTL_SECONDS
from src.domain.exceptions import StorageError
from src.domain.models import (
    AppFleetSnapshot,
    DbStorageLimitPolicy,
    StorageLimitEvaluation,
)
from src.storage.repository import SqlDashboardRepository
from src.ui.formatters import format_storage_size
from src.ui.notifications import emit_toast

_POLICY_CACHE_KEY = "_db_storage_policy_cache"


def _resolve_repo_cache_key(repository: SqlDashboardRepository | None) -> str | None:
    if repository is None:
        return None
    key = getattr(repository, "cache_identity", None)
    return key if isinstance(key, str) and key else None


def load_storage_policy(repository: SqlDashboardRepository | None) -> DbStorageLimitPolicy:
    """Lädt die gespeicherte Turso-Limit-Policy fehlertolerant (mit kurzem Session-Cache)."""
    if repository is None or not hasattr(repository, "get_storage_limit_policy"):
        return DbStorageLimitPolicy()
    cache_key = _resolve_repo_cache_key(repository)
    now = time.monotonic()
    if cache_key is not None:
        cached = st.session_state.get(_POLICY_CACHE_KEY)
        if (
            isinstance(cached, tuple)
            and len(cached) == 3
            and cached[0] == cache_key
            and (now - float(cached[1])) < DB_STORAGE_POLICY_CACHE_TTL_SECONDS
            and isinstance(cached[2], DbStorageLimitPolicy)
        ):
            return cached[2]
    try:
        loaded = repository.get_storage_limit_policy()
        policy = loaded if isinstance(loaded, DbStorageLimitPolicy) else DbStorageLimitPolicy()
        if cache_key is not None:
            st.session_state[_POLICY_CACHE_KEY] = (cache_key, now, policy)
        return policy
    except StorageError:
        return DbStorageLimitPolicy()


def _flush_db_feedback() -> None:
    feedback = st.session_state.pop("db_view_feedback", None)
    if not isinstance(feedback, dict):
        return
    level = str(feedback.get("level") or "info")
    msg = str(feedback.get("message") or "").strip()
    if not msg:
        return
    if level in {"success", "info"}:
        emit_toast(level, msg)
    elif level == "warning":
        st.warning(msg)
    else:
        st.error(msg)


def _render_quota_bar(evaluation: StorageLimitEvaluation, limit_label: str) -> None:
    if evaluation.level == "disabled":
        return
    pct_clamped = min(100.0, max(0.0, evaluation.usage_pct))
    used_label = format_storage_size(evaluation.total_bytes)
    bar_html = (
        '<div class="turso-quota-wrap">'
        '<div class="turso-quota-head">'
        '<span class="turso-quota-label">Pool Storage</span>'
        f'<span class="turso-quota-value">{html.escape(used_label)} / '
        f'{html.escape(limit_label)} ({evaluation.usage_pct:.1f}%)</span>'
        "</div>"
        '<div class="turso-quota-track">'
        f'<div class="turso-quota-fill turso-quota-fill--{html.escape(evaluation.level)}" '
        f'style="width: {pct_clamped:.1f}%;"></div>'
        "</div>"
        "</div>"
    )
    st.markdown(bar_html, unsafe_allow_html=True)


def _render_storage_alert(evaluation: StorageLimitEvaluation, policy: DbStorageLimitPolicy) -> None:
    if evaluation.level not in {"warning", "critical"}:
        return
    used_lbl = format_storage_size(evaluation.total_bytes)
    limit_lbl = format_storage_limit_mb(policy.limit_mb)
    top_hint = (
        f" Größte DB: **{evaluation.top_app_title}** ({format_storage_size(evaluation.top_app_bytes)})."
        if evaluation.top_app_title
        else ""
    )
    if evaluation.level == "critical":
        st.error(
            f"🔴 **Turso Storage Limit Reached** — {used_lbl} ({evaluation.usage_pct:.1f}%) "
            f"von {limit_lbl} belegt.{top_hint}"
        )
        return
    st.warning(
        f"⚠️ **Turso Storage Warning** — {used_lbl} ({evaluation.usage_pct:.1f}%) "
        f"von {limit_lbl} belegt (Warnschwelle {policy.warning_threshold_pct}%).{top_hint}"
    )


def _handle_storage_form_submit(
    repository: SqlDashboardRepository | None,
    *,
    limit_mb: float,
    warn_pct: int,
    warnings_enabled: bool,
    email_enabled: bool,
) -> None:
    if repository is None or not hasattr(repository, "set_storage_limit_policy"):
        st.session_state["db_view_feedback"] = {
            "level": "error",
            "message": "Kein Repository zum Speichern verfügbar.",
        }
        st.rerun()
    try:
        repository.set_storage_limit_policy(
            DbStorageLimitPolicy(
                limit_mb=float(limit_mb),
                warning_threshold_pct=int(warn_pct),
                warnings_enabled=bool(warnings_enabled),
                email_enabled=bool(email_enabled),
                alert_email="",
            )
        )
        st.session_state.pop(_POLICY_CACHE_KEY, None)
        st.session_state["db_view_feedback"] = {
            "level": "success",
            "message": "Storage-Limit-Regeln gespeichert.",
        }
    except (StorageError, ValueError) as exc:
        st.session_state["db_view_feedback"] = {
            "level": "error",
            "message": f"Storage-Limit-Regeln konnten nicht gespeichert werden: {exc}",
        }
    st.rerun()


def _render_storage_limit_expander(
    repository: SqlDashboardRepository | None,
    policy: DbStorageLimitPolicy,
    *,
    is_admin: bool,
) -> None:
    with st.expander("🛡️ Storage Limit & Alerts", expanded=False):
        with st.form("db_storage_limit_form"):
            c_ui, c_mail = st.columns(2)
            with c_ui:
                warnings_enabled = st.checkbox(
                    "🔔 Storage alerts enabled",
                    value=bool(policy.warnings_enabled),
                    key="db_storage_warn_enabled",
                    disabled=not is_admin,
                    help="Warnt automatisch bei Überschreitung der Schwelle in Turso DB und im Worker-Log.",
                )
            with c_mail:
                email_enabled = st.checkbox(
                    "📧 Email alert enabled",
                    value=bool(policy.email_enabled),
                    key="db_storage_email_enabled",
                    disabled=not is_admin,
                    help="Sendet bei Schwellenüberschreitung eine E-Mail via Resend an `EMAIL_TO` (max. 1× pro 24h je Stufe).",
                )
            c_lim, c_warn = st.columns(2)
            with c_lim:
                limit_mb = st.number_input(
                    "Storage Limit (MB, 0 = off)",
                    min_value=0.0,
                    max_value=100000.0,
                    step=100.0,
                    value=float(policy.limit_mb),
                    key="db_storage_limit_mb",
                    disabled=not is_admin,
                )
            with c_warn:
                warn_pct = st.number_input(
                    "Warning Threshold (%)",
                    min_value=10,
                    max_value=100,
                    step=5,
                    value=int(policy.warning_threshold_pct),
                    key="db_storage_warn_pct",
                    disabled=not is_admin,
                )
            submitted = st.form_submit_button(
                "💾 Save Storage Rules",
                width="stretch",
                disabled=not is_admin,
            )

        if submitted and is_admin:
            _handle_storage_form_submit(
                repository,
                limit_mb=float(limit_mb),
                warn_pct=int(warn_pct),
                warnings_enabled=bool(warnings_enabled),
                email_enabled=bool(email_enabled),
            )


def render_storage_summary_and_controls(
    configured: list[AppFleetSnapshot],
    *,
    repository: SqlDashboardRepository | None,
    is_admin: bool,
) -> tuple[DbStorageLimitPolicy, StorageLimitEvaluation]:
    """Rendert Speicher-Quota-Balken, Warn-Banner & Limit-Expander unterhalb der Übersicht."""
    _flush_db_feedback()
    policy = load_storage_policy(repository)
    evaluation = evaluate_storage_limit(configured, policy)
    limit_lbl = format_storage_limit_mb(policy.limit_mb)

    _render_quota_bar(evaluation, limit_lbl)
    _render_storage_alert(evaluation, policy)
    _render_storage_limit_expander(repository, policy, is_admin=is_admin)
    return policy, evaluation

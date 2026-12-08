"""Speicher-KPIs, Quota-Anzeige und konfigurierbarer Limit-Warn-Expander für Turso DB."""

from __future__ import annotations

import html
import smtplib

import streamlit as st

from src.checks.email_alerts import (
    build_storage_alert_email_content,
    is_valid_email_address,
    resolve_alert_recipient,
    send_smtp_email,
)
from src.checks.storage_limits import evaluate_storage_limit, format_storage_limit_mb
from src.config.settings import AppSettings
from src.domain.enums import HealthStatus
from src.domain.exceptions import StorageError
from src.domain.models import (
    AppFleetSnapshot,
    DbStorageLimitPolicy,
    StorageAlertDispatchState,
    StorageLimitEvaluation,
)
from src.storage.repository import SqlDashboardRepository
from src.ui.formatters import format_iso_timestamp, format_storage_size
from src.ui.notifications import emit_toast


def load_storage_policy(repository: SqlDashboardRepository | None) -> DbStorageLimitPolicy:
    """Lädt die gespeicherte Turso-Limit-Policy fehlertolerant (inkl. Test-Mock-Schutz)."""
    if repository is None or not hasattr(repository, "get_storage_limit_policy"):
        return DbStorageLimitPolicy()
    try:
        loaded = repository.get_storage_limit_policy()
        return loaded if isinstance(loaded, DbStorageLimitPolicy) else DbStorageLimitPolicy()
    except StorageError:
        return DbStorageLimitPolicy()


def _load_alert_state(repository: SqlDashboardRepository | None) -> StorageAlertDispatchState:
    if repository is None or not hasattr(repository, "get_storage_alert_state"):
        return StorageAlertDispatchState()
    try:
        loaded = repository.get_storage_alert_state()
        return (
            loaded
            if isinstance(loaded, StorageAlertDispatchState)
            else StorageAlertDispatchState()
        )
    except StorageError:
        return StorageAlertDispatchState()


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
    alert_email: str,
) -> None:
    clean_email = (alert_email or "").strip()
    if clean_email and not is_valid_email_address(clean_email):
        st.session_state["db_view_feedback"] = {
            "level": "error",
            "message": "Bitte eine gültige E-Mail-Adresse eingeben.",
        }
        st.rerun()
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
                alert_email=clean_email,
            )
        )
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


def _send_test_alert_email(
    settings: AppSettings,
    policy: DbStorageLimitPolicy,
    evaluation: StorageLimitEvaluation,
) -> None:
    recipient = resolve_alert_recipient(policy, settings)
    if not recipient:
        st.session_state["db_view_feedback"] = {
            "level": "warning",
            "message": "Bitte zuerst eine gültige Empfänger-Adresse hinterlegen.",
        }
        st.rerun()
    subject, body = build_storage_alert_email_content(evaluation, policy, is_test=True)
    try:
        send_smtp_email(settings, recipient, subject, body)
        st.session_state["db_view_feedback"] = {
            "level": "success",
            "message": f"Test-E-Mail an {recipient} gesendet.",
        }
    except (OSError, smtplib.SMTPException, ValueError) as exc:
        st.session_state["db_view_feedback"] = {
            "level": "error",
            "message": f"E-Mail-Versand fehlgeschlagen ({type(exc).__name__}).",
        }
    st.rerun()


def _render_storage_limit_expander(
    repository: SqlDashboardRepository | None,
    policy: DbStorageLimitPolicy,
    evaluation: StorageLimitEvaluation,
    *,
    is_admin: bool,
    settings: AppSettings | None,
) -> None:
    smtp_ready = settings is not None and settings.has_alert_smtp_configured
    default_email_hint = (settings.alert_email_to.strip() if settings else "") or "name@example.com"
    alert_state = _load_alert_state(repository)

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
                    help="Sendet bei Schwellenüberschreitung eine E-Mail (max. 1× pro 24h je Stufe).",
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
            alert_email = st.text_input(
                "Alert Email",
                value=policy.alert_email,
                placeholder=default_email_hint,
                key="db_storage_alert_email",
                disabled=not is_admin,
                help="Leer lassen = Fallback auf `ALERT_EMAIL_TO` aus den Secrets.",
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
                alert_email=alert_email,
            )

        smtp_status = (
            f"🟢 SMTP ready (`{settings.alert_smtp_host.strip()}:{settings.alert_smtp_port}`)"
            if smtp_ready and settings is not None
            else "⚪ SMTP not configured (`ALERT_SMTP_HOST`, `ALERT_SMTP_USER`, `ALERT_SMTP_PASSWORD`)"
        )
        if alert_state.last_sent_at:
            smtp_status += f" · Last alert: {format_iso_timestamp(alert_state.last_sent_at)}"
        st.caption(smtp_status)

        if (
            is_admin
            and smtp_ready
            and settings is not None
            and st.button("📧 Send Test Email", key="db_storage_test_email_btn", width="stretch")
        ):
            _send_test_alert_email(settings, policy, evaluation)


def render_storage_summary_and_controls(
    configured: list[AppFleetSnapshot],
    *,
    repository: SqlDashboardRepository | None,
    is_admin: bool,
    settings: AppSettings | None = None,
) -> tuple[DbStorageLimitPolicy, StorageLimitEvaluation]:
    """Rendert Flotten-KPIs, Speicher-Quota-Balken, Warn-Banner & Limit-Expander."""
    _flush_db_feedback()
    policy = load_storage_policy(repository)
    evaluation = evaluate_storage_limit(configured, policy)

    online_cnt = sum(1 for s in configured if s.db_check.status == HealthStatus.ONLINE)
    total_rows = sum(s.db_check.total_rows for s in configured)
    total_errors = sum(s.db_check.error_count for s in configured)
    limit_lbl = format_storage_limit_mb(policy.limit_mb)
    storage_delta = (
        f"{evaluation.usage_pct:.1f}% of {limit_lbl}" if evaluation.level != "disabled" else None
    )

    with st.container(key="db_storage_kpi_row"):
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Turso DBs", f"{online_cnt}/{len(configured)} Online")
        k2.metric("Total Rows", f"{total_rows:,}".replace(",", "."))
        k3.metric("Total Storage", format_storage_size(evaluation.total_bytes), delta=storage_delta)
        k4.metric("Open Issues", total_errors)

    _render_quota_bar(evaluation, limit_lbl)
    _render_storage_alert(evaluation, policy)
    _render_storage_limit_expander(
        repository,
        policy,
        evaluation,
        is_admin=is_admin,
        settings=settings,
    )
    return policy, evaluation

"""Resend-E-Mail-Warnungen für das monatliche AI-Brain-Budgetlimit."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import requests
from ai_brain import PaidBudgetPolicy

from src.checks.email_alerts import (
    is_valid_email_address,
    render_alert_email_html,
    send_resend_email,
    should_send_cooldown_alert,
)
from src.config.constants import STORAGE_ALERT_EMAIL_COOLDOWN_HOURS
from src.config.settings import AppSettings
from src.domain.exceptions import StorageError
from src.domain.models import StorageAlertDispatchState

logger = logging.getLogger(__name__)


def evaluate_ai_budget_level(
    current_month_usd: float,
    policy: PaidBudgetPolicy,
) -> tuple[str, float]:
    """Bewertet den laufenden Monatsverbrauch gegen das konfigurierte USD-Monatslimit."""
    if policy.monthly_limit_usd <= 0.0:
        return "disabled", 0.0
    usage_pct = max(0.0, (current_month_usd / policy.monthly_limit_usd) * 100.0)
    if usage_pct >= 100.0:
        return "critical", usage_pct
    if usage_pct >= float(policy.warning_threshold_pct):
        return "warning", usage_pct
    return "ok", usage_pct


def resolve_ai_budget_recipient(policy: PaidBudgetPolicy, settings: AppSettings) -> str:
    """Ermittelt den gültigen Empfänger aus `PaidBudgetPolicy.alert_email` oder `EMAIL_TO`."""
    for candidate in (policy.alert_email, settings.email_to):
        clean = (candidate or "").strip()
        if is_valid_email_address(clean):
            return clean
    return ""


def should_send_ai_budget_alert_email(
    level: str,
    policy: PaidBudgetPolicy,
    state: StorageAlertDispatchState,
    *,
    now: datetime | None = None,
    cooldown_hours: int = STORAGE_ALERT_EMAIL_COOLDOWN_HOURS,
) -> bool:
    """Prüft E-Mail-Policy, Warnstufe, Eskalation (`warning -> critical`) und 24h-Cooldown."""
    return should_send_cooldown_alert(
        warnings_enabled=(policy.monthly_limit_usd > 0.0),
        email_enabled=bool(policy.email_enabled),
        level=level,
        state=state,
        now=now,
        cooldown_hours=cooldown_hours,
    )


def build_ai_budget_alert_email_content(
    current_month_usd: float,
    policy: PaidBudgetPolicy,
    level: str,
    usage_pct: float,
    *,
    is_test: bool = False,
    dashboard_url: str = "",
) -> tuple[str, str, str]:
    """Erstellt Betreff, Klartext-Body und HTML-Body für AI-Budget-Warn- und Test-E-Mails."""
    now_str = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    limit_str = (
        f"${policy.monthly_limit_usd:.2f}" if policy.monthly_limit_usd > 0.0 else "Unbegrenzt"
    )
    paid_status = "Aktiv" if policy.paid_enabled else "Pausiert"
    if is_test:
        subject = "AI Budget Test Alert"
        title = "AI Budget Test Alert"
        badge = "Test"
        theme_level = "test"
        headline = "Testbenachrichtigung für AI-Brain-Budgetwarnungen."
    elif level == "critical":
        subject = f"🔴 AI Budget Limit Reached ({usage_pct:.1f}%)"
        title = "AI Budget Limit Reached"
        badge = "Critical"
        theme_level = "critical"
        headline = (
            "Das monatliche AI-Brain-Budgetlimit wurde erreicht — "
            "der automatische Free-Fallback ist aktiv."
        )
    else:
        subject = f"⚠️ AI Budget Warning ({usage_pct:.1f}%)"
        title = "AI Budget Warning"
        badge = "Warning"
        theme_level = "warning"
        headline = "Die Warnschwelle für das monatliche AI-Brain-Budget wurde überschritten."

    primary_value = f"${current_month_usd:.4f} / {limit_str} ({usage_pct:.1f}%)"
    body = (
        f"{headline}\n\n"
        f"Monatsverbrauch: {primary_value}\n"
        f"Warnschwelle:    {policy.warning_threshold_pct}%\n"
        f"Paid-Status:     {paid_status}\n"
        f"Zeitpunkt:       {now_str}\n"
    )
    html_body = render_alert_email_html(
        title=title,
        badge_label=badge,
        headline=headline,
        primary_value=primary_value,
        usage_pct=usage_pct,
        level=theme_level,
        rows=[
            ("Monats-Limit", limit_str),
            ("Warnschwelle", f"{policy.warning_threshold_pct}%"),
            ("Paid-Status", paid_status),
            ("Zeitpunkt", now_str),
        ],
        dashboard_url=dashboard_url,
    )
    return subject, body, html_body


def _load_budget_alert_state(repository: Any) -> StorageAlertDispatchState:
    if repository is None or not hasattr(repository, "get_ai_budget_alert_state"):
        return StorageAlertDispatchState()
    try:
        loaded = repository.get_ai_budget_alert_state()
        return loaded if isinstance(loaded, StorageAlertDispatchState) else StorageAlertDispatchState()
    except StorageError:
        return StorageAlertDispatchState()


def _save_budget_alert_state(repository: Any, state: StorageAlertDispatchState) -> None:
    if repository is None or not hasattr(repository, "set_ai_budget_alert_state"):
        return
    try:
        repository.set_ai_budget_alert_state(state)
    except StorageError as exc:
        logger.debug("Konnte AI-Budget-Alert-Status nicht speichern: %s", exc)


def dispatch_ai_budget_alert_email_if_needed(
    current_month_usd: float,
    policy: PaidBudgetPolicy,
    settings: AppSettings,
    repository: Any = None,
    *,
    now: datetime | None = None,
    session: requests.Session | None = None,
) -> tuple[bool, str]:
    """Prüft AI-Budget-Limit/Cooldown, versendet bei Bedarf per Resend und speichert den Zustand."""
    level, usage_pct = evaluate_ai_budget_level(current_month_usd, policy)
    state = _load_budget_alert_state(repository)
    if level == "ok":
        if state.last_sent_at or state.last_level:
            _save_budget_alert_state(repository, StorageAlertDispatchState())
        return False, "reset"

    now_utc = (
        (now.astimezone(UTC) if now and now.tzinfo else now.replace(tzinfo=UTC))
        if now
        else datetime.now(UTC)
    )
    if not should_send_ai_budget_alert_email(level, policy, state, now=now_utc):
        return False, "skipped"
    if not settings.has_resend_configured:
        return False, "resend_unconfigured"

    recipient = resolve_ai_budget_recipient(policy, settings)
    if not recipient:
        return False, "no_recipient"

    subject, body, html_body = build_ai_budget_alert_email_content(
        current_month_usd,
        policy,
        level,
        usage_pct,
        dashboard_url=settings.streamlit_app_url,
    )
    try:
        send_resend_email(
            settings,
            recipient,
            subject,
            body,
            html_body=html_body,
            session=session,
        )
    except (requests.RequestException, ValueError, RuntimeError) as exc:
        return False, f"error:{type(exc).__name__}"

    now_iso = now_utc.replace(microsecond=0).isoformat()
    _save_budget_alert_state(
        repository,
        StorageAlertDispatchState(last_sent_at=now_iso, last_level=level),
    )
    return True, f"sent:{recipient}"

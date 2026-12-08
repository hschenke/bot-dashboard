"""SMTP-E-Mail-Warnungen für das Turso-Speicherlimit (inkl. Cooldown & Eskalation)."""

from __future__ import annotations

import logging
import re
import smtplib
import ssl
from collections.abc import Callable
from datetime import UTC, datetime
from email.message import EmailMessage
from typing import Any

from src.checks.storage_limits import format_bytes_compact, format_storage_limit_mb
from src.config.constants import (
    SMTP_TIMEOUT_SECONDS,
    STORAGE_ALERT_EMAIL_COOLDOWN_HOURS,
)
from src.config.settings import AppSettings
from src.domain.exceptions import StorageError
from src.domain.models import (
    DbStorageLimitPolicy,
    StorageAlertDispatchState,
    StorageLimitEvaluation,
)

logger = logging.getLogger(__name__)
_EMAIL_RE = re.compile(r"^[^@\s\r\n]+@[^@\s\r\n]+\.[^@\s\r\n]+$")


def is_valid_email_address(raw: str) -> bool:
    """Validiert E-Mail-Adressen strikt gegen Formatfehler und Header-Injection."""
    if not raw or "\r" in raw or "\n" in raw:
        return False
    clean = raw.strip()
    return len(clean) <= 254 and bool(_EMAIL_RE.fullmatch(clean))


def resolve_alert_recipient(policy: DbStorageLimitPolicy, settings: AppSettings) -> str:
    """Ermittelt den gültigen Empfänger aus Policy-Feld oder `ALERT_EMAIL_TO`."""
    for candidate in (policy.alert_email, settings.alert_email_to):
        clean = (candidate or "").strip()
        if is_valid_email_address(clean):
            return clean
    return ""


def _parse_utc_iso(raw_iso: str) -> datetime | None:
    clean = (raw_iso or "").strip()
    if not clean:
        return None
    try:
        dt = datetime.fromisoformat(clean.replace("Z", "+00:00"))
        return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


def should_send_storage_alert_email(
    evaluation: StorageLimitEvaluation,
    policy: DbStorageLimitPolicy,
    state: StorageAlertDispatchState,
    *,
    now: datetime | None = None,
    cooldown_hours: int = STORAGE_ALERT_EMAIL_COOLDOWN_HOURS,
) -> bool:
    """Prüft Policy, Warnstufe, Eskalation (`warning -> critical`) und 24h-Cooldown."""
    if not policy.warnings_enabled or not policy.email_enabled:
        return False
    if evaluation.level not in {"warning", "critical"}:
        return False
    if not state.last_sent_at:
        return True
    if state.last_level == "warning" and evaluation.level == "critical":
        return True
    last_dt = _parse_utc_iso(state.last_sent_at)
    if last_dt is None:
        return True
    now_utc = (now.astimezone(UTC) if now and now.tzinfo else now.replace(tzinfo=UTC)) if now else datetime.now(UTC)
    return (now_utc - last_dt).total_seconds() >= max(1, cooldown_hours) * 3600


def build_storage_alert_email_content(
    evaluation: StorageLimitEvaluation,
    policy: DbStorageLimitPolicy,
    *,
    is_test: bool = False,
) -> tuple[str, str]:
    """Erstellt Betreff und Klartext-Body für Speicherwarn- und Test-E-Mails."""
    used_lbl = format_bytes_compact(evaluation.total_bytes)
    limit_lbl = format_storage_limit_mb(policy.limit_mb)
    top_lbl = (
        f"{evaluation.top_app_title} ({format_bytes_compact(evaluation.top_app_bytes)})"
        if evaluation.top_app_title
        else "–"
    )
    now_str = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    if is_test:
        subject = "[Holli Dashboard] Turso Storage Test Alert"
        headline = "Testbenachrichtigung für Turso-Speicherwarnungen."
    elif evaluation.level == "critical":
        subject = f"[Holli Dashboard] Turso Storage Critical ({evaluation.usage_pct:.1f}%)"
        headline = "Das konfigurierte Turso-Speicherlimit wurde erreicht oder überschritten."
    else:
        subject = f"[Holli Dashboard] Turso Storage Warning ({evaluation.usage_pct:.1f}%)"
        headline = "Die konfigurierte Warnschwelle für Turso-Speicher wurde überschritten."

    body = (
        f"{headline}\n\n"
        f"Aktuelle Belegung: {used_lbl} / {limit_lbl} ({evaluation.usage_pct:.1f}%)\n"
        f"Warnschwelle:      {policy.warning_threshold_pct}%\n"
        f"Größte Datenbank:  {top_lbl}\n"
        f"Zeitpunkt:         {now_str}\n"
    )
    return subject, body


def send_smtp_email(
    settings: AppSettings,
    recipient: str,
    subject: str,
    body: str,
    *,
    smtp_factory: Callable[..., Any] | None = None,
) -> None:
    """Versendet eine E-Mail sicher über TLS/STARTTLS mit explizitem Timeout."""
    if not settings.has_alert_smtp_configured:
        raise ValueError("SMTP-Zugangsdaten nicht vollständig konfiguriert.")
    clean_recipient = (recipient or "").strip()
    if not is_valid_email_address(clean_recipient):
        raise ValueError("Ungültige Empfänger-E-Mail-Adresse.")
    sender = (settings.alert_email_from or settings.alert_smtp_user).strip()
    if not is_valid_email_address(sender):
        raise ValueError("Ungültige Absender-E-Mail-Adresse.")

    msg = EmailMessage()
    msg["Subject"] = " ".join(subject.replace("\r", " ").replace("\n", " ").split())[:200]
    msg["From"] = sender
    msg["To"] = clean_recipient
    msg.set_content(body)

    host = settings.alert_smtp_host.strip()
    port = int(settings.alert_smtp_port)
    use_ssl = bool(settings.alert_smtp_use_ssl or port == 465)
    ctx = ssl.create_default_context()

    if smtp_factory is not None:
        client = smtp_factory(host, port, timeout=SMTP_TIMEOUT_SECONDS, use_ssl=use_ssl, context=ctx)
    elif use_ssl:
        client = smtplib.SMTP_SSL(host, port, timeout=SMTP_TIMEOUT_SECONDS, context=ctx)
    else:
        client = smtplib.SMTP(host, port, timeout=SMTP_TIMEOUT_SECONDS)

    with client as conn:
        if not use_ssl:
            conn.ehlo()
            conn.starttls(context=ctx)
            conn.ehlo()
        conn.login(settings.alert_smtp_user.strip(), settings.alert_smtp_password)
        conn.send_message(msg)


def _load_alert_state(repository: Any) -> StorageAlertDispatchState:
    if repository is None or not hasattr(repository, "get_storage_alert_state"):
        return StorageAlertDispatchState()
    try:
        loaded = repository.get_storage_alert_state()
        return loaded if isinstance(loaded, StorageAlertDispatchState) else StorageAlertDispatchState()
    except StorageError:
        return StorageAlertDispatchState()


def _save_alert_state(repository: Any, state: StorageAlertDispatchState) -> None:
    if repository is None or not hasattr(repository, "set_storage_alert_state"):
        return
    try:
        repository.set_storage_alert_state(state)
    except StorageError as exc:
        logger.debug("Konnte Alert-Status nicht speichern: %s", exc)


def dispatch_storage_alert_email_if_needed(
    evaluation: StorageLimitEvaluation,
    policy: DbStorageLimitPolicy,
    settings: AppSettings,
    repository: Any = None,
    *,
    now: datetime | None = None,
    smtp_factory: Callable[..., Any] | None = None,
) -> tuple[bool, str]:
    """Prüft Cooldown/Policy, versendet bei Bedarf eine Warn-E-Mail und speichert den Zustand."""
    state = _load_alert_state(repository)
    if evaluation.level == "ok":
        if state.last_sent_at or state.last_level:
            _save_alert_state(repository, StorageAlertDispatchState())
        return False, "reset"

    now_utc = (now.astimezone(UTC) if now and now.tzinfo else now.replace(tzinfo=UTC)) if now else datetime.now(UTC)
    if not should_send_storage_alert_email(evaluation, policy, state, now=now_utc):
        return False, "skipped"
    if not settings.has_alert_smtp_configured:
        return False, "smtp_unconfigured"

    recipient = resolve_alert_recipient(policy, settings)
    if not recipient:
        return False, "no_recipient"

    subject, body = build_storage_alert_email_content(evaluation, policy)
    try:
        send_smtp_email(settings, recipient, subject, body, smtp_factory=smtp_factory)
    except (OSError, smtplib.SMTPException, ValueError) as exc:
        return False, f"error:{type(exc).__name__}"

    now_iso = now_utc.replace(microsecond=0).isoformat()
    _save_alert_state(
        repository,
        StorageAlertDispatchState(last_sent_at=now_iso, last_level=evaluation.level),
    )
    return True, f"sent:{recipient}"

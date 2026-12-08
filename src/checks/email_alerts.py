"""Resend-E-Mail-Warnungen für das Turso-Speicherlimit (inkl. Cooldown, Eskalation & HTML)."""

from __future__ import annotations

import html
import logging
import re
from datetime import UTC, datetime
from typing import Any

import requests

from src.checks.storage_limits import format_bytes_compact, format_storage_limit_mb
from src.config.constants import (
    DEFAULT_ALERT_EMAIL_FROM,
    RESEND_API_URL,
    RESEND_TIMEOUT_SECONDS,
    STORAGE_ALERT_EMAIL_COOLDOWN_HOURS,
)
from src.config.settings import AppSettings
from src.domain.exceptions import StorageError
from src.domain.models import (
    DbStorageLimitPolicy,
    StorageAlertDispatchState,
    StorageLimitEvaluation,
)
from src.security.sanitization import sanitize_display_url

logger = logging.getLogger(__name__)
_EMAIL_RE = re.compile(r"^[^@\s\r\n]+@[^@\s\r\n]+\.[^@\s\r\n]+$")
_DISPLAY_SENDER_RE = re.compile(r"^[^<>\r\n]+<([^<>\s\r\n]+)>$")

_HTML_THEMES: dict[str, tuple[str, str, str]] = {
    "critical": ("linear-gradient(135deg, #dc2626 0%, #ea580c 100%)", "#ef4444", "#fef2f2"),
    "warning": ("linear-gradient(135deg, #d97706 0%, #eab308 100%)", "#f59e0b", "#fffbeb"),
    "test": ("linear-gradient(135deg, #0284c7 0%, #2563eb 100%)", "#0ea5e9", "#f0f9ff"),
    "ok": ("linear-gradient(135deg, #059669 0%, #10b981 100%)", "#10b981", "#ecfdf5"),
}


def is_valid_email_address(raw: str) -> bool:
    """Validiert E-Mail-Adressen strikt gegen Formatfehler und Header-Injection."""
    if not raw or "\r" in raw or "\n" in raw:
        return False
    clean = raw.strip()
    return len(clean) <= 254 and bool(_EMAIL_RE.fullmatch(clean))


def _is_valid_sender(raw: str) -> bool:
    if not raw or "\r" in raw or "\n" in raw:
        return False
    clean = raw.strip()
    if len(clean) > 254:
        return False
    if is_valid_email_address(clean):
        return True
    match = _DISPLAY_SENDER_RE.fullmatch(clean)
    return bool(match and is_valid_email_address(match.group(1)))


def resolve_alert_recipient(policy: DbStorageLimitPolicy, settings: AppSettings) -> str:
    """Ermittelt den gültigen Empfänger aus Policy-Feld oder `EMAIL_TO`."""
    for candidate in (policy.alert_email, settings.email_to):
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


def should_send_cooldown_alert(
    *,
    warnings_enabled: bool,
    email_enabled: bool,
    level: str,
    state: StorageAlertDispatchState,
    now: datetime | None = None,
    cooldown_hours: int = STORAGE_ALERT_EMAIL_COOLDOWN_HOURS,
) -> bool:
    """Gemeinsame Cooldown- & Eskalationsprüfung (`warning -> critical`, sonst 24h)."""
    if not warnings_enabled or not email_enabled:
        return False
    if level not in {"warning", "critical"}:
        return False
    if not state.last_sent_at:
        return True
    if state.last_level == "warning" and level == "critical":
        return True
    last_dt = _parse_utc_iso(state.last_sent_at)
    if last_dt is None:
        return True
    now_utc = (
        (now.astimezone(UTC) if now and now.tzinfo else now.replace(tzinfo=UTC))
        if now
        else datetime.now(UTC)
    )
    return (now_utc - last_dt).total_seconds() >= max(1, cooldown_hours) * 3600


def should_send_storage_alert_email(
    evaluation: StorageLimitEvaluation,
    policy: DbStorageLimitPolicy,
    state: StorageAlertDispatchState,
    *,
    now: datetime | None = None,
    cooldown_hours: int = STORAGE_ALERT_EMAIL_COOLDOWN_HOURS,
) -> bool:
    """Prüft Policy, Warnstufe, Eskalation (`warning -> critical`) und 24h-Cooldown."""
    return should_send_cooldown_alert(
        warnings_enabled=policy.warnings_enabled,
        email_enabled=policy.email_enabled,
        level=evaluation.level,
        state=state,
        now=now,
        cooldown_hours=cooldown_hours,
    )


def render_alert_email_html(
    *,
    title: str,
    badge_label: str,
    headline: str,
    primary_value: str,
    usage_pct: float,
    level: str,
    rows: list[tuple[str, str]],
    dashboard_url: str = "",
) -> str:
    """Erstellt ein modernes, farbiges Responsive-HTML-E-Mail-Layout mit Inline-CSS."""
    gradient, accent, soft_bg = _HTML_THEMES.get(level, _HTML_THEMES["test"])
    pct_clamped = min(100.0, max(0.0, float(usage_pct)))
    rows_html = "".join(
        "<tr>"
        f'<td style="padding:10px 0;border-bottom:1px solid #e2e8f0;color:#64748b;font-size:13px;">'
        f"{html.escape(label, quote=True)}</td>"
        f'<td style="padding:10px 0;border-bottom:1px solid #e2e8f0;color:#0f172a;'
        f'font-size:14px;font-weight:600;text-align:right;font-variant-numeric:tabular-nums;">'
        f"{html.escape(val, quote=True)}</td>"
        "</tr>"
        for label, val in rows
    )
    safe_url = sanitize_display_url(dashboard_url)
    cta_html = (
        '<div style="margin-top:22px;text-align:center;">'
        f'<a href="{html.escape(safe_url, quote=True)}" target="_blank" rel="noopener noreferrer" '
        f'style="display:inline-block;padding:11px 22px;border-radius:10px;background:{accent};'
        'color:#ffffff;font-size:14px;font-weight:600;text-decoration:none;">'
        "Dashboard öffnen &rarr;</a></div>"
        if safe_url != "#"
        else ""
    )

    return (
        '<!doctype html><html><body style="margin:0;padding:24px 12px;background:#f1f5f9;'
        'font-family:-apple-system,BlinkMacSystemFont,\'Segoe UI\',Roboto,sans-serif;color:#0f172a;">'
        '<table role="presentation" cellpadding="0" cellspacing="0" width="100%" '
        'style="max-width:540px;margin:0 auto;background:#ffffff;border-radius:16px;'
        'overflow:hidden;border:1px solid #e2e8f0;box-shadow:0 6px 20px rgba(15,23,42,0.08);">'
        f'<tr><td style="background:{gradient};padding:22px 24px;color:#ffffff;">'
        '<div style="display:inline-block;padding:4px 10px;border-radius:999px;'
        'background:rgba(255,255,255,0.22);font-size:11px;font-weight:700;'
        f'letter-spacing:0.04em;text-transform:uppercase;">{html.escape(badge_label, quote=True)}</div>'
        f'<h1 style="margin:10px 0 4px 0;font-size:21px;line-height:1.25;font-weight:700;">'
        f"{html.escape(title, quote=True)}</h1>"
        f'<p style="margin:0;font-size:14px;line-height:1.45;opacity:0.95;">'
        f"{html.escape(headline, quote=True)}</p>"
        "</td></tr>"
        '<tr><td style="padding:22px 24px;">'
        f'<div style="background:{soft_bg};border:1px solid {accent}33;border-radius:12px;padding:14px 16px;margin-bottom:18px;">'
        '<div style="font-size:12px;color:#475569;font-weight:600;margin-bottom:6px;">Aktuelle Auslastung</div>'
        f'<div style="font-size:22px;font-weight:700;color:#0f172a;font-variant-numeric:tabular-nums;margin-bottom:10px;">'
        f"{html.escape(primary_value, quote=True)}</div>"
        '<div style="width:100%;height:8px;background:#e2e8f0;border-radius:999px;overflow:hidden;">'
        f'<div style="width:{pct_clamped:.1f}%;height:100%;background:{accent};border-radius:999px;"></div>'
        "</div></div>"
        f'<table role="presentation" cellpadding="0" cellspacing="0" width="100%" style="border-collapse:collapse;">'
        f"{rows_html}</table>"
        f"{cta_html}"
        '<p style="margin:20px 0 0 0;font-size:12px;color:#94a3b8;text-align:center;">'
        "Automatische Benachrichtigung &middot; Resend Alert</p>"
        "</td></tr></table></body></html>"
    )


def build_storage_alert_email_content(
    evaluation: StorageLimitEvaluation,
    policy: DbStorageLimitPolicy,
    *,
    is_test: bool = False,
    dashboard_url: str = "",
) -> tuple[str, str, str]:
    """Erstellt Betreff, Klartext-Body und HTML-Body für Speicherwarn- und Test-E-Mails."""
    used_lbl = format_bytes_compact(evaluation.total_bytes)
    limit_lbl = format_storage_limit_mb(policy.limit_mb)
    top_lbl = (
        f"{evaluation.top_app_title} ({format_bytes_compact(evaluation.top_app_bytes)})"
        if evaluation.top_app_title
        else "–"
    )
    now_str = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    if is_test:
        subject = "Turso Storage Test Alert"
        title = "Turso Storage Test Alert"
        badge = "Test"
        theme_level = "test"
        headline = "Testbenachrichtigung für Turso-Speicherwarnungen."
    elif evaluation.level == "critical":
        subject = f"🔴 Turso Storage Critical ({evaluation.usage_pct:.1f}%)"
        title = "Turso Storage Limit Reached"
        badge = "Critical"
        theme_level = "critical"
        headline = "Das konfigurierte Turso-Speicherlimit wurde erreicht oder überschritten."
    else:
        subject = f"⚠️ Turso Storage Warning ({evaluation.usage_pct:.1f}%)"
        title = "Turso Storage Warning"
        badge = "Warning"
        theme_level = "warning"
        headline = "Die konfigurierte Warnschwelle für Turso-Speicher wurde überschritten."

    primary_value = f"{used_lbl} / {limit_lbl} ({evaluation.usage_pct:.1f}%)"
    body = (
        f"{headline}\n\n"
        f"Aktuelle Belegung: {primary_value}\n"
        f"Warnschwelle:      {policy.warning_threshold_pct}%\n"
        f"Größte Datenbank:  {top_lbl}\n"
        f"Zeitpunkt:         {now_str}\n"
    )
    html_body = render_alert_email_html(
        title=title,
        badge_label=badge,
        headline=headline,
        primary_value=primary_value,
        usage_pct=evaluation.usage_pct,
        level=theme_level,
        rows=[
            ("Speicherlimit", limit_lbl),
            ("Warnschwelle", f"{policy.warning_threshold_pct}%"),
            ("Größte Datenbank", top_lbl),
            ("Zeitpunkt", now_str),
        ],
        dashboard_url=dashboard_url,
    )
    return subject, body, html_body


def send_resend_email(
    settings: AppSettings,
    recipient: str,
    subject: str,
    body: str,
    *,
    html_body: str = "",
    session: requests.Session | None = None,
) -> None:
    """Versendet eine E-Mail sicher über die Resend REST API (`api.resend.com`)."""
    if not settings.has_resend_configured:
        raise ValueError("Resend API-Key (`RESEND_API_KEY`) nicht konfiguriert.")
    clean_recipient = (recipient or "").strip()
    if not is_valid_email_address(clean_recipient):
        raise ValueError("Ungültige Empfänger-E-Mail-Adresse.")
    sender = (settings.email_from or DEFAULT_ALERT_EMAIL_FROM).strip()
    if not _is_valid_sender(sender):
        raise ValueError("Ungültige Absender-E-Mail-Adresse (`EMAIL_FROM`).")

    clean_subject = " ".join(subject.replace("\r", " ").replace("\n", " ").split())[:200]
    payload: dict[str, Any] = {
        "from": sender,
        "to": [clean_recipient],
        "subject": clean_subject,
        "text": body,
    }
    if html_body.strip():
        payload["html"] = html_body
    headers = {
        "Authorization": f"Bearer {settings.resend_api_key.strip()}",
        "Content-Type": "application/json",
    }
    post_fn = session.post if session is not None else requests.post
    resp = post_fn(
        RESEND_API_URL,
        json=payload,
        headers=headers,
        timeout=RESEND_TIMEOUT_SECONDS,
    )
    if not (200 <= int(resp.status_code) < 300):
        raise RuntimeError(f"Resend HTTP {resp.status_code}")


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
    session: requests.Session | None = None,
) -> tuple[bool, str]:
    """Prüft Cooldown/Policy, versendet bei Bedarf eine Resend-Warn-E-Mail und speichert den Zustand."""
    state = _load_alert_state(repository)
    if evaluation.level == "ok":
        if state.last_sent_at or state.last_level:
            _save_alert_state(repository, StorageAlertDispatchState())
        return False, "reset"

    now_utc = (
        (now.astimezone(UTC) if now and now.tzinfo else now.replace(tzinfo=UTC))
        if now
        else datetime.now(UTC)
    )
    if not should_send_storage_alert_email(evaluation, policy, state, now=now_utc):
        return False, "skipped"
    if not settings.has_resend_configured:
        return False, "resend_unconfigured"

    recipient = resolve_alert_recipient(policy, settings)
    if not recipient:
        return False, "no_recipient"

    subject, body, html_body = build_storage_alert_email_content(
        evaluation,
        policy,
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
    _save_alert_state(
        repository,
        StorageAlertDispatchState(last_sent_at=now_iso, last_level=evaluation.level),
    )
    return True, f"sent:{recipient}"

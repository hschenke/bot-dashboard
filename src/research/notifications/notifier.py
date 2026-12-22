"""Resend email notifier for completed Research Orchestrator reports (no PII in logs)."""

from __future__ import annotations

import logging

import requests

from src.research.constants import EMAIL_HTTP_TIMEOUT_SECONDS, RESEND_API_URL
from src.research.enums import EmailProvider
from src.research.exceptions import InputValidationError
from src.research.models import ResearchJob, ResearchReport
from src.research.notifications.email_renderer import build_report_app_url, render_report_email_html
from src.research.sanitization import validate_email_address
from src.research.settings import ResearchSettings

logger = logging.getLogger(__name__)


def mask_email_for_log(email: str) -> str:
    if "@" not in email:
        return "***"
    local, domain = email.split("@", 1)
    prefix = local[0] if local else "*"
    return f"{prefix}***@{domain}"


class EmailNotifier:
    """Sends HTML research reports via Resend API."""

    def __init__(self, settings: ResearchSettings) -> None:
        self._settings = settings

    def notify_report_ready(
        self,
        job: ResearchJob,
        report: ResearchReport,
        override_recipient: str = "",
    ) -> bool:
        raw = override_recipient.strip() or job.notify_email.strip() or self._settings.email_to.strip()
        if not raw:
            logger.info("No email recipient configured for research job '%s'.", job.id)
            return False
        try:
            recipient = validate_email_address(raw)
        except InputValidationError as exc:
            logger.warning("Invalid recipient for research job '%s': %s", job.id, exc)
            return False
        if not self._settings.has_email_configured or self._settings.email_provider != EmailProvider.RESEND:
            logger.info("Resend email provider not configured; skipping notification.")
            return False

        app_url = build_report_app_url(
            base_url=self._settings.streamlit_app_url,
            job_id=report.job_id,
            app_password=self._settings.app_password,
        )
        html_body = render_report_email_html(report=report, app_report_url=app_url)
        subject = f"Research Ready: {report.title[:90]}"
        masked = mask_email_for_log(recipient)
        try:
            resp = requests.post(
                RESEND_API_URL,
                headers={
                    "Authorization": f"Bearer {self._settings.resend_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "from": self._settings.email_from,
                    "to": [recipient],
                    "subject": subject,
                    "html": html_body,
                },
                timeout=EMAIL_HTTP_TIMEOUT_SECONDS,
            )
            if resp.status_code in {200, 201}:
                logger.info("Research report email sent to %s.", masked)
                return True
            logger.error("Resend API returned HTTP %d for research email.", resp.status_code)
            return False
        except requests.RequestException as exc:
            logger.error("Network error sending research email to %s: %s", masked, exc)
            return False

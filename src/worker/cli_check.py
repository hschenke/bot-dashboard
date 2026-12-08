"""CLI-Entrypoint (`python -m src.worker.cli_check`) für automatische Health-Checks & Wakeups."""

from __future__ import annotations

import argparse
import logging
import sys

from src.ai.brain_bridge import create_dashboard_brain
from src.checks.ai_budget_alerts import dispatch_ai_budget_alert_email_if_needed
from src.checks.coordinator import FleetCheckCoordinator
from src.checks.diagnostics import format_degraded_cause_short
from src.checks.email_alerts import dispatch_storage_alert_email_if_needed
from src.checks.storage_limits import evaluate_storage_limit, format_bytes_compact
from src.config.settings import AppSettings, load_app_settings
from src.domain.enums import HealthStatus
from src.domain.models import DbStorageLimitPolicy
from src.storage.repository import SqlDashboardRepository, create_dashboard_repository

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _check_and_wake_dashboard(coordinator: FleetCheckCoordinator, wake_sleeping: bool) -> None:
    dash_res = coordinator.check_dashboard_url()
    if dash_res is None:
        logger.warning(
            "STREAMLIT_APP_URL ist nicht gesetzt – Selbst-Überwachung/Wakeup des Dashboards übersprungen."
        )
        return

    logger.info(
        "Holli Dashboard: URL=%s (awake=%s, %d ms) | %s",
        dash_res.status.value,
        dash_res.is_streamlit_awake,
        dash_res.latency_ms,
        dash_res.message,
    )
    if wake_sleeping and not dash_res.is_streamlit_awake and dash_res.status in {
        HealthStatus.ASLEEP,
        HealthStatus.DEGRADED,
    }:
        ok, msg = coordinator.url_probe.wake_app(dash_res.target_url)
        logger.info("Wakeup Holli Dashboard: ok=%s | %s", ok, msg)


def _check_ai_budget_email_alert(
    settings: AppSettings,
    repository: SqlDashboardRepository,
) -> None:
    if not settings.has_resend_configured:
        return
    brain = None
    try:
        brain = create_dashboard_brain(settings)
        summary = brain.get_paid_usage_summary()
        sent, status = dispatch_ai_budget_alert_email_if_needed(
            summary.current_month_usd,
            summary.budget_policy,
            settings,
            repository,
        )
        if sent:
            logger.info("AI-Budget-Warnung per E-Mail versendet (%s).", status)
        elif status.startswith("error:"):
            logger.warning("AI-Budget-Warn-E-Mail fehlgeschlagen (%s).", status)
    except Exception as exc:  # noqa: BLE001
        logger.debug("AI-Budget-Check übersprungen: %s", exc)
    finally:
        if brain is not None:
            brain.close()


def run_cli_fleet_check(wake_sleeping: bool = False) -> int:
    """Prüft alle dynamisch erkannten Streamlit-Apps + Dashboard-URL und weckt schlafende Apps auf."""
    settings = load_app_settings()
    repository = create_dashboard_repository(settings)
    coordinator = FleetCheckCoordinator(settings)

    try:
        snapshots = coordinator.check_all_apps(repository=repository)
        configured_urls = sum(1 for snap in snapshots if snap.spec.streamlit_url.strip())
        if configured_urls == 0:
            logger.warning(
                "Keine überwachten Apps auf share.streamlit.io gefunden! "
                "Bitte STREAMLIT_CLOUD_USER (oder GITHUB_REPOSITORY_OWNER) und STREAMLIT_APP_URL prüfen."
            )

        for snap in snapshots:
            cause = format_degraded_cause_short(snap)
            cause_suffix = f" | Ursache={cause}" if cause else ""
            wf_txt = (
                snap.workflow_check.state.value if snap.effective_workflows else "none"
            )
            db_txt = (
                f"{snap.db_check.status.value} ({snap.db_check.total_rows} Zeilen)"
                if snap.db_check.is_configured
                else "none"
            )
            logger.info(
                "%s (%s): Gesamt=%s | URL=%s (awake=%s, %d ms) | Worker=%s | DB=%s%s",
                snap.spec.title,
                snap.spec.app_id,
                snap.overall_status.value,
                snap.url_check.status.value,
                snap.url_check.is_streamlit_awake,
                snap.url_check.latency_ms,
                wf_txt,
                db_txt,
                cause_suffix,
            )

        raw_policy = repository.get_storage_limit_policy()
        storage_policy = (
            raw_policy
            if isinstance(raw_policy, DbStorageLimitPolicy)
            else DbStorageLimitPolicy()
        )
        storage_eval = evaluate_storage_limit(snapshots, storage_policy)
        if storage_eval.level in {"warning", "critical"}:
            top_info = (
                f" | Größte DB: {storage_eval.top_app_title} ({format_bytes_compact(storage_eval.top_app_bytes)})"
                if storage_eval.top_app_title
                else ""
            )
            logger.warning(
                "Turso-Speicherlimit (%s): %s / %s (%.1f%%)%s",
                storage_eval.level.upper(),
                format_bytes_compact(storage_eval.total_bytes),
                format_bytes_compact(storage_eval.limit_bytes),
                storage_eval.usage_pct,
                top_info,
            )
        sent_email, email_status = dispatch_storage_alert_email_if_needed(
            storage_eval,
            storage_policy,
            settings,
            repository,
        )
        if sent_email:
            logger.info("Turso-Speicherwarnung per E-Mail versendet (%s).", email_status)
        elif email_status.startswith("error:"):
            logger.warning("Turso-Speicherwarn-E-Mail fehlgeschlagen (%s).", email_status)

        _check_ai_budget_email_alert(settings, repository)

        if wake_sleeping:
            for title, ok, msg in coordinator.wake_sleeping_apps(snapshots):
                logger.info("Wakeup %s: ok=%s | %s", title, ok, msg)

        _check_and_wake_dashboard(coordinator, wake_sleeping=wake_sleeping)
        return 0
    finally:
        repository.close()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Holli Dashboard Health-Check & Wakeup CLI")
    parser.add_argument(
        "--wake",
        action="store_true",
        help="Sendet Wakeup-Signale an schlafende Streamlit Community Cloud Apps inkl. Dashboard.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    sys.exit(run_cli_fleet_check(wake_sleeping=args.wake))

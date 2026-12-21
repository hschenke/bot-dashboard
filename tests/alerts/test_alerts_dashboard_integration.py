"""Integration tests for Alerts inside bot-dashboard (nav, Turso DB, isolation, AI-Brain caller)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from ai_brain.telemetry import detect_caller_app
from src.alerts.enums import DetectorType, RuleStatus
from src.alerts.models import AlertEvent, AlertRule
from src.alerts.notifications.email_renderer import build_event_app_url
from src.alerts.settings import load_alert_settings
from src.alerts.storage.repository import SqlAlertRepository
from src.checks.coordinator import FleetCheckCoordinator
from src.checks.streamlit_discovery import _is_excluded_app
from src.config.settings import AppSettings
from src.domain.enums import HealthStatus, WorkflowRunState
from src.domain.models import (
    AppFleetSnapshot,
    DatabaseHealthSummary,
    DatabaseTableMetric,
    ManagedAppSpec,
    UrlCheckResult,
    WorkflowRunSummary,
)
from src.storage.sqlite_executor import SqliteExecutor
from src.ui.app import _NAV_PAGES
from streamlit.testing.v1 import AppTest


def _make_snapshot(app_id: str, title: str, *, is_integrated: bool = False) -> AppFleetSnapshot:
    spec = ManagedAppSpec(
        app_id=app_id,
        title=title,
        streamlit_url="" if is_integrated else f"https://{app_id}.streamlit.app/",
        github_repo=f"hschenke/{app_id}",
        turso_url=f"libsql://{app_id}.turso.io",
        turso_auth_token="tok",
        icon="🔔" if is_integrated else "📰",
        is_integrated=is_integrated,
    )
    return AppFleetSnapshot(
        spec=spec,
        overall_status=HealthStatus.ONLINE,
        url_check=UrlCheckResult(
            app_id=app_id,
            target_url=spec.streamlit_url,
            health_endpoint_url="",
            status=HealthStatus.ONLINE,
            http_status_code=200,
            latency_ms=10,
            is_streamlit_awake=True,
            health_endpoint_ok=True,
            message="OK",
            checked_at="2026-12-21T16:00:00+00:00",
        ),
        workflow_check=WorkflowRunSummary(
            app_id=app_id,
            workflow_file="",
            state=WorkflowRunState.UNKNOWN,
            status_label="No Worker",
            conclusion="",
            run_url="",
            branch="main",
            started_at="",
            updated_at="",
            message="",
        ),
        workflow_checks=(),
        db_check=DatabaseHealthSummary(
            app_id=app_id,
            backend_label="Turso Cloud",
            status=HealthStatus.ONLINE,
            latency_ms=25,
            table_metrics=(DatabaseTableMetric("alert_rules", 4),),
            active_count=4,
            error_count=0,
            checked_at="2026-12-21T16:00:00+00:00",
            is_configured=True,
            storage_bytes=4096,
        ),
        checked_at="2026-12-21T16:00:00+00:00",
    )


def test_nav_pages_order_includes_alerts_second() -> None:
    keys = [k for k, _, _ in _NAV_PAGES]
    labels = [lbl for _, _, lbl in _NAV_PAGES]
    assert keys == ["dashboard", "alerts", "db", "ai"]
    assert labels == ["Dashboard", "Alerts", "Turso DB", "AI-Brain"]


def test_detect_caller_app_honors_explicit_caller_for_admin() -> None:
    assert detect_caller_app(explicit_caller="Alert-Bot", is_admin=True) == "Alert-Bot"
    assert detect_caller_app(explicit_caller="", is_admin=True) == "Dashboard"


def test_alert_settings_do_not_fallback_to_dashboard_turso(monkeypatch) -> None:
    monkeypatch.setenv("TURSO_URL", "libsql://dashboard-only.turso.io")
    monkeypatch.setenv("TURSO_KEY", "dashboard-secret-token")
    monkeypatch.delenv("ALERT_BOT_TURSO_URL", raising=False)
    monkeypatch.delenv("ALERT_BOT_TURSO_KEY", raising=False)
    monkeypatch.delenv("ALERT_BOT_TURSO_DATABASE_URL", raising=False)
    monkeypatch.delenv("ALERT_BOT_TURSO_AUTH_TOKEN", raising=False)

    with patch("src.alerts.settings._load_local_secrets_mapping", return_value={}):
        cfg = load_alert_settings()
    assert cfg.turso_url == ""
    assert cfg.turso_auth_token == ""
    assert cfg.has_turso_configured is False


def test_discovery_excludes_alert_bot_builtin() -> None:
    settings = AppSettings(streamlit_cloud_user="hschenke", dashboard_repo="hschenke/bot-dashboard")
    assert _is_excluded_app(
        app_id="alert_bot",
        github_repo="hschenke/alert-bot",
        app_url="https://alert-bot.streamlit.app",
        settings=settings,
    )
    assert not _is_excluded_app(
        app_id="news_aggregator_bot",
        github_repo="hschenke/news-aggregator-bot",
        app_url="https://news-bot.streamlit.app",
        settings=settings,
    )


def test_coordinator_appends_integrated_alert_bot_db_without_url_probe() -> None:
    settings = AppSettings(dashboard_repo="hschenke/bot-dashboard")
    url_probe = MagicMock()
    github_probe = MagicMock()
    db_inspector = MagicMock()
    db_inspector.inspect_bot_database.return_value = _make_snapshot(
        "alert_bot", "Alert-Bot", is_integrated=True
    ).db_check
    discovery = MagicMock()
    discovery.discover_apps.return_value = ()

    coord = FleetCheckCoordinator(
        settings,
        url_probe=url_probe,
        github_probe=github_probe,
        db_inspector=db_inspector,
        discovery=discovery,
    )
    with patch(
        "src.checks.coordinator.resolve_env_app_overrides",
        return_value={"turso_url": "libsql://alert-bot.turso.io", "turso_auth_token": "tok"},
    ):
        snaps = coord.check_all_apps(refresh_apps=True)

    assert len(snaps) == 1
    assert snaps[0].spec.app_id == "alert_bot"
    assert snaps[0].spec.is_integrated is True
    url_probe.check_app_url.assert_not_called()
    github_probe.check_app_workflows.assert_not_called()
    db_inspector.inspect_bot_database.assert_called_once()


def test_overview_hides_integrated_alert_bot_and_db_view_shows_it() -> None:
    def _run_overview() -> None:
        from unittest.mock import MagicMock

        from src.domain.enums import AuthRole
        from src.ui.views.overview_view import render_overview_view

        from tests.alerts.test_alerts_dashboard_integration import _make_snapshot

        snaps = [
            _make_snapshot("news_bot", "News-Bot", is_integrated=False),
            _make_snapshot("alert_bot", "Alert-Bot", is_integrated=True),
        ]
        render_overview_view(snaps, MagicMock(), MagicMock(), role=AuthRole.ADMIN)

    at_ov = AppTest.from_function(_run_overview).run(timeout=15)
    assert not at_ov.exception
    rendered_md = " ".join(m.value for m in at_ov.markdown)
    assert "News-Bot" in rendered_md
    assert "Alert-Bot" not in rendered_md

    def _run_db() -> None:
        from src.domain.enums import AuthRole
        from src.ui.views.db_view import render_db_view

        from tests.alerts.test_alerts_dashboard_integration import _make_snapshot

        snaps = [
            _make_snapshot("news_bot", "News-Bot", is_integrated=False),
            _make_snapshot("alert_bot", "Alert-Bot", is_integrated=True),
        ]
        render_db_view(snaps, coordinator=None, repository=None, role=AuthRole.ADMIN, settings=None)

    at_db = AppTest.from_function(_run_db).run(timeout=15)
    assert not at_db.exception
    tab_labels = [t.label for t in at_db.tabs]
    assert any("Alert-Bot DB" in lbl for lbl in tab_labels)


def test_email_event_url_targets_integrated_alerts_page() -> None:
    url = build_event_app_url("https://holli.streamlit.app", "evt123", app_password="secret")
    assert "page=alerts" in url
    assert "alert_tab=history" in url
    assert "event_id=evt123" in url
    assert "token=ro%3Aevents%3A" in url


def test_alerts_page_renders_three_tabs_and_deep_link_resolution(tmp_path) -> None:
    db_file = tmp_path / "alerts_int.db"
    repo = SqlAlertRepository(SqliteExecutor(db_file))
    try:
        repo.upsert_rule(
            AlertRule(
                id="r1",
                title="Goldpreis unter 2400",
                user_prompt="Goldpreis unter 2400",
                detector_type=DetectorType.PRICE_THRESHOLD,
                status=RuleStatus.ACTIVE,
                last_value_text="2450 €",
                created_at="2026-12-21T10:00:00+00:00",
                updated_at="2026-12-21T10:00:00+00:00",
            )
        )
        repo.save_event(
            AlertEvent(
                id="e1",
                rule_id="r1",
                rule_title="Goldpreis unter 2400",
                detector_type=DetectorType.PRICE_THRESHOLD,
                headline="Goldpreis Hit",
                summary="Fell below 2400 EUR",
                measured_display="2390 €",
                created_at="2026-12-21T11:00:00+00:00",
            )
        )
    finally:
        repo.close()

    def _run_alerts(db_path: str) -> None:
        from unittest.mock import MagicMock, patch

        import streamlit as st
        from src.alerts.storage.repository import SqlAlertRepository
        from src.config.settings import AppSettings
        from src.domain.enums import AuthRole
        from src.storage.sqlite_executor import SqliteExecutor
        from src.ui.app import _resolve_active_page
        from src.ui.views.alerts_view import _resolve_default_alert_tab, render_alerts_view

        st.query_params["event_id"] = "e1"
        assert _resolve_active_page(AuthRole.ADMIN) == "alerts"
        assert _resolve_default_alert_tab().endswith("Alert History")

        del st.query_params["event_id"]
        st.query_params["alert_tab"] = "new"
        assert _resolve_default_alert_tab().endswith("New Alert")

        st.query_params.clear()
        local_repo = SqlAlertRepository(SqliteExecutor(db_path))
        try:
            with (
                patch("src.ui.views.alerts_view._get_shared_alert_repository", return_value=local_repo),
                patch("src.ui.views.alerts_view._get_shared_alert_dispatcher", return_value=MagicMock()),
            ):
                render_alerts_view(AppSettings(), role=AuthRole.ADMIN)
        finally:
            local_repo.close()

    at = AppTest.from_function(_run_alerts, args=(str(db_file),)).run(timeout=15)
    assert not at.exception
    tab_labels = [t.label for t in at.tabs]
    assert len(tab_labels) == 3
    assert "Active Alerts" in tab_labels[0]
    assert "New Alert" in tab_labels[1]
    assert "Alert History" in tab_labels[2]

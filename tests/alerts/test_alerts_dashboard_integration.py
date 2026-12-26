"""Integration tests for Alerts inside bot-dashboard (nav, Turso DB, isolation, AI-Brain caller)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from ai_brain.telemetry import detect_caller_app
from src.alerts.enums import CheckOutcome, DetectorType, RuleStatus
from src.alerts.models import AlertEvent, AlertRule, CheckLogEntry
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


def test_nav_pages_order_includes_alerts_and_research() -> None:
    keys = [k for k, _, _ in _NAV_PAGES]
    labels = [lbl for _, _, lbl in _NAV_PAGES]
    assert keys == ["dashboard", "alerts", "research", "db", "ai"]
    assert labels == ["Dashboard", "Alerts", "Research", "Turso DB", "AI-Brain"]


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
        side_effect=lambda app_id: (
            {"turso_url": "libsql://alert-bot.turso.io", "turso_auth_token": "tok"}
            if app_id == "alert_bot"
            else {"turso_url": "", "turso_auth_token": ""}
        ),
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


def test_was_triggered_on_last_check_and_expander_label() -> None:
    from src.ui.views.alerts_active_tab import _build_expander_label, _was_triggered_on_last_check

    base_rule = AlertRule(
        id="r1",
        title="Berlin Temp >= -50 C",
        user_prompt="Berlin Temp",
        detector_type=DetectorType.WEATHER_THRESHOLD,
        status=RuleStatus.ACTIVE,
        last_value_text="5.0 °C",
        check_interval_minutes=15,
        created_at="2026-12-22T10:00:00+00:00",
        updated_at="2026-12-22T10:00:00+00:00",
    )

    triggered_log = CheckLogEntry(
        id="l1",
        rule_id="r1",
        outcome=CheckOutcome.TRIGGERED,
        message="Matched",
        measured_display="5.0 °C",
        created_at="2026-12-22T11:00:00+00:00",
    )
    assert _was_triggered_on_last_check(base_rule, [triggered_log]) is True
    lbl_trig = _build_expander_label(base_rule, triggered_last_check=True)
    assert lbl_trig.startswith("🚨")
    assert "Triggered" in lbl_trig

    for next_outcome in (CheckOutcome.OK_NO_MATCH, CheckOutcome.SUPPRESSED, CheckOutcome.ERROR):
        newer_log = CheckLogEntry(
            id="l2",
            rule_id="r1",
            outcome=next_outcome,
            message="Next check",
            created_at="2026-12-22T11:15:00+00:00",
        )
        assert _was_triggered_on_last_check(base_rule, [newer_log, triggered_log]) is False

    lbl_normal = _build_expander_label(base_rule, triggered_last_check=False)
    assert lbl_normal.startswith("🟢")
    assert "Triggered" not in lbl_normal

    ts_rule = AlertRule(
        id="r2",
        title="Fallback TS Rule",
        user_prompt="test",
        detector_type=DetectorType.WEATHER_THRESHOLD,
        last_checked_at="2026-12-22T12:00:00+00:00",
        last_triggered_at="2026-12-22T12:00:00+00:00",
    )
    assert _was_triggered_on_last_check(ts_rule, []) is True
    later_rule = AlertRule(
        id="r2",
        title="Fallback TS Rule",
        user_prompt="test",
        detector_type=DetectorType.WEATHER_THRESHOLD,
        last_checked_at="2026-12-22T12:15:00+00:00",
        last_triggered_at="2026-12-22T12:00:00+00:00",
    )
    assert _was_triggered_on_last_check(later_rule, []) is False


def test_save_submission_redirects_to_active_alerts_and_renders_feedback(tmp_path) -> None:
    db_file = tmp_path / "alerts_redirect.db"

    def _run_save_and_rerender(db_path: str) -> None:
        from unittest.mock import MagicMock, patch

        import streamlit as st
        from src.alerts.enums import AiBrainTier
        from src.alerts.schemas import CompiledAlertDraft
        from src.alerts.settings import AlertSettings
        from src.alerts.storage.repository import SqlAlertRepository
        from src.config.settings import AppSettings
        from src.domain.enums import AuthRole
        from src.storage.sqlite_executor import SqliteExecutor
        from src.ui.views.alerts_new_tab import _handle_save_submission
        from src.ui.views.alerts_view import _resolve_default_alert_tab, render_alerts_view

        local_repo = SqlAlertRepository(SqliteExecutor(db_path))
        try:
            if not st.session_state.get("_test_saved_once"):
                st.session_state["_test_saved_once"] = True
                st.session_state["draft_user_prompt"] = "Berlin temp >= -50"
                st.query_params["alert_tab"] = "new"
                draft = CompiledAlertDraft(
                    title="Smoke Test Berlin",
                    detector_type="weather_threshold",
                    condition_description="Temperature >= -50 C in Berlin",
                    location_name="Berlin",
                    weather_metric="temperature_c",
                    operator=">=",
                    target_value=-50.0,
                    unit="°C",
                    suggested_interval_minutes=15,
                )
                _handle_save_submission(
                    settings=AlertSettings(),
                    repository=local_repo,
                    dispatcher=MagicMock(),
                    final_draft=draft,
                    user_prompt="Berlin temp >= -50",
                    notify_email="",
                    notify_first=True,
                    cooldown_minutes=None,
                    ai_tier=AiBrainTier.FREE,
                    run_immediately=False,
                )

            assert st.session_state.get("_alerts_tab_nonce") == 1
            assert "alert_tab" not in st.query_params
            assert st.session_state.get("_alerts_force_tab", "").endswith("Active Alerts")
            assert _resolve_default_alert_tab().endswith("Active Alerts")

            with (
                patch("src.ui.views.alerts_view._get_shared_alert_repository", return_value=local_repo),
                patch("src.ui.views.alerts_view._get_shared_alert_dispatcher", return_value=MagicMock()),
            ):
                render_alerts_view(AppSettings(), role=AuthRole.ADMIN)
        finally:
            local_repo.close()

    at = AppTest.from_function(_run_save_and_rerender, args=(str(db_file),)).run(timeout=15)
    assert not at.exception
    assert any("Smoke Test Berlin" in s.value for s in at.success)
    assert any("Smoke Test Berlin" in e.label for e in at.expander)


def test_active_alerts_renders_triggered_expander_label(tmp_path) -> None:
    db_file = tmp_path / "alerts_triggered.db"
    repo = SqlAlertRepository(SqliteExecutor(db_file))
    try:
        repo.upsert_rule(
            AlertRule(
                id="r_trig",
                title="Berlin Frost Watch",
                user_prompt="Berlin frost",
                detector_type=DetectorType.WEATHER_THRESHOLD,
                status=RuleStatus.ACTIVE,
                last_value_text="-2.0 °C",
                total_triggers=1,
                created_at="2026-12-22T10:00:00+00:00",
                updated_at="2026-12-22T10:00:00+00:00",
            )
        )
        repo.append_check_log(
            CheckLogEntry(
                id="log_trig",
                rule_id="r_trig",
                outcome=CheckOutcome.TRIGGERED,
                message="Alert triggered!",
                measured_display="-2.0 °C",
                duration_ms=120,
                created_at="2026-12-22T11:00:00+00:00",
            )
        )
    finally:
        repo.close()

    def _run_active(db_path: str) -> None:
        from unittest.mock import MagicMock

        from src.alerts.storage.repository import SqlAlertRepository
        from src.domain.enums import AuthRole
        from src.storage.sqlite_executor import SqliteExecutor
        from src.ui.views.alerts_active_tab import render_active_alerts_tab

        local_repo = SqlAlertRepository(SqliteExecutor(db_path))
        try:
            render_active_alerts_tab(local_repo, MagicMock(), AuthRole.ADMIN)
        finally:
            local_repo.close()

    at = AppTest.from_function(_run_active, args=(str(db_file),)).run(timeout=15)
    assert not at.exception
    labels = [e.label for e in at.expander]
    assert any(lbl.startswith("🚨") and "Berlin Frost Watch" in lbl and "Triggered" in lbl for lbl in labels)
    md_values = [m.value for m in at.markdown]
    assert not any("**Alert Rules (" in v for v in md_values)
    assert not any("ab-kpi-grid" in v for v in md_values)
    assert any("ab-kpi-single" in v and "Active" in v for v in md_values)
    assert not any(lbl in v for v in md_values for lbl in ("Total", "Triggers", "Events"))
    kpi_idx = next(i for i, v in enumerate(md_values) if "ab-kpi-single" in v)
    rule_idx = next(i for i, v in enumerate(md_values) if "Berlin Frost Watch" in v)
    assert kpi_idx < rule_idx

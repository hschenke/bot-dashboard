"""Tests für Resend-E-Mail-Warnungen (Turso-Speicherlimit & AI-Budgetlimit)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from ai_brain import PaidBudgetPolicy
from src.checks.ai_budget_alerts import (
    build_ai_budget_alert_email_content,
    dispatch_ai_budget_alert_email_if_needed,
    evaluate_ai_budget_level,
    resolve_ai_budget_recipient,
    should_send_ai_budget_alert_email,
)
from src.checks.email_alerts import (
    build_storage_alert_email_content,
    dispatch_storage_alert_email_if_needed,
    is_valid_email_address,
    resolve_alert_recipient,
    send_resend_email,
    should_send_storage_alert_email,
)
from src.config.settings import AppSettings
from src.domain.enums import HealthStatus, WorkflowRunState
from src.domain.models import (
    AppFleetSnapshot,
    DatabaseHealthSummary,
    DbStorageLimitPolicy,
    ManagedAppSpec,
    StorageAlertDispatchState,
    StorageLimitEvaluation,
    UrlCheckResult,
    WorkflowRunSummary,
)
from src.storage.repository import SqlDashboardRepository
from src.storage.sqlite_executor import SqliteExecutor


def _resend_settings(
    *,
    api_key: str = "re_test_123456",
    email_from: str = "Holli Dashboard <onboarding@resend.dev>",
    email_to: str = "fallback@example.com",
) -> AppSettings:
    return AppSettings(
        resend_api_key=api_key,
        email_from=email_from,
        email_to=email_to,
    )


def _mock_post_session(status_code: int = 200) -> MagicMock:
    session = MagicMock()
    resp = MagicMock()
    resp.status_code = status_code
    session.post.return_value = resp
    return session


def test_email_validation_and_recipient_resolution() -> None:
    assert is_valid_email_address("holger@example.com") is True
    assert is_valid_email_address("user.name+tag@sub.domain.de") is True
    assert is_valid_email_address("") is False
    assert is_valid_email_address("invalid-email") is False
    assert is_valid_email_address("evil@example.com\r\nBcc: attacker@evil.com") is False

    settings = _resend_settings()
    pol_override = DbStorageLimitPolicy(email_enabled=True, alert_email="direct@example.com")
    pol_fallback = DbStorageLimitPolicy(email_enabled=True, alert_email="")
    assert resolve_alert_recipient(pol_override, settings) == "direct@example.com"
    assert resolve_alert_recipient(pol_fallback, settings) == "fallback@example.com"


def test_should_send_storage_alert_email_cooldown_and_escalation() -> None:
    now = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)
    policy = DbStorageLimitPolicy(warnings_enabled=True, email_enabled=True)
    warn_eval = StorageLimitEvaluation(
        total_bytes=850 * 1024 * 1024,
        limit_bytes=1024 * 1024 * 1024,
        usage_pct=83.0,
        level="warning",
        top_app_title="News Bot",
        top_app_bytes=600 * 1024 * 1024,
    )
    crit_eval = StorageLimitEvaluation(
        total_bytes=1050 * 1024 * 1024,
        limit_bytes=1024 * 1024 * 1024,
        usage_pct=102.5,
        level="critical",
        top_app_title="News Bot",
        top_app_bytes=800 * 1024 * 1024,
    )

    assert should_send_storage_alert_email(warn_eval, policy, StorageAlertDispatchState(), now=now) is True

    recent_warn = StorageAlertDispatchState(
        last_sent_at=(now - timedelta(hours=3)).isoformat(),
        last_level="warning",
    )
    assert should_send_storage_alert_email(warn_eval, policy, recent_warn, now=now) is False
    assert should_send_storage_alert_email(crit_eval, policy, recent_warn, now=now) is True

    expired_warn = StorageAlertDispatchState(
        last_sent_at=(now - timedelta(hours=25)).isoformat(),
        last_level="warning",
    )
    assert should_send_storage_alert_email(warn_eval, policy, expired_warn, now=now) is True

    disabled_email = DbStorageLimitPolicy(warnings_enabled=True, email_enabled=False)
    assert should_send_storage_alert_email(crit_eval, disabled_email, StorageAlertDispatchState(), now=now) is False


def test_send_resend_email_posts_json_and_handles_http_errors() -> None:
    session_ok = _mock_post_session(status_code=200)
    send_resend_email(
        _resend_settings(),
        "owner@example.com",
        "Test\r\nSubject",
        "Body line",
        html_body="<p>HTML</p>",
        session=session_ok,
    )
    session_ok.post.assert_called_once()
    call = session_ok.post.call_args
    assert call.args[0] == "https://api.resend.com/emails"
    assert call.kwargs["headers"]["Authorization"] == "Bearer re_test_123456"
    assert call.kwargs["json"]["from"] == "Holli Dashboard <onboarding@resend.dev>"
    assert call.kwargs["json"]["to"] == ["owner@example.com"]
    assert call.kwargs["json"]["subject"] == "Test Subject"
    assert call.kwargs["json"]["html"] == "<p>HTML</p>"

    # Prüfe Betreff ohne [Holli Dashboard] und modernes HTML inkl. Escaping
    st_eval = StorageLimitEvaluation(
        total_bytes=85 * 1024 * 1024,
        limit_bytes=100 * 1024 * 1024,
        usage_pct=85.0,
        level="warning",
        top_app_title="<Bot & Co>",
        top_app_bytes=50 * 1024 * 1024,
    )
    st_subj, _, st_html = build_storage_alert_email_content(
        st_eval,
        DbStorageLimitPolicy(limit_mb=100.0, warning_threshold_pct=80),
        dashboard_url="https://holli-dashboard.streamlit.app/",
    )
    assert "[Holli Dashboard]" not in st_subj
    assert "Turso Storage Warning" in st_subj
    assert "&lt;Bot &amp; Co&gt;" in st_html
    assert "width:85.0%" in st_html
    assert "Dashboard öffnen" in st_html

    ai_subj, _, ai_html = build_ai_budget_alert_email_content(
        9.0,
        PaidBudgetPolicy(monthly_limit_usd=10.0, warning_threshold_pct=80),
        "warning",
        90.0,
        is_test=True,
    )
    assert ai_subj == "AI Budget Test Alert"
    assert "[Holli Dashboard]" not in ai_subj
    assert "linear-gradient" in ai_html
    assert "width:90.0%" in ai_html

    session_err = _mock_post_session(status_code=403)
    with pytest.raises(RuntimeError, match="Resend HTTP 403"):
        send_resend_email(
            _resend_settings(),
            "owner@example.com",
            "Subject",
            "Body",
            session=session_err,
        )

    with pytest.raises(ValueError, match="RESEND_API_KEY"):
        send_resend_email(
            _resend_settings(api_key=""),
            "owner@example.com",
            "Subject",
            "Body",
            session=session_ok,
        )


def test_dispatch_storage_alert_email_persists_cooldown_and_resets_on_ok() -> None:
    repo = SqlDashboardRepository(SqliteExecutor(":memory:"))
    try:
        settings = _resend_settings()
        policy = DbStorageLimitPolicy(
            limit_mb=100.0,
            warning_threshold_pct=80,
            warnings_enabled=True,
            email_enabled=True,
            alert_email="owner@example.com",
        )
        warn_eval = StorageLimitEvaluation(
            total_bytes=85 * 1024 * 1024,
            limit_bytes=100 * 1024 * 1024,
            usage_pct=85.0,
            level="warning",
            top_app_title="Research Bot",
            top_app_bytes=60 * 1024 * 1024,
        )
        t0 = datetime(2026, 12, 8, 10, 0, tzinfo=UTC)
        session = _mock_post_session(200)

        ok1, msg1 = dispatch_storage_alert_email_if_needed(
            warn_eval, policy, settings, repo, now=t0, session=session
        )
        assert ok1 is True
        assert msg1 == "sent:owner@example.com"
        assert session.post.call_count == 1
        assert repo.get_storage_alert_state().last_level == "warning"

        # Zweiter Lauf innerhalb 24h wird blockiert
        ok2, msg2 = dispatch_storage_alert_email_if_needed(
            warn_eval,
            policy,
            settings,
            repo,
            now=t0 + timedelta(hours=2),
            session=session,
        )
        assert ok2 is False
        assert msg2 == "skipped"
        assert session.post.call_count == 1

        # Entspannung auf ok setzt State zurück
        ok_eval = StorageLimitEvaluation(
            total_bytes=40 * 1024 * 1024,
            limit_bytes=100 * 1024 * 1024,
            usage_pct=40.0,
            level="ok",
        )
        ok3, msg3 = dispatch_storage_alert_email_if_needed(
            ok_eval, policy, settings, repo, now=t0 + timedelta(hours=3), session=session
        )
        assert ok3 is False
        assert msg3 == "reset"
        assert repo.get_storage_alert_state() == StorageAlertDispatchState()
    finally:
        repo.close()


def test_ai_budget_alert_evaluation_cooldown_escalation_and_reset() -> None:
    policy = PaidBudgetPolicy(
        paid_enabled=True,
        monthly_limit_usd=10.0,
        warning_threshold_pct=80,
        email_enabled=True,
        alert_email="ai-owner@example.com",
    )
    settings = _resend_settings()
    assert resolve_ai_budget_recipient(policy, settings) == "ai-owner@example.com"

    assert evaluate_ai_budget_level(5.0, PaidBudgetPolicy(monthly_limit_usd=0.0)) == ("disabled", 0.0)
    assert evaluate_ai_budget_level(4.0, policy) == ("ok", 40.0)
    assert evaluate_ai_budget_level(8.5, policy) == ("warning", 85.0)
    assert evaluate_ai_budget_level(10.5, policy) == ("critical", 105.0)

    now = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)
    recent_warn = StorageAlertDispatchState(
        last_sent_at=(now - timedelta(hours=4)).isoformat(),
        last_level="warning",
    )
    assert should_send_ai_budget_alert_email("warning", policy, recent_warn, now=now) is False
    assert should_send_ai_budget_alert_email("critical", policy, recent_warn, now=now) is True

    repo = SqlDashboardRepository(SqliteExecutor(":memory:"))
    try:
        session = _mock_post_session(200)
        sent1, res1 = dispatch_ai_budget_alert_email_if_needed(
            8.5, policy, settings, repo, now=now, session=session
        )
        assert sent1 is True
        assert res1 == "sent:ai-owner@example.com"
        assert repo.get_ai_budget_alert_state().last_level == "warning"

        # Eskalation warning -> critical innerhalb 24h sendet sofort erneut
        sent2, res2 = dispatch_ai_budget_alert_email_if_needed(
            10.2,
            policy,
            settings,
            repo,
            now=now + timedelta(hours=1),
            session=session,
        )
        assert sent2 is True
        assert res2 == "sent:ai-owner@example.com"
        assert repo.get_ai_budget_alert_state().last_level == "critical"
        assert session.post.call_count == 2

        # Rückgang auf ok setzt Budget-Alert-State zurück
        sent3, res3 = dispatch_ai_budget_alert_email_if_needed(
            2.0,
            policy,
            settings,
            repo,
            now=now + timedelta(hours=2),
            session=session,
        )
        assert sent3 is False
        assert res3 == "reset"
        assert repo.get_ai_budget_alert_state() == StorageAlertDispatchState()
    finally:
        repo.close()


def test_cli_check_dispatches_storage_and_ai_budget_resend_emails() -> None:
    from src.worker.cli_check import run_cli_fleet_check

    spec = ManagedAppSpec(
        app_id="alert_bot",
        title="Alert Bot",
        streamlit_url="https://alert-bot.streamlit.app/",
        github_repo="owner/alert-bot",
        turso_url="libsql://alert-bot-owner.aws-eu-west-1.turso.io",
        turso_auth_token="tok",
    )
    snap = AppFleetSnapshot(
        spec=spec,
        overall_status=HealthStatus.ONLINE,
        url_check=UrlCheckResult(
            app_id="alert_bot",
            target_url=spec.streamlit_url,
            health_endpoint_url=f"{spec.streamlit_url}_stcore/health",
            status=HealthStatus.ONLINE,
            http_status_code=200,
            latency_ms=40,
            is_streamlit_awake=True,
            health_endpoint_ok=True,
            message="OK",
            checked_at="2026-12-08T10:00:00Z",
        ),
        workflow_check=WorkflowRunSummary(
            app_id="alert_bot",
            workflow_file="worker.yaml",
            state=WorkflowRunState.SUCCESS,
            status_label="Success",
            conclusion="success",
            run_url="https://github.com/owner/alert-bot/actions/runs/1",
            branch="main",
            started_at="2026-12-08T09:00:00Z",
            updated_at="2026-12-08T09:02:00Z",
            message="OK",
        ),
        db_check=DatabaseHealthSummary(
            app_id="alert_bot",
            backend_label="Turso Cloud",
            status=HealthStatus.ONLINE,
            latency_ms=25,
            is_configured=True,
            storage_bytes=950 * 1024,
        ),
        checked_at="2026-12-08T10:00:00Z",
    )

    repo = SqlDashboardRepository(SqliteExecutor(":memory:"))
    repo.set_storage_limit_policy(
        DbStorageLimitPolicy(
            limit_mb=1.0,
            warning_threshold_pct=80,
            warnings_enabled=True,
            email_enabled=True,
            alert_email="owner@example.com",
        )
    )
    mock_coord = MagicMock()
    mock_coord.check_all_apps.return_value = [snap]
    mock_coord.check_dashboard_url.return_value = None

    mock_brain = MagicMock()
    mock_brain.get_paid_usage_summary.return_value = MagicMock(
        current_month_usd=9.0,
        budget_policy=PaidBudgetPolicy(
            paid_enabled=True,
            monthly_limit_usd=10.0,
            warning_threshold_pct=80,
            email_enabled=True,
            alert_email="budget@example.com",
        ),
    )

    posted_payloads: list[dict[str, Any]] = []

    def _fake_post(url: str, *, json: dict[str, Any], **_kw: Any) -> MagicMock:
        assert url == "https://api.resend.com/emails"
        posted_payloads.append(json)
        resp = MagicMock()
        resp.status_code = 200
        return resp

    with (
        patch("src.worker.cli_check.load_app_settings", return_value=_resend_settings()),
        patch("src.worker.cli_check.create_dashboard_repository", return_value=repo),
        patch("src.worker.cli_check.FleetCheckCoordinator", return_value=mock_coord),
        patch("src.worker.cli_check.create_dashboard_brain", return_value=mock_brain),
        patch("requests.post", side_effect=_fake_post),
    ):
        exit_code = run_cli_fleet_check(wake_sleeping=False)

    assert exit_code == 0
    assert len(posted_payloads) == 2
    assert posted_payloads[0]["to"] == ["owner@example.com"]
    assert "Turso Storage Warning" in posted_payloads[0]["subject"]
    assert "[Holli Dashboard]" not in posted_payloads[0]["subject"]
    assert "html" in posted_payloads[0]
    assert posted_payloads[1]["to"] == ["budget@example.com"]
    assert "AI Budget Warning" in posted_payloads[1]["subject"]
    assert "[Holli Dashboard]" not in posted_payloads[1]["subject"]
    assert "html" in posted_payloads[1]
    mock_brain.close.assert_called_once()

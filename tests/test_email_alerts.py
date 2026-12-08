"""Tests für SMTP-E-Mail-Warnungen bei Turso-Speicherlimits (Cooldown, Eskalation, CLI & SSL)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock, patch

from src.checks.email_alerts import (
    dispatch_storage_alert_email_if_needed,
    is_valid_email_address,
    resolve_alert_recipient,
    send_smtp_email,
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


class _FakeSmtpClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.messages: list[Any] = []

    def __enter__(self) -> _FakeSmtpClient:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False

    def ehlo(self) -> None:
        self.calls.append(("ehlo", None))

    def starttls(self, *, context: Any = None) -> None:
        self.calls.append(("starttls", context is not None))

    def login(self, user: str, password: str) -> None:
        self.calls.append(("login", (user, password)))

    def send_message(self, msg: Any) -> None:
        self.calls.append(("send_message", msg["To"]))
        self.messages.append(msg)


def _smtp_settings(*, port: int = 587, use_ssl: bool = False) -> AppSettings:
    return AppSettings(
        alert_smtp_host="smtp.example.com",
        alert_smtp_port=port,
        alert_smtp_user="alerts@example.com",
        alert_smtp_password="app-password-secret",
        alert_email_from="alerts@example.com",
        alert_email_to="fallback@example.com",
        alert_smtp_use_ssl=use_ssl,
    )


def test_email_validation_and_recipient_resolution() -> None:
    assert is_valid_email_address("holger@example.com") is True
    assert is_valid_email_address("user.name+tag@sub.domain.de") is True
    assert is_valid_email_address("") is False
    assert is_valid_email_address("invalid-email") is False
    assert is_valid_email_address("evil@example.com\r\nBcc: attacker@evil.com") is False

    settings = _smtp_settings()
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
    # Eskalation warning -> critical umgeht den 24h-Cooldown
    assert should_send_storage_alert_email(crit_eval, policy, recent_warn, now=now) is True

    expired_warn = StorageAlertDispatchState(
        last_sent_at=(now - timedelta(hours=25)).isoformat(),
        last_level="warning",
    )
    assert should_send_storage_alert_email(warn_eval, policy, expired_warn, now=now) is True

    disabled_email = DbStorageLimitPolicy(warnings_enabled=True, email_enabled=False)
    assert should_send_storage_alert_email(crit_eval, disabled_email, StorageAlertDispatchState(), now=now) is False


def test_send_smtp_email_supports_starttls_and_ssl() -> None:
    starttls_client = _FakeSmtpClient()
    seen_flags: list[tuple[str, int, bool]] = []

    def _factory(host: str, port: int, *, timeout: float, use_ssl: bool, context: Any) -> _FakeSmtpClient:
        seen_flags.append((host, port, use_ssl))
        assert timeout > 0
        assert context is not None
        return starttls_client

    send_smtp_email(
        _smtp_settings(port=587, use_ssl=False),
        "owner@example.com",
        "Test\r\nSubject",
        "Body line",
        smtp_factory=_factory,
    )
    assert seen_flags[-1] == ("smtp.example.com", 587, False)
    assert any(c[0] == "starttls" for c in starttls_client.calls)
    assert starttls_client.messages[0]["Subject"] == "Test Subject"

    ssl_client = _FakeSmtpClient()

    def _ssl_factory(host: str, port: int, *, timeout: float, use_ssl: bool, context: Any) -> _FakeSmtpClient:
        seen_flags.append((host, port, use_ssl))
        return ssl_client

    send_smtp_email(
        _smtp_settings(port=465, use_ssl=False),
        "owner@example.com",
        "SSL Alert",
        "Body",
        smtp_factory=_ssl_factory,
    )
    assert seen_flags[-1] == ("smtp.example.com", 465, True)
    assert not any(c[0] == "starttls" for c in ssl_client.calls)


def test_dispatch_storage_alert_email_persists_cooldown_and_resets_on_ok() -> None:
    repo = SqlDashboardRepository(SqliteExecutor(":memory:"))
    try:
        settings = _smtp_settings()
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
        sent_clients: list[_FakeSmtpClient] = []

        def _factory(*_args: Any, **_kwargs: Any) -> _FakeSmtpClient:
            client = _FakeSmtpClient()
            sent_clients.append(client)
            return client

        ok1, msg1 = dispatch_storage_alert_email_if_needed(
            warn_eval, policy, settings, repo, now=t0, smtp_factory=_factory
        )
        assert ok1 is True
        assert msg1 == "sent:owner@example.com"
        assert len(sent_clients) == 1
        assert repo.get_storage_alert_state().last_level == "warning"

        # Zweiter Lauf innerhalb 24h wird blockiert
        ok2, msg2 = dispatch_storage_alert_email_if_needed(
            warn_eval,
            policy,
            settings,
            repo,
            now=t0 + timedelta(hours=2),
            smtp_factory=_factory,
        )
        assert ok2 is False
        assert msg2 == "skipped"
        assert len(sent_clients) == 1

        # Entspannung auf ok setzt State zurück
        ok_eval = StorageLimitEvaluation(
            total_bytes=40 * 1024 * 1024,
            limit_bytes=100 * 1024 * 1024,
            usage_pct=40.0,
            level="ok",
        )
        ok3, msg3 = dispatch_storage_alert_email_if_needed(
            ok_eval, policy, settings, repo, now=t0 + timedelta(hours=3), smtp_factory=_factory
        )
        assert ok3 is False
        assert msg3 == "reset"
        assert repo.get_storage_alert_state() == StorageAlertDispatchState()
    finally:
        repo.close()


def test_cli_check_dispatches_storage_warning_email() -> None:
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
    fake_smtp = _FakeSmtpClient()

    with (
        patch("src.worker.cli_check.load_app_settings", return_value=_smtp_settings()),
        patch("src.worker.cli_check.create_dashboard_repository", return_value=repo),
        patch("src.worker.cli_check.FleetCheckCoordinator", return_value=mock_coord),
        patch("smtplib.SMTP", return_value=fake_smtp),
    ):
        exit_code = run_cli_fleet_check(wake_sleeping=False)

    assert exit_code == 0
    assert len(fake_smtp.messages) == 1
    assert fake_smtp.messages[0]["To"] == "owner@example.com"
    assert "Turso Storage Warning" in fake_smtp.messages[0]["Subject"]

"""Tests für Streamlit-Discovery, URL-Probe, GitHub-Probe, generischen DB-Inspektor & Repository."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pytest
from src.checks.db_probe import BotDatabaseInspector
from src.checks.github_probe import GitHubWorkflowProbe, aggregate_workflow_summaries
from src.checks.streamlit_discovery import (
    StreamlitCloudDiscovery,
    clean_streamlit_app_title,
    extract_github_repo_slug,
)
from src.checks.url_probe import SafeUrlProbe, build_streamlit_health_url
from src.config.settings import AppSettings
from src.domain.enums import HealthStatus, WorkflowRunState
from src.domain.models import ManagedAppSpec
from src.storage.sqlite_executor import SqliteExecutor


def _sample_spec(app_id: str = "demo_app") -> ManagedAppSpec:
    return ManagedAppSpec(
        app_id=app_id,
        title="Demo App",
        streamlit_url="https://demo-app.streamlit.app/",
        github_repo="owner/demo-app",
        primary_workflow="worker_job.yaml",
    )


def test_streamlit_cloud_discovery_parses_sorts_excludes_dashboard_and_enriches_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert clean_streamlit_app_title("Alpha App | Daily Summary") == "Alpha App"
    assert clean_streamlit_app_title("Streamlit", github_repo="owner/video-uploader") == "Video Uploader"
    assert extract_github_repo_slug("https://github.com/owner/video-uploader") == "owner/video-uploader"
    assert extract_github_repo_slug("https://evil.example.com/a/b") == ""

    monkeypatch.setenv("VIDEO_UPLOADER_TURSO_URL", "libsql://video-db.turso.io")
    monkeypatch.setenv("VIDEO_UPLOADER_TURSO_KEY", "secret-tok")

    payload = {
        "userName": "owner",
        "apps": [
            {
                "title": "Zeta App | Subtitle",
                "gitHubUrl": "https://github.com/owner/zeta-app",
                "appUrl": "https://zeta-app.streamlit.app",
            },
            {
                "title": "Holli Dashboard",
                "gitHubUrl": "https://github.com/owner/bot-dashboard",
                "appUrl": "https://my-dashboard.streamlit.app",
            },
            {
                "title": "Video Uploader",
                "gitHubUrl": "https://github.com/owner/video-uploader",
                "appUrl": "https://video-uploader.streamlit.app",
            },
            {
                "title": "Alpha Monitor | 24/7",
                "gitHubUrl": "https://github.com/owner/alpha-monitor",
                "appUrl": "https://alpha-monitor.streamlit.app",
            },
            {
                "title": "Hidden Tool",
                "gitHubUrl": "https://github.com/owner/hidden-tool",
                "appUrl": "https://hidden-tool.streamlit.app",
            },
        ],
    }

    mock_session = MagicMock()
    resp = MagicMock()
    resp.status_code = 200
    resp.encoding = "utf-8"
    resp.iter_content.return_value = [json.dumps(payload).encode("utf-8")]
    mock_session.get.return_value = resp

    settings = AppSettings(
        streamlit_cloud_user="owner",
        streamlit_app_url="https://my-dashboard.streamlit.app/",
        dashboard_repo="owner/bot-dashboard",
        excluded_apps=("hidden-tool",),
    )
    discovery = StreamlitCloudDiscovery(
        settings,
        session=mock_session,
        dns_resolver=lambda host, port: ["34.120.10.20"],
        local_secrets={},
    )
    specs = discovery.discover_apps()
    assert [s.title for s in specs] == ["Alpha Monitor", "Video Uploader", "Zeta App"]
    assert [s.app_id for s in specs] == ["alpha_monitor", "video_uploader", "zeta_app"]
    assert all("bot-dashboard" not in s.github_repo for s in specs)
    assert all(s.icon == "" for s in specs)

    video_spec = next(s for s in specs if s.app_id == "video_uploader")
    assert video_spec.turso_url == "libsql://video-db.turso.io"
    assert video_spec.turso_auth_token == "secret-tok"
    assert video_spec.has_database_configured is True


def test_url_probe_detects_online_and_sleeping_apps() -> None:
    assert (
        build_streamlit_health_url("https://demo-app.streamlit.app")
        == "https://demo-app.streamlit.app/_stcore/health"
    )

    mock_session = MagicMock()

    def _fake_get(url: str, **kwargs: Any) -> MagicMock:
        resp = MagicMock()
        resp.is_redirect = False
        resp.status_code = 200
        resp.encoding = "utf-8"
        body = b"ok" if "_stcore/health" in url else b"<html>Streamlit App Running</html>"
        resp.iter_content.return_value = [body]
        return resp

    mock_session.get.side_effect = _fake_get
    probe = SafeUrlProbe(
        session=mock_session,
        dns_resolver=lambda host, port: ["35.190.10.10"],
    )
    res = probe.check_app_url(_sample_spec())
    assert res.status == HealthStatus.ONLINE
    assert res.is_streamlit_awake is True
    assert res.health_endpoint_ok is True

    def _sleeping_get(url: str, **kwargs: Any) -> MagicMock:
        resp = MagicMock()
        resp.is_redirect = False
        resp.status_code = 200
        resp.encoding = "utf-8"
        resp.iter_content.return_value = [b"This app has gone to sleep. Yes, get this app back up!"]
        return resp

    mock_session.get.side_effect = _sleeping_get
    res_sleep = probe.check_app_url(_sample_spec())
    assert res_sleep.status == HealthStatus.ASLEEP
    assert res_sleep.is_streamlit_awake is False
    assert res_sleep.health_endpoint_ok is False


def test_url_probe_detects_sleeping_streamlit_cloud_spa_without_sleep_html() -> None:
    mock_session = MagicMock()

    def _cloud_sleeping_get(url: str, **kwargs: Any) -> MagicMock:
        resp = MagicMock()
        resp.is_redirect = False
        resp.encoding = "utf-8"
        if "api/v2/app/status" in url:
            resp.status_code = 200
            resp.iter_content.return_value = [b'{"status": 7, "platformStatus": 0}']
        elif "~/+/_stcore/health" in url:
            resp.status_code = 503
            resp.iter_content.return_value = [b"Service Unavailable"]
        else:
            resp.status_code = 200
            resp.iter_content.return_value = [
                b'<!doctype html><html><head><title>Streamlit</title></head><body><div id="root">cookie</div></body></html>'
            ]
        return resp

    mock_session.get.side_effect = _cloud_sleeping_get
    probe = SafeUrlProbe(
        session=mock_session,
        dns_resolver=lambda host, port: ["35.190.10.10"],
    )
    res = probe.check_app_url(_sample_spec())
    assert res.status == HealthStatus.ASLEEP
    assert res.is_streamlit_awake is False
    assert res.health_endpoint_ok is False


def test_url_probe_wake_app_calls_status_and_resume_with_csrf() -> None:
    mock_session = MagicMock()
    status_resp = MagicMock()
    status_resp.status_code = 200
    status_resp.headers = {"x-csrf-token": "csrf-xyz-123"}
    status_resp.cookies = {"_streamlit_csrf": "csrf-xyz-123"}
    mock_session.get.return_value = status_resp

    resume_resp = MagicMock()
    resume_resp.status_code = 204
    mock_session.post.return_value = resume_resp

    probe = SafeUrlProbe(
        session=mock_session,
        dns_resolver=lambda host, port: ["35.190.10.10"],
    )
    ok, msg = probe.wake_app("https://demo-app.streamlit.app/")
    assert ok is True
    assert "204" in msg

    post_call = mock_session.post.call_args
    assert post_call.args[0] == "https://demo-app.streamlit.app/api/v2/app/resume"
    assert post_call.kwargs["headers"]["x-csrf-token"] == "csrf-xyz-123"
    assert post_call.kwargs["headers"]["origin"] == "https://demo-app.streamlit.app"

    non_cloud_ok, _ = probe.wake_app("https://example.com/")
    assert non_cloud_ok is False


def test_parse_streamlit_cloud_status_handles_numeric_and_string_states() -> None:
    from src.checks.streamlit_cloud import parse_streamlit_cloud_status

    assert parse_streamlit_cloud_status(200, '{"status": 5}')[0] == "running"
    assert parse_streamlit_cloud_status(200, '{"status": "5"}')[0] == "running"
    assert parse_streamlit_cloud_status(200, '{"status": "RUNNING"}')[0] == "running"
    assert parse_streamlit_cloud_status(200, '{"status": 12}')[0] == "asleep"
    assert parse_streamlit_cloud_status(200, '{"state": "ERROR"}')[0] == "error"


def test_github_workflow_probe_discovers_non_ci_workflows_and_triggers_dispatch() -> None:
    mock_session = MagicMock()

    def _fake_get(url: str, **kwargs: Any) -> MagicMock:
        resp = MagicMock()
        resp.status_code = 200
        if url.endswith("/actions/workflows?per_page=50"):
            resp.json.return_value = {
                "workflows": [
                    {"path": ".github/workflows/ci.yaml", "name": "CI", "state": "active"},
                    {"path": ".github/workflows/sync_feeds.yaml", "name": "Sync Feeds", "state": "active"},
                    {"path": ".github/workflows/daily_job.yaml", "name": "Daily Job", "state": "active"},
                    {"path": ".github/workflows/disabled.yaml", "name": "Old", "state": "disabled_manually"},
                ]
            }
        elif "daily_job.yaml/runs" in url:
            resp.json.return_value = {
                "workflow_runs": [
                    {
                        "status": "completed",
                        "conclusion": "success",
                        "html_url": "https://github.com/owner/demo-app/actions/runs/101",
                        "head_branch": "main",
                        "run_started_at": "2026-11-11T07:00:00Z",
                        "updated_at": "2026-11-11T07:02:00Z",
                    }
                ]
            }
        else:
            resp.json.return_value = {
                "workflow_runs": [
                    {
                        "status": "queued",
                        "conclusion": "",
                        "html_url": "https://github.com/owner/demo-app/actions/runs/102",
                        "head_branch": "main",
                        "run_started_at": "2026-11-11T08:00:00Z",
                        "updated_at": "2026-11-11T08:00:00Z",
                    }
                ]
            }
        return resp

    mock_session.get.side_effect = _fake_get
    dispatch_resp = MagicMock()
    dispatch_resp.status_code = 204
    mock_session.post.return_value = dispatch_resp

    probe = GitHubWorkflowProbe(github_token="ghp_test_token", session=mock_session)
    spec = ManagedAppSpec(
        app_id="demo_app",
        title="Demo App",
        streamlit_url="https://demo-app.streamlit.app",
        github_repo="owner/demo-app",
    )
    workflows = probe.check_app_workflows(spec)
    assert [w.workflow_file for w in workflows] == ["daily_job.yaml", "sync_feeds.yaml"]
    assert workflows[0].state == WorkflowRunState.SUCCESS
    assert workflows[1].state == WorkflowRunState.QUEUED

    agg = aggregate_workflow_summaries(spec, workflows)
    assert agg.state == WorkflowRunState.QUEUED

    msg = probe.trigger_workflow_dispatch(spec, workflow_file="sync_feeds.yaml")
    assert "sync_feeds.yaml" in msg

    waited = probe.wait_for_triggered_run(
        spec,
        prev_run_url="https://github.com/owner/demo-app/actions/runs/101",
        prev_started_at="2026-11-11T07:00:00Z",
        wait_timeout_seconds=4.0,
        poll_interval_seconds=2.0,
        sleep_fn=lambda _: None,
        workflow_file="sync_feeds.yaml",
    )
    assert waited is not None
    assert waited.state == WorkflowRunState.QUEUED


def test_generic_database_inspector_handles_unconfigured_and_arbitrary_schemas() -> None:
    inspector = BotDatabaseInspector()

    # 1. Keine Turso-DB konfiguriert -> UNKNOWN & is_configured=False (kein Offline/Degraded)
    unconfigured_spec = _sample_spec("web_only_app")
    unconf = inspector.inspect_bot_database(unconfigured_spec)
    assert unconf.is_configured is False
    assert unconf.backend_label == "Keine Turso-DB"
    assert unconf.status == HealthStatus.UNKNOWN
    assert unconf.issues == ()

    # 2. Beliebiges neues App-Schema (z. B. Video-Upload-Queue) automatisch über sqlite_master
    exec_vid = SqliteExecutor(":memory:")
    exec_vid.execute(
        """
        CREATE TABLE upload_queue (
            id TEXT PRIMARY KEY,
            video_title TEXT,
            status TEXT,
            error_message TEXT,
            created_at TEXT,
            completed_at TEXT,
            video_url TEXT
        )
        """
    )
    exec_vid.execute(
        """
        INSERT INTO upload_queue VALUES
        ('v1', 'Demo Video 1', 'failed', 'Quota exceeded', '2026-11-25T10:00:00Z', '', 'https://youtu.be/abc')
        """
    )
    degraded = inspector.inspect_bot_database(_sample_spec("video_app"), executor_override=exec_vid)
    assert degraded.is_configured is True
    assert degraded.status == HealthStatus.DEGRADED
    assert degraded.total_rows == 1
    assert degraded.storage_bytes > 0
    assert degraded.error_count == 1
    assert len(degraded.issues) == 1
    assert degraded.issues[0].title == "Demo Video 1"
    assert "Quota exceeded" in degraded.issues[0].detail

    # Neuerer erfolgreicher Eintrag -> automatische Erholung auf Online
    exec_vid.execute(
        """
        INSERT INTO upload_queue VALUES
        ('v2', 'Demo Video 2', 'uploaded', '', '2026-11-26T10:00:00Z', '2026-11-26T10:05:00Z', 'https://youtu.be/def')
        """
    )
    recovered = inspector.inspect_bot_database(_sample_spec("video_app"), executor_override=exec_vid)
    assert recovered.status == HealthStatus.ONLINE
    assert recovered.error_count == 0
    assert recovered.issues == ()
    assert recovered.total_rows == 2
    exec_vid.close()

    # 3. Generisches Wächter-Schema mit consecutive_failures ignoriert pausierte Fehler
    exec_rules = SqliteExecutor(":memory:")
    exec_rules.execute(
        """
        CREATE TABLE monitor_rules (
            id TEXT PRIMARY KEY, title TEXT, status TEXT,
            last_error TEXT, consecutive_failures INTEGER, updated_at TEXT
        )
        """
    )
    exec_rules.execute(
        """
        INSERT INTO monitor_rules VALUES
        ('r1', 'Aktive Regel', 'active', '', 0, '2026-11-22T13:30:00Z'),
        ('r2', 'Pausierte Regel', 'paused', 'Alter Timeout', 3, '2026-11-20T10:00:00Z')
        """
    )
    clean_rules = inspector.inspect_bot_database(_sample_spec("monitor_app"), executor_override=exec_rules)
    assert clean_rules.status == HealthStatus.ONLINE
    assert clean_rules.active_count == 1
    assert clean_rules.error_count == 0

    exec_rules.execute(
        "INSERT INTO monitor_rules VALUES ('r3', 'Defekte Regel', 'active', 'HTTP 504 Timeout', 2, '2026-11-22T13:35:00Z')"
    )
    broken_rules = inspector.inspect_bot_database(_sample_spec("monitor_app"), executor_override=exec_rules)
    assert broken_rules.status == HealthStatus.DEGRADED
    assert broken_rules.error_count == 1
    assert broken_rules.issues[0].title == "Defekte Regel"
    assert "HTTP 504 Timeout" in broken_rules.issues[0].detail
    exec_rules.close()


def test_generic_database_inspector_auto_resolves_run_timestamps_and_rowid_fallback() -> None:
    inspector = BotDatabaseInspector()

    # 1. Run-Tabelle mit started_at/finished_at + reason + run_id (z. B. upload_runs)
    exec_runs = SqliteExecutor(":memory:")
    exec_runs.execute(
        """
        CREATE TABLE upload_runs (
            run_id TEXT PRIMARY KEY,
            status TEXT,
            reason TEXT,
            started_at TEXT,
            finished_at TEXT
        )
        """
    )
    exec_runs.execute(
        """
        INSERT INTO upload_runs VALUES
        ('run_001', 'failed', 'YouTube API 503', '2026-12-09T10:00:00Z', '')
        """
    )
    degraded = inspector.inspect_bot_database(_sample_spec("yt_app"), executor_override=exec_runs)
    assert degraded.status == HealthStatus.DEGRADED
    assert degraded.error_count == 1
    assert degraded.issues[0].title == "run_001"
    assert degraded.issues[0].detail == "YouTube API 503"
    assert degraded.issues[0].timestamp == "2026-12-09T10:00:00Z"

    exec_runs.execute(
        """
        INSERT INTO upload_runs VALUES
        ('run_002', 'success', '', '2026-12-09T16:00:00Z', '2026-12-09T16:04:00Z')
        """
    )
    healed = inspector.inspect_bot_database(_sample_spec("yt_app"), executor_override=exec_runs)
    assert healed.status == HealthStatus.ONLINE
    assert healed.error_count == 0
    assert healed.issues == ()
    exec_runs.close()

    # 2. Tabelle ohne erkannte Zeitstempel-Spalte -> Auto-Resolution über SQLite rowid
    exec_no_ts = SqliteExecutor(":memory:")
    exec_no_ts.execute("CREATE TABLE custom_runs (status TEXT, details TEXT)")
    exec_no_ts.execute("INSERT INTO custom_runs VALUES ('failed', 'Temporärer Fehler')")
    first_err = inspector.inspect_bot_database(_sample_spec("no_ts_app"), executor_override=exec_no_ts)
    assert first_err.status == HealthStatus.DEGRADED
    assert first_err.error_count == 1
    assert first_err.issues[0].detail == "Temporärer Fehler"

    exec_no_ts.execute("INSERT INTO custom_runs VALUES ('success', 'OK')")
    rowid_healed = inspector.inspect_bot_database(_sample_spec("no_ts_app"), executor_override=exec_no_ts)
    assert rowid_healed.status == HealthStatus.ONLINE
    assert rowid_healed.error_count == 0
    assert rowid_healed.issues == ()

    exec_no_ts.execute("INSERT INTO custom_runs VALUES ('failed', 'Neuer akuter Fehler')")
    new_err = inspector.inspect_bot_database(_sample_spec("no_ts_app"), executor_override=exec_no_ts)
    assert new_err.status == HealthStatus.DEGRADED
    assert new_err.error_count == 1
    assert new_err.issues[0].detail == "Neuer akuter Fehler"
    exec_no_ts.close()


def test_sql_dashboard_repository_caches_turso_schema_and_recovers_missing_table() -> None:
    from src.domain.exceptions import StorageError
    from src.storage.executor import StatementResult
    from src.storage.repository import _INITIALIZED_BACKENDS, SqlDashboardRepository
    from src.storage.turso_executor import TursoExecutor

    fake_url = "https://cache-unit-test.turso.io/v2/pipeline"
    _INITIALIZED_BACKENDS.discard(f"turso:{fake_url}")

    exec1 = MagicMock(spec=TursoExecutor)
    exec1._pipeline_url = fake_url
    exec1.execute_batch.return_value = []
    repo1 = SqlDashboardRepository(exec1)
    assert exec1.execute_batch.call_count == 1

    exec2 = MagicMock(spec=TursoExecutor)
    exec2._pipeline_url = fake_url
    exec2.execute_batch.return_value = []
    repo2 = SqlDashboardRepository(exec2)
    assert exec2.execute_batch.call_count == 0

    exec2.execute.side_effect = [
        StorageError("Turso SQL-Fehler: no such table: fleet_check_logs"),
        StatementResult(rows=[], affected_rows=0),
    ]
    assert repo2.list_recent_logs(limit=10) == []
    assert exec2.execute_batch.call_count == 1
    assert exec2.execute.call_count == 2

    repo1.close()
    repo2.close()
    _INITIALIZED_BACKENDS.discard(f"turso:{fake_url}")

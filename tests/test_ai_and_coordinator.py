"""Tests für Flotten-Koordinator, Dashboard-Repository und Health-Diagnosen."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.checks.coordinator import FleetCheckCoordinator, derive_overall_health
from src.checks.github_probe import GitHubWorkflowProbe, aggregate_workflow_summaries
from src.config.settings import AppSettings
from src.domain.enums import HealthStatus, WorkflowRunState
from src.domain.models import (
    AppFleetSnapshot,
    DatabaseHealthSummary,
    DatabaseIssue,
    DatabaseTableMetric,
    ManagedAppSpec,
    UrlCheckResult,
    WorkflowRunSummary,
)
from src.storage.repository import SqlDashboardRepository
from src.storage.sqlite_executor import SqliteExecutor


def _make_spec(app_id: str = "app_alpha", title: str = "App Alpha") -> ManagedAppSpec:
    return ManagedAppSpec(
        app_id=app_id,
        title=title,
        streamlit_url=f"https://{app_id.replace('_', '-')}.streamlit.app/",
        github_repo=f"owner/{app_id.replace('_', '-')}",
        primary_workflow="worker.yaml",
    )


def _make_snapshot(
    app_id: str = "app_alpha",
    title: str = "App Alpha",
    url_status: HealthStatus = HealthStatus.ONLINE,
    wf_state: WorkflowRunState = WorkflowRunState.SUCCESS,
    db_status: HealthStatus = HealthStatus.ONLINE,
    db_configured: bool = True,
    with_worker: bool = True,
) -> AppFleetSnapshot:
    spec = _make_spec(app_id, title)
    url_res = UrlCheckResult(
        app_id=app_id,
        target_url=spec.streamlit_url,
        health_endpoint_url=f"{spec.streamlit_url}_stcore/health",
        status=url_status,
        http_status_code=200 if url_status == HealthStatus.ONLINE else 503,
        latency_ms=120,
        is_streamlit_awake=(url_status == HealthStatus.ONLINE),
        health_endpoint_ok=(url_status == HealthStatus.ONLINE),
        message="OK",
        checked_at="2026-11-11T18:00:00+00:00",
    )
    workflows: tuple[WorkflowRunSummary, ...] = (
        (
            WorkflowRunSummary(
                app_id=app_id,
                workflow_file="worker.yaml",
                state=wf_state,
                status_label="Success" if wf_state == WorkflowRunState.SUCCESS else wf_state.value.capitalize(),
                conclusion="success" if wf_state == WorkflowRunState.SUCCESS else "",
                run_url=f"https://github.com/{spec.github_repo}/actions/runs/1",
                branch="main",
                started_at="2026-11-11T07:00:00Z",
                updated_at="2026-11-11T07:02:00Z",
                message="OK",
            ),
        )
        if with_worker
        else ()
    )
    wf_primary = aggregate_workflow_summaries(spec, workflows)
    db_res = DatabaseHealthSummary(
        app_id=app_id,
        backend_label="Turso Cloud" if db_configured else "Keine DB angebunden",
        status=db_status if db_configured else HealthStatus.UNKNOWN,
        latency_ms=45 if db_configured else 0,
        table_metrics=(DatabaseTableMetric("items", 42),) if db_configured else (),
        message="Verbunden" if db_configured else "Keine Datenbank konfiguriert.",
        checked_at="2026-11-11T18:00:00+00:00",
        is_configured=db_configured,
    )
    overall = derive_overall_health(url_res, workflows, db_res)
    return AppFleetSnapshot(
        spec=spec,
        overall_status=overall,
        url_check=url_res,
        workflow_check=wf_primary,
        workflow_checks=workflows,
        db_check=db_res,
        checked_at="2026-11-11T18:00:00+00:00",
    )


def test_dashboard_repository_records_and_lists_snapshots() -> None:
    repo = SqlDashboardRepository(SqliteExecutor(":memory:"))
    snap = _make_snapshot("app_alpha", "App Alpha")
    saved = repo.record_snapshot(snap)
    assert saved.app_id == "app_alpha"
    assert saved.db_total_rows == 42

    logs = repo.list_recent_logs(app_id="app_alpha")
    assert len(logs) == 1
    assert logs[0].overall_status == "online"
    repo.close()


def test_coordinator_discovers_and_checks_dynamic_apps() -> None:
    specs = (
        _make_spec("app_alpha", "App Alpha"),
        _make_spec("app_beta", "App Beta"),
        _make_spec("app_gamma", "App Gamma"),
        _make_spec("app_delta", "App Delta"),
    )
    settings = AppSettings(streamlit_cloud_user="owner")
    mock_discovery = MagicMock()
    mock_discovery.discover_apps.return_value = specs
    mock_url = MagicMock()
    mock_gh = MagicMock()
    mock_db = MagicMock()

    snap = _make_snapshot()
    mock_url.check_app_url.return_value = snap.url_check
    mock_gh.check_app_workflows.return_value = snap.workflow_checks
    mock_db.inspect_bot_database.return_value = snap.db_check

    repo = SqlDashboardRepository(SqliteExecutor(":memory:"))
    coord = FleetCheckCoordinator(
        settings,
        url_probe=mock_url,
        github_probe=mock_gh,
        db_inspector=mock_db,
        discovery=mock_discovery,
    )
    results = coord.check_all_apps(repository=repo)
    assert len(results) == 4
    assert len(repo.list_recent_logs()) == 4

    sleeping_snap = _make_snapshot("app_beta", "App Beta", url_status=HealthStatus.ASLEEP)
    awake_snap = _make_snapshot("app_alpha", "App Alpha", url_status=HealthStatus.ONLINE)
    mock_url.wake_app.return_value = (True, "Wakeup-Signal gesendet (HTTP 204).")
    wake_results = coord.wake_sleeping_apps([awake_snap, sleeping_snap])
    assert len(wake_results) == 1
    assert wake_results[0][0] == sleeping_snap.spec.title
    assert wake_results[0][1] is True
    repo.close()


def test_cli_check_wakes_sleeping_apps_and_dashboard_url() -> None:
    from src.worker.cli_check import run_cli_fleet_check

    sleeping = _make_snapshot("app_alpha", "App Alpha", url_status=HealthStatus.ASLEEP)
    dash_sleeping = sleeping.url_check
    mock_coord = MagicMock()
    mock_coord.check_all_apps.return_value = [sleeping]
    mock_coord.wake_sleeping_apps.return_value = [("App Alpha", True, "HTTP 204")]
    mock_coord.check_dashboard_url.return_value = dash_sleeping
    mock_coord.url_probe.wake_app.return_value = (True, "HTTP 204")

    mock_repo = MagicMock()
    with (
        patch(
            "src.worker.cli_check.load_app_settings",
            return_value=AppSettings(streamlit_app_url="https://my-dashboard.streamlit.app/"),
        ),
        patch("src.worker.cli_check.create_dashboard_repository", return_value=mock_repo),
        patch("src.worker.cli_check.FleetCheckCoordinator", return_value=mock_coord),
    ):
        exit_code = run_cli_fleet_check(wake_sleeping=True)

    assert exit_code == 0
    mock_coord.wake_sleeping_apps.assert_called_once()
    mock_coord.check_dashboard_url.assert_called_once()
    mock_coord.url_probe.wake_app.assert_called_once_with(dash_sleeping.target_url)
    mock_repo.close.assert_called_once()


def test_wake_and_refresh_apps_stops_early_and_refreshes_snapshots() -> None:
    specs = (_make_spec("app_alpha", "App Alpha"), _make_spec("app_beta", "App Beta"))
    settings = AppSettings(managed_apps=specs)
    mock_url = MagicMock()
    mock_gh = MagicMock()
    mock_db = MagicMock()

    online_snap = _make_snapshot("app_alpha", "App Alpha", url_status=HealthStatus.ONLINE)
    asleep_snap = _make_snapshot("app_beta", "App Beta", url_status=HealthStatus.ASLEEP)
    mock_gh.check_app_workflows.return_value = online_snap.workflow_checks
    mock_db.inspect_bot_database.return_value = online_snap.db_check
    mock_url.wake_app.return_value = (True, "Wakeup-Signal gesendet (HTTP 204).")

    poll_calls = 0

    def _check_app_url(spec: ManagedAppSpec) -> UrlCheckResult:
        nonlocal poll_calls
        if spec.app_id == "app_beta":
            poll_calls += 1
            return asleep_snap.url_check if poll_calls == 1 else online_snap.url_check
        return online_snap.url_check

    mock_url.check_app_url.side_effect = _check_app_url
    sleep_calls: list[float] = []

    coord = FleetCheckCoordinator(
        settings,
        url_probe=mock_url,
        github_probe=mock_gh,
        db_inspector=mock_db,
    )
    progress_events: list[tuple[float, str]] = []
    wake_results, updated = coord.wake_and_refresh_apps(
        [online_snap, asleep_snap],
        wait_timeout_seconds=9.0,
        poll_interval_seconds=3.0,
        sleep_fn=sleep_calls.append,
        on_progress=lambda f, m: progress_events.append((f, m)),
    )

    assert len(wake_results) == 1
    assert wake_results[0][0] == asleep_snap.spec.title
    assert sleep_calls == [3.0, 3.0]
    assert len(updated) == 2
    assert all(s.url_check.is_streamlit_awake for s in updated)
    assert progress_events[0][0] <= 0.15
    assert progress_events[-1][0] == 1.0


def test_trigger_specific_workflow_and_quiet_refresh() -> None:
    spec = _make_spec("app_alpha", "App Alpha")
    settings = AppSettings(managed_apps=(spec,))
    mock_url = MagicMock()
    mock_gh = MagicMock(spec=GitHubWorkflowProbe)
    mock_db = MagicMock()

    snap = _make_snapshot("app_alpha", "App Alpha")
    queued_wf = WorkflowRunSummary(
        app_id="app_alpha",
        workflow_file="secondary.yaml",
        state=WorkflowRunState.QUEUED,
        status_label="Queued",
        conclusion="",
        run_url="https://github.com/owner/app-alpha/actions/runs/888",
        branch="main",
        started_at="2026-11-13T13:05:00Z",
        updated_at="2026-11-13T13:05:00Z",
        message="secondary.yaml: Queued",
    )
    mock_url.check_app_url.return_value = snap.url_check
    mock_db.inspect_bot_database.return_value = snap.db_check
    mock_gh.trigger_workflow_dispatch.return_value = "Workflow 'secondary.yaml' gestartet."
    mock_gh.wait_for_triggered_run.return_value = queued_wf
    mock_gh.check_app_workflows.return_value = (queued_wf,)

    coord = FleetCheckCoordinator(
        settings,
        url_probe=mock_url,
        github_probe=mock_gh,
        db_inspector=mock_db,
    )
    msg, refreshed = coord.trigger_and_refresh_worker(
        snap,
        wait_timeout_seconds=4.0,
        poll_interval_seconds=2.0,
        sleep_fn=lambda _: None,
        workflow_file="secondary.yaml",
    )
    assert "secondary.yaml" in msg
    assert refreshed.workflow_check.state == WorkflowRunState.QUEUED
    mock_gh.trigger_workflow_dispatch.assert_called_once_with(
        snap.spec, workflow_file="secondary.yaml"
    )
    mock_gh.wait_for_triggered_run.assert_called_once()

    mock_gh.has_token = False
    mock_gh.check_app_workflows.reset_mock()
    quiet_res = coord.refresh_quiet_all([snap])
    assert len(quiet_res) == 1
    assert quiet_res[0].effective_workflows == snap.effective_workflows
    mock_gh.check_app_workflows.assert_not_called()


def test_refresh_quiet_all_with_token_skips_discovery_and_refreshes_known_specs() -> None:
    snap = _make_snapshot("app_alpha", "App Alpha")
    settings = AppSettings(streamlit_cloud_user="demo-user")
    mock_url = MagicMock()
    mock_gh = MagicMock()
    mock_db = MagicMock()
    mock_discovery = MagicMock()
    mock_url.check_app_url.return_value = snap.url_check
    mock_gh.has_token = True
    mock_gh.check_app_workflows.return_value = snap.effective_workflows
    mock_db.inspect_bot_database.return_value = snap.db_check

    coord = FleetCheckCoordinator(
        settings,
        url_probe=mock_url,
        github_probe=mock_gh,
        db_inspector=mock_db,
        discovery=mock_discovery,
    )
    quiet_res = coord.refresh_quiet_all([snap])
    assert len(quiet_res) == 1
    assert quiet_res[0].spec.app_id == "app_alpha"
    mock_discovery.discover_apps.assert_not_called()
    mock_url.check_app_url.assert_called_once_with(snap.spec)
    mock_gh.check_app_workflows.assert_called_once_with(snap.spec)
    mock_db.inspect_bot_database.assert_called_once_with(snap.spec)


def test_health_diagnostics_breakdown_and_optional_components() -> None:
    from src.checks.diagnostics import (
        collect_health_diagnostics,
        format_degraded_cause_short,
        get_issue_diagnostics,
    )

    # Reine Web-App ohne DB & ohne Worker -> Online ohne Warnungen
    web_only = _make_snapshot("web_only", "Web Only", db_configured=False, with_worker=False)
    assert web_only.overall_status == HealthStatus.ONLINE
    assert get_issue_diagnostics(web_only) == []
    assert format_degraded_cause_short(web_only) == ""
    assert [d.component for d in collect_health_diagnostics(web_only.url_check, web_only.effective_workflows, web_only.db_check)] == ["Web-App"]

    # Komplette App mit DB- & Worker-Fehler
    base = _make_snapshot("app_alpha", "App Alpha")
    issue = DatabaseIssue(
        source="Monitor Rules",
        title="Beispiel-Regel",
        status="error (3× fehlgeschlagen)",
        detail="HTTP 504 Timeout",
        timestamp="2026-11-22T13:31:00Z",
    )
    degraded_db = DatabaseHealthSummary(
        app_id="app_alpha",
        backend_label="Turso Cloud (demo)",
        status=HealthStatus.DEGRADED,
        latency_ms=420,
        table_metrics=(DatabaseTableMetric("monitor_rules", 3),),
        active_count=2,
        error_count=1,
        message="DB erreichbar — 1 Fehler in App-Daten",
        checked_at="2026-11-22T13:35:00+00:00",
        issues=(issue,),
        is_configured=True,
    )
    failed_wf = WorkflowRunSummary(
        app_id="app_alpha",
        workflow_file="worker.yaml",
        state=WorkflowRunState.FAILURE,
        status_label="Failed",
        conclusion="failure",
        run_url="https://github.com/owner/app-alpha/actions/runs/1",
        branch="main",
        started_at="2026-11-22T14:00:00Z",
        updated_at="2026-11-22T14:01:00Z",
        message="ModuleNotFoundError",
    )
    combined_snap = AppFleetSnapshot(
        spec=base.spec,
        overall_status=derive_overall_health(base.url_check, (failed_wf,), degraded_db),
        url_check=base.url_check,
        workflow_check=failed_wf,
        workflow_checks=(failed_wf,),
        db_check=degraded_db,
        checked_at="2026-11-22T14:02:00+00:00",
    )
    assert combined_snap.overall_status == HealthStatus.DEGRADED
    assert format_degraded_cause_short(combined_snap) == "Worker: Failed · DB: 1 Fehler"
    assert len(get_issue_diagnostics(combined_snap)) == 2

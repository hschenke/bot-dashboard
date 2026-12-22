"""Tests für die mobile-first Dashboard-Übersicht, App-Karten, Expander & DB-Ansicht."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from src.checks.coordinator import FleetCheckCoordinator
from src.checks.github_probe import aggregate_workflow_summaries
from src.domain.enums import AuthRole, HealthStatus, WorkflowRunState
from src.domain.models import (
    AppFleetSnapshot,
    DatabaseHealthSummary,
    DatabaseIssue,
    DatabaseTableMetric,
    ManagedAppSpec,
    UrlCheckResult,
    WorkflowRunSummary,
)
from src.ui.views.overview_view import render_overview_view


def _create_mock_snapshot(
    app_id: str = "demo_app",
    title: str = "Demo App",
    *,
    url_status: HealthStatus = HealthStatus.ONLINE,
    workflows: tuple[WorkflowRunSummary, ...] | None = None,
    db_configured: bool = True,
    db_status: HealthStatus = HealthStatus.ONLINE,
    db_issues: tuple[DatabaseIssue, ...] = (),
) -> AppFleetSnapshot:
    spec = ManagedAppSpec(
        app_id=app_id,
        title=title,
        streamlit_url=f"https://{app_id.replace('_', '-')}.streamlit.app/",
        github_repo=f"owner/{app_id.replace('_', '-')}",
        primary_workflow="daily_job.yaml",
    )
    url_res = UrlCheckResult(
        app_id=app_id,
        target_url=spec.streamlit_url,
        health_endpoint_url=f"{spec.streamlit_url}_stcore/health",
        status=url_status,
        http_status_code=200,
        latency_ms=85,
        is_streamlit_awake=(url_status == HealthStatus.ONLINE),
        health_endpoint_ok=(url_status == HealthStatus.ONLINE),
        message="OK" if url_status == HealthStatus.ONLINE else "Sleeping",
        checked_at="2026-11-12T10:00:00+00:00",
    )
    wf_list = (
        (
            WorkflowRunSummary(
                app_id=app_id,
                workflow_file="daily_job.yaml",
                state=WorkflowRunState.SUCCESS,
                status_label="Success",
                conclusion="success",
                run_url=f"https://github.com/{spec.github_repo}/actions/runs/123",
                branch="main",
                started_at="2026-11-12T07:00:00Z",
                updated_at="2026-11-12T07:05:00Z",
                message="OK",
            ),
        )
        if workflows is None
        else workflows
    )
    wf_primary = aggregate_workflow_summaries(spec, wf_list)
    db_res = DatabaseHealthSummary(
        app_id=app_id,
        backend_label="Turso Cloud" if db_configured else "Keine DB angebunden",
        status=db_status if db_configured else HealthStatus.UNKNOWN,
        latency_ms=40 if db_configured else 0,
        table_metrics=(DatabaseTableMetric("items", 120),) if db_configured else (),
        error_count=len(db_issues),
        issues=db_issues,
        message="Verbunden" if db_configured else "Keine Datenbank konfiguriert.",
        checked_at="2026-11-12T10:00:00+00:00",
        is_configured=db_configured,
    )
    overall = (
        HealthStatus.ASLEEP
        if url_status == HealthStatus.ASLEEP
        else (
            HealthStatus.DEGRADED
            if (db_configured and db_status == HealthStatus.DEGRADED)
            or any(w.state == WorkflowRunState.FAILURE for w in wf_list)
            else url_status
        )
    )
    return AppFleetSnapshot(
        spec=spec,
        overall_status=overall,
        url_check=url_res,
        workflow_check=wf_primary,
        workflow_checks=wf_list,
        db_check=db_res,
        checked_at="2026-11-12T10:00:00+00:00",
    )


class _DummyContext(MagicMock):
    def __enter__(self) -> _DummyContext:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> bool:
        return False


def _fake_columns(spec: Any, **kwargs: Any) -> list[_DummyContext]:
    count = spec if isinstance(spec, int) else len(spec)
    return [_DummyContext() for _ in range(count)]


class _RerunCalled(Exception):
    pass


def test_format_iso_timestamp_and_workflow_file_url() -> None:
    from src.ui.formatters import (
        build_turso_dashboard_url,
        build_workflow_file_url,
        format_iso_timestamp,
        format_storage_size,
    )

    assert format_iso_timestamp("2026-11-12T07:05:00Z") == "12.11.2026 - 07:05"
    assert format_iso_timestamp("2026-11-12T10:30:00+00:00") == "12.11.2026 - 10:30"
    assert format_iso_timestamp("") == "–"
    assert format_iso_timestamp(None) == "–"

    assert format_storage_size(None) == "–"
    assert format_storage_size(0) == "–"
    assert format_storage_size(512) == "512 B"
    assert format_storage_size(2048) == "2.0 KB"
    assert format_storage_size(262144) == "256.0 KB"
    assert format_storage_size(2 * 1024 * 1024) == "2.00 MB"
    assert format_storage_size(3 * 1024 * 1024 * 1024) == "3.00 GB"

    assert (
        build_turso_dashboard_url("libsql://alert-bot-hschenke.aws-eu-west-1.turso.io")
        == "https://app.turso.tech/hschenke/databases/alert-bot"
    )
    assert (
        build_turso_dashboard_url(
            "https://my-app-my-org.turso.io",
            org_hint="my-org",
        )
        == "https://app.turso.tech/my-org/databases/my-app"
    )
    assert build_turso_dashboard_url("https://example.com/db") == "#"
    assert build_turso_dashboard_url("") == "#"

    assert (
        build_workflow_file_url("https://github.com/owner/demo-app", "daily_job.yaml", "main")
        == "https://github.com/owner/demo-app/blob/main/.github/workflows/daily_job.yaml"
    )
    assert build_workflow_file_url("https://github.com/owner/demo-app", "../bad.yaml") == "#"
    assert build_workflow_file_url("javascript:alert(1)", "daily_job.yaml") == "#"


@patch("streamlit.columns", side_effect=_fake_columns)
@patch("streamlit.container", return_value=_DummyContext())
@patch("streamlit.expander", return_value=_DummyContext())
@patch("streamlit.title")
@patch("streamlit.metric")
@patch("streamlit.table")
@patch("streamlit.caption")
@patch("streamlit.markdown")
@patch("streamlit.link_button")
@patch("streamlit.button", return_value=False)
def test_overview_removes_kpis_and_health_table_and_renders_launch_button_and_expander(
    mock_btn: MagicMock,
    mock_link: MagicMock,
    mock_md: MagicMock,
    mock_cap: MagicMock,
    mock_table: MagicMock,
    mock_metric: MagicMock,
    mock_title: MagicMock,
    mock_expander: MagicMock,
    mock_container: MagicMock,
    mock_cols: MagicMock,
) -> None:
    snapshot = _create_mock_snapshot("demo_app", "Demo App")
    coordinator = MagicMock(spec=FleetCheckCoordinator)
    repository = MagicMock()

    render_overview_view([snapshot], coordinator, repository, role=AuthRole.ADMIN)

    mock_title.assert_called_once_with("Holli Dashboard")
    # Keine KPI-Boxen und keine Health-Tabelle mehr auf der Startseite
    mock_metric.assert_not_called()
    mock_table.assert_not_called()

    # Kompakter Launch-Button öffnet App im neuen Tab, valides HTML5 (kein <div> in <a>) & Basic Facts nebeneinander
    md_calls = [str(call.args[0]) for call in mock_md.call_args_list]
    launch_html = next(m for m in md_calls if "app-launch-btn" in m)
    assert launch_html.startswith('<div class="app-launch-wrap"><a ')
    assert "<div" not in launch_html.split("<a ", 1)[1]
    assert 'href="https://demo-app.streamlit.app/"' in launch_html
    assert 'target="_blank"' in launch_html
    assert "Demo App" in launch_html
    assert "✅ Awake" in launch_html
    assert "Worker: 🟢 Success" in launch_html
    assert "DB: 🟢 Online" in launch_html

    # Expander direkt darunter, standardmäßig zugeklappt & OHNE "Web-App öffnen"
    assert mock_expander.call_args.args[0] == "⚙️ Details & Aktionen"
    assert mock_expander.call_args.kwargs["expanded"] is False
    link_labels = [call.args[0] for call in mock_link.call_args_list]
    assert "📋 Action Log" in link_labels
    assert not any("Web-App öffnen" in lbl for lbl in link_labels)

    btn_labels = [call.args[0] for call in mock_btn.call_args_list]
    assert "⚡ Check All" in btn_labels
    assert "☀️ Wake All" in btn_labels
    assert "🔄 App prüfen" in btn_labels
    assert "▶️ Worker starten" in btn_labels


@pytest.mark.parametrize("trigger_label", ["⚡ Check All", "☀️ Wake All"])
def test_check_all_and_wake_all_buttons_run_task_overlay_outside_columns(
    trigger_label: str,
) -> None:
    from src.ui.task_overlay import INSTANT_OVERLAY_HTML

    assert "st-key-overview_top_btn_" in INSTANT_OVERLAY_HTML
    assert "st-key-ai_top_btn_" in INSTANT_OVERLAY_HTML

    awake_snap = _create_mock_snapshot("demo_app", "Demo App", url_status=HealthStatus.ONLINE)
    sleeping_snap = _create_mock_snapshot("demo_app", "Demo App", url_status=HealthStatus.ASLEEP)

    session_state: dict[str, Any] = {"fleet_snapshots": [sleeping_snap]}
    coordinator = MagicMock(spec=FleetCheckCoordinator)
    coordinator.check_all_apps.return_value = [awake_snap]
    coordinator.wake_and_refresh_apps.return_value = ([("Demo App", True, "HTTP 204")], [awake_snap])
    repository = MagicMock()

    col_depth = {"current": 0, "max": 0}
    spinner_depths: list[int] = []
    overlay_keys: list[str] = []
    md_calls: list[str] = []
    empty_clears = {"count": 0}

    class _TrackedCol:
        def __enter__(self) -> _TrackedCol:
            col_depth["current"] += 1
            col_depth["max"] = max(col_depth["max"], col_depth["current"])
            return self

        def __exit__(self, *args: object) -> bool:
            col_depth["current"] -= 1
            return False

    class _TrackedSpinner:
        def __enter__(self) -> _TrackedSpinner:
            spinner_depths.append(col_depth["current"])
            return self

        def __exit__(self, *args: object) -> bool:
            return False

    class _TrackedEmpty:
        def markdown(self, text: str, **_kw: object) -> None:
            md_calls.append(str(text))

        def info(self, *_a: object, **_kw: object) -> None:
            return None

        def container(self, **kwargs: Any) -> _DummyContext:
            if "key" in kwargs:
                overlay_keys.append(str(kwargs["key"]))
            return _DummyContext()

        def empty(self) -> None:
            empty_clears["count"] += 1

    def _tracked_cols(spec: Any, **kwargs: Any) -> list[_TrackedCol]:
        count = spec if isinstance(spec, int) else len(spec)
        return [_TrackedCol() for _ in range(count)]

    def _tracked_container(**kwargs: Any) -> _DummyContext:
        if "key" in kwargs:
            overlay_keys.append(str(kwargs["key"]))
        return _DummyContext()

    with (
        patch("streamlit.session_state", session_state),
        patch("streamlit.columns", side_effect=_tracked_cols),
        patch("streamlit.container", side_effect=_tracked_container),
        patch("streamlit.empty", side_effect=lambda: _TrackedEmpty()),
        patch("streamlit.markdown", side_effect=lambda text, **kw: md_calls.append(str(text))),
        patch("streamlit.spinner", return_value=_TrackedSpinner()),
        patch("streamlit.title"),
        patch("streamlit.button", side_effect=lambda label, **kwargs: label == trigger_label),
        patch("streamlit.rerun", side_effect=_RerunCalled),
        pytest.raises(_RerunCalled),
    ):
        render_overview_view([sleeping_snap], coordinator, repository, role=AuthRole.ADMIN)

    if trigger_label == "⚡ Check All":
        coordinator.check_all_apps.assert_called_once_with(repository=repository)
    else:
        coordinator.wake_and_refresh_apps.assert_called_once()
    assert col_depth == {"current": 0, "max": 1}
    assert spinner_depths == [0]
    assert "overview_kpi_row" not in overlay_keys
    assert "overview_action_row" in overlay_keys
    assert "ai_task_overlay" in overlay_keys
    assert empty_clears["count"] >= 2


def test_wake_all_releases_background_overlay_on_error() -> None:
    from src.ui.views.overview_actions import run_wake_all_action

    snap = _create_mock_snapshot()
    session_state: dict[str, Any] = {"fleet_snapshots": [snap]}
    coordinator = MagicMock(spec=FleetCheckCoordinator)
    coordinator.wake_and_refresh_apps.side_effect = RuntimeError("Streamlit Cloud timeout")
    repository = MagicMock()
    cleared_slots: list[str] = []

    class _Slot:
        def __init__(self, idx: int) -> None:
            self._idx = idx

        def markdown(self, *_a: object, **_kw: object) -> None:
            return None

        def info(self, *_a: object, **_kw: object) -> None:
            return None

        def container(self, **_kw: object) -> _DummyContext:
            return _DummyContext()

        def empty(self) -> None:
            cleared_slots.append(f"slot_{self._idx}")

    slot_counter = {"n": 0}

    def _make_slot() -> _Slot:
        slot_counter["n"] += 1
        return _Slot(slot_counter["n"])

    with (
        patch("streamlit.session_state", session_state),
        patch("streamlit.empty", side_effect=_make_slot),
        patch("streamlit.spinner", return_value=_DummyContext()),
        patch("streamlit.progress", return_value=MagicMock()),
        patch("streamlit.markdown"),
        patch("streamlit.rerun", side_effect=_RerunCalled),
        pytest.raises(_RerunCalled),
    ):
        run_wake_all_action([snap], coordinator, repository)

    assert len(cleared_slots) >= 2
    assert session_state["overview_feedback"]["level"] == "error"
    assert "Streamlit Cloud timeout" in session_state["overview_feedback"]["message"]


def test_poll_live_updates_detects_multi_workflow_completion_and_db_change() -> None:
    from src.ui.views.live_poller import poll_live_updates, snapshot_fingerprint

    done_snap = _create_mock_snapshot("demo_app", "Demo App")
    queued_wf = WorkflowRunSummary(
        app_id="demo_app",
        workflow_file="daily_job.yaml",
        state=WorkflowRunState.QUEUED,
        status_label="Queued",
        conclusion="",
        run_url="https://github.com/owner/demo-app/actions/runs/777",
        branch="main",
        started_at="2026-11-13T13:00:00Z",
        updated_at="2026-11-13T13:00:00Z",
        message="daily_job.yaml: Queued",
    )
    queued_snap = _create_mock_snapshot("demo_app", "Demo App", workflows=(queued_wf,))
    assert snapshot_fingerprint(queued_snap) != snapshot_fingerprint(done_snap)

    session_state: dict[str, Any] = {
        "fleet_snapshots": [queued_snap],
        "overview_feedback": {
            "level": "success",
            "message": "Demo App: Worker [⏳ Queued](...) · Live-Update aktiv.",
            "wake_titles": [],
            "worker_titles": ["Demo App"],
            "worker_file": "daily_job.yaml",
        },
    }
    coordinator = MagicMock(spec=FleetCheckCoordinator)
    coordinator.check_single_app.return_value = queued_snap

    with patch("streamlit.session_state", session_state):
        assert poll_live_updates(coordinator, fast_only=True) is False

    coordinator.check_single_app.return_value = done_snap
    with patch("streamlit.session_state", session_state):
        assert poll_live_updates(coordinator, fast_only=True) is True

    assert session_state["fleet_snapshots"] == [done_snap]
    assert session_state["overview_feedback"]["worker_titles"] == []
    assert "[🟢 Success](" in session_state["overview_feedback"]["message"]


def test_apptest_mobile_first_overview_multi_workflow_and_db_view() -> None:
    from src.ui.styles import _STATIC_CSS
    from streamlit.testing.v1 import AppTest

    assert ".app-launch-btn" in _STATIC_CSS
    assert ".st-key-overview_action_row" in _STATIC_CSS
    assert ".st-key-overview_kpi_row" not in _STATIC_CSS

    def _app() -> None:
        from unittest.mock import MagicMock

        import streamlit as st
        from src.checks.coordinator import FleetCheckCoordinator
        from src.checks.github_probe import aggregate_workflow_summaries
        from src.domain.enums import AuthRole, HealthStatus, WorkflowRunState
        from src.domain.models import (
            AppFleetSnapshot,
            DatabaseHealthSummary,
            DatabaseIssue,
            DatabaseTableMetric,
            ManagedAppSpec,
            UrlCheckResult,
            WorkflowRunSummary,
        )
        from src.ui.views.db_view import render_db_view
        from src.ui.views.overview_view import render_overview_view

        spec_multi = ManagedAppSpec(
            app_id="multi_app",
            title="Multi Workflow App",
            streamlit_url="https://multi-app.streamlit.app/",
            github_repo="owner/multi-app",
            turso_url="libsql://multi-app-owner.aws-eu-west-1.turso.io",
        )
        wf1 = WorkflowRunSummary(
            app_id="multi_app",
            workflow_file="daily_job.yaml",
            state=WorkflowRunState.SUCCESS,
            status_label="Success",
            conclusion="success",
            run_url="https://github.com/owner/multi-app/actions/runs/1",
            branch="main",
            started_at="2026-11-22T06:00:00Z",
            updated_at="2026-11-22T06:02:00Z",
            message="Success",
        )
        wf2 = WorkflowRunSummary(
            app_id="multi_app",
            workflow_file="sync_feed.yaml",
            state=WorkflowRunState.QUEUED,
            status_label="Queued",
            conclusion="",
            run_url="https://github.com/owner/multi-app/actions/runs/2",
            branch="main",
            started_at="2026-11-22T07:00:00Z",
            updated_at="2026-11-22T07:00:00Z",
            message="Queued",
        )
        snap_multi = AppFleetSnapshot(
            spec=spec_multi,
            overall_status=HealthStatus.DEGRADED,
            url_check=UrlCheckResult(
                app_id="multi_app",
                target_url=spec_multi.streamlit_url,
                health_endpoint_url=f"{spec_multi.streamlit_url}_stcore/health",
                status=HealthStatus.ONLINE,
                http_status_code=200,
                latency_ms=95,
                is_streamlit_awake=True,
                health_endpoint_ok=True,
                message="OK",
                checked_at="2026-11-22T07:01:00+00:00",
            ),
            workflow_check=aggregate_workflow_summaries(spec_multi, (wf1, wf2)),
            workflow_checks=(wf1, wf2),
            db_check=DatabaseHealthSummary(
                app_id="multi_app",
                backend_label="Turso Cloud",
                status=HealthStatus.DEGRADED,
                latency_ms=110,
                table_metrics=(DatabaseTableMetric("jobs", 5),),
                active_count=1,
                error_count=1,
                issues=(
                    DatabaseIssue(
                        source="Jobs",
                        title="Sync Task",
                        status="failed",
                        detail="HTTP 504 Timeout",
                        timestamp="2026-11-22T07:00:00Z",
                    ),
                ),
                message="1 Fehler",
                checked_at="2026-11-22T07:01:00+00:00",
                is_configured=True,
                storage_bytes=262144,
            ),
            checked_at="2026-11-22T07:01:00+00:00",
        )

        spec_simple = ManagedAppSpec(
            app_id="simple_app",
            title="Simple Sleeping App",
            streamlit_url="https://simple-app.streamlit.app/",
            github_repo="owner/simple-app",
        )
        snap_simple = AppFleetSnapshot(
            spec=spec_simple,
            overall_status=HealthStatus.ASLEEP,
            url_check=UrlCheckResult(
                app_id="simple_app",
                target_url=spec_simple.streamlit_url,
                health_endpoint_url=f"{spec_simple.streamlit_url}_stcore/health",
                status=HealthStatus.ASLEEP,
                http_status_code=200,
                latency_ms=130,
                is_streamlit_awake=False,
                health_endpoint_ok=False,
                message="Sleeping",
                checked_at="2026-11-22T07:01:00+00:00",
            ),
            workflow_check=aggregate_workflow_summaries(spec_simple, ()),
            workflow_checks=(),
            db_check=DatabaseHealthSummary(
                app_id="simple_app",
                backend_label="Keine DB angebunden",
                status=HealthStatus.UNKNOWN,
                latency_ms=0,
                message="Keine DB",
                checked_at="2026-11-22T07:01:00+00:00",
                is_configured=False,
            ),
            checked_at="2026-11-22T07:01:00+00:00",
        )

        snapshots = [snap_multi, snap_simple]
        st.session_state["fleet_snapshots"] = snapshots
        coord = MagicMock(spec=FleetCheckCoordinator)
        repo = MagicMock()
        render_overview_view(snapshots, coord, repo, role=AuthRole.ADMIN)
        render_db_view(snapshots, coordinator=coord, repository=repo)

    at = AppTest.from_function(_app).run(timeout=15)
    assert not at.exception

    # Keine Overview-KPI-Boxen und keine Pool-KPI-Boxen (nur 4 DB-Tab-Metriken von Multi Workflow App)
    metric_labels = [m.label for m in at.metric]
    assert "Apps Online" not in metric_labels
    assert "Apps Awake" not in metric_labels
    assert "DBs Online" not in metric_labels
    assert "Turso DBs" not in metric_labels
    assert metric_labels == [
        "DB Status",
        "Total Rows",
        "Active Items",
        "Storage",
    ]
    assert at.metric[3].value == "256.0 KB"

    # Keine Health-Tabelle auf der Startseite (nur 1 Tabelle: Turso-DB-Übersicht)
    assert len(at.table) == 1
    db_table_df = at.table[0].value
    assert list(db_table_df["App"]) == ["Multi Workflow App"]
    assert "Backend" not in db_table_df.columns
    assert "Verbindung" not in db_table_df.columns
    assert "Latenz (ms)" not in db_table_df.columns
    assert list(db_table_df.columns) == [
        "App",
        "Status",
        "Tables",
        "Rows",
        "Active",
        "Issues",
        "Storage",
        "Turso",
    ]
    assert list(db_table_df["Storage"]) == ["256.0 KB"]
    assert list(db_table_df["Turso"]) == ["[Open ↗](https://app.turso.tech/owner/databases/multi-app)"]

    captions = [c.value for c in at.caption]
    assert all("Backend:" not in c for c in captions)
    assert any("https://app.turso.tech/owner/databases/multi-app" in c for c in captions)

    # 2 eingeklappte App-Expander + 1 eingeklappter Storage-Limit-Expander
    assert len(at.expander) == 3
    app_expanders = [e for e in at.expander if e.label == "⚙️ Details & Aktionen"]
    storage_expanders = [e for e in at.expander if e.label == "🛡️ Storage Limit & Alerts"]
    assert len(app_expanders) == 2
    assert len(storage_expanders) == 1
    assert all(exp.proto.expanded is False for exp in at.expander)

    # Launch-Buttons im HTML mit target="_blank" und Basic Facts
    markdowns = [m.value for m in at.markdown]
    assert any(
        "app-launch-btn" in m and "Multi Workflow App" in m and 'target="_blank"' in m
        for m in markdowns
    )
    assert any(
        "app-launch-btn" in m and "Simple Sleeping App" in m and "🌙 Sleeping" in m
        for m in markdowns
    )

    # Multi-Workflow-Dropdown vorhanden (nur für die App mit 2 Workflows!)
    wf_selects = [s for s in at.selectbox if s.key == "wf_select_multi_app"]
    assert len(wf_selects) == 1
    assert list(wf_selects[0].options) == ["daily_job.yaml", "sync_feed.yaml"]

    # Top-Buttons: Check All & Wake All (aktiv wegen schlafender App)
    check_btn = next(b for b in at.button if b.label == "⚡ Check All")
    wake_btn = next(b for b in at.button if b.label == "☀️ Wake All")
    assert wake_btn.disabled is False
    assert "overview_top_btn_check_all" in check_btn.proto.id
    assert "overview_top_btn_wake_all" in wake_btn.proto.id

    # Keine "Web-App öffnen"-Buttons im Expander
    assert not any("Web-App öffnen" in b.label for b in at.button)


def test_overview_feedback_uses_toast_for_routine_success_and_dismissible_banner_for_pending_or_warnings() -> None:
    from streamlit.testing.v1 import AppTest

    def _app() -> None:
        from src.ui.views.overview_feedback import render_feedback_banner

        render_feedback_banner()

    # 1. Abgeschlossene Routine-Meldung ("Online & Awake") -> kurzes Toast-Popup, KEIN Dauer-Banner
    at = AppTest.from_function(_app)
    at.session_state["overview_feedback"] = {
        "level": "success",
        "message": "Online & Awake: Alert Bot, Research Bot, YouTube Upload Bot.",
        "wake_titles": [],
        "worker_titles": [],
    }
    at = at.run()
    assert not at.exception
    assert any("Online & Awake: Alert Bot" in t.value for t in at.toast)
    assert len(at.success) == 0
    assert "overview_feedback" not in at.session_state

    # 2. Laufendes Live-Update ("Booting") -> wegklickbares Banner (✕), Polling-Liste bleibt intakt
    at.session_state["overview_feedback"] = {
        "level": "success",
        "message": "Wakeup gesendet (HTTP 204): Alert Bot startet (Live-Update aktiv).",
        "wake_titles": ["Alert Bot"],
        "worker_titles": [],
    }
    at = at.run()
    assert not at.exception
    assert len(at.success) == 1
    dismiss_btn = next(b for b in at.button if b.key == "dismiss_btn_overview_feedback")
    at = dismiss_btn.click().run()
    assert not at.exception
    assert len(at.success) == 0
    assert at.session_state["overview_feedback"]["dismissed"] is True
    assert at.session_state["overview_feedback"]["wake_titles"] == ["Alert Bot"]

    # 3. Fehler-/Warn-Meldung -> wegklickbares Banner (✕) entfernt State vollständig
    at.session_state["overview_feedback"] = {
        "level": "warning",
        "message": "Failed: Alert Bot (Timeout).",
        "wake_titles": [],
        "worker_titles": [],
    }
    at = at.run()
    assert not at.exception
    assert len(at.warning) == 1
    dismiss_warn = next(b for b in at.button if b.key == "dismiss_btn_overview_feedback")
    at = dismiss_warn.click().run()
    assert not at.exception
    assert len(at.warning) == 0
    assert "overview_feedback" not in at.session_state


def test_freshness_formatters_cover_fresh_syncing_stale_and_missing() -> None:
    from datetime import UTC, datetime, timedelta

    from src.ui.formatters import (
        format_freshness_caption,
        format_relative_age,
        latest_snapshot_checked_at,
        parse_iso_timestamp,
    )

    now = datetime(2026, 12, 3, 17, 0, tzinfo=UTC)
    assert parse_iso_timestamp(None) is None
    assert parse_iso_timestamp("ungueltig") is None
    assert parse_iso_timestamp("2026-12-03T16:56:00Z") == datetime(2026, 12, 3, 16, 56, tzinfo=UTC)

    assert format_relative_age(None, now=now) == "–"
    assert format_relative_age(now - timedelta(seconds=25), now=now) == "gerade eben"
    assert format_relative_age(now - timedelta(minutes=4), now=now) == "vor 4 Min"
    assert format_relative_age(now - timedelta(hours=2), now=now) == "vor 2 Std"
    assert format_relative_age(now - timedelta(days=3), now=now) == "vor 3 T"

    assert format_freshness_caption(None, now=now) == "🕒 Stand: –"
    assert format_freshness_caption(None, is_revalidating=True, now=now) == "🔄 Syncing…"
    assert format_freshness_caption("2026-12-03T16:56:00Z", now=now) == "🕒 Stand: 16:56 (vor 4 Min)"
    assert (
        format_freshness_caption("2026-12-03T16:52:00Z", is_revalidating=True, now=now)
        == "🔄 Stand: 16:52 (vor 8 Min) · Syncing…"
    )
    assert (
        format_freshness_caption("2026-12-03T16:40:00Z", now=now)
        == "⚠️ Stale · Stand: 16:40 (vor 20 Min)"
    )

    older = _create_mock_snapshot("app_a", "App A")
    newer = _create_mock_snapshot("app_b", "App B")
    newer_updated = AppFleetSnapshot(
        spec=newer.spec,
        overall_status=newer.overall_status,
        url_check=newer.url_check,
        workflow_check=newer.workflow_check,
        workflow_checks=newer.workflow_checks,
        db_check=newer.db_check,
        checked_at="2026-12-03T16:58:00Z",
    )
    assert latest_snapshot_checked_at([older, newer_updated]) == datetime(
        2026, 12, 3, 16, 58, tzinfo=UTC
    )


def test_fleet_cache_ttl_and_deduplicated_background_revalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from src.config.settings import AppSettings
    from src.ui.fleet_cache import (
        build_fleet_cache_key,
        clear_fleet_cache,
        get_cached_fleet_by_key,
        get_cached_fleet_with_status,
        is_cache_entry_expired,
        is_revalidating,
        set_cached_fleet,
        trigger_background_revalidation,
    )

    clear_fleet_cache()
    try:
        settings = AppSettings(sqlite_path="data/test_cache.db")
        cache_key = build_fleet_cache_key(settings)
        assert cache_key is not None

        snap_old = _create_mock_snapshot("demo_app", "Demo App", url_status=HealthStatus.ASLEEP)
        snap_new = _create_mock_snapshot("demo_app", "Demo App", url_status=HealthStatus.ONLINE)

        now_holder = {"t": 100.0}
        monkeypatch.setattr("src.ui.fleet_cache.time.monotonic", lambda: now_holder["t"])

        set_cached_fleet(settings, [snap_old], cache_key=cache_key)
        entry = get_cached_fleet_by_key(cache_key)
        assert entry is not None
        assert is_cache_entry_expired(entry, ttl_seconds=300.0) is False

        now_holder["t"] = 405.0
        cached_status = get_cached_fleet_with_status(settings, ttl_seconds=300.0)
        assert cached_status is not None
        snaps_out, _, expired, _ = cached_status
        assert expired is True
        assert snaps_out[0].url_check.status == HealthStatus.ASLEEP

        started_evt = threading.Event()
        release_evt = threading.Event()
        calls = {"count": 0}

        def _refresh_fn(_current: list[AppFleetSnapshot]) -> list[AppFleetSnapshot]:
            calls["count"] += 1
            started_evt.set()
            release_evt.wait(timeout=2.0)
            return [snap_new]

        assert trigger_background_revalidation(cache_key, [snap_old], _refresh_fn) is True
        assert started_evt.wait(timeout=2.0)
        assert is_revalidating(cache_key) is True
        # Deduplizierung: zweiter Aufruf während laufender Revalidierung startet keinen Thread
        assert trigger_background_revalidation(cache_key, [snap_old], _refresh_fn) is False

        release_evt.set()
        deadline = threading.Event()
        for _ in range(100):
            if not is_revalidating(cache_key):
                break
            deadline.wait(0.02)

        assert calls["count"] == 1
        assert is_revalidating(cache_key) is False
        updated_entry = get_cached_fleet_by_key(cache_key)
        assert updated_entry is not None
        assert updated_entry.snapshots[0].url_check.status == HealthStatus.ONLINE

        # Fehler im Worker darf den Lock nicht dauerhaft blockieren
        err_done = threading.Event()

        def _failing_refresh(_current: list[AppFleetSnapshot]) -> list[AppFleetSnapshot]:
            try:
                raise RuntimeError("transient network error")
            finally:
                err_done.set()

        assert trigger_background_revalidation(cache_key, [snap_new], _failing_refresh) is True
        assert err_done.wait(timeout=2.0)
        for _ in range(100):
            if not is_revalidating(cache_key):
                break
            deadline.wait(0.02)
        assert is_revalidating(cache_key) is False
    finally:
        clear_fleet_cache()


def test_ensure_initial_snapshots_uses_swr_on_expired_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.config.settings import AppSettings
    from src.ui.app import _ensure_initial_snapshots
    from src.ui.fleet_cache import build_fleet_cache_key, clear_fleet_cache, set_cached_fleet

    clear_fleet_cache()
    try:
        settings = AppSettings(sqlite_path="data/test_swr.db")
        cache_key = build_fleet_cache_key(settings)
        snap = _create_mock_snapshot("demo_app", "Demo App")

        now_holder = {"t": 10.0}
        monkeypatch.setattr("src.ui.fleet_cache.time.monotonic", lambda: now_holder["t"])
        set_cached_fleet(settings, [snap], cache_key=cache_key)
        now_holder["t"] = 500.0

        fake_state: dict[str, Any] = {}
        monkeypatch.setattr("src.ui.app.st.session_state", fake_state)
        triggered: list[tuple[object, int]] = []
        monkeypatch.setattr(
            "src.ui.app.trigger_background_revalidation",
            lambda key, snaps, _fn, **_kw: triggered.append((key, len(snaps))) or True,
        )

        coordinator = MagicMock(spec=FleetCheckCoordinator)
        result = _ensure_initial_snapshots(settings, coordinator, MagicMock())

        assert result == [snap]
        coordinator.check_all_apps.assert_not_called()
        assert fake_state["_fleet_swr_pending"] is True
        assert triggered == [(cache_key, 1)]

        # Auch wenn `fleet_snapshots` bereits im session_state liegt und Cache abgelaufen ist, startet SWR
        triggered.clear()
        fake_state.pop("_fleet_swr_pending", None)
        result_again = _ensure_initial_snapshots(settings, coordinator, MagicMock())
        assert result_again == [snap]
        coordinator.check_all_apps.assert_not_called()
        assert fake_state["_fleet_swr_pending"] is True
        assert triggered == [(cache_key, 1)]
    finally:
        clear_fleet_cache()


def test_live_poller_syncs_swr_and_steady_refresh_without_redundant_db_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.config.settings import AppSettings
    from src.ui.fleet_cache import (
        build_fleet_cache_key,
        clear_fleet_cache,
        get_cached_fleet_by_key,
        set_cached_fleet,
    )
    from src.ui.views.live_poller import poll_live_updates, sync_revalidated_cache

    clear_fleet_cache()
    try:
        settings = AppSettings(sqlite_path="data/test_poller.db")
        cache_key = build_fleet_cache_key(settings)
        snap_v1 = _create_mock_snapshot("demo_app", "Demo App", url_status=HealthStatus.ASLEEP)
        snap_v2 = _create_mock_snapshot("demo_app", "Demo App", url_status=HealthStatus.ONLINE)

        fake_state: dict[str, Any] = {
            "_fleet_cache_key": cache_key,
            "fleet_snapshots": [snap_v1],
            "_fleet_swr_pending": True,
        }
        monkeypatch.setattr("src.ui.views.live_poller.st.session_state", fake_state)

        set_cached_fleet(settings, [snap_v2], cache_key=cache_key)
        assert sync_revalidated_cache() is True
        assert fake_state["_fleet_swr_pending"] is False
        assert fake_state["fleet_snapshots"][0].url_check.status == HealthStatus.ONLINE
        assert fake_state["_persist_snapshot_indices"] == [0]

        # Steady-Refresh mit unverändertem Status aktualisiert Timestamp/Cache ohne DB-Write
        fake_state.pop("_persist_snapshot_indices", None)
        snap_v2_refreshed = AppFleetSnapshot(
            spec=snap_v2.spec,
            overall_status=snap_v2.overall_status,
            url_check=snap_v2.url_check,
            workflow_check=snap_v2.workflow_check,
            workflow_checks=snap_v2.workflow_checks,
            db_check=snap_v2.db_check,
            checked_at="2026-12-03T17:05:00+00:00",
        )
        coordinator = MagicMock(spec=FleetCheckCoordinator)
        coordinator.refresh_quiet_all.return_value = [snap_v2_refreshed]

        assert poll_live_updates(coordinator, fast_only=False) is True
        assert fake_state["fleet_snapshots"][0].checked_at == "2026-12-03T17:05:00+00:00"
        assert "_persist_snapshot_indices" not in fake_state
        entry = get_cached_fleet_by_key(cache_key)
        assert entry is not None
        assert entry.snapshots[0].checked_at == "2026-12-03T17:05:00+00:00"
    finally:
        clear_fleet_cache()


def test_steady_poller_tick_updates_stale_caption_refreshes_by_snapshot_age_and_adopts_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import UTC, datetime, timedelta

    from src.config.settings import AppSettings
    from src.ui.fleet_cache import (
        build_fleet_cache_key,
        clear_fleet_cache,
        get_cached_fleet_by_key,
        set_cached_fleet,
    )
    from src.ui.views.live_poller import run_steady_poller_tick

    clear_fleet_cache()
    try:
        settings = AppSettings(sqlite_path="data/test_steady_tick.db")
        cache_key = build_fleet_cache_key(settings)
        base_time = datetime(2026, 12, 22, 13, 53, tzinfo=UTC)
        snap_base = _create_mock_snapshot("demo_app", "Demo App", url_status=HealthStatus.ONLINE)
        snap_3m = AppFleetSnapshot(
            spec=snap_base.spec,
            overall_status=snap_base.overall_status,
            url_check=snap_base.url_check,
            workflow_check=snap_base.workflow_check,
            workflow_checks=snap_base.workflow_checks,
            db_check=snap_base.db_check,
            checked_at=base_time.isoformat(),
        )
        snap_fresh = AppFleetSnapshot(
            spec=snap_base.spec,
            overall_status=snap_base.overall_status,
            url_check=snap_base.url_check,
            workflow_check=snap_base.workflow_check,
            workflow_checks=snap_base.workflow_checks,
            db_check=snap_base.db_check,
            checked_at=(base_time + timedelta(minutes=5)).isoformat(),
        )

        mono_holder = {"t": 100.0}
        monkeypatch.setattr("src.ui.fleet_cache.time.monotonic", lambda: mono_holder["t"])
        set_cached_fleet(settings, [snap_3m], cache_key=cache_key)
        initial_entry = get_cached_fleet_by_key(cache_key)
        assert initial_entry is not None

        fake_state: dict[str, Any] = {
            "_fleet_cache_key": cache_key,
            "_fleet_cache_ts": initial_entry.cached_at_monotonic,
            "fleet_snapshots": [snap_3m],
            "_live_poll_render_ts": 100.0,
            "_fleet_rendered_caption": "🕒 Stand: 13:53 (vor 3 Min)",
            "_fleet_caption_external_only": True,
        }
        monkeypatch.setattr("src.ui.views.live_poller.st.session_state", fake_state)
        coordinator = MagicMock(spec=FleetCheckCoordinator)
        coordinator.refresh_quiet_all.return_value = [snap_fresh]

        # 1. Inline render guard suppresses immediate post-render tick
        assert (
            run_steady_poller_tick(
                coordinator,
                now_utc=base_time + timedelta(minutes=3),
                now_monotonic=102.0,
            )
            is False
        )
        coordinator.refresh_quiet_all.assert_not_called()

        # 2. Caption rollover (vor 3 Min -> vor 4 Min) triggers UI rerun with 0 network calls
        assert (
            run_steady_poller_tick(
                coordinator,
                now_utc=base_time + timedelta(minutes=4),
                now_monotonic=130.0,
            )
            is True
        )
        coordinator.refresh_quiet_all.assert_not_called()

        # 3. Snapshot-age refresh triggers even if _live_poll_render_ts was just refreshed 10s ago
        fake_state["_live_poll_render_ts"] = 180.0
        mono_holder["t"] = 190.0
        assert (
            run_steady_poller_tick(
                coordinator,
                now_utc=base_time + timedelta(minutes=5),
                now_monotonic=190.0,
            )
            is True
        )
        coordinator.refresh_quiet_all.assert_called_once_with([snap_3m])
        assert fake_state["fleet_snapshots"][0].checked_at == snap_fresh.checked_at
        assert "_steady_poll_attempt_ts" not in fake_state

        # 4. Shared process-cache adoption skips network calls when another tab refreshed
        coordinator.refresh_quiet_all.reset_mock()
        snap_other_tab = AppFleetSnapshot(
            spec=snap_base.spec,
            overall_status=HealthStatus.ASLEEP,
            url_check=snap_base.url_check,
            workflow_check=snap_base.workflow_check,
            workflow_checks=snap_base.workflow_checks,
            db_check=snap_base.db_check,
            checked_at=(base_time + timedelta(minutes=7)).isoformat(),
        )
        mono_holder["t"] = 250.0
        set_cached_fleet(settings, [snap_other_tab], cache_key=cache_key)
        assert (
            run_steady_poller_tick(
                coordinator,
                now_utc=base_time + timedelta(minutes=7),
                now_monotonic=255.0,
            )
            is True
        )
        coordinator.refresh_quiet_all.assert_not_called()
        assert fake_state["fleet_snapshots"][0].checked_at == snap_other_tab.checked_at

        # 5. Error backoff prevents tight retry loops and retries after 60s
        coordinator.refresh_quiet_all.side_effect = RuntimeError("transient network error")
        fake_state["_fleet_rendered_caption"] = "🕒 Stand: 14:00 (vor 5 Min)"
        assert (
            run_steady_poller_tick(
                coordinator,
                now_utc=base_time + timedelta(minutes=12),
                now_monotonic=300.0,
            )
            is False
        )
        assert coordinator.refresh_quiet_all.call_count == 1
        assert (
            run_steady_poller_tick(
                coordinator,
                now_utc=base_time + timedelta(minutes=12),
                now_monotonic=330.0,
            )
            is False
        )
        assert coordinator.refresh_quiet_all.call_count == 1
        assert (
            run_steady_poller_tick(
                coordinator,
                now_utc=base_time + timedelta(minutes=12),
                now_monotonic=361.0,
            )
            is False
        )
        assert coordinator.refresh_quiet_all.call_count == 2
    finally:
        clear_fleet_cache()


@patch("streamlit.columns", side_effect=_fake_columns)
@patch("streamlit.container", return_value=_DummyContext())
@patch("streamlit.expander", return_value=_DummyContext())
@patch("streamlit.title")
@patch("streamlit.caption")
@patch("streamlit.markdown")
@patch("streamlit.link_button")
@patch("streamlit.button", return_value=False)
@patch("src.ui.views.overview_view.render_live_status_poller")
def test_overview_renders_freshness_caption_and_card_checked_timestamp(
    mock_poller: MagicMock,
    mock_btn: MagicMock,
    mock_link: MagicMock,
    mock_md: MagicMock,
    mock_cap: MagicMock,
    mock_title: MagicMock,
    mock_expander: MagicMock,
    mock_container: MagicMock,
    mock_cols: MagicMock,
) -> None:
    snapshot = _create_mock_snapshot("demo_app", "Demo App")
    coordinator = MagicMock(spec=FleetCheckCoordinator)
    repository = MagicMock()

    render_overview_view([snapshot], coordinator, repository, role=AuthRole.ADMIN)

    captions = [str(call.args[0]) for call in mock_cap.call_args_list]
    assert any("Stand: 10:00" in c for c in captions)
    assert any("Checked: 12.11.2026 - 10:00" in c for c in captions)
    mock_poller.assert_called_once_with([snapshot], coordinator, enable_steady=True)


@patch("streamlit.header")
@patch("streamlit.caption")
@patch("streamlit.table")
@patch("streamlit.divider")
@patch("streamlit.tabs", side_effect=lambda labels, **_kw: [_DummyContext() for _ in labels])
@patch("streamlit.columns", side_effect=_fake_columns)
@patch("streamlit.metric")
@patch("streamlit.markdown")
@patch("streamlit.info")
@patch("streamlit.button", return_value=False)
@patch("src.ui.views.db_view.render_storage_summary_and_controls")
@patch("src.ui.views.db_view.render_live_status_poller")
def test_db_view_renders_freshness_caption_and_steady_poller(
    mock_poller: MagicMock,
    mock_storage: MagicMock,
    mock_btn: MagicMock,
    mock_info: MagicMock,
    mock_md: MagicMock,
    mock_metric: MagicMock,
    mock_cols: MagicMock,
    mock_tabs: MagicMock,
    mock_div: MagicMock,
    mock_table: MagicMock,
    mock_cap: MagicMock,
    mock_header: MagicMock,
) -> None:
    from src.checks.storage_limits import evaluate_storage_limit
    from src.domain.models import DbStorageLimitPolicy
    from src.ui.views.db_view import render_db_view

    snapshot = _create_mock_snapshot("demo_app", "Demo App")
    coordinator = MagicMock(spec=FleetCheckCoordinator)
    repository = MagicMock()
    pol = DbStorageLimitPolicy()
    mock_storage.return_value = (pol, evaluate_storage_limit([snapshot], pol))

    render_db_view([snapshot], coordinator=coordinator, repository=repository, role=AuthRole.ADMIN)

    captions = [str(call.args[0]) for call in mock_cap.call_args_list]
    assert any("Stand: 10:00" in c for c in captions)
    mock_poller.assert_called_once_with([snapshot], coordinator, enable_steady=True)


def test_evaluate_storage_limit_and_repository_policy_persistence() -> None:
    from src.checks.storage_limits import evaluate_storage_limit, format_storage_limit_mb
    from src.domain.models import DbStorageLimitPolicy
    from src.storage.repository import SqlDashboardRepository
    from src.storage.sqlite_executor import SqliteExecutor

    assert format_storage_limit_mb(0.0) == "Off"
    assert format_storage_limit_mb(500.0) == "500 MB"
    assert format_storage_limit_mb(5120.0) == "5.0 GB"

    snap_a = _create_mock_snapshot("app_a", "App A", db_configured=True)
    snap_a = AppFleetSnapshot(
        spec=snap_a.spec,
        overall_status=snap_a.overall_status,
        url_check=snap_a.url_check,
        workflow_check=snap_a.workflow_check,
        workflow_checks=snap_a.workflow_checks,
        db_check=DatabaseHealthSummary(
            app_id="app_a",
            backend_label="Turso Cloud",
            status=HealthStatus.ONLINE,
            latency_ms=25,
            is_configured=True,
            storage_bytes=850 * 1024,
        ),
        checked_at=snap_a.checked_at,
    )
    snap_b = _create_mock_snapshot("app_b", "App B", db_configured=False)

    ok_eval = evaluate_storage_limit([snap_a, snap_b], DbStorageLimitPolicy(limit_mb=2.0, warning_threshold_pct=80))
    assert ok_eval.level == "ok"
    assert ok_eval.top_app_title == "App A"

    warn_eval = evaluate_storage_limit([snap_a, snap_b], DbStorageLimitPolicy(limit_mb=1.0, warning_threshold_pct=80))
    assert warn_eval.level == "warning"
    assert warn_eval.usage_pct > 80.0

    crit_eval = evaluate_storage_limit([snap_a, snap_b], DbStorageLimitPolicy(limit_mb=0.5, warning_threshold_pct=80))
    assert crit_eval.level == "critical"
    assert crit_eval.usage_pct > 100.0

    off_eval = evaluate_storage_limit([snap_a], DbStorageLimitPolicy(limit_mb=1.0, warnings_enabled=False))
    assert off_eval.level == "disabled"

    repo = SqlDashboardRepository(SqliteExecutor(":memory:"))
    try:
        default_pol = repo.get_storage_limit_policy()
        assert default_pol.limit_mb == 5120.0
        assert default_pol.warning_threshold_pct == 80
        assert default_pol.warnings_enabled is True

        saved = repo.set_storage_limit_policy(
            DbStorageLimitPolicy(limit_mb=2048.0, warning_threshold_pct=75, warnings_enabled=False)
        )
        assert saved == DbStorageLimitPolicy(limit_mb=2048.0, warning_threshold_pct=75, warnings_enabled=False)
        assert repo.get_storage_limit_policy() == saved
    finally:
        repo.close()


def test_apptest_turso_db_storage_alerts_and_limit_expander(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.domain.models import DbStorageLimitPolicy
    from src.storage.repository import SqlDashboardRepository
    from src.storage.sqlite_executor import SqliteExecutor
    from streamlit.testing.v1 import AppTest

    db_file = tmp_path / "turso_policy_test.db"
    monkeypatch.setenv("TURSO_TEST_DB_PATH", str(db_file))
    monkeypatch.setenv("RESEND_API_KEY", "re_test_key_123")
    monkeypatch.setenv("EMAIL_FROM", "Holli Dashboard <onboarding@resend.dev>")
    monkeypatch.setenv("EMAIL_TO", "default@example.com")
    seed_repo = SqlDashboardRepository(SqliteExecutor(db_file))
    seed_repo.set_storage_limit_policy(
        DbStorageLimitPolicy(limit_mb=1.0, warning_threshold_pct=80, warnings_enabled=True)
    )
    seed_repo.close()

    def _app() -> None:
        import os
        from unittest.mock import MagicMock

        from src.checks.coordinator import FleetCheckCoordinator
        from src.checks.github_probe import aggregate_workflow_summaries
        from src.config.settings import load_app_settings
        from src.domain.enums import AuthRole, HealthStatus
        from src.domain.models import (
            AppFleetSnapshot,
            DatabaseHealthSummary,
            DatabaseTableMetric,
            ManagedAppSpec,
            UrlCheckResult,
        )
        from src.storage.repository import SqlDashboardRepository
        from src.storage.sqlite_executor import SqliteExecutor
        from src.ui.views.db_view import render_db_view

        spec = ManagedAppSpec(
            app_id="heavy_app",
            title="Heavy Bot",
            streamlit_url="https://heavy-bot.streamlit.app/",
            github_repo="owner/heavy-bot",
            turso_url="libsql://heavy-bot-owner.aws-eu-west-1.turso.io",
            turso_auth_token="tok_123",
        )
        snap = AppFleetSnapshot(
            spec=spec,
            overall_status=HealthStatus.ONLINE,
            url_check=UrlCheckResult(
                app_id="heavy_app",
                target_url=spec.streamlit_url,
                health_endpoint_url=f"{spec.streamlit_url}_stcore/health",
                status=HealthStatus.ONLINE,
                http_status_code=200,
                latency_ms=42,
                is_streamlit_awake=True,
                health_endpoint_ok=True,
                message="OK",
                checked_at="2026-12-08T10:00:00Z",
            ),
            workflow_check=aggregate_workflow_summaries(spec, ()),
            workflow_checks=(),
            db_check=DatabaseHealthSummary(
                app_id="heavy_app",
                backend_label="Turso Cloud",
                status=HealthStatus.ONLINE,
                latency_ms=30,
                table_metrics=(DatabaseTableMetric("events", 42),),
                is_configured=True,
                storage_bytes=900 * 1024,
            ),
            checked_at="2026-12-08T10:00:00Z",
        )
        coord = MagicMock(spec=FleetCheckCoordinator)
        settings = load_app_settings()
        repo = SqlDashboardRepository(SqliteExecutor(os.environ["TURSO_TEST_DB_PATH"]))
        try:
            render_db_view(
                [snap],
                coordinator=coord,
                repository=repo,
                role=AuthRole.ADMIN,
                settings=settings,
            )
        finally:
            repo.close()

    at = AppTest.from_function(_app).run(timeout=15)
    assert not at.exception
    assert any("Turso DB" in h.value for h in at.header)
    assert len(at.warning) == 1
    assert "Turso Storage Warning" in at.warning[0].value
    assert "Heavy Bot" in at.warning[0].value

    # Sicherstellen, dass keine überflüssigen Alert-Email / Resend-Ready / Test-Email-Elemente gerendert werden
    assert len(at.text_input) == 0
    assert not any("Send Test Email" in b.label for b in at.button)
    assert not any("Resend ready" in c.value for c in at.caption)

    # Limit & E-Mail-Warnung im Expander via Form setzen -> Warnung verschwindet
    at.number_input(key="db_storage_limit_mb").set_value(4096.0)
    at.number_input(key="db_storage_warn_pct").set_value(85)
    at.checkbox(key="db_storage_email_enabled").set_value(True)
    submit_btn = next(b for b in at.button if "Save Storage Rules" in b.label)
    at = submit_btn.click().run(timeout=15)
    assert not at.exception
    assert len(at.warning) == 0

    verify_repo = SqlDashboardRepository(SqliteExecutor(db_file))
    try:
        saved = verify_repo.get_storage_limit_policy()
        assert saved.limit_mb == 4096.0
        assert saved.warning_threshold_pct == 85
        assert saved.email_enabled is True
        assert saved.alert_email == ""
    finally:
        verify_repo.close()



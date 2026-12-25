"""Tests for instant text-first page transitions, semantic skeletons, and SWR UI caches."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from src.alerts.enums import CheckOutcome, DetectorType, RuleStatus
from src.alerts.models import AlertEvent, AlertRule, CheckLogEntry
from src.alerts.settings import AlertSettings
from src.alerts.storage.repository import SqlAlertRepository
from src.research.enums import ResearchDepth
from src.research.models import ResearchReport, ResearchRequest
from src.research.settings import ResearchSettings
from src.research.storage.repository import SqlResearchRepository
from src.storage.sqlite_executor import SqliteExecutor
from src.ui.alerts_cache import (
    get_cached_alerts_snapshot,
    invalidate_alerts_ui_cache,
    load_alerts_ui_snapshot,
)
from src.ui.app import _NAV_PAGES
from src.ui.nav_transition import (
    PAGE_SHELL_META,
    _build_bridge_payload,
    render_page_skeleton_html,
)
from src.ui.nav_transition_js import NAV_BRIDGE_JS
from src.ui.research_cache import (
    get_cached_orchestrator_preview,
    get_cached_research_snapshot,
    invalidate_research_ui_cache,
    load_research_ui_snapshot,
)
from src.ui.styles import _STATIC_CSS
from streamlit.testing.v1 import AppTest


def test_nav_transition_shell_metadata_skeleton_and_modern_css() -> None:
    nav_keys = [key for key, _, _ in _NAV_PAGES]
    assert set(nav_keys).issubset(PAGE_SHELL_META.keys())

    for variant in ("cards", "alerts", "research", "tabs", "table"):
        markup = render_page_skeleton_html(variant)
        assert 'role="status"' in markup
        assert 'aria-busy="true"' in markup
        assert "inert" in markup
        assert 'aria-hidden="true"' in markup

    payload = _build_bridge_payload("dashboard")
    assert payload["activePage"] == "dashboard"
    assert set(nav_keys).issubset(payload["meta"].keys())

    assert "st-key-nav_page_" in NAV_BRIDGE_JS
    assert "bot-page-marker" in NAV_BRIDGE_JS
    assert "stException" in NAV_BRIDGE_JS
    assert "bot-nav-transition-shell" in NAV_BRIDGE_JS
    assert "bot-nav-streaming" in NAV_BRIDGE_JS
    assert "MutationObserver" in NAV_BRIDGE_JS
    assert 'button[aria-label="Collapse sidebar"][aria-expanded="true"]' in NAV_BRIDGE_JS
    assert "getBoundingClientRect().width > 0" in NAV_BRIDGE_JS

    assert "#bot-nav-transition-shell" in _STATIC_CSS
    assert ".bot-dash-nav-bridge" in _STATIC_CSS
    assert "@media (prefers-reduced-motion: no-preference)" in _STATIC_CSS
    assert "@media (forced-colors: active)" in _STATIC_CSS
    assert "forced-color-adjust: none" in _STATIC_CSS
    assert "content-visibility: auto" in _STATIC_CSS
    assert "html.bot-nav-streaming" in _STATIC_CSS
    mobile_css = _STATIC_CSS.split("@media (max-width: 768px)", 1)[1]
    assert "a.app-launch-btn:visited" in mobile_css
    assert "padding-bottom: 4.25rem !important;" in mobile_css


def test_tab_url_sync_bridge_clears_research_view_tabs() -> None:
    src = Path("src/ui/task_overlay.py").read_text(encoding="utf-8")
    assert 'u.searchParams.delete("research_view_tabs")' in src
    assert "tabsRoot.parentElement.closest('div[data-testid=\"stTabs\"]')" in src


def test_ui_polish_placeholders_input_instructions_and_tab_scroll_lock() -> None:
    assert "input::placeholder" in _STATIC_CSS
    assert "rgba(148, 163, 184, 0.40)" in _STATIC_CSS
    assert 'div[data-testid="InputInstructions"]' in _STATIC_CSS
    assert "padding-bottom: 3.5rem !important;" in _STATIC_CSS
    assert "tabLock" in NAV_BRIDGE_JS
    assert "minHeight" in NAV_BRIDGE_JS
    assert "requestAnimationFrame" in NAV_BRIDGE_JS
    assert "releaseTabScrollLock()" in NAV_BRIDGE_JS
    assert "section[data-testid=\"stMain\"]" not in NAV_BRIDGE_JS
    assert "document.querySelector('[data-testid=\"stMain\"], section.main')" in NAV_BRIDGE_JS
    assert 'div[data-testid="stElementContainer"]:has(.bot-page-marker)' in _STATIC_CSS
    assert ":first-child:has(style)" in _STATIC_CSS
    assert ".bot-nav-shell-subtitle:empty" in _STATIC_CSS
    assert "getComputedStyle(block)" in NAV_BRIDGE_JS


def test_alerts_load_ui_snapshot_and_swr_cache(tmp_path: Path) -> None:
    db_file = tmp_path / "alerts_cache.db"
    repo = SqlAlertRepository(SqliteExecutor(db_file))
    mem_repo = SqlAlertRepository(SqliteExecutor(":memory:"))
    try:
        repo.upsert_rule(
            AlertRule(
                id="r1",
                title="Test Alert",
                user_prompt="Test Alert",
                detector_type=DetectorType.WEATHER_THRESHOLD,
                status=RuleStatus.ACTIVE,
                created_at="2026-12-22T10:00:00+00:00",
                updated_at="2026-12-22T10:00:00+00:00",
            )
        )
        repo.save_event(
            AlertEvent(
                id="e1",
                rule_id="r1",
                rule_title="Test Alert",
                detector_type=DetectorType.WEATHER_THRESHOLD,
                headline="Hit",
                summary="Matched",
                created_at="2026-12-22T11:00:00+00:00",
            )
        )
        repo.append_check_log(
            CheckLogEntry(
                id="l1",
                rule_id="r1",
                outcome=CheckOutcome.TRIGGERED,
                message="Alert triggered",
                created_at="2026-12-22T11:00:00+00:00",
            )
        )

        # In-memory DBs bypass cache identity so tests never leak state
        assert mem_repo.cache_identity is None
        assert get_cached_alerts_snapshot(mem_repo) is None

        # File-backed DB caches single-batch snapshot and invalidates cleanly
        fake_state: dict[str, Any] = {}
        invalidate_alerts_ui_cache()
        orig_batch = repo.load_ui_snapshot
        with (
            patch("src.ui.alerts_cache.st.session_state", fake_state),
            patch.object(repo, "load_ui_snapshot", side_effect=orig_batch) as spy,
        ):
            snap1 = load_alerts_ui_snapshot(repo, AlertSettings(sqlite_path=str(db_file)))
            snap2 = load_alerts_ui_snapshot(repo, AlertSettings(sqlite_path=str(db_file)))
            assert spy.call_count == 1
            assert len(snap1.rules) == 1
            assert len(snap1.events) == 1
            assert len(snap1.logs_by_rule["r1"]) == 1
            assert snap2.rules[0].id == "r1"

            invalidate_alerts_ui_cache()
            load_alerts_ui_snapshot(repo, AlertSettings(sqlite_path=str(db_file)))
            assert spy.call_count == 2
    finally:
        invalidate_alerts_ui_cache()
        repo.close()
        mem_repo.close()


def test_research_load_ui_snapshot_cache_and_shared_preview(tmp_path: Path) -> None:
    db_file = tmp_path / "research_cache.db"
    repo = SqlResearchRepository(SqliteExecutor(db_file))
    repo.initialize_schema()
    mem_repo = SqlResearchRepository(SqliteExecutor(":memory:"))
    mem_repo.initialize_schema()
    try:
        job = repo.create_job(ResearchRequest(topic="Fast UI", depth=ResearchDepth.FREE))
        report = ResearchReport(
            job_id=job.id,
            title="Fast UI Report",
            topic="Fast UI",
            depth=ResearchDepth.FREE,
            language="en",
            executive_summary="Summary",
            content_markdown="# Fast UI Report",
            models_attempted=3,
            models_succeeded=3,
            estimated_cost_usd=0.0,
            created_at="2026-12-22T12:00:00+00:00",
        )
        repo.mark_job_completed(job.id, report)

        assert mem_repo.cache_identity is None
        assert get_cached_research_snapshot(mem_repo) is None

        fake_state: dict[str, Any] = {}
        invalidate_research_ui_cache()
        orig_load = repo.load_ui_snapshot
        with (
            patch("src.ui.research_cache.st.session_state", fake_state),
            patch.object(repo, "load_ui_snapshot", side_effect=orig_load) as spy,
        ):
            snap1 = load_research_ui_snapshot(repo, ResearchSettings(sqlite_path=str(db_file)))
            snap2 = load_research_ui_snapshot(repo, ResearchSettings(sqlite_path=str(db_file)))
            assert spy.call_count == 1
            assert snap1.has_custom_config is False
            assert len(snap1.recent_jobs) == 1
            assert len(snap1.reports) == 1
            assert snap1.report_model_counts[job.id] == (3, 3)
            assert snap2.reports[0].job_id == job.id

            preview_mock = MagicMock(return_value=(["m1", "m2"], "m1", ["m1", "m2", "m3"]))
            first = get_cached_orchestrator_preview(
                ResearchDepth.FREE,
                count=3,
                pinned_model_ids=(),
                pinned_merger_id="",
                preview_fn=preview_mock,
            )
            second = get_cached_orchestrator_preview(
                ResearchDepth.FREE,
                count=3,
                pinned_model_ids=(),
                pinned_merger_id="",
                preview_fn=preview_mock,
            )
            assert preview_mock.call_count == 1
            assert first == second

            invalidate_research_ui_cache()
            load_research_ui_snapshot(repo, ResearchSettings(sqlite_path=str(db_file)))
            assert spy.call_count == 2
    finally:
        invalidate_research_ui_cache()
        repo.close()
        mem_repo.close()


def test_apptest_navigation_across_all_five_pages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BRAIN_SQLITE_PATH", str(tmp_path / "nav_brain.db"))
    monkeypatch.setenv("ALERT_BOT_SQLITE_PATH", str(tmp_path / "nav_alerts.db"))
    monkeypatch.setenv("RESEARCH_BOT_SQLITE_PATH", str(tmp_path / "nav_research.db"))
    monkeypatch.setenv("SQLITE_PATH", ":memory:")
    monkeypatch.setenv("APP_PASSWORD", "SecretAdminPass123!")

    def _app() -> None:
        from unittest.mock import patch

        import streamlit as st
        from src.security.auth import generate_admin_token
        from src.ui.app import run_streamlit_app

        st.session_state["auth_token"] = generate_admin_token("SecretAdminPass123!")
        with patch("src.checks.coordinator.FleetCheckCoordinator.check_all_apps", return_value=[]):
            run_streamlit_app()

    at = AppTest.from_function(_app, default_timeout=20).run()
    assert not at.exception
    assert any("Holli Dashboard" in t.value for t in at.title)

    page_expectations = (
        ("Alerts", "🔔 Alerts"),
        ("Research", "🔬 Research"),
        ("Turso DB", "🗄️ Turso DB"),
        ("AI-Brain", "🧠 AI-Brain"),
    )
    for label, expected_header in page_expectations:
        btn = next(b for b in at.sidebar.button if b.label == label)
        at = btn.click().run()
        assert not at.exception, f"Exception on page {label}: {at.exception}"
        assert any(expected_header in h.value for h in at.header)

    dash_btn = next(b for b in at.sidebar.button if b.label == "Dashboard")
    at = dash_btn.click().run()
    assert not at.exception
    assert any("Holli Dashboard" in t.value for t in at.title)

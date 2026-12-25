"""Integration and Streamlit AppTest smoke tests for the integrated Research page."""

from __future__ import annotations

from unittest.mock import patch

from src.checks.coordinator import FleetCheckCoordinator
from src.checks.streamlit_discovery import _is_excluded_app
from src.config.settings import AppSettings
from src.research.enums import ResearchDepth
from src.research.models import ModelDraft, ResearchReport, ResearchRequest
from src.research.storage.repository import SqlResearchRepository
from src.storage.sqlite_executor import SqliteExecutor
from streamlit.testing.v1 import AppTest


def test_discovery_excludes_research_bot_builtin() -> None:
    settings = AppSettings(streamlit_cloud_user="hschenke", dashboard_repo="hschenke/bot-dashboard")
    assert _is_excluded_app(
        app_id="research_bot",
        github_repo="hschenke/research-bot",
        app_url="https://holli-research-bot.streamlit.app",
        settings=settings,
    )


def test_coordinator_includes_both_alert_and_research_integrated_dbs() -> None:
    settings = AppSettings(dashboard_repo="hschenke/bot-dashboard")
    coord = FleetCheckCoordinator(settings)

    def _fake_override(app_id: str) -> dict[str, str]:
        return {
            "turso_url": f"libsql://{app_id}.turso.io",
            "turso_auth_token": "tok",
            "primary_workflow": "",
        }

    with patch("src.checks.coordinator.resolve_env_app_overrides", side_effect=_fake_override):
        specs = coord._build_integrated_db_specs()
    assert [s.app_id for s in specs] == ["alert_bot", "research_bot"]
    assert all(s.is_integrated for s in specs)


def test_research_view_apptest_renders_all_four_tabs_and_drafts() -> None:
    repo = SqlResearchRepository(SqliteExecutor(":memory:"))
    repo.initialize_schema()
    job = repo.create_job(ResearchRequest(topic="Test AI Models", depth=ResearchDepth.FREE))
    report = ResearchReport(
        job_id=job.id,
        title="Test Super Report",
        topic="Test AI Models",
        depth=ResearchDepth.FREE,
        language="de",
        executive_summary="Merged summary.",
        key_takeaways=["Key 1"],
        content_markdown="# Test Super Report\n\n| Name | Score |\n|---|---|\n| Alpha | 9 |",
        duration_seconds=42,
        models_attempted=3,
        models_succeeded=3,
        merger_model_id="gemini-4-hydrogen",
        model_drafts=[
            ModelDraft(model_id="gemini-4-hydrogen", provider="gemini", status="ok", draft_markdown="Draft 1"),
            ModelDraft(model_id="gemini-3.8-flash", provider="gemini", status="ok", draft_markdown="Draft 2"),
            ModelDraft(model_id="gemma-4-31b-it", provider="gemini", status="ok", draft_markdown="Draft 3"),
        ],
        created_at="2026-12-22T12:00:00+00:00",
    )
    repo.mark_job_completed(job.id, report)

    def _app() -> None:
        from src.config.settings import AppSettings
        from src.domain.enums import AuthRole
        from src.ui.views.research_view import render_research_view

        render_research_view(AppSettings(), role=AuthRole.ADMIN)

    with (
        patch("src.ui.views.research_view._get_shared_research_repository", return_value=repo),
        patch("src.ui.views.research_new_tab.is_research_brain_available", return_value=True),
        patch(
            "src.ui.views.research_new_tab.preview_orchestrator_models",
            return_value=(["gemini-4-hydrogen", "gemini-3.8-flash", "gemma-4-31b-it"], "gemini-4-hydrogen", ["gemini-4-hydrogen"]),
        ),
        patch(
            "src.ui.views.research_rules_tab.preview_orchestrator_models",
            return_value=(["gemini-4-hydrogen"], "gemini-4-hydrogen", ["gemini-4-hydrogen"]),
        ),
    ):
        at = AppTest.from_function(_app, default_timeout=15)
        at.run()

    assert not at.exception
    assert len(at.tabs) >= 4
    assert any("Model Drafts (3/3 · Merge: gemini-4-hydrogen)" in exp.label for exp in at.expander)
    assert not any(c.value.startswith("Orchestrator (") for c in at.caption)
    mode_sel = next(s for s in at.selectbox if s.label == "Mode")
    assert "Orchestrator (3 models):" in mode_sel.help
    assert "gemini-4-hydrogen" in mode_sel.help


def test_research_bot_profile_is_builtin_with_fanout_and_master_merge() -> None:
    from ai_brain import ExecutionMode
    from src.research.brain_client import (
        TASK_MASTER_MERGE,
        TASK_MODEL_DRAFT,
        TASK_SEARCH,
        build_research_bot_profile,
    )

    profile = build_research_bot_profile()
    assert profile.is_builtin is True
    assert [t.task_id for t in profile.tasks] == [TASK_SEARCH, TASK_MODEL_DRAFT, TASK_MASTER_MERGE]

    search_task = profile.get_task(TASK_SEARCH)
    draft_task = profile.get_task(TASK_MODEL_DRAFT)
    merge_task = profile.get_task(TASK_MASTER_MERGE)
    assert search_task is not None and search_task.search.enabled is True
    assert draft_task is not None
    assert draft_task.free_execution_mode == ExecutionMode.FANOUT
    assert draft_task.paid_execution_mode == ExecutionMode.FANOUT
    assert draft_task.fanout_count == 3
    assert draft_task.native_grounding_bonus is True
    assert draft_task.search.enabled is False
    assert merge_task is not None
    assert merge_task.free_execution_mode == ExecutionMode.MASTER_MERGE
    assert merge_task.paid_execution_mode == ExecutionMode.MASTER_MERGE

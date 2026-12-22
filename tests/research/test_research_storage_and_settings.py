"""Tests for ResearchSettings isolation, DB migrations, and legacy report compatibility."""

from __future__ import annotations

from unittest.mock import patch

from src.research.domain_loader import load_default_domain_config, merge_domain_config
from src.research.enums import ResearchDepth
from src.research.notifications.email_renderer import build_report_app_url
from src.research.settings import load_research_settings
from src.research.storage.repository import SqlResearchRepository
from src.storage.sqlite_executor import SqliteExecutor


def test_research_settings_do_not_fallback_to_dashboard_turso(monkeypatch) -> None:
    monkeypatch.setenv("TURSO_URL", "libsql://dashboard-only.turso.io")
    monkeypatch.setenv("TURSO_KEY", "dashboard-secret")
    monkeypatch.delenv("RESEARCH_BOT_TURSO_URL", raising=False)
    monkeypatch.delenv("RESEARCH_BOT_TURSO_KEY", raising=False)
    monkeypatch.delenv("RESEARCH_BOT_TURSO_DATABASE_URL", raising=False)
    monkeypatch.delenv("RESEARCH_BOT_TURSO_AUTH_TOKEN", raising=False)

    with patch("src.research.settings._load_local_secrets_mapping", return_value={}):
        cfg = load_research_settings()
    assert cfg.turso_url == ""
    assert cfg.turso_auth_token == ""
    assert cfg.has_turso_configured is False


def test_legacy_report_row_loads_without_model_drafts() -> None:
    executor = SqliteExecutor(":memory:")
    repo = SqlResearchRepository(executor)
    repo.initialize_schema()
    executor.execute(
        """
        INSERT INTO research_reports (
            job_id, title, topic, depth, language, executive_summary,
            content_markdown, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("legacy123", "Legacy Report", "Old Topic", "deep", "de", "Summary", "# Body", "2026-01-01T00:00:00+00:00"),
    )
    report = repo.get_report("legacy123")
    assert report is not None
    assert report.depth == ResearchDepth.PAID
    assert report.model_drafts == []
    assert report.models_attempted == 0
    assert report.merger_model_id == ""


def test_legacy_domain_config_overrides_merge_cleanly() -> None:
    defaults = load_default_domain_config()
    legacy = {
        "default_depth": "deep",
        "depth_profiles": {"deep": {"label": "💎 Paid Custom", "subtopic_count": 8}},
        "prompts": {"planner_system_prompt": "old ignored prompt"},
    }
    merged = merge_domain_config(defaults, legacy)
    assert merged.default_depth == ResearchDepth.PAID
    assert merged.depth_profiles[ResearchDepth.PAID].label == "💎 Paid Custom"
    assert merged.prompts.model_research_system_prompt == defaults.prompts.model_research_system_prompt


def test_build_report_app_url_uses_research_readonly_token() -> None:
    url = build_report_app_url("https://holli-bot-dashboard.streamlit.app/", "abc123", "secretpw")
    assert "page=research" in url
    assert "research_tab=reports" in url
    assert "job_id=abc123" in url
    assert "ro%3Aresearch%3A" in url

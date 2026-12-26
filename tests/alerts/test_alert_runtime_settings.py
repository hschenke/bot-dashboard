"""Tests for DB-backed Alert-Bot runtime settings, precedence, workers, cache, and UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from src.alerts.enums import CheckOutcome, DetectorType, RuleStatus
from src.alerts.models import AlertRule, EvaluationOutcome
from src.alerts.settings import (
    AlertSettings,
    apply_db_settings_overrides,
    load_alert_settings,
    merge_runtime_settings,
)
from src.alerts.storage.repository import SqlAlertRepository
from src.alerts.worker.cli_worker import run_cli_worker
from src.alerts.worker.local_scheduler import LocalAlertRunner
from src.storage.sqlite_executor import SqliteExecutor
from src.ui.alerts_cache import invalidate_alerts_ui_cache, load_alerts_ui_snapshot
from streamlit.testing.v1 import AppTest


def _make_repo(db_target: str | Path = ":memory:") -> SqlAlertRepository:
    return SqlAlertRepository(SqliteExecutor(db_target))


def _make_rule(rule_id: str = "r1") -> AlertRule:
    return AlertRule(
        id=rule_id,
        title="Test Rule",
        user_prompt="Test Rule",
        detector_type=DetectorType.PAGE_CHANGE,
        status=RuleStatus.ACTIVE,
        target_url="https://example.com",
        created_at="2026-12-26T10:00:00+00:00",
        updated_at="2026-12-26T10:00:00+00:00",
    )


def test_db_settings_crud_and_invalid_json_resilience() -> None:
    repo = _make_repo()
    try:
        assert repo.get_setting("decision_prefilter_enabled") is None
        assert repo.get_all_settings() == {}

        repo.set_setting("decision_prefilter_enabled", False, updated_at="2026-12-26T12:00:00+00:00")
        assert repo.get_setting("decision_prefilter_enabled") is False

        repo.set_settings(
            {
                "decision_prefilter_enabled": True,
                "decision_prefilter_confidence": 0.90,
                "default_check_interval_minutes": 15,
                "default_cooldown_minutes": 60,
            }
        )
        all_cfg = repo.get_all_settings()
        assert all_cfg == {
            "decision_prefilter_enabled": True,
            "decision_prefilter_confidence": 0.90,
            "default_check_interval_minutes": 15,
            "default_cooldown_minutes": 60,
        }

        # Invalid JSON row is ignored safely instead of crashing
        repo._executor.execute(
            "INSERT INTO alert_settings (key, value_json, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
            ("decision_prefilter_confidence", "{broken-json", "2026-12-26T12:05:00+00:00"),
        )
        assert repo.get_setting("decision_prefilter_confidence") is None
        assert "decision_prefilter_confidence" not in repo.get_all_settings()

        assert repo.delete_setting("default_cooldown_minutes") is True
        assert repo.delete_setting("default_cooldown_minutes") is False
    finally:
        repo.close()


@pytest.mark.parametrize(
    "forbidden_key",
    [
        "gemini_api_key",
        "turso_auth_token",
        "github_token",
        "resend_api_key",
        "app_password",
        "unknown_setting",
    ],
)
def test_db_settings_rejects_secret_and_unknown_keys(forbidden_key: str) -> None:
    repo = _make_repo()
    try:
        with pytest.raises(ValueError, match="Unsupported alert setting"):
            repo.set_setting(forbidden_key, "should-never-be-saved")
        assert repo.get_all_settings() == {}
    finally:
        repo.close()


def test_merge_runtime_settings_precedence_clamping_and_bool_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    yaml_file = tmp_path / "alert_settings.yaml"
    yaml_file.write_text(
        "\n".join(
            [
                "decision_prefilter_enabled: true",
                "decision_prefilter_confidence: 0.70",
                "default_check_interval_minutes: 45",
                "default_cooldown_minutes: 240",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("ALERT_DECISION_PREFILTER_ENABLED", "true")
    monkeypatch.setenv("ALERT_DECISION_PREFILTER_CONFIDENCE", "0.75")

    base = load_alert_settings(yaml_path=yaml_file)
    assert base.decision_prefilter_enabled is True
    assert base.decision_prefilter_confidence == 0.75
    assert base.default_check_interval_minutes == 45
    assert base.default_cooldown_minutes == 240

    # DB overrides Env & YAML; secret keys are strictly ignored; out-of-range values are clamped.
    merged = merge_runtime_settings(
        base,
        {
            "decision_prefilter_enabled": False,
            "decision_prefilter_confidence": 1.5,
            "default_check_interval_minutes": 99999,
            "default_cooldown_minutes": -5,
            "gemini_api_key": "injected-secret",
        },
    )
    assert merged.decision_prefilter_enabled is False
    assert merged.decision_prefilter_confidence == 0.99
    assert merged.default_check_interval_minutes == 1440
    assert merged.default_cooldown_minutes == 0
    assert merged.gemini_api_key == base.gemini_api_key

    # Booleans must never be coerced into int intervals/cooldowns.
    bool_guarded = merge_runtime_settings(
        base,
        {
            "default_check_interval_minutes": True,
            "default_cooldown_minutes": False,
            "decision_prefilter_confidence": 0.1,
        },
    )
    assert bool_guarded.default_check_interval_minutes == 45
    assert bool_guarded.default_cooldown_minutes == 240
    assert bool_guarded.decision_prefilter_confidence == 0.50


def test_apply_db_settings_overrides_falls_back_on_error() -> None:
    base = AlertSettings(decision_prefilter_enabled=True, decision_prefilter_confidence=0.80)
    broken_repo = MagicMock()
    broken_repo.get_all_settings.side_effect = RuntimeError("db down")
    assert apply_db_settings_overrides(base, broken_repo) == base


def test_cli_worker_applies_db_settings_overrides(tmp_path: Path) -> None:
    db_file = tmp_path / "worker_settings.db"
    repo = _make_repo(db_file)
    try:
        repo.upsert_rule(_make_rule("w1"))
        repo.set_settings(
            {
                "decision_prefilter_enabled": False,
                "decision_prefilter_confidence": 0.95,
            }
        )
    finally:
        repo.close()

    isolated_settings = AlertSettings(
        sqlite_path=str(db_file),
        turso_url="",
        turso_auth_token="",
        decision_prefilter_enabled=True,
        decision_prefilter_confidence=0.80,
    )

    captured_settings: list[AlertSettings] = []

    class _FakeEngine:
        def __init__(self, settings: AlertSettings, repository: Any, notifier: Any) -> None:
            captured_settings.append(settings)

        def evaluate_rule(self, rule: AlertRule, now: Any = None) -> EvaluationOutcome:
            return EvaluationOutcome(rule=rule, outcome=CheckOutcome.OK_NO_MATCH)

    with (
        patch("src.alerts.worker.cli_worker.load_app_settings", return_value=isolated_settings),
        patch("src.alerts.worker.cli_worker.AlertEvaluationEngine", _FakeEngine),
        patch("src.alerts.worker.cli_worker.create_notification_router", return_value=MagicMock()),
    ):
        exit_code = run_cli_worker(["--force", "--max-rules", "5"])

    assert exit_code == 0
    assert len(captured_settings) == 1
    assert captured_settings[0].decision_prefilter_enabled is False
    assert captured_settings[0].decision_prefilter_confidence == 0.95


def test_local_scheduler_run_rule_sync_applies_db_settings_overrides() -> None:
    repo = _make_repo()
    try:
        repo.upsert_rule(_make_rule("l1"))
        repo.set_settings(
            {
                "decision_prefilter_enabled": False,
                "decision_prefilter_confidence": 0.85,
            }
        )
        runner = LocalAlertRunner(AlertSettings(decision_prefilter_enabled=True, decision_prefilter_confidence=0.80))
        captured_settings: list[AlertSettings] = []

        class _FakeEngine:
            def __init__(self, settings: AlertSettings, repository: Any, notifier: Any) -> None:
                captured_settings.append(settings)

            def evaluate_rule(self, rule: AlertRule, now: Any = None) -> EvaluationOutcome:
                return EvaluationOutcome(rule=rule, outcome=CheckOutcome.OK_NO_MATCH)

        try:
            with (
                patch("src.alerts.worker.local_scheduler.AlertEvaluationEngine", _FakeEngine),
                patch("src.alerts.worker.local_scheduler.create_notification_router", return_value=MagicMock()),
            ):
                runner.run_rule_sync("l1", repository=repo)
        finally:
            runner.shutdown()

        assert len(captured_settings) == 1
        assert captured_settings[0].decision_prefilter_enabled is False
        assert captured_settings[0].decision_prefilter_confidence == 0.85
    finally:
        repo.close()


def test_alerts_ui_snapshot_caches_and_invalidates_runtime_settings(tmp_path: Path) -> None:
    db_file = tmp_path / "cache_settings.db"
    repo = _make_repo(db_file)
    fake_state: dict[str, Any] = {}
    try:
        repo.set_setting("decision_prefilter_enabled", True)
        invalidate_alerts_ui_cache()
        with patch("src.ui.alerts_cache.st.session_state", fake_state):
            snap1 = load_alerts_ui_snapshot(repo, AlertSettings(sqlite_path=str(db_file)))
            assert snap1.runtime_settings["decision_prefilter_enabled"] is True

            repo.set_setting("decision_prefilter_enabled", False)
            snap_cached = load_alerts_ui_snapshot(repo, AlertSettings(sqlite_path=str(db_file)))
            assert snap_cached.runtime_settings["decision_prefilter_enabled"] is True

            invalidate_alerts_ui_cache()
            snap_fresh = load_alerts_ui_snapshot(repo, AlertSettings(sqlite_path=str(db_file)))
            assert snap_fresh.runtime_settings["decision_prefilter_enabled"] is False
    finally:
        invalidate_alerts_ui_cache()
        repo.close()


def test_apptest_admin_settings_popover_persists_and_updates_caption(tmp_path: Path) -> None:
    db_file = tmp_path / "ui_settings.db"

    def _run_admin(db_path: str) -> None:
        from unittest.mock import MagicMock

        from src.alerts.settings import AlertSettings
        from src.alerts.storage.repository import SqlAlertRepository
        from src.domain.enums import AuthRole
        from src.storage.sqlite_executor import SqliteExecutor
        from src.ui.views.alerts_active_tab import render_active_alerts_tab

        repo = SqlAlertRepository(SqliteExecutor(db_path))
        try:
            render_active_alerts_tab(
                repo,
                MagicMock(),
                AuthRole.ADMIN,
                alert_settings=AlertSettings(sqlite_path=db_path),
                decision_api_available=True,
            )
        finally:
            repo.close()

    at = AppTest.from_function(_run_admin, args=(str(db_file),)).run(timeout=15)
    assert not at.exception
    assert any("Decision Pre-Filter: Online" in c.value for c in at.caption)
    assert len(at.toggle) >= 1
    assert len(at.slider) >= 1

    # Toggle pre-filter off and save settings form
    at.toggle[0].set_value(False)
    at.slider[0].set_value(0.90)
    at.number_input[0].set_value(15)
    at.number_input[1].set_value(60)
    save_btn = next(b for b in at.button if "Save Settings" in b.label)
    save_btn.click().run(timeout=15)

    assert not at.exception
    assert any("Decision Pre-Filter: Disabled" in c.value for c in at.caption)

    check_repo = _make_repo(db_file)
    try:
        stored = check_repo.get_all_settings()
    finally:
        check_repo.close()
    assert stored["decision_prefilter_enabled"] is False
    assert stored["decision_prefilter_confidence"] == pytest.approx(0.90)
    assert stored["default_check_interval_minutes"] == 15
    assert stored["default_cooldown_minutes"] == 60
    invalidate_alerts_ui_cache()


def test_apptest_readonly_hides_admin_settings_controls(tmp_path: Path) -> None:
    db_file = tmp_path / "ui_settings_ro.db"

    def _run_ro(db_path: str) -> None:
        from unittest.mock import MagicMock

        from src.alerts.settings import AlertSettings
        from src.alerts.storage.repository import SqlAlertRepository
        from src.domain.enums import AuthRole
        from src.storage.sqlite_executor import SqliteExecutor
        from src.ui.views.alerts_active_tab import render_active_alerts_tab

        repo = SqlAlertRepository(SqliteExecutor(db_path))
        try:
            render_active_alerts_tab(
                repo,
                MagicMock(),
                AuthRole.READONLY,
                alert_settings=AlertSettings(sqlite_path=db_path),
                decision_api_available=True,
            )
        finally:
            repo.close()

    at = AppTest.from_function(_run_ro, args=(str(db_file),)).run(timeout=15)
    assert not at.exception
    assert any("Decision Pre-Filter: Online" in c.value for c in at.caption)
    assert len(at.toggle) == 0
    assert len(at.slider) == 0
    assert not any("Save Settings" in b.label for b in at.button)

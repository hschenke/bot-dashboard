"""UI end-to-end tests for integrated Alerts views (Read-Only email links, rectification, rule editor)."""

from __future__ import annotations

from pathlib import Path

from src.alerts.enums import ComparisonOperator, DetectorType, RuleStatus, TriggerMode
from src.alerts.models import AlertEvent, AlertRule, ThresholdSpec
from src.alerts.storage.repository import SqlAlertRepository
from src.security.auth import generate_readonly_token
from src.storage.sqlite_executor import SqliteExecutor
from streamlit.testing.v1 import AppTest


def _seed_bogus_alert_db(db_file: Path) -> None:
    repo = SqlAlertRepository(SqliteExecutor(db_file))
    try:
        repo.upsert_rule(
            AlertRule(
                id="bkk1",
                title="BKK Firmus Zusatzbeitragssatz überwachen",
                user_prompt="BKK Firmus Zusatzbeitragssatz >= 2,18 %",
                detector_type=DetectorType.PRICE_THRESHOLD,
                status=RuleStatus.ACTIVE,
                search_query="BKK Firmus Zusatzbeitragssatz aktuell",
                threshold=ThresholdSpec(
                    operator=ComparisonOperator.GTE,
                    target_value=2.18,
                    unit="%",
                ),
                trigger_mode=TriggerMode.ON_STATE_CHANGE,
                last_condition_met=True,
                last_value_text="226 %",
                last_triggered_at="2026-11-19T16:31:00+00:00",
                total_triggers=1,
                created_at="2026-11-19T10:00:00+00:00",
                updated_at="2026-11-19T16:31:00+00:00",
            )
        )
        repo.save_event(
            AlertEvent(
                id="ev_bogus",
                rule_id="bkk1",
                rule_title="BKK Firmus Zusatzbeitragssatz überwachen",
                detector_type=DetectorType.PRICE_THRESHOLD,
                headline="BKK Firmus Zusatzbeitragssatz überwachen (226 %)",
                summary="Aktueller Wert: 226 % (aus Web-Suche ermittelt) – Bedingung >= 2,18 % ist erfüllt.",
                measured_display="226 %",
                source_url="https://news.google.com/rss/articles/example",
                notification_succeeded=True,
                created_at="2026-11-19T16:31:00+00:00",
            )
        )
    finally:
        repo.close()


class TestEmailLinkAdminFlowAndRectification:
    def test_readonly_email_link_provides_admin_login_and_start_page_and_allows_rectification(
        self,
        tmp_path: Path,
    ) -> None:
        db_file = tmp_path / "email_flow.db"
        _seed_bogus_alert_db(db_file)
        secret_pw = "AdminPass!2026"
        ro_token = generate_readonly_token(secret_pw, scope="events")

        def _render_ro(db_path: str, pw: str, tok: str) -> None:
            import streamlit as st
            from src.alerts.storage.repository import SqlAlertRepository
            from src.config.settings import AppSettings
            from src.domain.enums import AuthRole
            from src.storage.sqlite_executor import SqliteExecutor
            from src.ui.views.alerts_history_tab import render_alerts_history_tab

            st.query_params["page"] = "alerts"
            st.query_params["alert_tab"] = "history"
            st.query_params["event_id"] = "ev_bogus"
            st.query_params["token"] = tok
            r = SqlAlertRepository(SqliteExecutor(db_path))
            try:
                render_alerts_history_tab(r, role=AuthRole.READONLY, settings=AppSettings(app_password=pw))
            finally:
                r.close()

        at_ro = AppTest.from_function(_render_ro, args=(str(db_file), secret_pw, ro_token)).run()
        assert not at_ro.exception
        assert at_ro.button(key="ro_main_admin_login_btn") is not None
        assert at_ro.button(key="ro_main_home_btn") is not None
        assert not any("rectify_btn" in (b.key or "") for b in at_ro.button)

        def _render_admin(db_path: str, pw: str) -> None:
            import streamlit as st
            from src.alerts.storage.repository import SqlAlertRepository
            from src.config.settings import AppSettings
            from src.domain.enums import AuthRole
            from src.storage.sqlite_executor import SqliteExecutor
            from src.ui.views.alerts_history_tab import render_alerts_history_tab

            st.query_params["event_id"] = "ev_bogus"
            r = SqlAlertRepository(SqliteExecutor(db_path))
            try:
                render_alerts_history_tab(r, role=AuthRole.ADMIN, settings=AppSettings(app_password=pw))
            finally:
                r.close()

        at = AppTest.from_function(_render_admin, args=(str(db_file), secret_pw)).run()
        assert not at.exception
        assert at.button(key="rectify_btn_focus_ev_bogus") is not None

        at = at.button(key="rectify_btn_focus_ev_bogus").click().run()
        assert not at.exception
        at.text_input(key="corr_val_focus_ev_bogus").set_value("2,18 %")
        at = at.button(key="confirm_rectify_focus_ev_bogus").click().run()
        assert not at.exception

        verify_repo = SqlAlertRepository(SqliteExecutor(db_file))
        try:
            assert verify_repo.get_event("ev_bogus") is None
            fixed_rule = verify_repo.get_rule("bkk1")
            assert fixed_rule is not None
            assert fixed_rule.last_value_text == "2,18 %"
            assert fixed_rule.last_condition_met is False
            assert fixed_rule.total_triggers == 0
        finally:
            verify_repo.close()

    def test_readonly_go_to_start_page_clears_deep_link_params(
        self,
        tmp_path: Path,
    ) -> None:
        db_file = tmp_path / "start_page_flow.db"
        _seed_bogus_alert_db(db_file)
        secret_pw = "AdminPass!2026"
        ro_token = generate_readonly_token(secret_pw, scope="events")

        def _render(db_path: str, pw: str, tok: str) -> None:
            import streamlit as st
            from src.alerts.storage.repository import SqlAlertRepository
            from src.config.settings import AppSettings
            from src.domain.enums import AuthRole
            from src.storage.sqlite_executor import SqliteExecutor
            from src.ui.views.alerts_history_tab import render_alerts_history_tab

            if "_initialized" not in st.session_state:
                st.session_state["_initialized"] = True
                st.query_params["view"] = "events"
                st.query_params["event_id"] = "ev_bogus"
                st.query_params["token"] = tok
            r = SqlAlertRepository(SqliteExecutor(db_path))
            try:
                render_alerts_history_tab(r, role=AuthRole.READONLY, settings=AppSettings(app_password=pw))
            finally:
                r.close()

        at = AppTest.from_function(_render, args=(str(db_file), secret_pw, ro_token)).run()
        assert not at.exception
        at = at.button(key="ro_main_home_btn").click().run()
        assert not at.exception
        assert "token" not in at.query_params
        assert "view" not in at.query_params
        assert "event_id" not in at.query_params

    def test_admin_can_edit_rule_target_url_and_reset_bogus_state(
        self,
        tmp_path: Path,
    ) -> None:
        db_file = tmp_path / "edit_rule_flow.db"
        _seed_bogus_alert_db(db_file)

        def _render(db_path: str) -> None:
            from unittest.mock import MagicMock

            from src.alerts.storage.repository import SqlAlertRepository
            from src.domain.enums import AuthRole
            from src.storage.sqlite_executor import SqliteExecutor
            from src.ui.views.alerts_active_tab import render_active_alerts_tab

            r = SqlAlertRepository(SqliteExecutor(db_path))
            try:
                render_active_alerts_tab(r, MagicMock(), AuthRole.ADMIN)
            finally:
                r.close()

        at = AppTest.from_function(_render, args=(str(db_file),)).run()
        assert not at.exception

        at = at.button(key="edit_bkk1").click().run()
        assert not at.exception

        at.text_input(key="ed_bkk1_url").set_value("https://www.bkk-firmus.de/beitraege")
        at.text_input(key="ed_bkk1_lastval").set_value("")
        at.checkbox(key="ed_bkk1_reset_state").check()
        at = at.button(key="ed_bkk1_save").click().run()
        assert not at.exception

        verify_repo = SqlAlertRepository(SqliteExecutor(db_file))
        try:
            updated = verify_repo.get_rule("bkk1")
            assert updated is not None
            assert updated.target_url == "https://www.bkk-firmus.de/beitraege"
            assert updated.last_value_text == ""
            assert updated.last_condition_met is False
            assert updated.last_triggered_at == ""
            assert updated.last_triggered_value is None
        finally:
            verify_repo.close()

    def test_admin_can_configure_on_new_extreme_and_step_width(
        self,
        tmp_path: Path,
    ) -> None:
        db_file = tmp_path / "extreme_step_flow.db"
        _seed_bogus_alert_db(db_file)

        def _render(db_path: str) -> None:
            from unittest.mock import MagicMock

            from src.alerts.storage.repository import SqlAlertRepository
            from src.domain.enums import AuthRole
            from src.storage.sqlite_executor import SqliteExecutor
            from src.ui.views.alerts_active_tab import render_active_alerts_tab

            r = SqlAlertRepository(SqliteExecutor(db_path))
            try:
                render_active_alerts_tab(r, MagicMock(), AuthRole.ADMIN)
            finally:
                r.close()

        at = AppTest.from_function(_render, args=(str(db_file),)).run()
        assert not at.exception

        at = at.button(key="edit_bkk1").click().run()
        assert not at.exception

        at = at.selectbox(key="ed_bkk1_trig").select(TriggerMode.ON_NEW_EXTREME).run()
        assert not at.exception
        at.number_input(key="ed_bkk1_step").set_value(0.5)
        at = at.button(key="ed_bkk1_save").click().run()
        assert not at.exception

        verify_repo = SqlAlertRepository(SqliteExecutor(db_file))
        try:
            updated = verify_repo.get_rule("bkk1")
            assert updated is not None
            assert updated.trigger_mode == TriggerMode.ON_NEW_EXTREME
            assert updated.threshold.extreme_step == 0.5
        finally:
            verify_repo.close()

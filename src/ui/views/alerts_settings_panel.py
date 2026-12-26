"""Compact Admin runtime settings popover for the integrated Alerts page."""

from __future__ import annotations

import streamlit as st

from src.alerts.constants import MAX_CHECK_INTERVAL_MINUTES, MIN_CHECK_INTERVAL_MINUTES
from src.alerts.settings import (
    MAX_COOLDOWN_MINUTES,
    MAX_DECISION_PREFILTER_CONFIDENCE,
    MIN_COOLDOWN_MINUTES,
    MIN_DECISION_PREFILTER_CONFIDENCE,
    AlertSettings,
)
from src.alerts.storage.repository import SqlAlertRepository
from src.ui.alerts_cache import invalidate_alerts_ui_cache


def render_runtime_settings_popover(
    repository: SqlAlertRepository,
    alert_settings: AlertSettings,
    prefilter_caption: str,
) -> None:
    """Renders a compact inline Settings popover persisting editable defaults to the alert DB."""
    with st.popover("⚙️ Settings", width="stretch"):
        st.caption(prefilter_caption)
        with st.form("alert_runtime_settings_form"):
            prefilter_enabled = st.toggle(
                "Decision Pre-Filter",
                value=bool(alert_settings.decision_prefilter_enabled),
                help=(
                    "Uses gemini-decision-2 to filter irrelevant checks before calling "
                    "the main LLM. Takes effect immediately for UI and GitHub Actions workers."
                ),
            )
            clamped_conf = min(
                MAX_DECISION_PREFILTER_CONFIDENCE,
                max(
                    MIN_DECISION_PREFILTER_CONFIDENCE,
                    float(alert_settings.decision_prefilter_confidence),
                ),
            )
            prefilter_confidence = st.slider(
                "Confidence Threshold",
                min_value=MIN_DECISION_PREFILTER_CONFIDENCE,
                max_value=MAX_DECISION_PREFILTER_CONFIDENCE,
                value=round(clamped_conf, 2),
                step=0.05,
                format="%.2f",
                help="Minimum confidence required to skip the main LLM call.",
            )
            col_int, col_cd = st.columns(2)
            with col_int:
                default_interval = int(
                    st.number_input(
                        "Default Interval (min)",
                        min_value=MIN_CHECK_INTERVAL_MINUTES,
                        max_value=MAX_CHECK_INTERVAL_MINUTES,
                        value=min(
                            MAX_CHECK_INTERVAL_MINUTES,
                            max(
                                MIN_CHECK_INTERVAL_MINUTES,
                                int(alert_settings.default_check_interval_minutes),
                            ),
                        ),
                        step=5,
                    )
                )
            with col_cd:
                default_cooldown = int(
                    st.number_input(
                        "Default Cooldown (min)",
                        min_value=MIN_COOLDOWN_MINUTES,
                        max_value=MAX_COOLDOWN_MINUTES,
                        value=min(
                            MAX_COOLDOWN_MINUTES,
                            max(
                                MIN_COOLDOWN_MINUTES,
                                int(alert_settings.default_cooldown_minutes),
                            ),
                        ),
                        step=15,
                    )
                )
            submitted = st.form_submit_button("💾 Save Settings", type="primary", width="stretch")

        if submitted:
            repository.set_settings(
                {
                    "decision_prefilter_enabled": bool(prefilter_enabled),
                    "decision_prefilter_confidence": round(float(prefilter_confidence), 2),
                    "default_check_interval_minutes": default_interval,
                    "default_cooldown_minutes": default_cooldown,
                }
            )
            invalidate_alerts_ui_cache()
            st.session_state["_alerts_post_save_feedback"] = {
                "level": "success",
                "message": "Alert settings saved.",
            }
            st.rerun()

"""Compact Admin Decision-Verwaltung popover for the integrated Alerts page."""

from __future__ import annotations

import streamlit as st

from src.alerts.settings import (
    MAX_DECISION_PREFILTER_CONFIDENCE,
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
    """Renders a compact left-aligned Decision-Verwaltung popover persisted to the alert DB."""
    with st.popover("⚙️ Decision-Verwaltung"):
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
            submitted = st.form_submit_button("💾 Save Settings", type="primary", width="stretch")

        if submitted:
            repository.set_settings(
                {
                    "decision_prefilter_enabled": bool(prefilter_enabled),
                    "decision_prefilter_confidence": round(float(prefilter_confidence), 2),
                }
            )
            invalidate_alerts_ui_cache()
            st.session_state["_alerts_post_save_feedback"] = {
                "level": "success",
                "message": "Alert settings saved.",
            }
            st.rerun()

"""Active Alerts tab: compact KPI bar and collapsible alert cards."""

from __future__ import annotations

import inspect
from dataclasses import replace

import streamlit as st
from ai_brain import is_decision_api_available

from src.alerts.constants import INTERVAL_PRESETS_MINUTES
from src.alerts.detectors.diagnostics import deserialize_diagnostics, format_diagnostics_one_liner
from src.alerts.detectors.rule_compiler import utc_now_iso
from src.alerts.enums import CheckOutcome, RuleStatus
from src.alerts.models import AlertRule, CheckLogEntry
from src.alerts.sanitization import escape_html
from src.alerts.settings import AlertSettings, apply_db_settings_overrides
from src.alerts.storage.repository import SqlAlertRepository
from src.alerts.worker.dispatcher import AlertWorkDispatcher
from src.domain.enums import AuthRole
from src.ui.alerts_cache import AlertsUiSnapshot, invalidate_alerts_ui_cache
from src.ui.views.alerts_diagnostics import (
    render_check_log_diagnostics,
    render_last_error_diagnostics,
)
from src.ui.views.alerts_formatters import (
    DETECTOR_LABELS,
    OUTCOME_BADGES,
    STATUS_BADGES,
    TRIGGER_LABELS,
    build_active_kpi_html,
    build_rule_info_html,
    count_decision_prefilter_saves,
    format_ai_brain_badge,
    format_decision_prefilter_caption,
    format_interval_label,
    format_iso_timestamp,
)
from src.ui.views.alerts_rule_editor import render_rule_editor_panel
from src.ui.views.alerts_settings_panel import render_runtime_settings_popover

_EXPANDER_SUPPORTS_KEY = "key" in inspect.signature(st.expander).parameters
_STATUS_ICONS: dict[RuleStatus, str] = {
    RuleStatus.ACTIVE: "🟢",
    RuleStatus.PAUSED: "⏸️",
    RuleStatus.ERROR: "🔴",
}


def _render_post_save_feedback() -> None:
    feedback = st.session_state.pop("_alerts_post_save_feedback", None)
    if not isinstance(feedback, dict):
        return
    level = str(feedback.get("level", "success"))
    message = str(feedback.get("message", "")).strip()
    if feedback.get("balloons"):
        st.balloons()
    if not message:
        return
    if level == "triggered":
        st.success(message, icon=":material/notifications_active:")
        st.toast(message, icon=":material/notifications_active:")
    elif level == "warning":
        st.warning(message)
        st.toast(message, icon="⚠️")
    elif level == "info":
        st.info(message)
        st.toast(message)
    else:
        st.success(message)
        st.toast(message, icon="✅")


def _was_triggered_on_last_check(rule: AlertRule, logs: list[CheckLogEntry]) -> bool:
    if logs:
        return logs[0].outcome == CheckOutcome.TRIGGERED
    return bool(
        rule.last_triggered_at
        and rule.last_checked_at
        and rule.last_triggered_at == rule.last_checked_at
    )


def render_active_alerts_tab(
    repository: SqlAlertRepository,
    dispatcher: AlertWorkDispatcher,
    role: AuthRole,
    *,
    snapshot: AlertsUiSnapshot | None = None,
    alert_settings: AlertSettings | None = None,
    decision_api_available: bool | None = None,
) -> None:
    """Renders compact KPI tiles and collapsible cards for all configured alert rules."""
    _render_post_save_feedback()
    if snapshot is not None:
        rules = list(snapshot.rules)
        logs_map: dict[str, list[CheckLogEntry]] = {
            rid: list(entries) for rid, entries in snapshot.logs_by_rule.items()
        }
    else:
        rules = repository.list_rules()
        logs_map = repository.list_recent_check_logs_by_rule(per_rule_limit=8) if rules else {}
    effective_settings = (
        alert_settings
        if alert_settings is not None and snapshot is not None
        else apply_db_settings_overrides(
            alert_settings if alert_settings is not None else AlertSettings(),
            repository,
        )
    )
    if decision_api_available is None:
        api_key_hint = "configured" if effective_settings.has_gemini_configured else ""
        prefilter_available = is_decision_api_available(api_key=api_key_hint, allow_paid=True)
    else:
        prefilter_available = decision_api_available
    prefilter_caption = format_decision_prefilter_caption(
        enabled=effective_settings.decision_prefilter_enabled,
        available=prefilter_available,
        saved_calls=count_decision_prefilter_saves(logs_map),
    )
    active_kpi_html = build_active_kpi_html(
        sum(1 for r in rules if r.status == RuleStatus.ACTIVE)
    )
    if role == AuthRole.ADMIN:
        _render_active_header_with_admin(
            active_kpi_html,
            repository,
            effective_settings,
            prefilter_caption,
        )
    else:
        st.markdown(active_kpi_html, unsafe_allow_html=True)

    if not rules:
        st.info(
            "No alerts configured yet. Switch to the **➕ New Alert** tab above "
            "to create a Weather, Price, Web Search, or Page Change alert."
        )
    else:
        for rule in rules:
            _render_single_rule_card(rule, logs_map.get(rule.id, []), repository, dispatcher, role)


def _render_active_header_with_admin(
    active_kpi_html: str,
    repository: SqlAlertRepository,
    effective_settings: AlertSettings,
    prefilter_caption: str,
) -> None:
    try:
        with st.container(horizontal=True, vertical_alignment="center", key="alerts_top_toolbar"):
            st.markdown(active_kpi_html, unsafe_allow_html=True, width="content")
            render_runtime_settings_popover(repository, effective_settings, prefilter_caption)
    except TypeError:
        col_kpi, col_cfg, _spacer = st.columns([0.18, 0.38, 0.44], vertical_alignment="center")
        with col_kpi:
            st.markdown(active_kpi_html, unsafe_allow_html=True)
        with col_cfg:
            render_runtime_settings_popover(repository, effective_settings, prefilter_caption)


def _build_expander_label(rule: AlertRule, *, triggered_last_check: bool = False) -> str:
    icon = "🚨" if triggered_last_check else _STATUS_ICONS[rule.status]
    interval = format_interval_label(rule.check_interval_minutes)
    status_suffix = " · Triggered" if triggered_last_check else ""
    warn_suffix = (
        " · ⚠️"
        if not triggered_last_check and rule.last_error and rule.status != RuleStatus.ERROR
        else ""
    )
    if rule.last_value_text:
        val = rule.last_value_text.strip().replace("`", "'")
        short_val = val[:28] + ("…" if len(val) > 28 else "")
        return f"{icon} **{rule.title}** · `{short_val}` · ⏱️ {interval}{status_suffix}{warn_suffix}"
    return f"{icon} **{rule.title}** · ⏱️ {interval}{status_suffix}{warn_suffix}"


def _open_expander(label: str, key: str, expanded: bool = False):
    if _EXPANDER_SUPPORTS_KEY:
        return st.expander(label, expanded=expanded, key=key)
    return st.expander(label, expanded=expanded)


def _render_single_rule_card(
    rule: AlertRule,
    logs: list[CheckLogEntry],
    repository: SqlAlertRepository,
    dispatcher: AlertWorkDispatcher,
    role: AuthRole,
) -> None:
    is_confirming_delete = st.session_state.get("confirm_delete_rule_id") == rule.id
    is_editing = st.session_state.get("edit_rule_id") == rule.id
    triggered_last_check = _was_triggered_on_last_check(rule, logs)
    label = _build_expander_label(rule, triggered_last_check=triggered_last_check)
    expanded = is_confirming_delete or is_editing

    def _render_expander() -> None:
        with _open_expander(label, f"alert_box_{rule.id}", expanded):
            _render_rule_header(rule)
            _render_rule_details(rule, logs)
            if role == AuthRole.ADMIN:
                _render_admin_controls(rule, repository, dispatcher, is_confirming_delete, is_editing)
            _render_check_logs(rule.id, logs)

    if triggered_last_check:
        with st.container(key=f"alert_card_triggered_{rule.id}"):
            _render_expander()
    else:
        _render_expander()


def _render_rule_header(rule: AlertRule) -> None:
    top_left, top_right = st.columns([3.8, 1.2])
    with top_left:
        st.markdown(f"**{STATUS_BADGES[rule.status]} · {rule.title}**")
        st.caption(
            f"{DETECTOR_LABELS[rule.detector_type]}  •  "
            f"Interval: **{format_interval_label(rule.check_interval_minutes)}**  •  "
            f"**{format_ai_brain_badge(rule.ai_tier)}**  •  "
            f"{TRIGGER_LABELS[rule.trigger_mode]}"
        )
    with top_right:
        if rule.last_value_text:
            st.metric("Last Value", rule.last_value_text)
        else:
            st.caption("Pending")


def _render_rule_details(rule: AlertRule, logs: list[CheckLogEntry]) -> None:
    user_text = rule.condition_description or rule.user_prompt
    if user_text:
        st.markdown(
            f"<p style='font-size:0.9rem;margin:2px 0 6px 0;color:#e2e8f0;'>{escape_html(user_text)}</p>",
            unsafe_allow_html=True,
        )
    info_html = build_rule_info_html(rule)
    if info_html:
        st.markdown(
            f"<div style='font-size:0.8rem;color:#94a3b8;margin-bottom:8px;'>{info_html}</div>",
            unsafe_allow_html=True,
        )

    meta1, meta2, meta3 = st.columns(3)
    meta1.caption(f"🕓 Last Check: **{format_iso_timestamp(rule.last_checked_at)}**")
    meta2.caption(f"⏭️ Next Check: **{format_iso_timestamp(rule.next_check_at)}**")
    meta3.caption(
        f":material/notifications: Triggers: **{rule.total_triggers}**",
        help="Counts triggered alerts. The initial baseline reading is stored as reference.",
    )
    render_last_error_diagnostics(rule, logs)


def _render_admin_controls(
    rule: AlertRule,
    repository: SqlAlertRepository,
    dispatcher: AlertWorkDispatcher,
    is_confirming_delete: bool,
    is_editing: bool,
) -> None:
    clicked_check = False
    b1, b2, b3, b4, b5 = st.columns([1.2, 1.1, 1.0, 1.2, 0.9])
    with b1:
        if st.button("▶️ Check Now", key=f"chk_{rule.id}", width="stretch"):
            clicked_check = True
    with b2:
        is_active = rule.status == RuleStatus.ACTIVE
        label = "⏸️ Pause" if is_active else "▶️ Resume"
        next_status = RuleStatus.PAUSED if is_active else RuleStatus.ACTIVE
        if st.button(label, key=f"tgl_{rule.id}", width="stretch"):
            repository.set_rule_status(rule.id, next_status, utc_now_iso())
            invalidate_alerts_ui_cache()
            st.rerun()
    with b3:
        if st.button("✏️ Edit", key=f"edit_{rule.id}", disabled=is_editing, width="stretch"):
            st.session_state["edit_rule_id"] = rule.id
            st.session_state.pop("confirm_delete_rule_id", None)
            st.rerun()
    with b4:
        _render_interval_selector(rule, repository)
    with b5:
        if st.button("🗑️ Delete", key=f"del_{rule.id}", disabled=is_confirming_delete, width="stretch"):
            st.session_state["confirm_delete_rule_id"] = rule.id
            st.session_state.pop("edit_rule_id", None)
            st.session_state.pop(f"confirm_del_chk_{rule.id}", None)
            st.rerun()

    # Render spinner full-width below the button row (streamlit-standards).
    if clicked_check:
        _trigger_manual_check(rule, repository, dispatcher)

    if is_editing:
        render_rule_editor_panel(rule, repository, dispatcher)
    if is_confirming_delete:
        _render_delete_confirmation(rule, repository)


def _trigger_manual_check(
    rule: AlertRule,
    repository: SqlAlertRepository,
    dispatcher: AlertWorkDispatcher,
) -> None:
    with st.spinner(f"Checking »{rule.title}«..."):
        outcome, msg = dispatcher.check_rule_now(rule.id, repository=repository)
    invalidate_alerts_ui_cache()
    if outcome and outcome.outcome == CheckOutcome.TRIGGERED:
        st.toast(f"Alert triggered: {rule.title}", icon=":material/notifications_active:")
    else:
        st.toast(msg)
    st.rerun()


def _render_interval_selector(rule: AlertRule, repository: SqlAlertRepository) -> None:
    presets = list(INTERVAL_PRESETS_MINUTES)
    curr_idx = presets.index(rule.check_interval_minutes) if rule.check_interval_minutes in presets else 3
    new_interval = st.selectbox(
        "Interval",
        options=presets,
        index=curr_idx,
        key=f"int_{rule.id}",
        label_visibility="collapsed",
        format_func=lambda m: f"⏱️ {format_interval_label(m)}",
    )
    if new_interval != rule.check_interval_minutes:
        repository.upsert_rule(replace(rule, check_interval_minutes=new_interval, updated_at=utc_now_iso()))
        invalidate_alerts_ui_cache()
        st.rerun()


def _render_delete_confirmation(rule: AlertRule, repository: SqlAlertRepository) -> None:
    with st.container(border=True):
        st.warning(
            f"⚠️ Permanently delete **{rule.title}**? "
            "All check logs and seen items for this alert will be removed."
        )
        confirmed = st.checkbox("Yes, permanently delete this alert", key=f"confirm_del_chk_{rule.id}")
        c_cancel, c_confirm = st.columns(2)
        with c_cancel:
            if st.button("✖️ Cancel", key=f"cancel_del_{rule.id}", width="stretch"):
                st.session_state.pop("confirm_delete_rule_id", None)
                st.session_state.pop(f"confirm_del_chk_{rule.id}", None)
                st.rerun()
        with c_confirm:
            if st.button(
                "🗑️ Delete Permanently",
                key=f"confirm_del_{rule.id}",
                type="primary",
                disabled=not confirmed,
                width="stretch",
            ):
                st.session_state.pop("confirm_delete_rule_id", None)
                st.session_state.pop(f"confirm_del_chk_{rule.id}", None)
                repository.delete_rule(rule.id)
                invalidate_alerts_ui_cache()
                st.toast(f"Alert deleted: {rule.title}")
                st.rerun()


def _render_check_logs(rule_id: str, logs: list[CheckLogEntry]) -> None:
    with _open_expander("📋 Check Logs", key=f"alert_logs_{rule_id}"):
        if not logs:
            st.caption("No check logs yet.")
            return
        has_details = any(bool(log.details_json) for log in logs)
        show_details = (
            st.checkbox("🔎 Show detailed diagnostic trace", value=False, key=f"diag_trace_{rule_id}")
            if has_details
            else False
        )
        for log in logs:
            val_part = f" · `{log.measured_display}`" if log.measured_display else ""
            st.markdown(
                f"- `{format_iso_timestamp(log.created_at)}` — "
                f"**{OUTCOME_BADGES[log.outcome]}**{val_part} ({log.duration_ms} ms): {log.message}"
            )
            diag = deserialize_diagnostics(log.details_json) if log.details_json else None
            if diag is not None:
                one_liner = format_diagnostics_one_liner(diag)
                if one_liner:
                    st.caption(f"↳ {one_liner}")
                if show_details:
                    render_check_log_diagnostics(diag)

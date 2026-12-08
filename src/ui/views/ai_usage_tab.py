"""AI-Brain Tab 4 (Verbrauch): Paid-Kostenübersicht, Aufschlüsselung & Budget-Schutz."""

from __future__ import annotations

import datetime
from collections.abc import Callable

import requests
import streamlit as st
from ai_brain import (
    AIWebsearchBrain,
    BrainError,
    PaidBudgetPolicy,
    PaidUsageRow,
    PaidUsageSummary,
    SecretStatusEntry,
    compute_paid_spend_totals,
)

from src.checks.ai_budget_alerts import (
    build_ai_budget_alert_email_content,
    evaluate_ai_budget_level,
    resolve_ai_budget_recipient,
)
from src.checks.email_alerts import is_valid_email_address, send_resend_email
from src.config.settings import AppSettings
from src.ui.views.ai_task_overlay import invalidate_ai_ui_cache

_PERIOD_OPTIONS: tuple[str, ...] = (
    "Heute",
    "7 Tage",
    "Dieser Monat",
    "30 Tage",
    "Gesamt",
)


def _format_usd(amount: float) -> str:
    if amount <= 0.0:
        return "$0.00"
    if amount < 0.001:
        return f"${amount:.4f}"
    if amount < 1.0:
        return f"${amount:.3f}"
    return f"${amount:.2f}"


def _format_short_date(iso_date: str, *, include_year: bool = False) -> str:
    try:
        dt = datetime.date.fromisoformat(iso_date.strip()[:10])
        return dt.strftime("%d.%m.%y" if include_year else "%d.%m.")
    except ValueError:
        return iso_date


def _format_tokens(total: int) -> str:
    if total >= 1_000_000:
        return f"{total / 1_000_000:.2f}M"
    if total >= 1_000:
        return f"{total / 1_000:.1f}k"
    return str(total)


def build_paid_usage_summary_from_state(
    usage_daily: list[PaidUsageRow],
    policy: PaidBudgetPolicy,
    secret_statuses: list[SecretStatusEntry],
) -> PaidUsageSummary:
    """Erstellt die Paid-Verbrauchsübersicht rein aus dem geladenen UI-State (0 Extra-DB-Calls)."""
    norm_policy = (
        policy
        if isinstance(policy, PaidBudgetPolicy)
        else PaidBudgetPolicy.model_validate(
            policy.model_dump() if hasattr(policy, "model_dump") else policy
        )
    )
    norm_rows = [
        r
        if isinstance(r, PaidUsageRow)
        else PaidUsageRow.model_validate(r.model_dump() if hasattr(r, "model_dump") else r)
        for r in usage_daily
        if getattr(r, "budget_kind", "paid") == "paid"
    ]
    today_usd, month_usd, last_30d_usd, total_usd = compute_paid_spend_totals(norm_rows)
    paid_keys = [
        s.env_name
        for s in secret_statuses
        if s.is_configured and s.env_name.strip().upper().endswith("_PAID_API_KEY")
    ]
    if not paid_keys:
        is_active, reason = False, "Kein Paid-API-Key (`*_PAID_API_KEY`) konfiguriert."
    elif not norm_policy.paid_enabled:
        is_active, reason = False, "Paid-Modelle global pausiert."
    elif norm_policy.monthly_limit_usd > 0.0 and month_usd >= norm_policy.monthly_limit_usd:
        is_active, reason = False, f"Monats-Limit (${norm_policy.monthly_limit_usd:.2f}) erreicht."
    else:
        is_active, reason = True, ""
    return PaidUsageSummary(
        today_usd=today_usd,
        current_month_usd=month_usd,
        last_30d_usd=last_30d_usd,
        total_usd=total_usd,
        total_paid_calls=sum(r.call_count for r in norm_rows),
        total_paid_input_tokens=sum(r.input_tokens for r in norm_rows),
        total_paid_output_tokens=sum(r.output_tokens for r in norm_rows),
        total_paid_thought_tokens=sum(r.thought_tokens for r in norm_rows),
        budget_policy=norm_policy,
        paid_keys_configured=paid_keys,
        is_paid_active=is_active,
        paid_block_reason=reason,
        rows=norm_rows,
    )


def _filter_rows_by_period(rows: list[PaidUsageRow], period: str) -> list[PaidUsageRow]:
    now = datetime.datetime.now(datetime.UTC)
    if period == "Heute":
        today_str = now.strftime("%Y-%m-%d")
        return [r for r in rows if r.usage_date == today_str]
    if period == "7 Tage":
        cutoff = (now - datetime.timedelta(days=6)).strftime("%Y-%m-%d")
        return [r for r in rows if r.usage_date >= cutoff]
    if period == "Dieser Monat":
        month_prefix = now.strftime("%Y-%m")
        return [r for r in rows if r.usage_date.startswith(month_prefix)]
    if period == "30 Tage":
        cutoff = (now - datetime.timedelta(days=29)).strftime("%Y-%m-%d")
        return [r for r in rows if r.usage_date >= cutoff]
    return list(rows)


def _render_status_and_kpis(summary: PaidUsageSummary) -> None:
    pol = summary.budget_policy
    if not summary.paid_keys_configured:
        st.info("⚪ **No Paid Keys** — Hinterlege einen `*_PAID_API_KEY` unter **🔐 Vault**, um Paid in Fast/Standard/Deep zu aktivieren.")
    elif not pol.paid_enabled:
        st.warning("⏸️ **Paused** — Paid-Modelle sind aktuell pausiert (alle Modi laufen kostenfrei auf Free).")
    elif not summary.is_paid_active:
        st.error(f"🔴 **Monthly Limit Reached** — {summary.paid_block_reason} (automatischer Free-Fallback aktiv).")
    else:
        keys_txt = ", ".join(summary.paid_keys_configured[:4])
        st.caption(f"🟢 **Paid Active** · Aktive Keys: `{keys_txt}`")

    month_delta = None
    if pol.monthly_limit_usd > 0.0:
        pct = min(999, round((summary.current_month_usd / pol.monthly_limit_usd) * 100))
        month_delta = f"{pct}% von ${pol.monthly_limit_usd:.2f}"

    with st.container(key="ai_usage_kpi_row"):
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.metric("Heute", _format_usd(summary.today_usd))
        with k2:
            st.metric("Dieser Monat", _format_usd(summary.current_month_usd), delta=month_delta)
        with k3:
            st.metric("30 Tage", _format_usd(summary.last_30d_usd))
        with k4:
            st.metric("Gesamt", _format_usd(summary.total_usd))

    tok_sum = summary.total_paid_input_tokens + summary.total_paid_output_tokens
    st.caption(
        f"Paid-Calls gesamt: **{summary.total_paid_calls}** · "
        f"Tokens: **{_format_tokens(tok_sum)}** "
        f"(In {_format_tokens(summary.total_paid_input_tokens)} / "
        f"Out {_format_tokens(summary.total_paid_output_tokens)} / "
        f"Thought {_format_tokens(summary.total_paid_thought_tokens)})"
    )

    if (
        pol.monthly_limit_usd > 0.0
        and summary.is_paid_active
        and (summary.current_month_usd / pol.monthly_limit_usd) * 100.0 >= pol.warning_threshold_pct
    ):
        pct_now = round((summary.current_month_usd / pol.monthly_limit_usd) * 100)
        st.warning(f"⚠️ Monatsverbrauch bei **{pct_now}%** des Limits (${pol.monthly_limit_usd:.2f}).")


def _send_ai_budget_test_email(
    settings: AppSettings,
    summary: PaidUsageSummary,
) -> None:
    policy = summary.budget_policy
    recipient = resolve_ai_budget_recipient(policy, settings)
    if not recipient:
        st.session_state["ai_brain_feedback"] = {
            "level": "warning",
            "message": "Bitte zuerst eine gültige Empfänger-Adresse hinterlegen.",
            "persistent": True,
        }
        st.rerun()
    level, usage_pct = evaluate_ai_budget_level(summary.current_month_usd, policy)
    subject, body = build_ai_budget_alert_email_content(
        summary.current_month_usd,
        policy,
        level,
        usage_pct,
        is_test=True,
    )
    try:
        send_resend_email(settings, recipient, subject, body)
        st.session_state["ai_brain_feedback"] = {
            "level": "success",
            "message": f"AI-Budget Test-E-Mail an {recipient} gesendet.",
        }
    except (requests.RequestException, ValueError, RuntimeError) as exc:
        st.session_state["ai_brain_feedback"] = {
            "level": "error",
            "message": f"E-Mail-Versand fehlgeschlagen ({exc}).",
            "persistent": True,
        }
    st.rerun()


def _render_budget_controls(
    brain: AIWebsearchBrain,
    summary: PaidUsageSummary,
    *,
    is_admin: bool,
    settings: AppSettings | None,
) -> None:
    policy = summary.budget_policy
    resend_ready = settings is not None and settings.has_resend_configured
    default_email_hint = (settings.email_to.strip() if settings else "") or "name@example.com"

    with st.expander("🛡️ Budget-Limit & Paid-Steuerung", expanded=False):
        with st.form("ai_usage_budget_form"):
            c_paid, c_mail = st.columns(2)
            with c_paid:
                paid_enabled = st.checkbox(
                    "💰 Paid-Modelle global aktiv",
                    value=bool(policy.paid_enabled),
                    key="ai_usage_paid_enabled",
                    disabled=not is_admin,
                    help="Bei Deaktivierung fallen Fast, Standard & Deep nahtlos auf Free ($0) zurück.",
                )
            with c_mail:
                email_enabled = st.checkbox(
                    "📧 Email alert enabled",
                    value=bool(policy.email_enabled),
                    key="ai_usage_email_enabled",
                    disabled=not is_admin,
                    help="Sendet bei Überschreitung der Warnschwelle eine E-Mail via Resend (max. 1× pro 24h je Stufe).",
                )
            c_lim, c_warn = st.columns(2)
            with c_lim:
                monthly_limit = st.number_input(
                    "Monats-Limit (USD, 0 = unbegrenzt)",
                    min_value=0.0,
                    max_value=10000.0,
                    step=1.0,
                    value=float(policy.monthly_limit_usd),
                    key="ai_usage_monthly_limit",
                    disabled=not is_admin,
                )
            with c_warn:
                warn_pct = st.number_input(
                    "Warn-Schwelle (%)",
                    min_value=10,
                    max_value=100,
                    step=5,
                    value=int(policy.warning_threshold_pct),
                    key="ai_usage_warn_pct",
                    disabled=not is_admin,
                )
            alert_email = st.text_input(
                "Alert Email",
                value=policy.alert_email,
                placeholder=default_email_hint,
                key="ai_usage_alert_email",
                disabled=not is_admin,
                help="Leer lassen = Fallback auf `EMAIL_TO` aus den Secrets.",
            )
            submitted = st.form_submit_button(
                "💾 Budget-Regeln speichern",
                width="stretch",
                disabled=not is_admin,
            )
        if submitted and is_admin:
            clean_email = (alert_email or "").strip()
            if clean_email and not is_valid_email_address(clean_email):
                st.session_state["ai_brain_feedback"] = {
                    "level": "error",
                    "message": "Bitte eine gültige E-Mail-Adresse eingeben.",
                    "persistent": True,
                }
                st.rerun()
            try:
                brain.set_paid_budget_policy(
                    PaidBudgetPolicy(
                        paid_enabled=bool(paid_enabled),
                        monthly_limit_usd=float(monthly_limit),
                        warning_threshold_pct=int(warn_pct),
                        email_enabled=bool(email_enabled),
                        alert_email=clean_email,
                    )
                )
                invalidate_ai_ui_cache()
                st.session_state["ai_brain_feedback"] = {
                    "level": "success",
                    "message": "Budget-Einstellungen gespeichert.",
                }
            except (BrainError, ValueError) as exc:
                st.session_state["ai_brain_feedback"] = {
                    "level": "error",
                    "message": f"Budget-Regeln konnten nicht gespeichert werden: {exc}",
                    "persistent": True,
                }
            st.rerun()

        st.caption(
            "🟢 Resend ready"
            if resend_ready
            else "⚪ Resend not configured (`RESEND_API_KEY`)"
        )
        if (
            is_admin
            and resend_ready
            and settings is not None
            and st.button("📧 Send Test Email", key="ai_usage_test_email_btn", width="stretch")
        ):
            _send_ai_budget_test_email(settings, summary)


def _aggregate_table(
    rows: list[PaidUsageRow],
    key_fn: Callable[[PaidUsageRow], tuple[str, ...]],
    col_names: tuple[str, ...],
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, ...], list[int | float]] = {}
    for r in rows:
        k = key_fn(r)
        bucket = grouped.setdefault(k, [0, 0, 0.0])
        bucket[0] = int(bucket[0]) + r.call_count
        bucket[1] = int(bucket[1]) + r.input_tokens + r.output_tokens
        bucket[2] = float(bucket[2]) + r.estimated_cost_usd
    sorted_items = sorted(grouped.items(), key=lambda kv: (kv[1][2], kv[1][0]), reverse=True)
    out: list[dict[str, object]] = []
    for k_tuple, vals in sorted_items:
        row_dict: dict[str, object] = dict(zip(col_names, k_tuple, strict=True))
        row_dict["Calls"] = int(vals[0])
        row_dict["Tokens"] = _format_tokens(int(vals[1]))
        row_dict["Kosten (USD)"] = round(float(vals[2]), 6)
        out.append(row_dict)
    return out


def render_usage_tab(
    brain: AIWebsearchBrain,
    *,
    is_admin: bool,
    usage_daily: list[PaidUsageRow] | None = None,
    budget_policy: PaidBudgetPolicy | None = None,
    secret_statuses: list[SecretStatusEntry] | None = None,
    settings: AppSettings | None = None,
) -> None:
    """Rendert den Paid-Verbrauchs- & Budget-Tab im AI-Brain."""
    st.subheader("💰 Paid-Verbrauch & Budget")
    if usage_daily is not None and budget_policy is not None and secret_statuses is not None:
        summary = build_paid_usage_summary_from_state(usage_daily, budget_policy, secret_statuses)
    else:
        summary = brain.get_paid_usage_summary()

    _render_status_and_kpis(summary)
    _render_budget_controls(brain, summary, is_admin=is_admin, settings=settings)

    period = st.radio(
        "Zeitraum",
        options=list(_PERIOD_OPTIONS),
        index=2,
        horizontal=True,
        label_visibility="collapsed",
        key="ai_usage_period_filter",
    )
    filtered = _filter_rows_by_period(summary.rows, period)
    if not filtered:
        st.info("Für diesen Zeitraum liegen noch keine Paid-Verbrauchsdaten vor.")
        return

    daily_totals: dict[str, float] = {}
    for r in filtered:
        daily_totals[r.usage_date] = round(daily_totals.get(r.usage_date, 0.0) + r.estimated_cost_usd, 6)
    if daily_totals:
        multi_year = len({d[:4] for d in daily_totals}) > 1
        chart_rows = [
            {"Tag": _format_short_date(d, include_year=multi_year), "Datum": d, "USD": v}
            for d, v in sorted(daily_totals.items())
        ]
        st.vega_lite_chart(
            chart_rows,
            {
                "mark": {
                    "type": "bar",
                    "cornerRadiusTopLeft": 4,
                    "cornerRadiusTopRight": 4,
                    "color": "#60a5fa",
                    "maxBandSize": 42,
                },
                "encoding": {
                    "x": {
                        "field": "Tag",
                        "type": "ordinal",
                        "sort": None,
                        "axis": {
                            "title": None,
                            "labelAngle": 0,
                            "labelOverlap": "greedy",
                            "labelPadding": 6,
                            "ticks": False,
                        },
                    },
                    "y": {
                        "field": "USD",
                        "type": "quantitative",
                        "axis": {
                            "title": None,
                            "format": "$.3~f",
                            "tickCount": 4,
                            "gridOpacity": 0.25,
                        },
                    },
                    "tooltip": [
                        {"field": "Datum", "title": "Datum"},
                        {"field": "USD", "title": "Kosten", "format": "$.4f"},
                    ],
                },
                "config": {"view": {"stroke": None}},
            },
            width="stretch",
            height=150,
        )

    usd_cfg = {"Kosten (USD)": st.column_config.NumberColumn("Kosten (USD)", format="$%.4f")}
    st.markdown("**Nach App**")
    st.dataframe(
        _aggregate_table(filtered, lambda r: (r.caller_app or "Fleet-App",), ("App",)),
        width="stretch",
        hide_index=True,
        column_config=usd_cfg,
    )

    st.markdown("**Nach Provider & Modell**")
    st.dataframe(
        _aggregate_table(filtered, lambda r: (r.provider or "–", r.model_id or "–"), ("Provider", "Modell")),
        width="stretch",
        hide_index=True,
        column_config=usd_cfg,
    )

    st.markdown("**Nach Modus & Aktion**")
    st.dataframe(
        _aggregate_table(
            filtered,
            lambda r: (r.tier.capitalize() if r.tier else "–", r.action or "–"),
            ("Modus", "Aktion"),
        ),
        width="stretch",
        hide_index=True,
        column_config=usd_cfg,
    )

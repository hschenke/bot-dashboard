"""Display labels and timezone-safe formatters for the integrated Alerts page."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

from src.alerts.enums import (
    AiBrainTier,
    CheckOutcome,
    ComparisonOperator,
    DetectorType,
    RuleStatus,
    TriggerMode,
    WeatherMetric,
)
from src.alerts.models import AlertRule, CheckLogEntry
from src.alerts.sanitization import escape_html, sanitize_display_url

ALERT_TAB_ACTIVE = "📡 Active Alerts"
ALERT_TAB_NEW = "➕ New Alert"
ALERT_TAB_HISTORY = ":material/notifications: Alert History"
ALERT_TAB_LABELS: tuple[str, ...] = (
    ALERT_TAB_ACTIVE,
    ALERT_TAB_NEW,
    ALERT_TAB_HISTORY,
)
ALERT_TAB_SLUGS: tuple[str, ...] = ("active", "new", "history")

AI_TIER_LABELS: dict[AiBrainTier, str] = {
    AiBrainTier.FREE: "Free",
    AiBrainTier.PAID: "Paid",
}

AI_BRAIN_TIER_HELP = (
    "Applies to both AI analysis and web search for this alert: "
    "**Free** (strictly $0 Free-Only with automatic failover) or "
    "**Paid** (Dual-Slot Free+Paid Hybrid + Smart-Merge with Free fallback). "
    "Paid controls and monthly budget live under AI-Brain -> Verbrauch."
)


def format_ai_brain_badge(tier: AiBrainTier) -> str:
    """Formats the compact AI-Brain badge for an alert (`Free` / `Paid`)."""
    return f"🧠 {AI_TIER_LABELS[tier]}"


DETECTOR_LABELS: dict[DetectorType, str] = {
    DetectorType.WEATHER_THRESHOLD: "🌡️ Weather",
    DetectorType.WEB_SEARCH: "🌍 Web Search",
    DetectorType.PRICE_THRESHOLD: "💰 Price & Metric",
    DetectorType.PAGE_CHANGE: "📄 Page Change",
    DetectorType.HTTP_API: "🩺 HTTP / API",
}

TRIGGER_LABELS: dict[TriggerMode, str] = {
    TriggerMode.ON_STATE_CHANGE: "🔄 On State Change (once per breach)",
    TriggerMode.ON_NEW_EXTREME: "📉 On New Extreme (deeper / higher)",
    TriggerMode.EVERY_NEW_ITEM: "🆕 Every New Item",
    TriggerMode.COOLDOWN: "⏱️ Cooldown (repeat after pause)",
    TriggerMode.ONCE: "1️⃣ Once (auto-pause)",
}

TRIGGER_MODE_HELP = (
    "- **On State Change (once per breach):** Alerts once on False -> True transition. "
    "Remains silent until the condition resets to False.\n"
    "- **On New Extreme (deeper / higher):** Alerts on the first hit and on every further "
    "extreme value (new low for `<=`/`<`, new high for `>=`/`>`, optional minimum step). "
    "Resets when the condition becomes False.\n"
    "- **Every New Item:** Alerts for every newly discovered item (ideal for Web Search).\n"
    "- **Cooldown:** Repeats alerts after the configured pause while the condition holds.\n"
    "- **Once:** Alerts exactly once and pauses the rule automatically."
)

EXTREME_STEP_HELP = (
    "Minimum step size for the next alert (0 = every new extreme; "
    "e.g. 0.5 for at least 0.5 C colder or 1.0 for whole degrees)."
)

WEATHER_METRIC_LABELS: dict[WeatherMetric, str] = {
    WeatherMetric.TEMPERATURE_C: "Temperature (°C)",
    WeatherMetric.APPARENT_TEMPERATURE_C: "Feels Like (°C)",
    WeatherMetric.WIND_SPEED_KMH: "Wind Speed (km/h)",
    WeatherMetric.PRECIPITATION_MM: "Precipitation (mm)",
}

OPERATOR_LABELS: dict[ComparisonOperator, str] = {
    ComparisonOperator.GTE: ">= (at least)",
    ComparisonOperator.GT: "> (greater than)",
    ComparisonOperator.LTE: "<= (at most)",
    ComparisonOperator.LT: "< (less than)",
    ComparisonOperator.EQ: "== (equal)",
    ComparisonOperator.NEQ: "!= (not equal)",
    ComparisonOperator.CONTAINS: "contains",
    ComparisonOperator.NOT_CONTAINS: "not contains",
}

STATUS_BADGES: dict[RuleStatus, str] = {
    RuleStatus.ACTIVE: "🟢 Active",
    RuleStatus.PAUSED: "⏸️ Paused",
    RuleStatus.ERROR: "🔴 Error",
}

OUTCOME_BADGES: dict[CheckOutcome, str] = {
    CheckOutcome.TRIGGERED: ":material/notifications_active: Triggered",
    CheckOutcome.SUPPRESSED: ":material/notifications_off: Already Notified",
    CheckOutcome.OK_NO_MATCH: "✅ OK (No Match)",
    CheckOutcome.ERROR: "⚠️ Check Error",
}


def format_iso_timestamp(iso_str: str) -> str:
    """Formats an ISO-8601 timestamp into readable local system time."""
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(iso_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        local_dt = dt.astimezone()
        return local_dt.strftime("%d.%m.%Y %H:%M")
    except ValueError:
        return iso_str[:16]


def format_interval_label(minutes: int) -> str:
    """Formats minute intervals compactly (`15m`, `6h`, `1d`)."""
    if minutes < 60:
        return f"{minutes}m"
    if minutes % 1440 == 0:
        return f"{minutes // 1440}d"
    if minutes % 60 == 0:
        return f"{minutes // 60}h"
    return f"{minutes}m"


def build_active_kpi_html(active_count: int) -> str:
    """Builds compact, XSS-safe HTML for the single Active alerts KPI box."""
    dot_cls = "ab-kpi-dot-on" if int(active_count) > 0 else "ab-kpi-dot-off"
    return (
        "<div class='ab-kpi-single'>"
        "<div class='ab-kpi-card' title='Currently active alerts'>"
        f"<span class='ab-kpi-dot {dot_cls}'></span>"
        "<span class='ab-kpi-label'>Active</span>"
        f"<span class='ab-kpi-pill'>{int(active_count)}</span>"
        "</div>"
        "</div>"
    )


def build_kpi_grid_html(
    active_count: int,
    total_count: int,
    total_hits: int,
    recent_events_count: int,
) -> str:
    """Builds compact, XSS-safe HTML for the 4-card KPI bar."""
    kpis = (
        ("Active", active_count, "Currently active alerts"),
        ("Total", total_count, "All configured alerts"),
        ("Triggers", total_hits, "Total alerts triggered"),
        ("Events", recent_events_count, "Recent triggered events (max 20)"),
    )
    cards = "".join(
        f"<div class='ab-kpi-card' title='{escape_html(hint)}'>"
        f"<div class='ab-kpi-label'>{escape_html(label)}</div>"
        f"<div class='ab-kpi-value'>{int(val)}</div>"
        "</div>"
        for label, val, hint in kpis
    )
    return f"<div class='ab-kpi-grid'>{cards}</div>"


def count_decision_prefilter_saves(
    logs_by_rule: Mapping[str, Sequence[CheckLogEntry]],
) -> int:
    """Counts recent check log entries where `gemini-decision-2` filtered out noise."""
    saved = 0
    for entries in logs_by_rule.values():
        for entry in entries:
            if "Vorfilter (gemini-decision-2)" in (entry.message or "") or "Prefilter: irrelevant" in (
                entry.details_json or ""
            ):
                saved += 1
    return saved


def format_decision_prefilter_caption(
    *,
    enabled: bool,
    available: bool,
    saved_calls: int,
) -> str:
    """Returns a compact inline English status caption for the Alerts decision pre-filter."""
    if not enabled:
        return "⚡ Disabled"
    if available:
        return f"⚡ Online · {saved_calls} LLM calls saved"
    return f"⚡ Fallback · {saved_calls} LLM calls saved"


def build_rule_info_html(rule: AlertRule) -> str:
    """Formats a rule's target URL/query and threshold as XSS-safe HTML."""
    items: list[str] = []
    safe_url = sanitize_display_url(rule.target_url) if rule.target_url else "#"
    if safe_url != "#":
        short_url = rule.target_url[:50] + ("…" if len(rule.target_url) > 50 else "")
        items.append(
            f"🔗 <a href='{escape_html(safe_url)}' target='_blank' rel='noopener noreferrer' "
            f"style='color:#60a5fa;'>{escape_html(short_url)}</a>"
        )
    elif rule.search_query:
        items.append(f"🔍 Query: <code>{escape_html(rule.search_query)}</code>")
    if rule.threshold.target_value is not None:
        op_txt = escape_html(rule.threshold.operator.value)
        unit_txt = escape_html(rule.threshold.unit)
        items.append(f"🎯 Target: <b>{op_txt} {rule.threshold.target_value:g} {unit_txt}</b>")
    elif rule.trigger_mode == TriggerMode.ON_STATE_CHANGE:
        items.append("🎯 Trigger: <i>On Value Change</i>")
    if rule.trigger_mode == TriggerMode.ON_NEW_EXTREME:
        unit_txt = escape_html(rule.threshold.unit)
        unit_suffix = f" {unit_txt}" if unit_txt else ""
        if rule.threshold.extreme_step > 0:
            items.append(f"📏 Step: <b>{rule.threshold.extreme_step:g}{unit_suffix}</b>")
        else:
            items.append("📏 Step: <i>any new extreme</i>")
        if rule.last_triggered_value is not None:
            items.append(f"📌 Last Extreme: <b>{rule.last_triggered_value:g}{unit_suffix}</b>")
    return " &nbsp;•&nbsp; ".join(items)

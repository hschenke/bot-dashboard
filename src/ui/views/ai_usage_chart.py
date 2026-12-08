"""Chronologische Zeitraum-Filterung & Vega-Lite-Diagramm für den AI-Brain Verbrauchs-Tab."""

from __future__ import annotations

import calendar
import datetime
from typing import Any

import streamlit as st
from ai_brain import PaidUsageRow

PERIOD_OPTIONS: tuple[str, ...] = (
    "Heute",
    "7 Tage",
    "Dieser Monat",
    "30 Tage",
    "Gesamt",
)
_PERIOD_SLUGS: dict[str, str] = {
    "Heute": "today",
    "7 Tage": "7d",
    "Dieser Monat": "month",
    "30 Tage": "30d",
    "Gesamt": "total",
}
_MIN_TOTAL_MONTHS_SHOWN: int = 6
_SINGLE_BAR_WIDTH_PX: int = 44
_COMPACT_BAR_WIDTH_PX: int = 34
_COMPACT_BAR_MAX_COUNT: int = 10
_CHART_HEIGHT_PX: int = 160


def format_usd(amount: float) -> str:
    """Formatiert USD-Beträge kompakt und lesbar."""
    if amount <= 0.0:
        return "$0.00"
    if amount < 0.001:
        return f"${amount:.4f}"
    if amount < 1.0:
        return f"${amount:.3f}"
    return f"${amount:.2f}"


def format_tokens(total: int) -> str:
    """Formatiert Token-Summen kompakt (`k` / `M`)."""
    if total >= 1_000_000:
        return f"{total / 1_000_000:.2f}M"
    if total >= 1_000:
        return f"{total / 1_000:.1f}k"
    return str(total)


def format_short_date(iso_date: str, *, include_year: bool = False) -> str:
    """Formatiert ein ISO-Datum (`YYYY-MM-DD`) als `DD.MM.` bzw. `DD.MM.YY`."""
    try:
        dt = datetime.date.fromisoformat(iso_date.strip()[:10])
        return dt.strftime("%d.%m.%y" if include_year else "%d.%m.")
    except ValueError:
        return iso_date


def _resolve_today(now: datetime.datetime | datetime.date | None = None) -> datetime.date:
    if now is None:
        return datetime.datetime.now(datetime.UTC).date()
    if isinstance(now, datetime.datetime):
        return now.astimezone(datetime.UTC).date() if now.tzinfo else now.date()
    return now


def _build_date_range(start: datetime.date, end: datetime.date) -> list[datetime.date]:
    span = max(0, (end - start).days)
    return [start + datetime.timedelta(days=offset) for offset in range(span + 1)]


def _shift_year_month(year: int, month: int, delta_months: int) -> tuple[int, int]:
    total = (year * 12 + (month - 1)) + delta_months
    return total // 12, (total % 12) + 1


def filter_rows_by_period(
    rows: list[PaidUsageRow],
    period: str,
    *,
    now: datetime.datetime | datetime.date | None = None,
) -> list[PaidUsageRow]:
    """Filtert Paid-Verbrauchszeilen passend zum gewählten Zeitraum."""
    today = _resolve_today(now)
    today_iso = today.isoformat()
    if period == "Heute":
        return [r for r in rows if r.usage_date == today_iso]
    if period == "7 Tage":
        cutoff = (today - datetime.timedelta(days=6)).isoformat()
        return [r for r in rows if cutoff <= r.usage_date <= today_iso]
    if period == "Dieser Monat":
        month_prefix = today.strftime("%Y-%m")
        return [r for r in rows if r.usage_date.startswith(month_prefix)]
    if period == "30 Tage":
        cutoff = (today - datetime.timedelta(days=29)).isoformat()
        return [r for r in rows if cutoff <= r.usage_date <= today_iso]
    return list(rows)


def _build_monthly_total_rows(
    rows: list[PaidUsageRow],
    today: datetime.date,
) -> list[dict[str, object]]:
    monthly_totals: dict[tuple[int, int], float] = {}
    for row in rows:
        raw_ym = row.usage_date.strip()[:7]
        try:
            year_val, month_val = int(raw_ym[:4]), int(raw_ym[5:7])
            if 1 <= month_val <= 12:
                ym_key = (year_val, month_val)
                monthly_totals[ym_key] = monthly_totals.get(ym_key, 0.0) + row.estimated_cost_usd
        except (ValueError, IndexError):
            continue

    min_default = _shift_year_month(today.year, today.month, -(_MIN_TOTAL_MONTHS_SHOWN - 1))
    current_ym = (today.year, today.month)
    start_ym = min([min_default, *monthly_totals.keys()])
    end_ym = max([current_ym, *monthly_totals.keys()])

    out: list[dict[str, object]] = []
    cur_y, cur_m = start_ym
    while (cur_y, cur_m) <= end_ym:
        out.append(
            {
                "Tag": f"{cur_m:02d}.{str(cur_y)[2:]}",
                "Datum": f"{cur_m:02d}.{cur_y:04d}",
                "ISO": f"{cur_y:04d}-{cur_m:02d}",
                "USD": round(monthly_totals.get((cur_y, cur_m), 0.0), 6),
            }
        )
        cur_y, cur_m = _shift_year_month(cur_y, cur_m, 1)
    return out


def build_period_chart_rows(
    rows: list[PaidUsageRow],
    period: str,
    *,
    now: datetime.datetime | datetime.date | None = None,
) -> list[dict[str, object]]:
    """Erzeugt eine lückenlose, streng chronologische Zeitachse (inkl. `$0`-Tage/-Monate)."""
    today = _resolve_today(now)
    if period == "Gesamt":
        return _build_monthly_total_rows(rows, today)

    if period == "Heute":
        days = [today]
    elif period == "7 Tage":
        days = _build_date_range(today - datetime.timedelta(days=6), today)
    elif period == "Dieser Monat":
        last_day = calendar.monthrange(today.year, today.month)[1]
        days = _build_date_range(today.replace(day=1), today.replace(day=last_day))
    else:
        days = _build_date_range(today - datetime.timedelta(days=29), today)

    daily_totals: dict[str, float] = {}
    for row in rows:
        iso_key = row.usage_date.strip()[:10]
        daily_totals[iso_key] = daily_totals.get(iso_key, 0.0) + row.estimated_cost_usd

    multi_year = len({d.year for d in days}) > 1
    return [
        {
            "Tag": format_short_date(d.isoformat(), include_year=multi_year),
            "Datum": d.strftime("%d.%m.%Y"),
            "ISO": d.isoformat(),
            "USD": round(daily_totals.get(d.isoformat(), 0.0), 6),
        }
        for d in days
    ]


def format_period_summary_caption(
    filtered_rows: list[PaidUsageRow],
    all_rows: list[PaidUsageRow],
    period: str,
    *,
    now: datetime.datetime | datetime.date | None = None,
) -> str:
    """Erstellt eine präzise Statuszeile für den aktiv gewählten Zeitraum."""
    today = _resolve_today(now)
    if period == "Heute":
        span_txt = today.strftime("%d.%m.%Y")
    elif period == "7 Tage":
        start = today - datetime.timedelta(days=6)
        span_txt = f"{start.strftime('%d.%m.')} – {today.strftime('%d.%m.%Y')}"
    elif period == "Dieser Monat":
        last_day = calendar.monthrange(today.year, today.month)[1]
        span_txt = f"01.{today.strftime('%m.')} – {last_day:02d}.{today.strftime('%m.%Y')}"
    elif period == "30 Tage":
        start = today - datetime.timedelta(days=29)
        span_txt = f"{start.strftime('%d.%m.')} – {today.strftime('%d.%m.%Y')}"
    else:
        valid_dates = sorted(r.usage_date.strip()[:10] for r in all_rows if r.usage_date.strip())
        if valid_dates:
            first_fmt = format_short_date(valid_dates[0], include_year=True)
            span_txt = f"Monatsverlauf · seit {first_fmt}"
        else:
            span_txt = "Monatsverlauf"

    spend_usd = sum(r.estimated_cost_usd for r in filtered_rows)
    calls = sum(r.call_count for r in filtered_rows)
    tokens = sum(r.input_tokens + r.output_tokens for r in filtered_rows)
    return (
        f"📅 **{period}** ({span_txt}) · "
        f"Kosten: **{format_usd(spend_usd)}** · "
        f"Paid-Calls: **{calls}** · "
        f"Tokens: **{format_tokens(tokens)}**"
    )


def build_usage_vega_spec(chart_rows: list[dict[str, object]]) -> dict[str, Any]:
    """Erstellt die Vega-Lite-Spezifikation mit expliziter Domain-Reihenfolge (kein Umsortieren)."""
    tag_domain = [str(row["Tag"]) for row in chart_rows]
    mark_cfg: dict[str, object] = {
        "type": "bar",
        "cornerRadiusTopLeft": 4,
        "cornerRadiusTopRight": 4,
        "color": "#60a5fa",
    }
    if len(chart_rows) == 1:
        mark_cfg["size"] = _SINGLE_BAR_WIDTH_PX
    elif len(chart_rows) <= _COMPACT_BAR_MAX_COUNT:
        mark_cfg["size"] = _COMPACT_BAR_WIDTH_PX

    return {
        "mark": mark_cfg,
        "encoding": {
            "x": {
                "field": "Tag",
                "type": "ordinal",
                "sort": tag_domain,
                "scale": {
                    "domain": tag_domain,
                    "paddingInner": 0.25,
                    "paddingOuter": 0.15,
                },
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
                "scale": {"domainMin": 0},
                "axis": {
                    "title": None,
                    "format": "$.3~f",
                    "tickCount": 4,
                    "gridOpacity": 0.25,
                },
            },
            "tooltip": [
                {"field": "Datum", "title": "Zeitraum"},
                {"field": "USD", "title": "Kosten", "format": "$.4f"},
            ],
        },
        "config": {"view": {"stroke": None}},
    }


def render_usage_period_chart(
    filtered_rows: list[PaidUsageRow],
    period: str,
    *,
    now: datetime.datetime | datetime.date | None = None,
) -> None:
    """Rendert das Zeitraum-Balkendiagramm mit eigenem Component-Key je Zeitraum."""
    chart_rows = build_period_chart_rows(filtered_rows, period, now=now)
    slug = _PERIOD_SLUGS.get(period, "custom")
    st.vega_lite_chart(
        chart_rows,
        build_usage_vega_spec(chart_rows),
        width="stretch",
        height=_CHART_HEIGHT_PX,
        key=f"ai_usage_chart_{slug}",
    )

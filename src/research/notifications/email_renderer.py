"""Safe responsive HTML email renderer and deep-link builder for research reports."""

from __future__ import annotations

import html
import re
import urllib.parse

import markdown

from src.research.constants import DEPTH_LABELS
from src.research.domain_config import DomainConfig
from src.research.models import ResearchReport
from src.research.sanitization import sanitize_display_url, sanitize_markdown_links
from src.security.auth import generate_readonly_token

_RAW_HTML_TAG_PATTERN = re.compile(r"<(/?[a-zA-Z][^>]*)>")


def format_duration_human(seconds: int) -> str:
    """Formats seconds into a compact human-readable duration."""
    total = max(1, seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes}m"
    if minutes > 0:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def format_cost_usd(cost: float | None) -> str:
    if cost is None or cost <= 0.0:
        return "$0.00"
    if cost < 0.01:
        return f"${cost:.4f}"
    return f"${cost:.2f}"


def build_report_app_url(base_url: str, job_id: str, app_password: str = "") -> str:
    """Builds a dashboard deep-link URL to the report with a scoped Read-Only token."""
    clean_base = sanitize_display_url((base_url or "").strip().rstrip("/"))
    if clean_base == "#":
        return ""
    params: dict[str, str] = {
        "page": "research",
        "research_tab": "reports",
        "job_id": job_id,
    }
    if app_password.strip():
        params["token"] = generate_readonly_token(app_password, scope="research")
    return f"{clean_base}/?{urllib.parse.urlencode(params)}"


def _render_safe_markdown_html(md_content: str) -> str:
    sanitized_md = sanitize_markdown_links(md_content)
    escaped = _RAW_HTML_TAG_PATTERN.sub(lambda m: html.escape(m.group(0)), sanitized_md)
    rendered = markdown.markdown(escaped, extensions=["extra", "tables", "sane_lists"])
    return (
        rendered.replace("<h1>", '<h1 style="color:#0f172a;font-size:22px;margin:0 0 14px 0;">')
        .replace("<h2>", '<h2 style="color:#0f172a;font-size:18px;margin:22px 0 8px 0;border-bottom:2px solid #e2e8f0;padding-bottom:5px;">')
        .replace("<h3>", '<h3 style="color:#1e293b;font-size:15px;margin:16px 0 6px 0;">')
        .replace("<p>", '<p style="color:#334155;font-size:14px;line-height:1.6;margin:0 0 10px 0;">')
        .replace("<ul>", '<ul style="color:#334155;font-size:14px;line-height:1.6;padding-left:20px;margin:8px 0 14px 0;">')
        .replace("<ol>", '<ol style="color:#334155;font-size:14px;line-height:1.6;padding-left:20px;margin:8px 0 14px 0;">')
        .replace("<a href=", '<a target="_blank" rel="noopener noreferrer" style="color:#2563eb;font-weight:600;text-decoration:none;" href=')
    )


def render_report_email_html(
    report: ResearchReport,
    app_report_url: str = "",
    domain_config: DomainConfig | None = None,
) -> str:
    """Renders a self-contained HTML email/export document for a completed report."""
    safe_title = html.escape(report.title)
    profile_lbl = (
        domain_config.get_depth_profile(report.depth).label
        if domain_config is not None
        else DEPTH_LABELS.get(report.depth, report.depth.value)
    )
    meta_parts = [
        html.escape(profile_lbl),
        f"Duration: {html.escape(format_duration_human(report.duration_seconds))}",
    ]
    if report.models_attempted > 0:
        meta_parts.append(f"{report.models_succeeded}/{report.models_attempted} Models Merged")
    if report.estimated_cost_usd is not None and report.estimated_cost_usd > 0:
        meta_parts.append(f"Cost: {html.escape(format_cost_usd(report.estimated_cost_usd))}")
    meta_parts.append(f"{len(report.citations)} Sources")

    body_html = _render_safe_markdown_html(report.content_markdown)
    cta = ""
    if app_report_url:
        cta = (
            f'<div style="margin:0 0 20px 0;">'
            f'<a href="{html.escape(app_report_url)}" target="_blank" rel="noopener noreferrer" '
            f'style="display:inline-block;background:#2563eb;color:#ffffff;font-weight:600;'
            f'font-size:14px;padding:10px 18px;border-radius:8px;text-decoration:none;">'
            f"Open Report in Dashboard</a></div>"
        )
    return (
        f'<!DOCTYPE html><html lang="{html.escape(report.language)}"><head>'
        f'<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">'
        f"<title>{safe_title}</title></head>"
        f'<body style="margin:0;padding:24px 12px;background:#f1f5f9;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;">'
        f'<div style="max-width:720px;margin:0 auto;background:#ffffff;border-radius:14px;overflow:hidden;border:1px solid #e2e8f0;">'
        f'<div style="background:linear-gradient(135deg,#0f172a 0%,#1e3a8a 100%);padding:24px 28px;color:#ffffff;">'
        f'<div style="font-size:11px;text-transform:uppercase;letter-spacing:0.08em;color:#93c5fd;margin-bottom:6px;">Research Orchestrator</div>'
        f'<h1 style="margin:0 0 8px 0;font-size:21px;line-height:1.3;color:#ffffff;">{safe_title}</h1>'
        f'<div style="font-size:12.5px;color:#cbd5e1;">{" &middot; ".join(meta_parts)}</div>'
        f'</div><div style="padding:26px 28px;">{cta}{body_html}</div></div></body></html>'
    )

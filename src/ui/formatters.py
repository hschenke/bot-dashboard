"""Darstellungs-Hilfsfunktionen für Badges, Zeitstempel und Status-Texte."""

from __future__ import annotations

import inspect
from datetime import datetime
from typing import Any
from urllib.parse import quote, urlparse

import streamlit as st

from src.domain.enums import HealthStatus, WorkflowRunState
from src.domain.exceptions import ValidationError
from src.security.sanitization import sanitize_display_url, validate_workflow_filename

_TABLE_SUPPORTS_BORDER = "border" in inspect.signature(st.table).parameters
_TABLE_SUPPORTS_HIDE_INDEX = "hide_index" in inspect.signature(st.table).parameters


def format_health_badge(status: HealthStatus) -> str:
    """Liefert ein kurzes Status-Badge im englischen Originalbegriff."""
    mapping = {
        HealthStatus.ONLINE: "🟢 Online",
        HealthStatus.ASLEEP: "🌙 Sleeping",
        HealthStatus.DEGRADED: "🟡 Degraded",
        HealthStatus.OFFLINE: "🔴 Offline",
        HealthStatus.UNKNOWN: "⚪ Unknown",
    }
    return mapping.get(status, "⚪ Unknown")


def format_workflow_badge(state: WorkflowRunState) -> str:
    """Liefert ein kurzes Status-Badge für GitHub Actions Worker (`Queued`, `Running`, etc.)."""
    mapping = {
        WorkflowRunState.RUNNING: "🔵 Running",
        WorkflowRunState.QUEUED: "⏳ Queued",
        WorkflowRunState.SUCCESS: "🟢 Success",
        WorkflowRunState.FAILURE: "🔴 Failed",
        WorkflowRunState.CANCELLED: "⚪ Cancelled",
        WorkflowRunState.UNKNOWN: "⚪ Unknown",
    }
    return mapping.get(state, "⚪ Unknown")


def format_worker_status(state: WorkflowRunState, status_label: str) -> str:
    """Kombiniert Worker-Badge und Detail-Label ohne redundante Dopplungen."""
    badge = format_workflow_badge(state)
    clean_label = (status_label or "").strip()
    badge_word = badge.split(" ", 1)[-1].lower()
    if not clean_label or clean_label.lower() == badge_word:
        return badge
    return f"{badge} ({clean_label})"


def format_iso_timestamp(raw_iso: str | datetime | None) -> str:
    """Formatiert einen Zeitstempel einheitlich im Format tt.mm.yyyy - hh:mm."""
    if not raw_iso:
        return "–"
    if isinstance(raw_iso, datetime):
        return raw_iso.strftime("%d.%m.%Y - %H:%M")
    cleaned = str(raw_iso).strip()
    if not cleaned:
        return "–"
    try:
        normalized = cleaned.replace("Z", "+00:00")
        dt = datetime.fromisoformat(normalized)
        return dt.strftime("%d.%m.%Y - %H:%M")
    except Exception:
        return cleaned


def build_workflow_file_url(
    github_repo_url: str,
    workflow_file: str,
    branch: str = "main",
) -> str:
    """Erstellt einen sicheren GitHub-Link direkt zur Workflow-Datei im Repository."""
    base = sanitize_display_url(github_repo_url).rstrip("/")
    if base == "#":
        return "#"
    try:
        safe_wf = validate_workflow_filename(workflow_file)
    except ValidationError:
        return "#"
    clean_branch = quote((branch or "main").strip() or "main", safe="/")
    return sanitize_display_url(f"{base}/blob/{clean_branch}/.github/workflows/{safe_wf}")


def format_storage_size(num_bytes: int | None) -> str:
    """Formatiert eine Byte-Größe kompakt als B, KB, MB oder GB."""
    if num_bytes is None or num_bytes <= 0:
        return "–"
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024**2:
        return f"{num_bytes / 1024:.1f} KB"
    if num_bytes < 1024**3:
        return f"{num_bytes / (1024**2):.2f} MB"
    return f"{num_bytes / (1024**3):.2f} GB"


def build_turso_dashboard_url(turso_url: str, org_hint: str = "") -> str:
    """Erstellt einen sicheren Turso-Dashboard-Link aus einer `libsql://` oder `https://` DB-URL."""
    raw = (turso_url or "").strip()
    if not raw:
        return "#"
    normalized = f"https://{raw.removeprefix('libsql://')}" if raw.startswith("libsql://") else raw
    if not normalized.startswith(("http://", "https://")):
        normalized = f"https://{normalized}"
    host = (urlparse(normalized).hostname or "").strip().lower()
    if not host.endswith(".turso.io"):
        return "#"
    slug = host.split(".", 1)[0]
    clean_hint = (org_hint or "").strip().lower()
    if clean_hint and slug.endswith(f"-{clean_hint}"):
        org = clean_hint
        db_name = slug[: -(len(clean_hint) + 1)]
    elif "-" in slug:
        db_name, org = slug.rsplit("-", 1)
    else:
        return "https://app.turso.tech/"
    if not db_name or not org:
        return "https://app.turso.tech/"
    return sanitize_display_url(
        f"https://app.turso.tech/{quote(org, safe='')}/databases/{quote(db_name, safe='')}"
    )


def render_markdown_table(rows: list[dict[str, Any]]) -> None:
    """Rendert eine kompakte Markdown-Tabelle ohne Index-Spalte (inkl. Versions-Fallback)."""
    kwargs: dict[str, Any] = {}
    if _TABLE_SUPPORTS_BORDER:
        kwargs["border"] = "horizontal"
    if _TABLE_SUPPORTS_HIDE_INDEX:
        kwargs["hide_index"] = True
    st.table(rows, **kwargs)

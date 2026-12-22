"""Safe JSON deserialization and DB-row mapping for Research Orchestrator models."""

from __future__ import annotations

import json
import logging
from typing import Any

from src.research.enums import JobPhase, JobStatus, ResearchDepth
from src.research.models import (
    ModelDraft,
    ProgressLogEntry,
    ResearchJob,
    ResearchReport,
    SourceCitation,
)

logger = logging.getLogger(__name__)


def _safe_json_loads(raw_json: str | None, fallback: Any) -> Any:
    if not raw_json:
        return fallback
    try:
        return json.loads(raw_json)
    except json.JSONDecodeError as exc:
        logger.warning("Invalid JSON ignored in research DB column: %s", exc)
        return fallback


def _parse_research_depth(raw_depth: Any) -> ResearchDepth:
    norm = str(raw_depth or "free").strip().lower()
    if norm in {"free", "fast", "quick"}:
        return ResearchDepth.FREE
    if norm in {"paid", "standard", "deep", "exhaustive"}:
        return ResearchDepth.PAID
    return ResearchDepth.FREE


def _parse_job_phase(raw_phase: Any) -> JobPhase:
    norm = str(raw_phase or "queued").strip().lower()
    for member in JobPhase:
        if member.value == norm:
            return member
    return JobPhase.QUEUED


def _parse_job_status(raw_status: Any) -> JobStatus:
    norm = str(raw_status or "queued").strip().lower()
    for member in JobStatus:
        if member.value == norm:
            return member
    return JobStatus.QUEUED


def map_row_to_job(row: dict[str, Any]) -> ResearchJob:
    """Maps a `research_jobs` DB row into an immutable `ResearchJob`."""
    raw_logs = _safe_json_loads(row.get("progress_log_json"), [])
    progress_log: list[ProgressLogEntry] = []
    for item in raw_logs:
        if not isinstance(item, dict):
            continue
        try:
            progress_log.append(
                ProgressLogEntry(
                    timestamp_iso=str(item.get("timestamp_iso") or ""),
                    phase=_parse_job_phase(item.get("phase")),
                    message=str(item.get("message") or ""),
                )
            )
        except Exception as exc:
            logger.debug("Skipping malformed progress_log entry: %s", exc)

    return ResearchJob(
        id=str(row["id"]),
        topic=str(row["topic"]),
        focus_instructions=str(row.get("focus_instructions") or ""),
        depth=_parse_research_depth(row.get("depth")),
        report_format=str(row.get("report_format") or "compact"),
        language=str(row.get("language") or "de"),
        notify_email=str(row.get("notify_email") or ""),
        status=_parse_job_status(row.get("status")),
        phase=_parse_job_phase(row.get("phase")),
        progress_percent=max(0, min(100, int(row.get("progress_percent") or 0))),
        status_message=str(row.get("status_message") or ""),
        error_message=str(row.get("error_message") or ""),
        cancel_requested=bool(int(row.get("cancel_requested") or 0)),
        email_sent=bool(int(row.get("email_sent") or 0)),
        worker_id=str(row.get("worker_id") or ""),
        created_at=str(row.get("created_at") or ""),
        started_at=str(row["started_at"]) if row.get("started_at") else None,
        completed_at=str(row["completed_at"]) if row.get("completed_at") else None,
        heartbeat_at=str(row["heartbeat_at"]) if row.get("heartbeat_at") else None,
        progress_log=progress_log,
    )


def map_row_to_report(row: dict[str, Any]) -> ResearchReport:
    """Maps a `research_reports` DB row (including legacy rows without drafts) to `ResearchReport`."""
    raw_takeaways = _safe_json_loads(row.get("key_takeaways_json"), [])
    takeaways = [str(item) for item in raw_takeaways if item]

    raw_citations = _safe_json_loads(row.get("citations_json"), [])
    citations = [
        SourceCitation.model_validate(item)
        for item in raw_citations
        if isinstance(item, dict) and item.get("url")
    ]

    raw_drafts = _safe_json_loads(row.get("model_drafts_json"), [])
    drafts: list[ModelDraft] = []
    for item in raw_drafts:
        if isinstance(item, dict) and item.get("model_id"):
            try:
                drafts.append(ModelDraft.model_validate(item))
            except Exception as exc:
                logger.debug("Skipping invalid model draft entry: %s", exc)

    raw_cost = row.get("estimated_cost_usd")
    parsed_cost: float | None = None
    if raw_cost is not None:
        try:
            parsed_cost = max(0.0, float(raw_cost))
        except (TypeError, ValueError):
            parsed_cost = None

    return ResearchReport(
        job_id=str(row["job_id"]),
        title=str(row["title"]),
        topic=str(row["topic"]),
        depth=_parse_research_depth(row.get("depth")),
        language=str(row.get("language") or "de"),
        executive_summary=str(row.get("executive_summary") or ""),
        key_takeaways=takeaways,
        content_markdown=str(row.get("content_markdown") or ""),
        citations=citations,
        duration_seconds=int(row.get("duration_seconds") or 0),
        estimated_cost_usd=parsed_cost,
        input_tokens=max(0, int(row.get("input_tokens") or 0)),
        output_tokens=max(0, int(row.get("output_tokens") or 0)),
        thought_tokens=max(0, int(row.get("thought_tokens") or 0)),
        created_at=str(row.get("created_at") or ""),
        model_drafts=drafts,
        merger_model_id=str(row.get("merger_model_id") or ""),
        models_succeeded=max(0, int(row.get("models_succeeded") or 0)),
        models_attempted=max(0, int(row.get("models_attempted") or 0)),
    )

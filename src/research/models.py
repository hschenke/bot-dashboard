"""Immutable Pydantic and dataclass models for the 3-model Research Orchestrator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.research.enums import JobPhase, JobStatus, ResearchDepth


@dataclass(frozen=True)
class DepthProfile:
    """Runtime tier profile (`free` or `paid`)."""

    depth: ResearchDepth
    label: str
    target_word_range: str = "550–950 Wörter"


class ResearchRequest(BaseModel):
    """Validated user request to enqueue a research job."""

    model_config = ConfigDict(frozen=True)

    topic: str = Field(min_length=3, max_length=300)
    focus_instructions: str = Field(default="", max_length=2000)
    depth: ResearchDepth = Field(default=ResearchDepth.FREE)
    report_format: str = Field(default="compact", min_length=1, max_length=40)
    language: str = Field(default="de", pattern=r"^(de|en)$")
    notify_email: str = Field(default="", max_length=254)


class SourceCitation(BaseModel):
    """Verified web citation with title, URL, and snippet."""

    model_config = ConfigDict(frozen=True)

    url: str
    title: str = ""
    snippet: str = ""


class ModelDraft(BaseModel):
    """Individual model draft captured during the parallel 3-model fan-out."""

    model_config = ConfigDict(frozen=True)

    model_id: str
    model_name: str = ""
    provider: str = ""
    status: Literal["ok", "failed", "skipped"] = "ok"
    used_native_grounding: bool = False
    used_paid: bool = False
    duration_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    estimated_cost_usd: float = 0.0
    draft_markdown: str = ""
    citations: list[SourceCitation] = Field(default_factory=list)
    error_message: str = ""


class ProgressLogEntry(BaseModel):
    """Timestamped progress entry for the live Jobs tab."""

    model_config = ConfigDict(frozen=True)

    timestamp_iso: str
    phase: JobPhase
    message: str


class ResearchJob(BaseModel):
    """Persistent state of a research job stored in Turso/SQLite."""

    model_config = ConfigDict(frozen=True)

    id: str
    topic: str
    focus_instructions: str = ""
    depth: ResearchDepth = ResearchDepth.FREE
    report_format: str = "compact"
    language: str = "de"
    notify_email: str = ""
    status: JobStatus = JobStatus.QUEUED
    phase: JobPhase = JobPhase.QUEUED
    progress_percent: int = Field(default=0, ge=0, le=100)
    status_message: str = ""
    error_message: str = ""
    cancel_requested: bool = False
    email_sent: bool = False
    worker_id: str = ""
    created_at: str = ""
    started_at: str | None = None
    completed_at: str | None = None
    heartbeat_at: str | None = None
    progress_log: list[ProgressLogEntry] = Field(default_factory=list)


@dataclass(frozen=True)
class UsageTelemetry:
    """Aggregated token and cost telemetry for one research run."""

    estimated_cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    llm_calls: int = 0


class ResearchReport(BaseModel):
    """Final merged super-report including optional per-model draft provenance."""

    model_config = ConfigDict(frozen=True)

    job_id: str
    title: str
    topic: str
    depth: ResearchDepth
    language: str
    executive_summary: str
    key_takeaways: list[str] = Field(default_factory=list)
    content_markdown: str
    citations: list[SourceCitation] = Field(default_factory=list)
    duration_seconds: int = 0
    estimated_cost_usd: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    created_at: str = ""
    model_drafts: list[ModelDraft] = Field(default_factory=list)
    merger_model_id: str = ""
    models_succeeded: int = 0
    models_attempted: int = 0

"""Enumerations for job lifecycle, research tiers, worker modes, and email providers."""

from __future__ import annotations

from enum import StrEnum


class JobStatus(StrEnum):
    """Persistent lifecycle status of a research job."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobPhase(StrEnum):
    """Processing phase of a research job (includes legacy values for old DB rows)."""

    QUEUED = "queued"
    SEARCHING = "searching"
    DRAFTING = "drafting"
    MERGING = "merging"
    NOTIFYING = "notifying"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    # Legacy phases preserved so historical standalone research-bot rows load cleanly.
    PLANNING = "planning"
    DEEP_BASELINE = "deep_baseline"
    INVESTIGATING = "investigating"
    GAP_ANALYSIS = "gap_analysis"
    SYNTHESIZING = "synthesizing"


class ResearchDepth(StrEnum):
    """Research execution tier mapped 1:1 to AI-Brain (`free`, `paid`)."""

    FREE = "free"
    PAID = "paid"


class WorkerMode(StrEnum):
    """Execution mode for background research jobs."""

    AUTO = "auto"
    GITHUB = "github"
    LOCAL = "local"


class EmailProvider(StrEnum):
    """Supported email notification providers."""

    RESEND = "resend"
    NONE = "none"

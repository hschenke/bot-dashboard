"""Constants for the integrated Research Orchestrator module."""

from __future__ import annotations

from src.research.enums import ResearchDepth

DEFAULT_SQLITE_REL_PATH: str = "data/research_bot.db"
DEFAULT_MAX_CONCURRENT_LOCAL_JOBS: int = 4
DEFAULT_STALE_JOB_MINUTES: int = 10
DEFAULT_JOBS_LIST_LIMIT: int = 50
DEFAULT_REPORTS_LIST_LIMIT: int = 50
MAX_PROGRESS_LOG_ENTRIES: int = 80

HEARTBEAT_INTERVAL_SECONDS: float = 15.0
CANCEL_WATCH_INTERVAL_SECONDS: float = 1.5
CANCEL_POLL_SLICE_SECONDS: float = 0.25
AUTO_RECOVERY_CHECK_INTERVAL_SECONDS: float = 45.0
CLI_CANCEL_HARD_EXIT_GRACE_SECONDS: float = 5.0

GITHUB_API_TIMEOUT_SECONDS: float = 12.0
GITHUB_CANCEL_TIMEOUT_SECONDS: float = 10.0
EMAIL_HTTP_TIMEOUT_SECONDS: float = 15.0
RESEND_API_URL: str = "https://api.resend.com/emails"

UI_LIVE_REFRESH_INTERVAL: int = 3
MAX_TOPIC_LENGTH: int = 300
MAX_FOCUS_LENGTH: int = 2000
MAX_FANOUT_MODELS: int = 3
DEFAULT_PER_MODEL_TIMEOUT_SECONDS: int = 90
DEFAULT_SHARED_SEARCH_RESULTS: int = 8
DEFAULT_SHARED_SCRAPE_PAGES: int = 3

DEPTH_LABELS: dict[ResearchDepth, str] = {
    ResearchDepth.FREE: "🆓 Free",
    ResearchDepth.PAID: "💎 Paid",
}

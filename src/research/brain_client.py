"""AI-Brain connection, declarative app profile registration, and model preview helpers."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import ai_brain
from ai_brain import (
    AppProfileSpec,
    BrainError,
    BrainTier,
    ExecutionMode,
    ModelPreference,
    PaidSearchMode,
    ScrapeMode,
    TaskModality,
    TaskProfileSpec,
    build_task_preset,
)

from src.__version__ import __version__
from src.research.constants import CANCEL_POLL_SLICE_SECONDS
from src.research.enums import ResearchDepth
from src.research.models import SourceCitation
from src.research.sanitization import sanitize_display_url

logger = logging.getLogger(__name__)

BRAIN_CALLER_NAME: str = "Research-Bot"
BRAIN_APP_ID: str = "research-bot"
TASK_SEARCH: str = "search"
TASK_MODEL_DRAFT: str = "model_draft"
TASK_MASTER_MERGE: str = "master_merge"

_PROFILE_LOCK = threading.Lock()
_PROFILE_REGISTERED: bool = False


def _has_internal_dashboard_brain() -> bool:
    if os.getenv("PYTEST_CURRENT_TEST"):
        return False
    from src.config.settings import PROJECT_ROOT, load_app_settings

    dash_settings = load_app_settings()
    if dash_settings.brain_turso_url.strip() and dash_settings.brain_turso_auth_token.strip():
        return True
    if dash_settings.has_turso_configured or dash_settings.has_any_ai_key_configured:
        return True
    sqlite_path = Path(dash_settings.brain_sqlite_path)
    resolved = sqlite_path if sqlite_path.is_absolute() else (PROJECT_ROOT / sqlite_path)
    return resolved.is_file()


def is_research_brain_available() -> bool:
    """Returns True when AI-Brain is usable via `AI_BRAIN_KEY` or the dashboard's internal bridge."""
    if ai_brain.is_configured():
        return True
    return _has_internal_dashboard_brain()


def build_research_bot_profile() -> AppProfileSpec:
    """Builds the declarative Research-Bot 3-model orchestrator task profile."""
    return AppProfileSpec(
        app_id=BRAIN_APP_ID,
        display_name=BRAIN_CALLER_NAME,
        icon="🔬",
        description=(
            "3-model parallel research orchestrator with shared web search, "
            "native grounding bonus, and Chief-Editor master merge."
        ),
        app_version=__version__,
        is_builtin=True,
        tasks=[
            build_task_preset(
                "web_search",
                task_id=TASK_SEARCH,
                label="Shared Web Search",
                description="Single multi-source web search pool shared across all 3 models.",
                search={
                    "max_search_tools": 4,
                    "early_stop_min_hits": 4,
                    "allow_trailing_tools": False,
                    "paid_search": PaidSearchMode.ON,
                    "scrape_mode": ScrapeMode.ON_DEMAND,
                    "max_pages_to_scrape": 3,
                },
            ),
            TaskProfileSpec(
                task_id=TASK_MODEL_DRAFT,
                label="Parallel Model Draft",
                description=(
                    "Independent research drafts generated in parallel by 3 diverse models "
                    "with optional native grounding."
                ),
                modality=TaskModality.TEXT,
                model_preference=ModelPreference.BALANCED,
                free_execution_mode=ExecutionMode.FANOUT,
                paid_execution_mode=ExecutionMode.FANOUT,
                fanout_count=3,
                native_grounding_bonus=True,
                thinking_level="medium",
                paid_thinking_level="high",
            ),
            build_task_preset(
                "structured_quality",
                task_id=TASK_MASTER_MERGE,
                label="Master Merge",
                description="Chief-Editor synthesis fusing all surviving drafts into one report.",
                free_execution_mode=ExecutionMode.MASTER_MERGE,
                paid_execution_mode=ExecutionMode.MASTER_MERGE,
                thinking_level="low",
                paid_thinking_level="medium",
            ),
        ],
    )


def register_research_bot_profile(brain: Any, *, force: bool = False) -> bool:
    """Idempotently registers `research-bot` on `brain` once per process."""
    global _PROFILE_REGISTERED
    if brain is None or not hasattr(brain, "register_app_profile"):
        return False
    with _PROFILE_LOCK:
        if _PROFILE_REGISTERED and not force:
            return True
        try:
            brain.register_app_profile(build_research_bot_profile())
            _PROFILE_REGISTERED = True
            return True
        except Exception as exc:
            logger.warning("Research-Bot AI-Brain profile registration skipped: %s", exc)
            return False


def connect_research_brain(caller: str = BRAIN_CALLER_NAME) -> Any:
    """Connects to AI-Brain via `AI_BRAIN_KEY` or the dashboard's internal bridge."""
    if not ai_brain.is_configured() and _has_internal_dashboard_brain():
        from src.ai.brain_bridge import create_dashboard_brain
        from src.config.settings import load_app_settings

        brain = create_dashboard_brain(load_app_settings(), caller=caller)
    else:
        brain = ai_brain.connect(caller=caller)
    register_research_bot_profile(brain)
    return brain


def preview_orchestrator_models(
    depth: ResearchDepth,
    *,
    count: int = 3,
    pinned_model_ids: Sequence[str] = (),
    pinned_merger_id: str = "",
) -> tuple[list[str], str, list[str]]:
    """Returns `(selected_model_ids, merger_model_id, available_model_ids)` for UI display."""
    if not is_research_brain_available():
        return [], "", []
    brain = None
    try:
        brain = connect_research_brain()
        tier = BrainTier.PAID if depth == ResearchDepth.PAID else BrainTier.FREE
        selected, mergers, _warnings = brain.select_diverse_models(
            tier=tier,
            count=count,
            pinned_model_ids=pinned_model_ids,
            pinned_merger_id=pinned_merger_id,
        )
        all_models = [m.id for m in brain.list_models() if m.enabled and not m.is_deep_agent]
        selected_ids = [m.id for m, _ in selected]
        merger_id = mergers[0][0].id if mergers else (selected_ids[0] if selected_ids else "")
        return selected_ids, merger_id, sorted(dict.fromkeys(all_models))
    except (BrainError, Exception) as exc:
        logger.debug("Could not preview AI-Brain research models: %s", exc)
        return [], "", []
    finally:
        if brain is not None and callable(getattr(brain, "close", None)):
            try:
                brain.close()
            except Exception as exc:
                logger.debug("Failed to close preview AI-Brain handle: %s", exc)


def convert_brain_citations(raw_citations: Sequence[Any]) -> list[SourceCitation]:
    """Converts AI-Brain citations into deduplicated, XSS-safe `SourceCitation` models."""
    citations: list[SourceCitation] = []
    seen_urls: set[str] = set()
    for item in raw_citations or ():
        safe_url = sanitize_display_url(str(getattr(item, "url", "") or ""))
        if safe_url == "#" or safe_url in seen_urls:
            continue
        seen_urls.add(safe_url)
        title = str(getattr(item, "title", "") or "").strip()[:200]
        snippet = str(getattr(item, "snippet", "") or "").strip()[:650]
        citations.append(SourceCitation(url=safe_url, title=title, snippet=snippet))
    return citations


def sleep_with_cancel_check(
    duration_seconds: float,
    cancel_check: Callable[[], None] | None = None,
) -> None:
    """Sleeps in short slices so cancellation takes effect promptly."""
    deadline = time.monotonic() + max(0.0, duration_seconds)
    while True:
        if cancel_check is not None:
            cancel_check()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(CANCEL_POLL_SLICE_SECONDS, remaining))

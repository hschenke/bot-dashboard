"""Shared web-search evidence pool gathered once and reused by all 3 fan-out models."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from ai_brain import BrainTier

from src.research.brain_client import TASK_SEARCH, convert_brain_citations
from src.research.domain_config import DomainConfig
from src.research.enums import ResearchDepth
from src.research.exceptions import JobCancelledError
from src.research.models import ResearchJob, SourceCitation

logger = logging.getLogger(__name__)

_LOCAL_HINTS_RE = re.compile(
    r"\b(restaurant|caf[eé]|bar|hotel|bäckerei|biergarten|arzt|werkstatt|laden|shop|"
    r"adresse|öffnungszeiten|near me|in der nähe|parken|beach|strand|badesee|museum|park)\b",
    re.IGNORECASE,
)
_NEWS_HINTS_RE = re.compile(
    r"\b(news|nachrichten|aktuell|heute|gestern|2026|2025|meldung|update|election|wahl|krieg|urteil)\b",
    re.IGNORECASE,
)
_TECH_HINTS_RE = re.compile(
    r"\b(python|javascript|typescript|rust|go|docker|kubernetes|api|sdk|llm|github|linux|"
    r"framework|library|software|benchmark|gpu|cpu|code|database|turso|streamlit)\b",
    re.IGNORECASE,
)
_ACADEMIC_HINTS_RE = re.compile(
    r"\b(studie|paper|forschung|wissenschaft|arxiv|clinical|klinisch|meta-analyse|journal|theorie)\b",
    re.IGNORECASE,
)
_UNSCRAPEABLE_MARKERS: tuple[str, ...] = (
    "google.com/maps", "maps.google.", "maps.app.goo.gl", "vertexaisearch.cloud.google.com",
    "facebook.com", "instagram.com", "tiktok.com", "youtube.com", "youtu.be",
)


@dataclass(frozen=True)
class ScrapedExcerpt:
    """Short cleaned text excerpt scraped from a top search hit."""

    url: str
    title: str
    excerpt: str


@dataclass(frozen=True)
class SharedEvidencePool:
    """Single shared search + scrape context passed to all parallel models."""

    query: str
    source_scope: str
    prefer_maps: bool
    citations: list[SourceCitation] = field(default_factory=list)
    excerpts: list[ScrapedExcerpt] = field(default_factory=list)
    tools_executed: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def format_for_prompt(self, max_chars: int = 10000) -> str:
        """Formats citations and scraped page excerpts within a prompt budget."""
        parts: list[str] = []
        if self.citations:
            parts.append("### Web Search Hits")
            for idx, cite in enumerate(self.citations, start=1):
                title = cite.title or cite.url
                snippet = f" — {cite.snippet[:280]}" if cite.snippet else ""
                parts.append(f"{idx}. [{title}]({cite.url}){snippet}")
        if self.excerpts:
            parts.append("\n### Extracted Page Excerpts")
            for exc in self.excerpts:
                parts.append(f"#### [{exc.title}]({exc.url})\n{exc.excerpt[:1800]}")
        rendered = "\n".join(parts).strip()
        if not rendered:
            return "(No pre-fetched web hits; rely on native grounding if enabled.)"
        return rendered[:max_chars]


def detect_source_scope(topic: str, focus_instructions: str = "") -> tuple[str, bool]:
    """Detects the best AI-Brain `source_scope` and whether Google Maps grounding applies."""
    combined = f"{topic}\n{focus_instructions}"
    if _LOCAL_HINTS_RE.search(combined):
        return "local", True
    if _ACADEMIC_HINTS_RE.search(combined):
        return "academic", False
    if _TECH_HINTS_RE.search(combined):
        return "tech", False
    if _NEWS_HINTS_RE.search(combined):
        return "news", False
    return "general", False


def _is_scrapeable(url: str) -> bool:
    low = (url or "").lower()
    return low.startswith(("http://", "https://")) and not any(m in low for m in _UNSCRAPEABLE_MARKERS)


def _fetch_single_excerpt(
    brain: Any,
    cite: SourceCitation,
    cancel_check: Callable[[], None] | None,
) -> ScrapedExcerpt | None:
    try:
        page = brain.fetch_page(cite.url, cancel_check=cancel_check)
        text = str(getattr(page, "text_content", "") or "").strip()
        if not text:
            return None
        title = str(getattr(page, "title", "") or cite.title or cite.url).strip()[:140]
        return ScrapedExcerpt(url=cite.url, title=title, excerpt=text[:2000])
    except JobCancelledError:
        raise
    except Exception as exc:
        logger.debug("Skipping page scrape for %s: %s", cite.url[:60], exc)
        return None


def gather_shared_evidence(
    brain: Any,
    job: ResearchJob,
    cfg: DomainConfig,
    *,
    cancel_check: Callable[[], None] | None = None,
    on_action: Callable[[str], None] | None = None,
) -> SharedEvidencePool:
    """Runs ONE AI-Brain multi-source web search plus parallel top-page scraping."""
    source_scope, prefer_maps = detect_source_scope(job.topic, job.focus_instructions)
    tier = BrainTier.PAID if job.depth == ResearchDepth.PAID else BrainTier.FREE
    query = " ".join(job.topic.split())[:140]
    warnings: list[str] = []
    citations: list[SourceCitation] = []
    tools_executed: list[str] = []

    if on_action is not None:
        on_action(f"Searching shared web evidence ({source_scope})...")

    try:
        res = brain.search(
            query,
            tier=tier,
            language=job.language,
            max_results=cfg.orchestrator.shared_search_max_results,
            use_maps=True if prefer_maps else None,
            task=TASK_SEARCH,
            source_scope=source_scope,
            on_action=on_action,
            cancel_check=cancel_check,
        )
        citations = convert_brain_citations(getattr(res, "citations", ()))
        tools_executed = list(getattr(res, "tools_executed", ()) or ())
    except JobCancelledError:
        raise
    except Exception as exc:
        logger.warning("Shared web search failed for job '%s': %s", job.id, exc)
        warnings.append(f"Shared web search unavailable: {str(exc)[:140]}")

    excerpts: list[ScrapedExcerpt] = []
    max_scrape = max(0, int(cfg.orchestrator.shared_scrape_max_pages))
    scrape_targets = [c for c in citations if _is_scrapeable(c.url)][:max_scrape]
    if scrape_targets:
        if on_action is not None:
            on_action(f"Extracting {len(scrape_targets)} top web pages...")
        with ThreadPoolExecutor(max_workers=len(scrape_targets)) as pool:
            fetched = list(pool.map(lambda c: _fetch_single_excerpt(brain, c, cancel_check), scrape_targets))
        excerpts = [item for item in fetched if item is not None]

    return SharedEvidencePool(
        query=query,
        source_scope=source_scope,
        prefer_maps=prefer_maps,
        citations=citations,
        excerpts=excerpts,
        tools_executed=tools_executed,
        warnings=warnings,
    )

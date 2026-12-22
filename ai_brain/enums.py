"""Typisierte Enums für Stufen, AI-Provider, Tool-Kategorien und Prüfstatus."""

from __future__ import annotations

from enum import StrEnum


class BrainTier(StrEnum):
    """Ausführungsstufen für sämtliche Brain-Anfragen (Free $0 vs. Paid Hybrid)."""

    FREE = "free"
    PAID = "paid"


_LEGACY_TIER_MAP: dict[str, BrainTier] = {
    "free": BrainTier.FREE,
    "paid": BrainTier.PAID,
    "fast": BrainTier.FREE,
    "standard": BrainTier.PAID,
    "deep": BrainTier.PAID,
}


def normalize_brain_tier(
    value: BrainTier | str | None,
    *,
    default: BrainTier = BrainTier.FREE,
) -> BrainTier:
    """Normalisiert aktuelle (`free`/`paid`) und Legacy-Stufen (`fast`/`standard`/`deep`) sicher."""
    if isinstance(value, BrainTier):
        return value
    clean = str(value or "").strip().lower()
    if not clean:
        return default
    if clean in _LEGACY_TIER_MAP:
        return _LEGACY_TIER_MAP[clean]
    return BrainTier(clean)


class ModelProvider(StrEnum):
    """Unterstützte kostenfreie AI-Modell-Provider."""

    GOOGLE_GEMINI = "google_gemini"
    GEMINI_DEEP_AGENT = "gemini_deep_agent"
    OPENAI_COMPATIBLE = "openai_compatible"


class ToolCategory(StrEnum):
    """Fachliche Kategorie eines Websearch- oder Extraktions-Tools."""

    WEB_SEARCH = "web_search"
    NEWS_SEARCH = "news_search"
    COMMUNITY_SEARCH = "community_search"
    ACADEMIC_SEARCH = "academic_search"
    PAGE_EXTRACTOR = "page_extractor"
    AI_GROUNDING = "ai_grounding"
    REALTIME_API = "realtime_api"


class ProbeStatus(StrEnum):
    """Normierter Gesundheits- und Teststatus eines Modells oder Tools."""

    UNTESTED = "untested"
    OK = "ok"
    QUOTA_LIMITED = "quota_limited"
    AUTH_MISSING = "auth_missing"
    BLOCKED = "blocked"
    ERROR = "error"


class MediaKind(StrEnum):
    """Unterstützte multimodale Medientypen für Analyse und künftige Generierung."""

    VIDEO = "video"
    AUDIO = "audio"
    IMAGE = "image"


class MediaModalityTask(StrEnum):
    """Aufgabentyp innerhalb der multimodalen Media-Pipeline."""

    ANALYZE = "analyze"
    GENERATE = "generate"


class TaskModality(StrEnum):
    """Target modality of a registered bot task."""

    TEXT = "text"
    STRUCTURED = "structured"
    VIDEO = "video"
    AUDIO = "audio"
    IMAGE = "image"


class ExecutionMode(StrEnum):
    """Execution strategy for an LLM slot chain."""

    SINGLE = "single"
    DUAL_MERGE = "dual_merge"
    FANOUT = "fanout"
    MASTER_MERGE = "master_merge"


class ModelPreference(StrEnum):
    """Cost/latency vs. quality trade-off for model selection."""

    FAST_CHEAP = "fast_cheap"
    BALANCED = "balanced"
    QUALITY = "quality"


class ToolSelectionMode(StrEnum):
    """Search tool ordering strategy."""

    PRIORITY = "priority"
    DIVERSE = "diverse"


class PaidSearchMode(StrEnum):
    """Controls paid search/grounding tool eligibility for a task."""

    OFF = "off"
    FREE_FIRST = "free_first"
    ON = "on"


class ScrapeMode(StrEnum):
    """Controls page scraping after search results arrive."""

    OFF = "off"
    ON_DEMAND = "on_demand"
    ALWAYS = "always"


class SourceScope(StrEnum):
    """Semantic search scope selecting appropriate tool categories."""

    GENERAL = "general"
    LOCAL = "local"
    NEWS = "news"
    TECH = "tech"
    ACADEMIC = "academic"

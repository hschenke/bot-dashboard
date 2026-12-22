"""Typed, immutable domain configuration models for Research Orchestrator rules & prompts."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from src.research.constants import (
    DEFAULT_PER_MODEL_TIMEOUT_SECONDS,
    DEFAULT_SHARED_SCRAPE_PAGES,
    DEFAULT_SHARED_SEARCH_RESULTS,
    MAX_FANOUT_MODELS,
)
from src.research.enums import ResearchDepth
from src.research.models import DepthProfile

DEFAULT_MODEL_RESEARCH_SYSTEM_PROMPT = (
    "Du bist ein faktenorientierter Senior-Research-Analyst. Antworte präzise auf {language} "
    "ohne Fülltext.\n{style_rules}\n{format_override_rules}"
)
DEFAULT_MODEL_RESEARCH_USER_PROMPT = (
    'Thema: "{topic}"\n{focus_block}\nGewünschtes Berichtsformat ({format_label}):\n'
    "{format_instructions}\n\n"
    "Gemeinsame Web-Belegbasis (Suche + extrahierte Seiten):\n{evidence_block}\n\n"
    "Falls dir natives Web- oder Maps-Grounding aktiv zur Verfügung steht, ergänze damit gezielt "
    "fehlende Kandidaten, Bewertungen, Preise, Adressen und direkte URLs. "
    "Liefere einen dichten, sauber strukturierten Markdown-Entwurf mit allen verifizierten Fakten "
    "und anklickbaren Links `[Titel](URL)`. Erfinde niemals Zahlen."
)
DEFAULT_MASTER_MERGE_SYSTEM_PROMPT = (
    "Du bist ein präziser Chief-Editor, der mehrere unabhängige KI-Recherche-Entwürfe zu einem "
    "einzigen, faktisch saubersten Super-Bericht verschmilzt. Schreibe auf {language}.\n"
    "{style_rules}\n{format_override_rules}"
)
DEFAULT_MASTER_MERGE_USER_PROMPT = (
    "Thema: {topic}\n{focus_block}\n"
    "Verbindliches Zielformat ({format_label}) & Umfangsrichtwert ({target_word_range}):\n"
    "{format_instructions}\n\n"
    "Es liegen {drafts_count} unabhängige Modell-Entwürfe vor:\n\n{drafts_block}\n\n"
    "Gemeinsame Quellenbasis:\n{sources_summary}\n\n"
    "AUFGABE (CHIEF-EDITOR MERGE):\n"
    "- Vereine alle verifizierten Fakten, Zahlen, Bewertungen, Preise, Adressen und direkten Links "
    "`[Titel](URL)` aus allen Entwürfen.\n"
    "- Streiche Widersprüche, Duplikate, Fülltext und unbelegte Spekulationen.\n"
    "- Erwähne niemals 'Entwurf A/B/C' oder den Merge-Vorgang im Fließtext.\n"
    "- Liefere `report_title`, `executive_summary` (1–2 Sätze), `key_takeaways` "
    "(max. {max_takeaways}) und `body_markdown` (ohne H1-Titel und ohne Quellenverzeichnis)."
)


class OrchestratorConfig(BaseModel):
    """Settings controlling the 3-model fan-out, pinning, search pool, and grounding bonus."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    fanout_model_count: int = Field(default=MAX_FANOUT_MODELS, ge=1, le=5)
    pinned_model_ids: list[str] = Field(default_factory=list, max_length=5)
    pinned_merger_model_id: str = Field(default="", max_length=120)
    enable_native_grounding_bonus: bool = True
    shared_search_max_results: int = Field(default=DEFAULT_SHARED_SEARCH_RESULTS, ge=2, le=12)
    shared_scrape_max_pages: int = Field(default=DEFAULT_SHARED_SCRAPE_PAGES, ge=0, le=6)
    per_model_timeout_seconds: int = Field(default=DEFAULT_PER_MODEL_TIMEOUT_SECONDS, ge=20, le=240)


class ProcessingLimitsConfig(BaseModel):
    """Configurable context and takeaway limits."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    max_draft_chars_in_merge: int = Field(default=12000, ge=1000, le=30000)
    max_evidence_chars_in_context: int = Field(default=10000, ge=1000, le=24000)
    max_takeaways_count: int = Field(default=5, ge=1, le=12)


class StyleRulesConfig(BaseModel):
    """Editable editorial style, brevity, and format-override rules."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    global_style_rules: str = Field(min_length=10, max_length=6000)
    format_override_rules: str = Field(min_length=10, max_length=6000)
    compact_list_keywords: list[str] = Field(default_factory=list, max_length=50)
    include_sources_section: bool = True
    sources_heading_de: str = Field(default="## Quellen", min_length=2, max_length=120)
    sources_heading_en: str = Field(default="## Sources", min_length=2, max_length=120)


class ReportFormatPreset(BaseModel):
    """Configurable report format preset (Compact, Bullet List, Table, Deep Dossier)."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    label: str = Field(min_length=2, max_length=120)
    instructions: str = Field(min_length=10, max_length=4000)
    omit_wrapper_sections: bool = False


class DepthProfileConfig(BaseModel):
    """Editable tier profile (`free`, `paid`)."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    label: str = Field(min_length=2, max_length=120)
    target_word_range: str = Field(default="550–950 Wörter", min_length=2, max_length=80)

    def to_depth_profile(self, depth: ResearchDepth) -> DepthProfile:
        return DepthProfile(depth=depth, label=self.label, target_word_range=self.target_word_range)


class PromptTemplatesConfig(BaseModel):
    """Editable prompt templates for the 3-model fan-out and Chief-Editor master merge."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    model_research_system_prompt: str = Field(
        default=DEFAULT_MODEL_RESEARCH_SYSTEM_PROMPT, min_length=10, max_length=8000
    )
    model_research_user_prompt: str = Field(
        default=DEFAULT_MODEL_RESEARCH_USER_PROMPT, min_length=10, max_length=10000
    )
    master_merge_system_prompt: str = Field(
        default=DEFAULT_MASTER_MERGE_SYSTEM_PROMPT, min_length=10, max_length=8000
    )
    master_merge_user_prompt: str = Field(
        default=DEFAULT_MASTER_MERGE_USER_PROMPT, min_length=10, max_length=12000
    )


class DomainConfig(BaseModel):
    """Root editable domain configuration persisted as overrides in `app_domain_config`."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    default_language: str = Field(default="de", pattern=r"^(de|en)$")
    default_depth: ResearchDepth = Field(default=ResearchDepth.FREE)
    default_report_format: str = Field(default="compact", min_length=1, max_length=40)
    max_concurrent_local_jobs: int = Field(default=4, ge=1, le=16)
    stale_job_timeout_minutes: int = Field(default=10, ge=1, le=180)

    orchestrator: OrchestratorConfig = Field(default_factory=OrchestratorConfig)
    limits: ProcessingLimitsConfig = Field(default_factory=ProcessingLimitsConfig)
    style: StyleRulesConfig
    report_formats: dict[str, ReportFormatPreset] = Field(min_length=1)
    depth_profiles: dict[ResearchDepth, DepthProfileConfig]
    prompts: PromptTemplatesConfig = Field(default_factory=PromptTemplatesConfig)

    def get_depth_profile(self, depth: ResearchDepth) -> DepthProfile:
        cfg = self.depth_profiles.get(depth) or next(iter(self.depth_profiles.values()))
        return cfg.to_depth_profile(depth)

    def is_compact_list_triggered(self, topic: str, focus_instructions: str, format_key: str) -> bool:
        if format_key == "list":
            return True
        combined = f"{topic}\n{focus_instructions}".lower()
        return any(kw.strip().lower() in combined for kw in self.style.compact_list_keywords if kw.strip())

    def is_top_x_query(self, topic: str, focus_instructions: str = "") -> bool:
        combined = f"{topic}\n{focus_instructions}".lower()
        patterns = (
            r"\btop\s*\d+\b",
            r"\b(?:die\s+)?\d+\s+best(?:en|e)?\b",
            r"\bbest(?:en|e)?\s+\d+\b",
            r"\branking\b",
            r"\bvergleichstabelle\b",
            r"\btop-?\d+\b",
        )
        return any(re.search(pat, combined, re.IGNORECASE) for pat in patterns)

    def resolve_effective_format(
        self,
        topic: str,
        focus_instructions: str,
        format_key: str,
    ) -> tuple[str, ReportFormatPreset]:
        if self.is_compact_list_triggered(topic, focus_instructions, format_key) and "list" in self.report_formats:
            return "list", self.report_formats["list"]
        if format_key in self.report_formats:
            return format_key, self.report_formats[format_key]
        fallback_key = (
            self.default_report_format
            if self.default_report_format in self.report_formats
            else next(iter(self.report_formats))
        )
        return fallback_key, self.report_formats[fallback_key]

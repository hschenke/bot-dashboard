"""Unveränderliche Datenmodelle, Schemata und Secrets für ai_brain."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ai_brain.enums import (
    BrainTier,
    MediaKind,
    ModelProvider,
    ProbeStatus,
    ToolCategory,
    normalize_brain_tier,
)

ModelT = TypeVar("ModelT", bound=BaseModel)


def _is_placeholder_secret(value: str) -> bool:
    clean = (value or "").strip().lower()
    return not clean or clean.startswith(("your_", "dein_")) or clean == "aizasy..."


def derive_tier_key_envs(api_key_env: str, paid_api_key_env: str = "") -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Leitet `(free_key_envs, paid_key_envs)` konsistent für Free-Tier & Paid-Tier ab."""
    base = (api_key_env or "").strip().upper()
    explicit_paid = (paid_api_key_env or "").strip().upper()
    if not base and not explicit_paid:
        return (), ()

    stem = base
    for suffix in ("_FREE_API_KEY", "_PAID_API_KEY", "_API_KEY"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    else:
        stem = ""

    free_list: list[str] = []
    if stem:
        free_list.append(f"{stem}_FREE_API_KEY")
        if base and not base.endswith("_PAID_API_KEY") and base not in free_list:
            free_list.append(base)
        legacy = f"{stem}_API_KEY"
        if legacy not in free_list:
            free_list.append(legacy)
    elif base and not base.endswith("_PAID_API_KEY"):
        free_list.append(base)

    paid_list: list[str] = []
    if explicit_paid:
        paid_list.append(explicit_paid)
    if stem:
        derived_paid = f"{stem}_PAID_API_KEY"
        if derived_paid not in paid_list:
            paid_list.append(derived_paid)
        legacy = f"{stem}_API_KEY"
        if legacy not in paid_list:
            paid_list.append(legacy)
    elif base and base not in paid_list:
        paid_list.append(base)

    return tuple(free_list), tuple(paid_list)


@dataclass(frozen=True)
class BrainSecrets:
    """Sicheres API-Key-Container-Objekt (`repr=False` auf allen Geheimnissen)."""

    gemini_api_key: str = field(default="", repr=False)
    gemini_free_api_key: str = field(default="", repr=False)
    gemini_paid_api_key: str = field(default="", repr=False)
    browserbase_api_key: str = field(default="", repr=False)
    browserbase_project_id: str = ""
    brave_search_api_key: str = field(default="", repr=False)
    tavily_api_key: str = field(default="", repr=False)
    serper_api_key: str = field(default="", repr=False)
    firecrawl_api_key: str = field(default="", repr=False)
    reddit_client_id: str = field(default="", repr=False)
    reddit_client_secret: str = field(default="", repr=False)
    groq_api_key: str = field(default="", repr=False)
    groq_paid_api_key: str = field(default="", repr=False)
    openrouter_api_key: str = field(default="", repr=False)
    openrouter_paid_api_key: str = field(default="", repr=False)
    cerebras_api_key: str = field(default="", repr=False)
    cerebras_paid_api_key: str = field(default="", repr=False)
    mistral_api_key: str = field(default="", repr=False)
    mistral_paid_api_key: str = field(default="", repr=False)
    extra_keys: dict[str, str] = field(default_factory=dict, repr=False)

    def resolve_key(self, env_name: str) -> str:
        """Löst einen API-Key anhand des Env-Namens sicher ohne Secrets-Leak auf."""
        clean = (env_name or "").strip().upper()
        if not clean:
            return ""
        mapping = {
            "GEMINI_API_KEY": self.gemini_api_key,
            "GEMINI_FREE_API_KEY": self.gemini_free_api_key,
            "GEMINI_PAID_API_KEY": self.gemini_paid_api_key,
            "BROWSERBASE_API_KEY": self.browserbase_api_key,
            "BRAVE_SEARCH_API_KEY": self.brave_search_api_key or os.getenv("BRAVE_API_KEY", ""),
            "TAVILY_API_KEY": self.tavily_api_key,
            "SERPER_API_KEY": self.serper_api_key,
            "FIRECRAWL_API_KEY": self.firecrawl_api_key,
            "REDDIT_CLIENT_ID": self.reddit_client_id,
            "REDDIT_CLIENT_SECRET": self.reddit_client_secret,
            "GROQ_API_KEY": self.groq_api_key,
            "GROQ_PAID_API_KEY": self.groq_paid_api_key,
            "OPENROUTER_API_KEY": self.openrouter_api_key,
            "OPENROUTER_PAID_API_KEY": self.openrouter_paid_api_key,
            "CEREBRAS_API_KEY": self.cerebras_api_key,
            "CEREBRAS_PAID_API_KEY": self.cerebras_paid_api_key,
            "MISTRAL_API_KEY": self.mistral_api_key,
            "MISTRAL_PAID_API_KEY": self.mistral_paid_api_key,
        }
        val = self.extra_keys.get(clean) or mapping.get(clean) or os.getenv(clean, "")
        return "" if _is_placeholder_secret(val) else val.strip()

    def has_key(self, env_name: str) -> bool:
        return bool(self.resolve_key(env_name))

    def resolve_any_gemini_key(self) -> str:
        """Liefert den ersten verfügbaren Gemini-Key (Free -> Legacy -> Paid) für kostenfreie Metadaten."""
        for env in ("GEMINI_FREE_API_KEY", "GEMINI_API_KEY", "GEMINI_PAID_API_KEY"):
            val = self.resolve_key(env)
            if val:
                return val
        return ""

    def resolve_gemini_key(self, *, allow_paid: bool = False) -> tuple[str, str]:
        """Löst Gemini-Key strikt tier-getrennt auf (0%-Modus nutzt niemals `GEMINI_PAID_API_KEY`)."""
        candidates = (
            ("GEMINI_PAID_API_KEY", "GEMINI_API_KEY", "GEMINI_FREE_API_KEY")
            if allow_paid
            else ("GEMINI_FREE_API_KEY", "GEMINI_API_KEY")
        )
        for env in candidates:
            val = self.resolve_key(env)
            if val:
                return val, env
        return "", candidates[0]

    def resolve_model_key_with_env(
        self, model: AIModelSpec, *, allow_paid: bool = False
    ) -> tuple[str, str]:
        """Löst den passenden Free-Tier- oder Paid-Tier-Key für ein AI-Modell auf."""
        if not model.requires_api_key:
            return "", ""
        free_envs, paid_envs = derive_tier_key_envs(model.api_key_env, model.paid_api_key_env)
        if allow_paid:
            ordered = list(paid_envs)
            if model.is_free:
                for env in free_envs:
                    if env not in ordered:
                        ordered.append(env)
        else:
            if not model.is_free:
                return "", (paid_envs[0] if paid_envs else model.api_key_env)
            ordered = list(free_envs)
        for env in ordered:
            val = self.resolve_key(env)
            if val:
                return val, env
        return "", (ordered[0] if ordered else model.api_key_env)

    def resolve_model_key(self, model: AIModelSpec, *, allow_paid: bool = False) -> str:
        val, _ = self.resolve_model_key_with_env(model, allow_paid=allow_paid)
        return val

    def has_model_key(self, model: AIModelSpec, *, allow_paid: bool = False) -> bool:
        if not model.requires_api_key:
            return True
        return bool(self.resolve_model_key(model, allow_paid=allow_paid))

    def has_distinct_paid_key(self, model: AIModelSpec) -> bool:
        """Prüft, ob für ein Modell ein eigener, vom Free-Key getrennter Paid-Key konfiguriert ist."""
        if not model.requires_api_key:
            return False
        paid_key = self.resolve_model_key(model, allow_paid=True)
        if not paid_key:
            return False
        if not model.is_free:
            return True
        free_key = self.resolve_model_key(model, allow_paid=False)
        return bool(paid_key != free_key)

    def list_configured_paid_key_envs(self) -> list[str]:
        """Liefert alle konfigurierten expliziten `*_PAID_API_KEY`-Umgebungsvariablen."""
        known_paid = (
            "GEMINI_PAID_API_KEY",
            "GROQ_PAID_API_KEY",
            "OPENROUTER_PAID_API_KEY",
            "CEREBRAS_PAID_API_KEY",
            "MISTRAL_PAID_API_KEY",
        )
        candidates: list[str] = list(known_paid)
        for env in (*self.extra_keys.keys(), *os.environ.keys()):
            clean = str(env or "").strip().upper()
            if clean.endswith("_PAID_API_KEY") and clean not in candidates:
                candidates.append(clean)
        return [env for env in candidates if self.has_key(env)]

    def has_any_paid_key(self) -> bool:
        """Prüft, ob mindestens ein expliziter `*_PAID_API_KEY` konfiguriert ist."""
        return bool(self.list_configured_paid_key_envs())

    def resolve_paid_only_key_with_env(self, model: AIModelSpec) -> tuple[str, str]:
        """Löst ausschließlich einen expliziten `*_PAID_API_KEY` für ein Modell auf (niemals Free/Legacy)."""
        if not model.requires_api_key:
            return "", ""
        explicit_envs: list[str] = []
        paid_env = (model.paid_api_key_env or "").strip().upper()
        if paid_env.endswith("_PAID_API_KEY"):
            explicit_envs.append(paid_env)
        base_env = (model.api_key_env or "").strip().upper()
        if base_env.endswith("_PAID_API_KEY") and base_env not in explicit_envs:
            explicit_envs.append(base_env)
        _, derived_paid = derive_tier_key_envs(model.api_key_env, model.paid_api_key_env)
        for env in derived_paid:
            if env.endswith("_PAID_API_KEY") and env not in explicit_envs:
                explicit_envs.append(env)
        for env in explicit_envs:
            val = self.resolve_key(env)
            if val:
                return val, env
        return "", (explicit_envs[0] if explicit_envs else (paid_env or base_env))

    def has_paid_only_key(self, model: AIModelSpec) -> bool:
        """Prüft, ob für ein Modell ein expliziter `*_PAID_API_KEY` vorliegt."""
        if not model.requires_api_key:
            return True
        val, _ = self.resolve_paid_only_key_with_env(model)
        return bool(val)

    def resolve_tool_key(self, tool: ToolSpec, *, allow_paid: bool = False) -> str:
        """Löst den API-Key eines Tools auf (inkl. Gemini Free-/Paid-Tier-Trennung)."""
        if not tool.requires_api_key:
            return ""
        clean = (tool.api_key_env or "").strip().upper()
        if clean in {"GEMINI_API_KEY", "GEMINI_FREE_API_KEY", "GEMINI_PAID_API_KEY"}:
            val, _ = self.resolve_gemini_key(allow_paid=allow_paid)
            return val
        return self.resolve_key(clean)

    def has_tool_key(self, tool: ToolSpec, *, allow_paid: bool = False) -> bool:
        if not tool.requires_api_key:
            return True
        return bool(self.resolve_tool_key(tool, allow_paid=allow_paid))

    def with_extra_keys(self, overrides: dict[str, str]) -> BrainSecrets:
        """Erstellt eine neue `BrainSecrets`-Instanz mit zusammengeführten verschlüsselten DB-Keys."""
        merged = {
            **self.extra_keys,
            **{k.strip().upper(): v.strip() for k, v in overrides.items() if v.strip()},
        }
        return BrainSecrets(
            gemini_api_key=self.gemini_api_key,
            gemini_free_api_key=self.gemini_free_api_key,
            gemini_paid_api_key=self.gemini_paid_api_key,
            browserbase_api_key=self.browserbase_api_key,
            browserbase_project_id=self.browserbase_project_id,
            brave_search_api_key=self.brave_search_api_key,
            tavily_api_key=self.tavily_api_key,
            serper_api_key=self.serper_api_key,
            firecrawl_api_key=self.firecrawl_api_key,
            reddit_client_id=self.reddit_client_id,
            reddit_client_secret=self.reddit_client_secret,
            groq_api_key=self.groq_api_key,
            groq_paid_api_key=self.groq_paid_api_key,
            openrouter_api_key=self.openrouter_api_key,
            openrouter_paid_api_key=self.openrouter_paid_api_key,
            cerebras_api_key=self.cerebras_api_key,
            cerebras_paid_api_key=self.cerebras_paid_api_key,
            mistral_api_key=self.mistral_api_key,
            mistral_paid_api_key=self.mistral_paid_api_key,
            extra_keys=merged,
        )

    @classmethod
    def from_env(cls) -> BrainSecrets:
        """Lädt bekannte optionale Free-/Paid-Tier-Keys sicher aus Umgebungsvariablen."""
        brave_val = os.getenv("BRAVE_SEARCH_API_KEY", "").strip() or os.getenv("BRAVE_API_KEY", "").strip()
        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_free_api_key=os.getenv("GEMINI_FREE_API_KEY", "").strip(),
            gemini_paid_api_key=os.getenv("GEMINI_PAID_API_KEY", "").strip(),
            browserbase_api_key=os.getenv("BROWSERBASE_API_KEY", "").strip(),
            browserbase_project_id=os.getenv("BROWSERBASE_PROJECT_ID", "").strip(),
            brave_search_api_key=brave_val,
            tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
            serper_api_key=os.getenv("SERPER_API_KEY", "").strip(),
            firecrawl_api_key=os.getenv("FIRECRAWL_API_KEY", "").strip(),
            reddit_client_id=os.getenv("REDDIT_CLIENT_ID", "").strip(),
            reddit_client_secret=os.getenv("REDDIT_CLIENT_SECRET", "").strip(),
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            groq_paid_api_key=os.getenv("GROQ_PAID_API_KEY", "").strip(),
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
            openrouter_paid_api_key=os.getenv("OPENROUTER_PAID_API_KEY", "").strip(),
            cerebras_api_key=os.getenv("CEREBRAS_API_KEY", "").strip(),
            cerebras_paid_api_key=os.getenv("CEREBRAS_PAID_API_KEY", "").strip(),
            mistral_api_key=os.getenv("MISTRAL_API_KEY", "").strip(),
            mistral_paid_api_key=os.getenv("MISTRAL_PAID_API_KEY", "").strip(),
        )


class AIModelSpec(BaseModel):
    """Konfigurierbarer Eintrag eines AI-Modells im Brain-Katalog (Standard: 0%-Kosten Free-Tier)."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=2, max_length=100)
    name: str = Field(min_length=2, max_length=120)
    provider: ModelProvider = ModelProvider.GOOGLE_GEMINI
    model_id: str = Field(min_length=2, max_length=140)
    tier_hint: BrainTier = BrainTier.FREE
    is_free: bool = True

    @field_validator("tier_hint", mode="before")
    @classmethod
    def _normalize_tier_hint(cls, val: object) -> BrainTier:
        if isinstance(val, BrainTier):
            return val
        return normalize_brain_tier(str(val or ""), default=BrainTier.FREE)
    free_quota_limit: int = Field(default=0, ge=0)
    free_quota_period: str = Field(default="unlimited", max_length=24)
    free_quota_unit: str = Field(default="requests", max_length=32)
    requires_api_key: bool = True
    api_key_env: str = Field(default="GEMINI_API_KEY", max_length=64)
    paid_api_key_env: str = Field(default="", max_length=64)
    base_url: str = Field(default="", max_length=300)
    supports_structured_output: bool = True
    supports_google_search: bool = True
    supports_url_context: bool = True
    is_deep_agent: bool = False
    max_rpm: int = Field(default=15, ge=1, le=240)
    enabled: bool = True
    source: str = Field(default="builtin", max_length=32)
    origin_apps: list[str] = Field(default_factory=list)
    notes: str = Field(default="", max_length=400)
    input_cost_per_1m: float | None = Field(default=None, ge=0.0, le=1000.0)
    output_cost_per_1m: float | None = Field(default=None, ge=0.0, le=1000.0)
    last_status: ProbeStatus = ProbeStatus.UNTESTED
    last_latency_ms: int = Field(default=0, ge=0)
    paid_status: ProbeStatus = ProbeStatus.UNTESTED
    paid_latency_ms: int = Field(default=0, ge=0)
    quality_score: float = Field(default=0.0, ge=0.0, le=100.0)
    last_tested_at: str = Field(default="", max_length=64)
    last_error: str = Field(default="", max_length=400)


class ToolSpec(BaseModel):
    """Konfigurierbarer Eintrag eines Websearch-, Grounding- oder Extraktions-Tools."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=2, max_length=80)
    name: str = Field(min_length=2, max_length=120)
    category: ToolCategory = ToolCategory.WEB_SEARCH
    executor_type: str = Field(min_length=2, max_length=64)
    description: str = Field(default="", max_length=400)
    endpoint_url: str = Field(default="", max_length=400)
    is_free: bool = True
    free_quota_limit: int = Field(default=0, ge=0)
    free_quota_period: str = Field(default="unlimited", max_length=24)
    free_quota_unit: str = Field(default="queries", max_length=32)
    paid_cost_per_1k: float = Field(default=0.0, ge=0.0, le=1000.0)
    requires_api_key: bool = False
    api_key_env: str = Field(default="", max_length=64)
    origin_apps: list[str] = Field(default_factory=list)
    enabled: bool = True
    timeout_seconds: float = Field(default=5.0, ge=1.0, le=60.0)
    max_results: int = Field(default=5, ge=1, le=20)
    source: str = Field(default="builtin", max_length=32)
    config: dict[str, Any] = Field(default_factory=dict)
    last_status: ProbeStatus = ProbeStatus.UNTESTED
    last_latency_ms: int = Field(default=0, ge=0)
    last_result_count: int = Field(default=0, ge=0)
    reliability_score: float = Field(default=0.0, ge=0.0, le=100.0)
    quality_score: float = Field(default=0.0, ge=0.0, le=100.0)
    last_tested_at: str = Field(default="", max_length=64)
    last_error: str = Field(default="", max_length=400)


class TierSequenceConfig(BaseModel):
    """Optimierte Abfolge von Tools & Modellen (0%-Standard plus optionales Paid-Opt-In)."""

    model_config = ConfigDict(frozen=True)

    tier: BrainTier
    search_tool_sequence: list[str] = Field(default_factory=list)
    extractor_tool_sequence: list[str] = Field(default_factory=list)
    model_sequence: list[str] = Field(default_factory=list)
    paid_search_tool_sequence: list[str] = Field(default_factory=list)
    paid_extractor_tool_sequence: list[str] = Field(default_factory=list)
    paid_model_sequence: list[str] = Field(default_factory=list)
    slot1_model_sequence: list[str] = Field(default_factory=list)
    slot2_model_sequence: list[str] = Field(default_factory=list)
    merge_model_sequence: list[str] = Field(default_factory=list)
    slot1_uses_paid: bool = False
    slot2_uses_paid: bool = True
    max_search_tools: int = Field(default=3, ge=1, le=25)
    enable_page_scraping: bool = False
    max_pages_to_scrape: int = Field(default=0, ge=0, le=10)
    max_followup_rounds: int = Field(default=0, ge=0, le=4)
    single_pass: bool = True
    use_deep_agent: bool = False
    paid_use_deep_agent: bool = False
    manual_override: bool = False
    optimization_rationale: str = Field(default="", max_length=1200)
    updated_at: str = Field(default="", max_length=64)


class BenchmarkEntry(BaseModel):
    """Einzelergebnis eines Tool- oder Modell-Testlaufs."""

    model_config = ConfigDict(frozen=True)

    item_type: str
    item_id: str
    name: str
    status: ProbeStatus
    latency_ms: int = 0
    result_count: int = 0
    quality_score: float = 0.0
    details: str = ""


class BenchmarkReport(BaseModel):
    """Gesamtprotokoll eines Benchmark-Testlaufs inkl. optimierter Sequenzen."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    started_at: str
    finished_at: str
    test_query: str
    test_url: str
    entries: list[BenchmarkEntry] = Field(default_factory=list)
    sequences: dict[str, TierSequenceConfig] = Field(default_factory=dict)
    healthy_tools_count: int = 0
    healthy_models_count: int = 0


class BasicCheckItem(BaseModel):
    """Einzelergebnis eines automatischen Funktions-Basis-Checks nach `Sync & Optimize`."""

    model_config = ConfigDict(frozen=True)

    check_id: str
    label: str
    scope: str = "free"  # "core" | "free" | "paid"
    tier: str = ""
    passed: bool = False
    skipped: bool = False
    latency_ms: int = 0
    model_used: str = ""
    tools_used: list[str] = Field(default_factory=list)
    estimated_cost_usd: float = 0.0
    details: str = ""


class BasicCheckReport(BaseModel):
    """Konsolidiertes Ergebnis des automatischen Basic-Checks aller Brain-Funktionen."""

    model_config = ConfigDict(frozen=True)

    checked_at: str
    include_paid: bool = False
    items: list[BasicCheckItem] = Field(default_factory=list)
    passed_count: int = 0
    failed_count: int = 0
    skipped_count: int = 0
    total_cost_usd: float = 0.0

    @property
    def all_passed(self) -> bool:
        return self.failed_count == 0


class BrainCitation(BaseModel):
    """Normalisierter Web- oder Wissenstreffer aus einem Brain-Tool."""

    model_config = ConfigDict(frozen=True)

    url: str
    title: str = ""
    snippet: str = ""
    source_tool: str = ""
    published_at: str = ""


class BrainFetchedPage(BaseModel):
    """Bereinigter Volltext-Auszug einer geladenen Webseite."""

    model_config = ConfigDict(frozen=True)

    url: str
    title: str = ""
    text_content: str = ""
    extractor_used: str = ""
    latency_ms: int = 0


class BrainSearchResult(BaseModel):
    """Ergebnis einer stufenoptimierten Brain-Websuche."""

    model_config = ConfigDict(frozen=True)

    query: str
    tier: BrainTier
    citations: list[BrainCitation] = Field(default_factory=list)
    tools_executed: list[str] = Field(default_factory=list)
    tool_errors: dict[str, str] = Field(default_factory=dict)
    latency_ms: int = 0


class BrainGenerationResult(BaseModel):
    """Ergebnis einer LLM-Text-, Struktur- oder Komplettanfrage im Brain."""

    model_config = ConfigDict(frozen=True)

    text: str
    tier: BrainTier
    model_used: str
    models_used: list[str] = Field(default_factory=list)
    merge_strategy: str = Field(default="single")
    slot_results_count: int = Field(default=1, ge=0)
    citations: list[BrainCitation] = Field(default_factory=list)
    tools_executed: list[str] = Field(default_factory=list)
    pages_fetched: int = 0
    latency_ms: int = 0
    thinking_level: str = ""
    budget_mode: str = "free"
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    estimated_cost_usd: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    used_heuristic_fallback: bool = False


class BrainStructuredResult(BaseModel, Generic[ModelT]):
    """Strukturiertes Ergebnis einer Brain-Anfrage inkl. direkter Token- & Kosten-Telemetrie."""

    model_config = ConfigDict(frozen=True)

    parsed: ModelT
    model_used: str
    models_used: list[str] = Field(default_factory=list)
    merge_strategy: str = Field(default="single")
    slot_results_count: int = Field(default=1, ge=0)
    tier: BrainTier
    budget_mode: str = "free"
    thinking_level: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: int = 0
    warnings: list[str] = Field(default_factory=list)


class BrainMediaResult(BrainStructuredResult[ModelT], Generic[ModelT]):
    """Strukturiertes Ergebnis einer multimodalen Medienanalyse (Video/Audio/Image) inkl. Telemetrie."""

    media_kind: MediaKind = MediaKind.VIDEO


class BrainVideoResult(BrainMediaResult[ModelT], Generic[ModelT]):
    """Strukturiertes Ergebnis einer multimodalen Videoanalyse inkl. direkter Telemetrie."""


class PaidBudgetPolicy(BaseModel):
    """Globale Paid-Steuerung und monatliches USD-Budgetlimit für das AI-Brain."""

    model_config = ConfigDict(frozen=True)

    paid_enabled: bool = True
    monthly_limit_usd: float = Field(default=0.0, ge=0.0, le=100_000.0)
    max_cost_per_query_usd: float = Field(default=0.025, ge=0.0, le=10.0)
    warning_threshold_pct: int = Field(default=80, ge=10, le=100)
    email_enabled: bool = False
    alert_email: str = ""
    updated_at: str = ""


class PaidUsageRow(BaseModel):
    """Tagesbasierter Verbrauchs-Rollup nach App, Provider, Modell, Modus & Aktion."""

    model_config = ConfigDict(frozen=True)

    usage_date: str
    caller_app: str
    provider: str
    model_id: str
    tier: str = ""
    action: str = ""
    budget_kind: str = "paid"
    call_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    estimated_cost_usd: float = 0.0


class PaidUsageSummary(BaseModel):
    """Konsolidierte Paid-Verbrauchsübersicht für das Bot-Dashboard."""

    model_config = ConfigDict(frozen=True)

    today_usd: float = 0.0
    current_month_usd: float = 0.0
    last_30d_usd: float = 0.0
    total_usd: float = 0.0
    total_paid_calls: int = 0
    total_paid_input_tokens: int = 0
    total_paid_output_tokens: int = 0
    total_paid_thought_tokens: int = 0
    budget_policy: PaidBudgetPolicy = Field(default_factory=PaidBudgetPolicy)
    paid_keys_configured: list[str] = Field(default_factory=list)
    is_paid_active: bool = False
    paid_block_reason: str = ""
    rows: list[PaidUsageRow] = Field(default_factory=list)


class BrainConfigSnapshot(BaseModel):
    """Exportierbarer Gesamtzustand des Brain-Katalogs und der Free-/Paid-Sequenzen."""

    model_config = ConfigDict(frozen=True)

    version: str = "1.0"
    models: list[AIModelSpec] = Field(default_factory=list)
    tools: list[ToolSpec] = Field(default_factory=list)
    sequences: dict[str, TierSequenceConfig] = Field(default_factory=dict)
    last_benchmark: BenchmarkReport | None = None
    exported_at: str = ""


class SecretStatusEntry(BaseModel):
    """Write-Only Status-Metadaten eines API-Keys (enthält niemals den Klartext-Key!)."""

    model_config = ConfigDict(frozen=True)

    env_name: str
    is_configured: bool
    source: str = ""
    updated_at: str = ""
    affected_items: list[str] = Field(default_factory=list)
    category: str = Field(default="tool")
    key_tier: str = Field(default="tool")


class BrainAccessLogEntry(BaseModel):
    """Protokolleintrag eines AI-Brain-Zugriffs (Wann, Wer, Wo, Wie, Budget, Verbrauch & Erfolg)."""

    model_config = ConfigDict(frozen=True)

    id: str
    created_at: str
    caller_app: str
    environment: str
    action: str
    tier: str = ""
    budget_mode: str = "free"
    status: str = "Success"
    latency_ms: int = 0
    model_used: str = ""
    tools_used: list[str] = Field(default_factory=list)
    result_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    summary: str = ""


_ALLOWED_MAPS_MODES: frozenset[str] = frozenset({"auto", "always", "off"})


class AppBrainPolicy(BaseModel):
    """Persistente App-Optionen für Modus-Auswahl (Free/Paid) & Maps."""

    model_config = ConfigDict(frozen=True)

    llm_tier: BrainTier = BrainTier.FREE
    search_tier: BrainTier = BrainTier.FREE
    allow_paid: bool = False
    maps_mode: str = "auto"

    @field_validator("llm_tier", "search_tier", mode="before")
    @classmethod
    def _normalize_tier_field(cls, val: object) -> BrainTier:
        if isinstance(val, BrainTier):
            return val
        return normalize_brain_tier(str(val or ""), default=BrainTier.FREE)

    @field_validator("maps_mode", mode="before")
    @classmethod
    def _normalize_maps_mode(cls, val: object) -> str:
        clean = str(val or "auto").strip().lower()
        return clean if clean in _ALLOWED_MAPS_MODES else "auto"

    @property
    def resolved_use_maps(self) -> bool | None:
        """Übersetzt `maps_mode` in den `use_maps`-Parameter (`True`, `False` oder `None`=Geo-Smart)."""
        if self.maps_mode == "always":
            return True
        if self.maps_mode == "off":
            return False
        return None


def default_app_policy(app_name: str = "") -> AppBrainPolicy:
    """Liefert sinnvolle, strikt kostenfreie ($0) Start-Optionen je App."""
    key = (app_name or "").strip().lower().replace("_", "-")
    if "news" in key:
        return AppBrainPolicy(llm_tier=BrainTier.FREE, search_tier=BrainTier.FREE, allow_paid=False, maps_mode="off")
    return AppBrainPolicy(llm_tier=BrainTier.FREE, search_tier=BrainTier.FREE, allow_paid=False, maps_mode="auto")

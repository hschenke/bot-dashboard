"""Hauptfassade des wiederverwendbaren AI & Websearch Brain Frameworks."""

from __future__ import annotations

import datetime
import logging
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel

from ai_brain.access import (
    INTERNAL_DASHBOARD_APP,
    FleetAccessStatus,
    authorize_fleet_client,
    build_fleet_access_status,
    generate_fleet_access_secret,
)
from ai_brain.basic_check import run_basic_function_check
from ai_brain.benchmark import BrainBenchmarkRunner
from ai_brain.connection import encode_connection_key, resolve_connection_config
from ai_brain.decisions import (
    DEFAULT_DECISION_MODEL,
    DEFAULT_DECISION_TIMEOUT_SECONDS,
    ChoiceDecision,
    DecisionBatchResult,
    ScoreDecision,
    YesNoDecision,
)
from ai_brain.decisions import (
    decide_choice as _decide_choice_impl,
)
from ai_brain.decisions import (
    decide_score as _decide_score_impl,
)
from ai_brain.decisions import (
    decide_yes_no as _decide_yes_no_impl,
)
from ai_brain.decisions import (
    evaluate_decisions as _evaluate_decisions_impl,
)
from ai_brain.decisions import (
    is_decision_api_available as _is_decision_api_available_impl,
)
from ai_brain.discovery import DiscoverySummary, auto_sync_catalog
from ai_brain.enums import (
    BrainTier,
    MediaKind,
    PaidSearchMode,
    ProbeStatus,
    SourceScope,
    ToolCategory,
    normalize_brain_tier,
)
from ai_brain.exceptions import BrainAuthError, BrainValidationError
from ai_brain.execution import (
    execute_tiered_ask,
    execute_tiered_fetch_page,
    execute_tiered_search,
    execute_tiered_structured,
    execute_tiered_structured_with_details,
    execute_tiered_text,
)
from ai_brain.fanout import (
    build_native_grounding_tools,
)
from ai_brain.fanout import (
    select_diverse_models as _select_diverse_models_impl,
)
from ai_brain.llm_runner import (
    UnifiedLLMRunner,
    UsageSnapshot,
    check_cancelled,
    is_cancel_exception,
    pop_usage_snapshot,
    reset_usage_accumulator,
)
from ai_brain.media import (
    DEFAULT_AUDIO_MIME_TYPE,
    DEFAULT_IMAGE_MIME_TYPE,
    execute_tiered_media_structured_with_details,
    execute_tiered_media_text,
    preview_media_sequences,
)
from ai_brain.models import (
    AIModelSpec,
    AppBrainPolicy,
    BasicCheckReport,
    BenchmarkEntry,
    BenchmarkReport,
    BrainAccessLogEntry,
    BrainConfigSnapshot,
    BrainFetchedPage,
    BrainGenerationResult,
    BrainMediaResult,
    BrainSearchResult,
    BrainSecrets,
    BrainStructuredResult,
    BrainVideoResult,
    PaidBudgetPolicy,
    PaidUsageRow,
    PaidUsageSummary,
    SecretStatusEntry,
    TierSequenceConfig,
    ToolSpec,
    derive_tier_key_envs,
)
from ai_brain.optimizer import DEFAULT_TEST_QUERY, DEFAULT_TEST_URL, optimize_tier_sequences
from ai_brain.pricing import exceeds_query_cost_limit
from ai_brain.profile_resolver import (
    apply_source_scope,
    normalize_source_scope,
    resolve_task_thinking_level,
)
from ai_brain.profiles import (
    AppProfileSpec,
    TaskOverrideSpec,
    TaskProfileSpec,
    merge_app_profile_registration,
    should_skip_profile_write,
)
from ai_brain.rate_limiter import LlmRateLimiter, get_global_rate_limiter
from ai_brain.secrets_vault import encrypt_secret_value, validate_secret_env_name
from ai_brain.security import validate_safe_external_url
from ai_brain.storage import (
    ACCESS_LOG_RETENTION_DAYS,
    BrainRepository,
    compute_paid_spend_totals,
    create_brain_repository,
)
from ai_brain.telemetry import (
    build_access_log_entry,
    detect_caller_app,
    detect_runtime_environment,
    normalize_caller_label,
    sanitize_url_for_log,
)
from ai_brain.thinking import build_inference_generation_config
from ai_brain.unblock import UnblockSummary
from ai_brain.unblock import resolve_blocked_tools as _resolve_blocked_tools_impl
from ai_brain.version import (
    BRAIN_VERSION,
    BrainVersionStatus,
    build_version_status,
    is_version_newer,
)
from ai_brain.video import (
    DEFAULT_VIDEO_MIME_TYPE,
    execute_tiered_video_structured_with_details,
    execute_tiered_video_text,
)

logger = logging.getLogger(__name__)
ModelT = TypeVar("ModelT", bound=BaseModel)

_DEFAULT_AI_SECRET_SPECS: tuple[tuple[str, str], ...] = (
    ("GEMINI_FREE_API_KEY", "free"),
    ("GEMINI_PAID_API_KEY", "paid"),
    ("GEMINI_API_KEY", "legacy"),
    ("GROQ_API_KEY", "free"),
    ("GROQ_PAID_API_KEY", "paid"),
    ("OPENROUTER_API_KEY", "free"),
    ("OPENROUTER_PAID_API_KEY", "paid"),
    ("DEEPSEEK_PAID_API_KEY", "paid"),
)
_KNOWN_TOOL_SECRET_ORDER: tuple[str, ...] = (
    "TAVILY_API_KEY",
    "SERPER_API_KEY",
    "FIRECRAWL_API_KEY",
    "BROWSERBASE_API_KEY",
)
_DEFAULT_AI_SECRET_NAMES: tuple[str, ...] = tuple(name for name, _ in _DEFAULT_AI_SECRET_SPECS)
_AI_SECRET_TIERS: dict[str, str] = dict(_DEFAULT_AI_SECRET_SPECS)
_HTTP_202_RE = re.compile(r"(?:(?:http|status)\s*202\b|\b202\s*\(anti-bot)", re.IGNORECASE)
_PERMANENT_RETIRE_MARKERS: tuple[str, ...] = (
    "404",
    "not_found",
    "not found",
    "410",
    "gone",
    "deprecated",
    "decommissioned",
    "retired",
    "model unavailable",
    "does not exist",
)
_TRANSIENT_FAILURE_MARKERS: tuple[str, ...] = (
    "429",
    "quota",
    "resource_exhausted",
    "too_many_requests",
    "ratelimit",
    "500",
    "502",
    "503",
    "504",
    "unavailable",
    "overloaded",
    "internal",
    "timeout",
    "timed out",
    "connection",
    "temporarily",
    "reset by peer",
    "leere antwort",
    "leere json-antwort",
    "empty",
    "eof",
)


@dataclass(frozen=True)
class PipelineSummary:
    """Konsolidiertes Ergebnis des vereinten AI-Brain-Ablaufs (Discover → Benchmark → Unblock → Prune → Basic Check)."""

    executed_steps: tuple[str, ...] = ()
    discovery: DiscoverySummary | None = None
    benchmark: BenchmarkReport | None = None
    unblock: UnblockSummary | None = None
    pruned_models: tuple[tuple[str, ProbeStatus], ...] = ()
    pruned_tools: tuple[tuple[str, ProbeStatus], ...] = ()
    basic_check: BasicCheckReport | None = None
    warnings: tuple[str, ...] = ()


def _is_permanent_retired_error(last_error: str) -> bool:
    low = (last_error or "").lower()
    return any(tok in low for tok in _PERMANENT_RETIRE_MARKERS)


def _is_transient_failure(last_error: str) -> bool:
    low = (last_error or "").lower()
    if _is_permanent_retired_error(low):
        return False
    return any(tok in low for tok in _TRANSIENT_FAILURE_MARKERS)


def _should_clean_model(model: AIModelSpec, bad: set[ProbeStatus], *, fault_tolerant: bool = True) -> bool:
    """Entscheidet fehlertolerant, ob ein AI-Modell dauerhaft entfernt werden darf (schützt Builtins & 429/5xx)."""
    if model.last_status not in bad:
        return False
    if not fault_tolerant:
        return True
    if model.paid_status == ProbeStatus.OK:
        return False
    # Temporäre 429-Limits sind KEIN defektes Modell (Recover automatisch / Paid-Key hat eigenes Kontingent)
    if model.last_status == ProbeStatus.QUOTA_LIMITED:
        return False
    # Kern-Builtin-Modelle (Gemini 4/3/Gemma 4) nur bei bestätigter Abschaltung (404/Gone/Deprecated) entfernen
    if model.source == "builtin":
        return _is_permanent_retired_error(model.last_error)
    # Auto-discovered/custom Modelle nicht wegen kurzzeitiger 5xx/Timeout/Leere-Antwort-Spikes löschen
    return not _is_transient_failure(model.last_error)


def _should_clean_tool(
    tool: ToolSpec,
    bad: set[ProbeStatus],
    include_http_202: bool,
    *,
    fault_tolerant: bool = True,
) -> bool:
    """Entfernt fehlertolerant nur dauerhaft defekte Einträge; schützt Builtin-Grounding & 429/5xx."""
    if include_http_202 and tool.last_status == ProbeStatus.BLOCKED and bool(_HTTP_202_RE.search(tool.last_error or "")):
        return True
    if tool.last_status not in bad:
        return False
    if not fault_tolerant:
        return True
    # Bei temporärem 429 oder kurzzeitigem 5xx/Timeout keine API-/Builtin-Tools unwiderruflich vernichten
    if tool.last_status == ProbeStatus.QUOTA_LIMITED and tool.requires_api_key:
        return False
    if tool.category == ToolCategory.AI_GROUNDING and tool.source == "builtin":
        return _is_permanent_retired_error(tool.last_error)
    return not _is_transient_failure(tool.last_error)


def _model_matches_secret_env(model: AIModelSpec, clean_env: str) -> bool:
    if not model.requires_api_key:
        return False
    free_envs, paid_envs = derive_tier_key_envs(model.api_key_env, model.paid_api_key_env)
    return clean_env in free_envs or clean_env in paid_envs


def _tool_matches_secret_env(tool: ToolSpec, clean_env: str) -> bool:
    if not tool.requires_api_key:
        return False
    t_env = tool.api_key_env.strip().upper()
    if t_env == clean_env:
        return True
    return t_env == "GEMINI_API_KEY" and clean_env in {"GEMINI_FREE_API_KEY", "GEMINI_PAID_API_KEY"}


def _classify_secret_env(
    env_name: str, models_list: list[AIModelSpec], tools_list: list[ToolSpec]
) -> tuple[str, str]:
    if env_name in _AI_SECRET_TIERS:
        return "ai", _AI_SECRET_TIERS[env_name]
    if env_name in _KNOWN_TOOL_SECRET_ORDER:
        return "tool", "tool"
    if any(_model_matches_secret_env(m, env_name) for m in models_list):
        tier = "paid" if env_name.endswith("_PAID_API_KEY") else "free"
        return "ai", tier
    if any(_tool_matches_secret_env(t, env_name) for t in tools_list):
        return "tool", "tool"
    if env_name.endswith("_PAID_API_KEY"):
        return "ai", "paid"
    if env_name.endswith("_FREE_API_KEY"):
        return "ai", "free"
    return "tool", "tool"


class AIWebsearchBrain:
    """Zentrale, dynamische Schaltzentrale für kostenfreie AI-Modelle & Websearch-Tools."""

    def __init__(
        self,
        repository: BrainRepository,
        secrets: BrainSecrets | None = None,
        *,
        fleet_secret: bytes = b"",
        caller: str = "",
        genai_client: Any = None,
        rate_limiter: LlmRateLimiter | None = None,
        vault_passphrase: str = "",
        explicit_vault_key: str = "",
        _internal_admin: bool = False,
    ) -> None:
        self._repo = repository
        self._caller_app = detect_caller_app(explicit_caller=caller, is_admin=_internal_admin)
        self._environment = detect_runtime_environment()
        if _internal_admin:
            self._client_app_id = INTERNAL_DASHBOARD_APP
            self._is_admin_client = True
        else:
            try:
                self._client_app_id = authorize_fleet_client(repository, fleet_secret)
            except BrainAuthError as exc:
                self._record_access(action="auth", status="Failed", summary=str(exc))
                raise
            self._is_admin_client = False
        self._vault_passphrase = vault_passphrase.strip()
        self._explicit_vault_key = explicit_vault_key.strip()
        self._base_secrets = secrets or BrainSecrets.from_env()
        self._secrets = self._base_secrets.with_extra_keys(
            self._repo.load_decrypted_secrets(passphrase=self._vault_passphrase)
        )
        self._genai_client = genai_client
        self._rate_limiter = rate_limiter or get_global_rate_limiter()
        self._runner = UnifiedLLMRunner(
            self._secrets, genai_client=genai_client, rate_limiter=self._rate_limiter
        )

    @classmethod
    def for_dashboard(
        cls,
        repository: BrainRepository,
        secrets: BrainSecrets | None = None,
        *,
        caller: str = "",
        genai_client: Any = None,
        rate_limiter: LlmRateLimiter | None = None,
        vault_passphrase: str = "",
        explicit_vault_key: str = "",
    ) -> AIWebsearchBrain:
        """Erstellt die interne Admin-Instanz für das authentifizierte Holli Dashboard."""
        return cls(
            repository=repository,
            secrets=secrets,
            caller=caller,
            genai_client=genai_client,
            rate_limiter=rate_limiter,
            vault_passphrase=vault_passphrase,
            explicit_vault_key=explicit_vault_key,
            _internal_admin=True,
        )

    @classmethod
    def connect(
        cls,
        connection_key: str = "",
        *,
        caller: str = "",
        sqlite_path: str | Path = "data/ai_brain.db",
        base_dir: Path | None = None,
        secrets: BrainSecrets | None = None,
    ) -> AIWebsearchBrain:
        """Plug-&-Play-Verbindung für News-Bot, Research-Bot & Alert-Bot (1 Secret: `AI_BRAIN_KEY`)."""
        cfg = resolve_connection_config(connection_key=connection_key, base_dir=base_dir)
        repo = create_brain_repository(
            turso_url=cfg.turso_url,
            turso_auth_token=cfg.turso_auth_token,
            sqlite_path=sqlite_path,
            base_dir=base_dir,
        )
        try:
            return cls(
                repository=repo,
                secrets=secrets or BrainSecrets.from_env(),
                fleet_secret=cfg.fleet_secret,
                caller=caller,
                vault_passphrase=cfg.effective_vault_passphrase,
            )
        except Exception:
            repo.close()
            raise

    @classmethod
    def from_env(
        cls,
        *,
        connection_key: str = "",
        caller: str = "",
        sqlite_path: str | Path = "data/ai_brain.db",
        base_dir: Path | None = None,
        secrets: BrainSecrets | None = None,
    ) -> AIWebsearchBrain:
        """Alias für `AIWebsearchBrain.connect()`."""
        return cls.connect(
            connection_key=connection_key,
            caller=caller,
            sqlite_path=sqlite_path,
            base_dir=base_dir,
            secrets=secrets,
        )

    @property
    def repository(self) -> BrainRepository:
        return self._repo

    @property
    def backend_name(self) -> str:
        return self._repo.backend_name

    @property
    def client_app_id(self) -> str:
        return self._client_app_id

    @property
    def is_admin_client(self) -> bool:
        return self._is_admin_client

    def _require_admin(self) -> None:
        if not self._is_admin_client:
            raise BrainAuthError(
                f"Zugriff verweigert: App '{self._client_app_id}' besitzt keine Admin-Rechte für diese Vault-Aktion."
            )

    # --- Dynamische Verwaltung von Modellen, Tools & Sequenzen ---
    def list_models(self, enabled_only: bool = False) -> list[AIModelSpec]:
        return self._repo.list_models(enabled_only=enabled_only)

    def get_model(self, model_id: str) -> AIModelSpec | None:
        return self._repo.get_model(model_id)

    def add_or_update_model(self, spec: AIModelSpec) -> AIModelSpec:
        if spec.base_url.strip():
            validate_safe_external_url(spec.base_url.strip(), resolve_dns=False)
        saved = self._repo.upsert_model(spec)
        self._repo.remove_excluded_id(model_id=saved.id)
        return saved

    def set_model_enabled(self, model_id: str, enabled: bool) -> AIModelSpec | None:
        current = self._repo.get_model(model_id)
        return self._repo.upsert_model(current.model_copy(update={"enabled": enabled})) if current else None

    def _prune_ids_from_sequences(
        self, *, model_ids: set[str] | None = None, tool_ids: set[str] | None = None
    ) -> None:
        from ai_brain.optimizer import _format_rationale

        drop_m = model_ids or set()
        drop_t = tool_ids or set()
        if not drop_m and not drop_t:
            return
        all_models = self._repo.list_models()
        all_tools = self._repo.list_tools()
        usage_state = self._repo.load_usage_quotas()
        for seq in self._repo.list_sequences().values():
            new_s = [tid for tid in seq.search_tool_sequence if tid not in drop_t]
            new_e = [tid for tid in seq.extractor_tool_sequence if tid not in drop_t]
            new_m = [mid for mid in seq.model_sequence if mid not in drop_m]
            new_ps = [tid for tid in seq.paid_search_tool_sequence if tid not in drop_t]
            new_pe = [tid for tid in seq.paid_extractor_tool_sequence if tid not in drop_t]
            new_pm = [mid for mid in seq.paid_model_sequence if mid not in drop_m]
            new_s1 = [mid for mid in seq.slot1_model_sequence if mid not in drop_m]
            new_s2 = [mid for mid in seq.slot2_model_sequence if mid not in drop_m]
            new_mg = [mid for mid in seq.merge_model_sequence if mid not in drop_m]
            new_use_deep = False
            new_paid_deep = False
            rationale_stale = any(
                dropped in (seq.optimization_rationale or "") for dropped in (*drop_m, *drop_t)
            )
            if (
                new_s != seq.search_tool_sequence
                or new_e != seq.extractor_tool_sequence
                or new_m != seq.model_sequence
                or new_ps != seq.paid_search_tool_sequence
                or new_pe != seq.paid_extractor_tool_sequence
                or new_pm != seq.paid_model_sequence
                or new_s1 != seq.slot1_model_sequence
                or new_s2 != seq.slot2_model_sequence
                or new_mg != seq.merge_model_sequence
                or new_use_deep != seq.use_deep_agent
                or new_paid_deep != seq.paid_use_deep_agent
                or rationale_stale
            ):
                new_rationale = (
                    seq.optimization_rationale
                    if seq.manual_override and not rationale_stale
                    else _format_rationale(
                        seq.tier,
                        new_s,
                        new_m,
                        all_tools,
                        all_models,
                        usage_state,
                        paid_model_ids=new_pm,
                        slot1_ids=new_s1,
                        slot2_ids=new_s2,
                        merge_ids=new_mg,
                    )
                )
                self._repo.upsert_sequence(
                    seq.model_copy(
                        update={
                            "search_tool_sequence": new_s,
                            "extractor_tool_sequence": new_e,
                            "model_sequence": new_m,
                            "paid_search_tool_sequence": new_ps,
                            "paid_extractor_tool_sequence": new_pe,
                            "paid_model_sequence": new_pm,
                            "slot1_model_sequence": new_s1,
                            "slot2_model_sequence": new_s2,
                            "merge_model_sequence": new_mg,
                            "use_deep_agent": new_use_deep,
                            "paid_use_deep_agent": new_paid_deep,
                            "optimization_rationale": new_rationale,
                        }
                    )
                )

    def remove_model(self, model_id: str) -> bool:
        removed = self._repo.delete_model(model_id)
        if removed:
            self._repo.add_excluded_ids(model_ids=[model_id], reason="manual")
            self._prune_ids_from_sequences(model_ids={model_id.strip().lower()})
        return removed

    def list_tools(self, enabled_only: bool = False) -> list[ToolSpec]:
        return self._repo.list_tools(enabled_only=enabled_only)

    def get_tool(self, tool_id: str) -> ToolSpec | None:
        return self._repo.get_tool(tool_id)

    def add_or_update_tool(self, spec: ToolSpec) -> ToolSpec:
        if spec.endpoint_url.strip():
            validate_safe_external_url(spec.endpoint_url.strip(), resolve_dns=False)
        saved = self._repo.upsert_tool(spec)
        self._repo.remove_excluded_id(tool_id=saved.id)
        return saved

    def set_tool_enabled(self, tool_id: str, enabled: bool) -> ToolSpec | None:
        current = self._repo.get_tool(tool_id)
        return self._repo.upsert_tool(current.model_copy(update={"enabled": enabled})) if current else None

    def remove_tool(self, tool_id: str) -> bool:
        removed = self._repo.delete_tool(tool_id)
        if removed:
            self._repo.add_excluded_ids(tool_ids=[tool_id], reason="manual")
            self._prune_ids_from_sequences(tool_ids={tool_id.strip().lower()})
        return removed

    def list_sequences(self) -> dict[BrainTier, TierSequenceConfig]:
        return self._repo.list_sequences()

    def get_sequence(self, tier: BrainTier | str) -> TierSequenceConfig:
        return self._repo.get_sequence(tier)

    def update_sequence(self, config: TierSequenceConfig) -> TierSequenceConfig:
        return self._repo.upsert_sequence(config)

    def reset_defaults(self) -> None:
        self._repo.reset_to_defaults()

    def load_usage_quotas(self) -> dict[str, dict[str, dict[str, Any]]]:
        """Liefert den periodenbasierten Free-Kontingent-Verbrauch (Monat/Tag/Lifetime)."""
        return self._repo.load_usage_quotas()

    def reset_usage_quotas(self) -> None:
        """Setzt gespeicherte Verbrauchs-Zähler der Free-Kontingente zurück."""
        self._repo.reset_usage_quotas()

    def cleanup_unhealthy_items_with_status(
        self,
        statuses: tuple[ProbeStatus, ...] = (
            ProbeStatus.ERROR,
            ProbeStatus.QUOTA_LIMITED,
        ),
        *,
        include_http_202: bool = True,
        fault_tolerant: bool = True,
        max_cost_per_query_usd: float | None = None,
    ) -> tuple[list[tuple[str, ProbeStatus]], list[tuple[str, ProbeStatus]]]:
        """Entfernt fehlertolerant nur dauerhaft defekte/abgeschaltete Einträge, zu teure Modelle & HTTP-202-Blocker."""
        bad = set(statuses)
        eff_max_cost = (
            self.get_paid_budget_policy().max_cost_per_query_usd
            if max_cost_per_query_usd is None
            else float(max_cost_per_query_usd)
        )
        removed_model_records = [
            (m.id, m.last_status, m.last_error, exceeds_query_cost_limit(m, eff_max_cost))
            for m in self._repo.list_models()
            if (
                exceeds_query_cost_limit(m, eff_max_cost)
                or _should_clean_model(m, bad, fault_tolerant=fault_tolerant)
            )
            and self._repo.delete_model(m.id)
        ]
        removed_models = [(mid, st) for mid, st, _, _ in removed_model_records]
        removed_tools = [
            (t.id, t.last_status)
            for t in self._repo.list_tools()
            if _should_clean_tool(t, bad, include_http_202, fault_tolerant=fault_tolerant) and self._repo.delete_tool(t.id)
        ]
        if removed_models or removed_tools:
            rem_m_ids = [mid for mid, _ in removed_models]
            rem_t_ids = [tid for tid, _ in removed_tools]
            model_reasons = {
                mid: (
                    "too_expensive"
                    if too_exp
                    else (
                        "quota_limited"
                        if st == ProbeStatus.QUOTA_LIMITED
                        else ("retired" if _is_permanent_retired_error(err) else "error")
                    )
                )
                for mid, st, err, too_exp in removed_model_records
            }
            tool_reasons = {
                tid: ("quota_limited" if st == ProbeStatus.QUOTA_LIMITED else "error")
                for tid, st in removed_tools
            }
            self._repo.add_excluded_ids(
                model_ids=rem_m_ids,
                tool_ids=rem_t_ids,
                model_reasons=model_reasons,
                tool_reasons=tool_reasons,
            )
            self._prune_ids_from_sequences(model_ids=set(rem_m_ids), tool_ids=set(rem_t_ids))
            seqs = optimize_tier_sequences(
                self._repo.list_models(),
                self._repo.list_tools(),
                self._repo.list_sequences(),
                force_overwrite=False,
                usage_state=self._repo.load_usage_quotas(),
            )
            for seq in seqs.values():
                self._repo.upsert_sequence(seq)
        return removed_models, removed_tools

    def cleanup_unhealthy_items(
        self,
        statuses: tuple[ProbeStatus, ...] = (
            ProbeStatus.ERROR,
            ProbeStatus.QUOTA_LIMITED,
        ),
        *,
        include_http_202: bool = True,
        fault_tolerant: bool = True,
        max_cost_per_query_usd: float | None = None,
    ) -> tuple[list[str], list[str]]:
        """Entfernt fehlertolerant nur dauerhaft defekte/abgeschaltete Einträge, zu teure Modelle & HTTP-202-Blocker."""
        rem_m, rem_t = self.cleanup_unhealthy_items_with_status(
            statuses=statuses,
            include_http_202=include_http_202,
            fault_tolerant=fault_tolerant,
            max_cost_per_query_usd=max_cost_per_query_usd,
        )
        return [mid for mid, _ in rem_m], [tid for tid, _ in rem_t]

    def resolve_blocked_tools(
        self,
        *,
        test_query: str = DEFAULT_TEST_QUERY,
        test_url: str = DEFAULT_TEST_URL,
        on_progress: Callable[[float, str], None] | None = None,
    ) -> UnblockSummary:
        """Wendet Rules, searx.space-Pool & Endpoint-Fallbacks auf `Blocked`-Tools an und testet live nach."""
        return _resolve_blocked_tools_impl(
            self._repo,
            self._secrets,
            self._runner,
            test_query=test_query,
            test_url=test_url,
            on_progress=on_progress,
        )

    # --- Write-Only Secret-Management (wie GitHub Secrets) ---
    def _refresh_runtime_secrets(self) -> None:
        self._secrets = self._base_secrets.with_extra_keys(
            self._repo.load_decrypted_secrets(passphrase=self._vault_passphrase)
        )
        self._runner = UnifiedLLMRunner(
            self._secrets, genai_client=self._genai_client, rate_limiter=self._rate_limiter
        )

    def _reset_items_for_secret(
        self, clean_name: str, from_statuses: set[ProbeStatus], target_status: ProbeStatus, error_msg: str = ""
    ) -> None:
        is_paid_key = clean_name.endswith("_PAID_API_KEY")
        models_to_save: list[AIModelSpec] = []
        for m in self._repo.list_models():
            if not _model_matches_secret_env(m, clean_name):
                continue
            if is_paid_key and m.is_free and self._secrets.has_model_key(m, allow_paid=False):
                continue
            if m.last_status in from_statuses:
                models_to_save.append(m.model_copy(update={"last_status": target_status, "last_error": error_msg}))
        tools_to_save: list[ToolSpec] = [
            t.model_copy(update={"last_status": target_status, "last_error": error_msg})
            for t in self._repo.list_tools()
            if _tool_matches_secret_env(t, clean_name) and t.last_status in from_statuses
        ]
        self._repo.upsert_models_batch(models_to_save)
        self._repo.upsert_tools_batch(tools_to_save)

    def set_secret(self, env_name: str, new_secret_value: str) -> str:
        """Speichert oder überschreibt ein Secret komplett verschlüsselt (Write-Only) und entsperrt Key-/Quota-Einträge."""
        self._require_admin()
        clean_name = validate_secret_env_name(env_name)
        encrypted = encrypt_secret_value(new_secret_value, passphrase=self._vault_passphrase)
        updated_at = self._repo.upsert_encrypted_secret(clean_name, encrypted)
        self._refresh_runtime_secrets()
        self._reset_items_for_secret(
            clean_name,
            {ProbeStatus.AUTH_MISSING, ProbeStatus.QUOTA_LIMITED, ProbeStatus.ERROR},
            ProbeStatus.UNTESTED,
        )
        return updated_at

    def delete_secret(self, env_name: str) -> bool:
        """Entfernt ein im Brain-Vault gespeichertes Secret und aktualisiert abhängige Statuswerte."""
        self._require_admin()
        clean_name = validate_secret_env_name(env_name)
        removed = self._repo.delete_encrypted_secret(clean_name)
        self._refresh_runtime_secrets()
        if removed:
            models_to_save: list[AIModelSpec] = []
            for m in self._repo.list_models():
                if not _model_matches_secret_env(m, clean_name):
                    continue
                has_key = self._secrets.has_model_key(m, allow_paid=not m.is_free)
                if has_key and m.last_status in {ProbeStatus.OK, ProbeStatus.QUOTA_LIMITED, ProbeStatus.ERROR, ProbeStatus.AUTH_MISSING}:
                    models_to_save.append(m.model_copy(update={"last_status": ProbeStatus.UNTESTED, "last_error": ""}))
                elif not has_key and m.last_status in {ProbeStatus.OK, ProbeStatus.QUOTA_LIMITED, ProbeStatus.ERROR, ProbeStatus.UNTESTED}:
                    models_to_save.append(
                        m.model_copy(update={"last_status": ProbeStatus.AUTH_MISSING, "last_error": f"Key {clean_name} fehlt."})
                    )
            tools_to_save: list[ToolSpec] = []
            for t in self._repo.list_tools():
                if not _tool_matches_secret_env(t, clean_name):
                    continue
                has_key = self._secrets.has_tool_key(t, allow_paid=False)
                if has_key and t.last_status in {ProbeStatus.OK, ProbeStatus.QUOTA_LIMITED, ProbeStatus.ERROR, ProbeStatus.AUTH_MISSING}:
                    tools_to_save.append(t.model_copy(update={"last_status": ProbeStatus.UNTESTED, "last_error": ""}))
                elif not has_key and t.last_status in {ProbeStatus.OK, ProbeStatus.QUOTA_LIMITED, ProbeStatus.ERROR, ProbeStatus.UNTESTED}:
                    tools_to_save.append(
                        t.model_copy(update={"last_status": ProbeStatus.AUTH_MISSING, "last_error": f"Key {clean_name} fehlt."})
                    )
            self._repo.upsert_models_batch(models_to_save)
            self._repo.upsert_tools_batch(tools_to_save)
        return removed

    # --- Einheitlicher Flotten-Zugriff (1 kompakter AI_BRAIN_KEY für alle 3 Apps) ---
    def get_fleet_access_status(
        self, *, client_record: dict[str, Any] | None = None
    ) -> FleetAccessStatus:
        """Liefert den sicheren Zugriffsstatus des gemeinsamen Flotten-Keys."""
        rec = client_record if client_record is not None else self._repo.get_fleet_client_record()
        return build_fleet_access_status(rec)

    def issue_fleet_key(self) -> tuple[str, bool]:
        """Erzeugt/rotiert den kompakten 1-Secret `AI_BRAIN_KEY` für alle 3 Apps (`(key, has_turso)`)."""
        self._require_admin()
        raw_secret, token_hash = generate_fleet_access_secret()
        self._repo.upsert_fleet_client(token_hash, enabled=True)
        turso_url, turso_token = self._repo.get_turso_connection_credentials()
        explicit_vault_key = self._explicit_vault_key or os.getenv("BRAIN_SECRET_KEY", "").strip()
        connection_key = encode_connection_key(
            raw_secret,
            turso_url=turso_url,
            turso_auth_token=turso_token,
            vault_passphrase=explicit_vault_key,
        )
        return connection_key, bool(turso_url and turso_token)

    def set_fleet_enabled(self, enabled: bool) -> bool:
        """Aktiviert oder sperrt den gemeinsamen Flotten-Key für alle 3 Apps sofort."""
        self._require_admin()
        return self._repo.set_fleet_client_enabled(enabled)

    def revoke_fleet_key(self) -> bool:
        """Widerruft den gemeinsamen Flotten-Key sofort."""
        self._require_admin()
        return self._repo.revoke_fleet_client()

    @staticmethod
    def _select_quick_verify_model(models: list[AIModelSpec]) -> AIModelSpec:
        from ai_brain.capability import estimate_model_capability

        def _rank(m: AIModelSpec) -> tuple[bool, int, int, float, str]:
            mid = m.model_id.lower()
            tier_rank = 0 if "lite" in mid else (1 if "flash" in mid else 2)
            lat = m.last_latency_ms if m.last_latency_ms > 0 else 999_999
            cap = estimate_model_capability(m)
            return (m.is_deep_agent, tier_rank, lat, -cap, m.id)

        return min(models, key=_rank)

    def _merge_entries_into_latest_benchmark(
        self,
        entries: list[BenchmarkEntry],
        updated_seqs: dict[BrainTier, TierSequenceConfig],
    ) -> None:
        latest = self._repo.get_latest_benchmark()
        if latest is None or not entries:
            return
        by_key = {(e.item_type, e.item_id): e for e in latest.entries}
        for new_entry in entries:
            by_key[(new_entry.item_type, new_entry.item_id)] = new_entry
        merged = list(by_key.values())
        refreshed = latest.model_copy(
            update={
                "entries": merged,
                "sequences": {t.value: cfg for t, cfg in updated_seqs.items()},
                "healthy_tools_count": sum(1 for e in merged if e.item_type == "tool" and e.status == ProbeStatus.OK),
                "healthy_models_count": sum(1 for e in merged if e.item_type == "model" and e.status == ProbeStatus.OK),
            }
        )
        self._repo.save_benchmark_run(refreshed)

    def probe_single_tool(
        self,
        tool_id: str,
        *,
        test_query: str = DEFAULT_TEST_QUERY,
        test_url: str = DEFAULT_TEST_URL,
    ) -> BenchmarkEntry:
        """Testet gezielt genau ein Tool live (inkl. Kontingent-Tools, ohne Paid-Key-Routing)."""
        from ai_brain.quotas import select_grounding_model

        tool = self._repo.get_tool(tool_id)
        if tool is None:
            raise BrainValidationError(f"Tool '{tool_id}' nicht gefunden.")
        self._refresh_runtime_secrets()
        bench = BrainBenchmarkRunner(self._repo, self._secrets, self._runner)
        usage_state = self._repo.load_usage_quotas()
        g_model = (
            select_grounding_model(
                self._repo.list_models(enabled_only=True),
                self._secrets,
                executor_type=tool.executor_type,
                allow_paid=False,
            )
            if tool.category == ToolCategory.AI_GROUNDING
            else None
        )
        ut, entry = None, None
        reset_usage_accumulator()
        try:
            ut, entry = bench.probe_tool(
                tool,
                test_query=test_query,
                test_url=test_url,
                grounding_model=g_model,
                usage_state=usage_state,
                include_paid=False,
                include_quota_tools=True,
            )
        finally:
            self._record_usage_from_snapshot(action="probe", tier="", snap=pop_usage_snapshot())
        if ut != tool:
            self._repo.upsert_tool(ut)
        updated_seqs = self._repo.list_sequences()
        if ut.last_status != tool.last_status or entry.status == ProbeStatus.OK:
            seqs = optimize_tier_sequences(
                self._repo.list_models(),
                self._repo.list_tools(),
                updated_seqs,
                force_overwrite=False,
                usage_state=self._repo.load_usage_quotas(),
            )
            updated_seqs = {t: self._repo.upsert_sequence(seq) for t, seq in seqs.items()}
        self._merge_entries_into_latest_benchmark([entry], updated_seqs)
        return entry

    def probe_single_model(
        self,
        model_id: str,
        *,
        include_paid: bool | None = None,
    ) -> BenchmarkEntry:
        """Testet gezielt genau ein AI-Modell live (Free zuerst; bei 503/429 optional Paid-Fallback)."""
        model = self._repo.get_model(model_id)
        if model is None:
            raise BrainValidationError(f"Modell '{model_id}' nicht gefunden.")
        self._refresh_runtime_secrets()
        bench = BrainBenchmarkRunner(self._repo, self._secrets, self._runner)
        usage_state = self._repo.load_usage_quotas()
        use_paid = (
            ((not model.is_free) or self._secrets.has_distinct_paid_key(model))
            if include_paid is None
            else bool(include_paid)
        )
        reset_usage_accumulator()
        try:
            um, entry = bench.probe_model(
                model,
                usage_state=usage_state,
                include_paid=use_paid,
                force_paid_key=bool(include_paid is True),
                timeout_seconds=35.0,
            )
        finally:
            self._record_usage_from_snapshot(action="probe", tier="", snap=pop_usage_snapshot())
        if um != model:
            self._repo.upsert_model(um)
        updated_seqs = self._repo.list_sequences()
        if um.last_status != model.last_status or um.paid_status != model.paid_status or entry.status == ProbeStatus.OK:
            seqs = optimize_tier_sequences(
                self._repo.list_models(),
                self._repo.list_tools(),
                updated_seqs,
                force_overwrite=False,
                usage_state=self._repo.load_usage_quotas(),
            )
            updated_seqs = {t: self._repo.upsert_sequence(seq) for t, seq in seqs.items()}
        self._merge_entries_into_latest_benchmark([entry], updated_seqs)
        return entry

    def _ensure_deepseek_probe_targets(self) -> tuple[list[AIModelSpec], bool]:
        """Discovers DeepSeek models on demand or returns a transient probe target."""
        from ai_brain.discovery import (
            _build_deepseek_model_spec,
            _discover_deepseek_models,
            is_preview_or_experimental_model,
        )

        ds_key = self._secrets.resolve_key("DEEPSEEK_PAID_API_KEY")
        max_cost = self.get_paid_budget_policy().max_cost_per_query_usd
        excluded_models, _ = self._repo.list_excluded_ids()
        existing_ids = {m.id for m in self._repo.list_models()}
        discovered: list[AIModelSpec] = []
        if ds_key:
            try:
                raw_specs = _discover_deepseek_models(ds_key)
            except Exception as exc:  # noqa: BLE001
                logger.warning("DeepSeek discovery during secret probe failed: %s", exc)
                raw_specs = []
            for spec in raw_specs:
                if (
                    spec.id in existing_ids
                    or spec.id in excluded_models
                    or is_preview_or_experimental_model(spec.model_id, spec.name)
                    or exceeds_query_cost_limit(spec, max_cost)
                ):
                    continue
                self._repo.upsert_model(spec)
                discovered.append(spec)
        if discovered:
            return discovered, False
        fallback = _build_deepseek_model_spec("deepseek-flash")
        return ([fallback] if fallback is not None else []), True

    def probe_items_for_secret(self, env_name: str, *, quick_verify: bool = False) -> list[BenchmarkEntry]:
        """Testet zu einem Secret gehörende Modelle/Tools live (`quick_verify=True` prüft 1 schnelles Referenzmodell)."""
        from ai_brain.quotas import select_grounding_model

        clean_name = validate_secret_env_name(env_name)
        is_paid_key = clean_name.endswith("_PAID_API_KEY")
        self._refresh_runtime_secrets()
        bench = BrainBenchmarkRunner(self._repo, self._secrets, self._runner)
        usage_state = self._repo.load_usage_quotas()
        entries: list[BenchmarkEntry] = []

        target_models = [
            m
            for m in self._repo.list_models(enabled_only=True)
            if _model_matches_secret_env(m, clean_name) and (is_paid_key or m.is_free)
        ]
        is_transient_fallback = False
        if not target_models and clean_name == "DEEPSEEK_PAID_API_KEY":
            target_models, is_transient_fallback = self._ensure_deepseek_probe_targets()
        if quick_verify and target_models:
            target_models = [self._select_quick_verify_model(target_models)]

        probe_timeout = 25.0 if quick_verify else 30.0
        reset_usage_accumulator()
        try:
            for model in target_models:
                um, entry = bench.probe_model(
                    model,
                    usage_state=usage_state,
                    include_paid=is_paid_key,
                    force_paid_key=is_paid_key,
                    timeout_seconds=probe_timeout,
                )
                if not is_transient_fallback and um != model:
                    self._repo.upsert_model(um)
                entries.append(entry)

            target_tools = (
                []
                if (quick_verify and target_models)
                else [t for t in self._repo.list_tools(enabled_only=True) if _tool_matches_secret_env(t, clean_name)]
            )
            if target_tools:
                all_models = self._repo.list_models(enabled_only=True)
                for tool in target_tools:
                    g_model = select_grounding_model(
                        all_models, self._secrets, executor_type=tool.executor_type, allow_paid=is_paid_key
                    )
                    ut, entry = bench.probe_tool(
                        tool,
                        DEFAULT_TEST_QUERY,
                        DEFAULT_TEST_URL,
                        g_model,
                        usage_state=usage_state,
                        include_paid=is_paid_key,
                        include_quota_tools=True,
                    )
                    if ut != tool:
                        self._repo.upsert_tool(ut)
                    entries.append(entry)
        finally:
            self._record_usage_from_snapshot(
                action="probe",
                tier=("paid" if is_paid_key else ""),
                snap=pop_usage_snapshot(),
            )

        updated_seqs = self._repo.list_sequences()
        if any(e.status == ProbeStatus.OK for e in entries):
            seqs = optimize_tier_sequences(
                self._repo.list_models(),
                self._repo.list_tools(),
                updated_seqs,
                force_overwrite=False,
                usage_state=self._repo.load_usage_quotas(),
            )
            updated_seqs = {t: self._repo.upsert_sequence(seq) for t, seq in seqs.items()}

        self._merge_entries_into_latest_benchmark(entries, updated_seqs)
        return entries

    def list_secret_statuses(
        self,
        *,
        models: list[AIModelSpec] | None = None,
        tools: list[ToolSpec] | None = None,
        secret_timestamps: dict[str, str] | None = None,
    ) -> list[SecretStatusEntry]:
        """Liefert Write-Only-Metadaten aller relevanten API-Keys (ungenutzte Tool-Keys werden ausgeblendet)."""
        vault_ts = secret_timestamps if secret_timestamps is not None else self._repo.list_secret_timestamps()
        models_list = models if models is not None else self._repo.list_models()
        tools_list = tools if tools is not None else self._repo.list_tools()

        all_names = list(_DEFAULT_AI_SECRET_NAMES)
        active_tool_envs = {
            t.api_key_env.strip().upper()
            for t in tools_list
            if t.requires_api_key and t.api_key_env.strip()
        }
        for known_tool_env in _KNOWN_TOOL_SECRET_ORDER:
            if (
                known_tool_env in active_tool_envs
                or known_tool_env in vault_ts
                or self._base_secrets.has_key(known_tool_env)
            ) and known_tool_env not in all_names:
                all_names.append(known_tool_env)

        extra_envs = [
            *(m.api_key_env for m in models_list),
            *(m.paid_api_key_env for m in models_list),
            *(t.api_key_env for t in tools_list),
            *vault_ts.keys(),
        ]
        for item_env in extra_envs:
            clean = item_env.strip().upper()
            if clean and clean not in all_names:
                all_names.append(clean)

        entries: list[SecretStatusEntry] = []
        for name in all_names:
            in_vault = name in vault_ts
            in_env = self._base_secrets.has_key(name)
            if name == "GEMINI_API_KEY" and not in_vault and not in_env:
                continue
            cat, key_tier = _classify_secret_env(name, models_list, tools_list)
            affected_tools = [f"Tool: {t.id}" for t in tools_list if _tool_matches_secret_env(t, name)]
            if cat == "tool" and not in_vault and not in_env and not affected_tools:
                continue
            if in_vault and in_env:
                source = "Brain Vault (verschlüsselt, überschreibt ENV/Secrets)"
            elif in_vault:
                source = "Brain Vault (verschlüsselt)"
            elif in_env:
                source = "ENV / Streamlit Secrets"
            else:
                source = "Nicht gesetzt"
            affected = [
                *[
                    f"Model: {m.id}"
                    for m in models_list
                    if _model_matches_secret_env(m, name)
                    and (key_tier != "free" or m.is_free)
                ],
                *affected_tools,
            ]
            entries.append(
                SecretStatusEntry(
                    env_name=name,
                    is_configured=(in_vault or in_env),
                    source=source,
                    updated_at=vault_ts.get(name, ""),
                    affected_items=affected,
                    category=cat,
                    key_tier=key_tier,
                )
            )
        return entries

    def load_ui_state(self) -> tuple[Any, list[SecretStatusEntry]]:
        """Lädt den gesamten Dashboard-Zustand in einem DB-Batch plus abgeleitete Secret-Metadaten."""
        state = self._repo.load_dashboard_state()
        if self._is_admin_client and is_version_newer(BRAIN_VERSION, state.latest_brain_version):
            published = self._repo.publish_latest_brain_version(BRAIN_VERSION)
            state = replace(state, latest_brain_version=published)
        statuses = self.list_secret_statuses(
            models=state.models,
            tools=state.tools,
            secret_timestamps=state.secret_timestamps,
        )
        return state, statuses

    # --- Auto-Discovery, Testlauf & Vereinte Pipeline (Free & Paid) ---
    def auto_sync(
        self,
        manifest_url: str = "",
        *,
        verify_discovered: bool = True,
        include_paid: bool | None = None,
        include_quota_tools: bool = False,
        max_cost_per_query_usd: float | None = None,
        on_progress: Callable[[float, str], None] | None = None,
    ) -> DiscoverySummary:
        eff_paid = self._resolve_paid_availability()[0] if include_paid is None else bool(include_paid)
        eff_max_cost = (
            self.get_paid_budget_policy().max_cost_per_query_usd
            if max_cost_per_query_usd is None
            else float(max_cost_per_query_usd)
        )
        reset_usage_accumulator()
        try:
            return auto_sync_catalog(
                self._repo,
                self._secrets,
                genai_client=self._genai_client,
                manifest_url=manifest_url,
                runner=self._runner,
                verify_discovered=verify_discovered,
                include_paid=eff_paid,
                include_quota_tools=include_quota_tools,
                max_cost_per_query_usd=eff_max_cost,
                on_progress=on_progress,
            )
        finally:
            self._record_usage_from_snapshot(action="discover", tier="", snap=pop_usage_snapshot())

    def run_benchmark(
        self,
        *,
        test_query: str = DEFAULT_TEST_QUERY,
        test_url: str = DEFAULT_TEST_URL,
        force_overwrite_sequences: bool = False,
        include_paid: bool | None = None,
        include_quota_tools: bool = False,
        on_progress: Callable[[float, str], None] | None = None,
    ) -> BenchmarkReport:
        eff_paid = self._resolve_paid_availability()[0] if include_paid is None else bool(include_paid)
        runner = BrainBenchmarkRunner(self._repo, self._secrets, self._runner)
        reset_usage_accumulator()
        try:
            return runner.run_benchmark(
                test_query=test_query,
                test_url=test_url,
                force_overwrite_sequences=force_overwrite_sequences,
                include_paid=eff_paid,
                include_quota_tools=include_quota_tools,
                on_progress=on_progress,
            )
        finally:
            self._record_usage_from_snapshot(action="benchmark", tier="", snap=pop_usage_snapshot())

    def run_basic_check(
        self,
        *,
        include_paid: bool | None = None,
        test_query: str = DEFAULT_TEST_QUERY,
        test_url: str = DEFAULT_TEST_URL,
        on_progress: Callable[[float, str], None] | None = None,
    ) -> BasicCheckReport:
        """Prüft alle Brain-Funktionen (Search, Fetch, Text, Structured, Ask) für Free & optional Paid."""
        self._refresh_runtime_secrets()
        eff_paid = self._resolve_paid_availability()[0] if include_paid is None else bool(include_paid)
        return run_basic_function_check(
            self,
            include_paid=eff_paid,
            test_query=test_query,
            test_url=test_url,
            on_progress=on_progress,
        )

    def get_latest_basic_check(self) -> BasicCheckReport | None:
        return self._repo.get_latest_basic_check()

    def run_full_pipeline(
        self,
        *,
        run_discover: bool = True,
        run_benchmark: bool = True,
        run_unblock: bool = True,
        run_prune: bool = True,
        run_basic_check: bool = True,
        include_paid: bool | None = None,
        include_quota_tools: bool = True,
        max_cost_per_query_usd: float | None = None,
        on_progress: Callable[[float, str], None] | None = None,
    ) -> PipelineSummary:
        """Führt den kombinierten AI-Brain-Ablauf aus (Discover → Benchmark → Unblock → Prune → Basic Check)."""
        self._refresh_runtime_secrets()
        eff_paid = self._resolve_paid_availability()[0] if include_paid is None else bool(include_paid)
        policy = self.get_paid_budget_policy()
        if max_cost_per_query_usd is not None:
            eff_max_cost = max(0.0, float(max_cost_per_query_usd))
            if abs(policy.max_cost_per_query_usd - eff_max_cost) > 1e-9:
                self._repo.save_paid_budget_policy(
                    policy.model_copy(update={"max_cost_per_query_usd": eff_max_cost})
                )
        else:
            eff_max_cost = policy.max_cost_per_query_usd

        steps: list[tuple[str, float]] = [
            (name, weight)
            for name, enabled, weight in (
                ("discover", run_discover, 0.26),
                ("benchmark", run_benchmark, 0.36),
                ("unblock", run_unblock, 0.14),
                ("prune", run_prune, 0.08),
                ("basic_check", run_basic_check, 0.16),
            )
            if enabled
        ]
        if not steps:
            return PipelineSummary()

        total_w = sum(w for _, w in steps)
        total_steps = len(steps)
        cursor = 0.0
        executed: list[str] = []
        warnings: list[str] = []
        discovery: DiscoverySummary | None = None
        benchmark: BenchmarkReport | None = None
        unblock: UnblockSummary | None = None
        pruned_models: list[tuple[str, ProbeStatus]] = [
            (mid, ProbeStatus.UNTESTED)
            for mid in self._repo.prune_models_above_cost(eff_max_cost)
        ]
        pruned_tools: list[tuple[str, ProbeStatus]] = []
        basic_check: BasicCheckReport | None = None

        def _slice_cb(start: float, span: float, label: str) -> Callable[[float, str], None]:
            def _inner(frac: float, msg: str) -> None:
                if on_progress:
                    clamped = max(0.0, min(1.0, float(frac)))
                    on_progress(min(0.99, start + span * clamped), f"[{label}] {msg}")

            return _inner

        for step_idx, (step_name, weight) in enumerate(steps, start=1):
            span = weight / total_w
            if step_name == "discover":
                cb = _slice_cb(cursor, span, f"{step_idx}/{total_steps} Discover")
                cb(0.05, "Prüfe Quota-Recovery & neue Modelle/Tools...")
                discovery = self.auto_sync(
                    verify_discovered=True,
                    include_paid=eff_paid,
                    include_quota_tools=include_quota_tools,
                    max_cost_per_query_usd=eff_max_cost,
                    on_progress=cb,
                )
                warnings.extend(discovery.warnings)
                executed.append("discover")
            elif step_name == "benchmark":
                cb = _slice_cb(cursor, span, f"{step_idx}/{total_steps} Benchmark")
                cb(0.05, "Teste aktive Modelle & Tools live...")
                benchmark = self.run_benchmark(
                    include_paid=eff_paid,
                    include_quota_tools=include_quota_tools,
                    on_progress=cb,
                )
                executed.append("benchmark")
            elif step_name == "unblock":
                cb = _slice_cb(cursor, span, f"{step_idx}/{total_steps} Unblock")
                cb(0.05, "Prüfe & entsperre Blocked-Tools...")
                unblock = self.resolve_blocked_tools(on_progress=cb)
                executed.append("unblock")
            elif step_name == "prune":
                cb = _slice_cb(cursor, span, f"{step_idx}/{total_steps} Prune")
                cb(0.25, "Bereinige dauerhaft defekte & HTTP-202-Einträge...")
                extra_pruned_models, pruned_tools = self.cleanup_unhealthy_items_with_status(
                    max_cost_per_query_usd=eff_max_cost,
                )
                pruned_models.extend(extra_pruned_models)
                cb(1.0, "Bereinigung & Sequenz-Optimierung abgeschlossen.")
                executed.append("prune")
            elif step_name == "basic_check":
                mode_lbl = "Hybrid Free+Paid" if eff_paid else "Free $0"
                cb = _slice_cb(cursor, span, f"{step_idx}/{total_steps} Basic Check")
                cb(0.05, f"Prüfe alle Kernfunktionen ({mode_lbl})...")
                basic_check = self.run_basic_check(include_paid=eff_paid, on_progress=cb)
                for failed_item in basic_check.items:
                    if not failed_item.passed:
                        warnings.append(f"Basic Check {failed_item.label}: {failed_item.details}")
                executed.append("basic_check")
            cursor += span

        if self._is_admin_client:
            self._repo.publish_latest_brain_version(BRAIN_VERSION)
        if on_progress:
            on_progress(1.0, "AI-Brain Ablauf & Basic Check abgeschlossen.")
        return PipelineSummary(
            executed_steps=tuple(executed),
            discovery=discovery,
            benchmark=benchmark,
            unblock=unblock,
            pruned_models=tuple(pruned_models),
            pruned_tools=tuple(pruned_tools),
            basic_check=basic_check,
            warnings=tuple(warnings),
        )

    def get_latest_benchmark(self) -> BenchmarkReport | None:
        return self._repo.get_latest_benchmark()

    # --- Paid-Budget, Verbrauchs-Rollups & Zugriffs-Logs ---
    def get_paid_budget_policy(self) -> PaidBudgetPolicy:
        """Liefert die globale Paid-Steuerung und das monatliche USD-Budgetlimit."""
        return self._repo.get_paid_budget_policy()

    def set_paid_budget_policy(self, policy: PaidBudgetPolicy) -> PaidBudgetPolicy:
        """Aktualisiert die globale Paid-Steuerung & Budgetgrenze (nur Dashboard-Admin)."""
        self._require_admin()
        saved = self._repo.save_paid_budget_policy(policy)
        state_lbl = "aktiv" if saved.paid_enabled else "pausiert"
        lim_lbl = f"${saved.monthly_limit_usd:.2f}/Mo" if saved.monthly_limit_usd > 0 else "unbegrenzt"
        self._record_access(
            action="budget_policy_update",
            status="Success",
            allow_paid=False,
            summary=f"Paid {state_lbl} · Limit {lim_lbl} · Warnung {saved.warning_threshold_pct}%",
        )
        return saved

    def _resolve_paid_availability(self, *, free_only: bool = False) -> tuple[bool, str]:
        """Prüft, ob Paid-Slots genutzt werden dürfen (Keys + globaler Schalter + Monatslimit)."""
        if free_only:
            return False, "Nur-Free-Modus aktiv (`free_only=True`)."
        paid_keys = self._secrets.list_configured_paid_key_envs()
        if not paid_keys:
            return False, "Kein expliziter Paid-API-Key (`*_PAID_API_KEY`) konfiguriert."
        policy = self._repo.get_paid_budget_policy()
        if not policy.paid_enabled:
            return False, "Paid-Modelle sind im Dashboard global pausiert."
        if policy.monthly_limit_usd > 0.0:
            _, month_usd, _, _ = self._repo.get_paid_spend_totals()
            if month_usd >= policy.monthly_limit_usd:
                return False, f"Monats-Limit (${policy.monthly_limit_usd:.2f}) erreicht."
        return True, ""

    def get_paid_usage_summary(
        self,
        *,
        usage_daily: list[PaidUsageRow] | None = None,
        policy: PaidBudgetPolicy | None = None,
    ) -> PaidUsageSummary:
        """Liefert die konsolidierte Paid-Verbrauchsübersicht für das Dashboard."""
        rows = usage_daily if usage_daily is not None else self._repo.list_usage_daily(limit=2000)
        pol = policy if policy is not None else self._repo.get_paid_budget_policy()
        paid_rows = [r for r in rows if r.budget_kind == "paid"]
        today_usd, month_usd, last_30d_usd, total_usd = compute_paid_spend_totals(paid_rows)
        paid_keys = self._secrets.list_configured_paid_key_envs()
        if not paid_keys:
            is_active, reason = False, "Kein Paid-API-Key (`*_PAID_API_KEY`) konfiguriert."
        elif not pol.paid_enabled:
            is_active, reason = False, "Paid-Modelle global pausiert."
        elif pol.monthly_limit_usd > 0.0 and month_usd >= pol.monthly_limit_usd:
            is_active, reason = False, f"Monats-Limit (${pol.monthly_limit_usd:.2f}) erreicht."
        else:
            is_active, reason = True, ""
        return PaidUsageSummary(
            today_usd=today_usd,
            current_month_usd=month_usd,
            last_30d_usd=last_30d_usd,
            total_usd=total_usd,
            total_paid_calls=sum(r.call_count for r in paid_rows),
            total_paid_input_tokens=sum(r.input_tokens for r in paid_rows),
            total_paid_output_tokens=sum(r.output_tokens for r in paid_rows),
            total_paid_thought_tokens=sum(r.thought_tokens for r in paid_rows),
            budget_policy=pol,
            paid_keys_configured=paid_keys,
            is_paid_active=is_active,
            paid_block_reason=reason,
            rows=paid_rows,
        )

    def _record_usage_from_snapshot(self, *, action: str, tier: str, snap: UsageSnapshot) -> None:
        if not snap.events:
            return
        try:
            self._repo.record_usage_events(
                caller_app=self._caller_app,
                tier=tier,
                action=action,
                events=snap.events,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Usage-Rollup übersprungen: %s", exc)

    def _record_access(
        self,
        *,
        action: str,
        status: str,
        tier: str = "",
        allow_paid: bool = False,
        budget_mode: str = "",
        latency_ms: int = 0,
        model_used: str = "",
        tools_used: list[str] | tuple[str, ...] = (),
        result_count: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
        summary: str = "",
    ) -> None:
        try:
            entry = build_access_log_entry(
                caller_app=self._caller_app,
                environment=self._environment,
                action=action,
                status=status,
                tier=tier,
                allow_paid=allow_paid,
                budget_mode=budget_mode,
                latency_ms=latency_ms,
                model_used=model_used,
                tools_used=tools_used,
                result_count=result_count,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                estimated_cost_usd=estimated_cost_usd,
                summary=summary,
            )
            self._repo.append_access_log(entry)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Zugriffs-Log übersprungen: %s", exc)

    def list_access_logs(
        self,
        *,
        limit: int = 200,
        caller_app: str = "",
        status: str = "",
    ) -> list[BrainAccessLogEntry]:
        """Liefert die neuesten AI-Brain-Zugriffsprotokolle (innerhalb der 90-Tage-Frist)."""
        return self._repo.list_access_logs(limit=limit, caller_app=caller_app, status=status)

    def prune_expired_access_logs(self, *, retention_days: int = ACCESS_LOG_RETENTION_DAYS) -> int:
        """Bereinigt Zugriffs-Logs älter als `retention_days` (Standard: 90 Tage)."""
        return self._repo.prune_expired_access_logs(retention_days=retention_days)

    def clear_access_logs(self) -> int:
        """Löscht alle Zugriffs-Logs (nur Dashboard-Admin)."""
        self._require_admin()
        return self._repo.clear_access_logs()

    # --- Persistente App-Optionen (Free / Paid & Maps) ---
    def get_app_policy(self, app_name: str = "") -> AppBrainPolicy:
        """Liefert die gespeicherten Modus-/Budget-Optionen dieser App (oder kostenfreien Default)."""
        target = normalize_caller_label(app_name) if app_name.strip() else self._caller_app
        return self._repo.get_app_policy(target)

    def set_app_policy(self, policy: AppBrainPolicy, app_name: str = "") -> AppBrainPolicy:
        """Speichert Modus-/Budget-Optionen in Turso (Apps dürfen nur ihre eigene Policy ändern)."""
        target = normalize_caller_label(app_name) if app_name.strip() else self._caller_app
        if not self._is_admin_client and target != self._caller_app:
            raise BrainAuthError(
                f"Zugriff verweigert: '{self._caller_app}' darf keine Optionen für '{target}' ändern."
            )
        saved = self._repo.save_app_policy(target, policy)
        budget_label = "Paid" if (saved.llm_tier == BrainTier.PAID or saved.allow_paid) else "Free"
        self._record_access(
            action="policy_update",
            status="Success",
            tier=saved.llm_tier.value,
            allow_paid=False,
            summary=(
                f"{target}: LLM={saved.llm_tier.value} · Search={saved.search_tier.value} "
                f"· Maps={saved.maps_mode} · {budget_label}"
            ),
        )
        return saved

    def _resolve_call_policy(
        self,
        tier: BrainTier | str,
        allow_paid: bool | None = None,
        *,
        for_search: bool = False,
        use_maps: bool | None = None,
        free_only: bool = False,
    ) -> tuple[BrainTier, bool, bool | None]:
        _ = allow_paid  # Gesteuert über `tier=BrainTier.FREE|PAID` sowie Vault-Keys & Budget-Policy.
        raw_tier = tier.strip().lower() if isinstance(tier, str) else tier
        use_policy = raw_tier == "auto"
        policy = self.get_app_policy() if use_policy else None
        resolved_tier = (
            (policy.search_tier if for_search else policy.llm_tier)
            if policy is not None
            else normalize_brain_tier(raw_tier)
        )
        if resolved_tier == BrainTier.FREE or for_search:
            resolved_paid = False
        else:
            resolved_paid = self._resolve_paid_availability(free_only=free_only)[0]
        resolved_maps = (
            policy.resolved_use_maps if (use_maps is None and policy is not None) else use_maps
        )
        return resolved_tier, resolved_paid, resolved_maps

    # --- App-Profile, Task-Overrides & Versionsstatus ---
    def register_app_profile(self, profile: AppProfileSpec) -> AppProfileSpec:
        """Registers or updates an app's declarative task profile while preserving admin overrides."""
        raw_id = (profile.app_id or "").strip() or self._caller_app
        canonical_label = normalize_caller_label(raw_id) or raw_id
        target_key = canonical_label.lower()
        caller_key = (self._caller_app or "").strip().lower()
        if not self._is_admin_client and target_key != caller_key:
            raise BrainAuthError(
                f"Access denied: '{self._caller_app}' cannot register profile for '{canonical_label}'."
            )
        normalized_incoming = profile.model_copy(
            update={
                "app_id": target_key,
                "display_name": profile.display_name.strip() or canonical_label,
            }
        )
        existing = self._repo.get_app_profile(target_key)
        now_iso = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
        merged, changed = merge_app_profile_registration(
            existing,
            normalized_incoming,
            brain_version=BRAIN_VERSION,
            now_iso=now_iso,
        )
        if should_skip_profile_write(existing, changed, now_iso=now_iso):
            return existing  # type: ignore[return-value]
        saved = self._repo.save_app_profile(merged)
        if changed:
            self._record_access(
                action="profile_register",
                status="Success",
                allow_paid=False,
                result_count=len(saved.tasks),
                summary=f"{saved.display_name}: {len(saved.tasks)} tasks (v{BRAIN_VERSION})",
            )
        return saved

    def list_app_profiles(self) -> list[AppProfileSpec]:
        """Lists all registered app profiles."""
        return self._repo.load_app_profiles()

    def get_app_profile(self, app_id: str = "") -> AppProfileSpec | None:
        """Returns a registered app profile for app_id or the current caller app."""
        target = normalize_caller_label(app_id) if app_id.strip() else self._caller_app
        return self._repo.get_app_profile(target.lower())

    def set_task_override(
        self,
        app_id: str,
        task_id: str,
        override: TaskOverrideSpec | None,
    ) -> AppProfileSpec:
        """Saves or clears a dashboard admin override for a registered app task."""
        self._require_admin()
        key = (normalize_caller_label(app_id) or app_id).strip().lower()
        existing = self._repo.get_app_profile(key)
        if existing is None:
            raise BrainValidationError(f"App profile '{app_id}' is not registered.")
        clean_tid = (task_id or "").strip().lower()
        if existing.get_task(clean_tid) is None:
            raise BrainValidationError(f"Task '{task_id}' not found in app profile '{existing.display_name}'.")
        overrides = dict(existing.overrides)
        if override is None or override.is_empty():
            overrides.pop(clean_tid, None)
            state_lbl = "reset"
        else:
            now_iso = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
            overrides[clean_tid] = override.model_copy(update={"updated_at": now_iso})
            state_lbl = "updated"
        saved = self._repo.save_app_profile(existing.model_copy(update={"overrides": overrides}))
        self._record_access(
            action="profile_override",
            status="Success",
            allow_paid=False,
            summary=f"{saved.display_name}.{clean_tid}: {state_lbl}",
        )
        return saved

    def delete_app_profile(self, app_id: str) -> bool:
        """Removes a registered app profile (dashboard admin only)."""
        self._require_admin()
        key = (normalize_caller_label(app_id) or app_id).strip().lower()
        return self._repo.delete_app_profile(key)

    def get_version_status(self) -> BrainVersionStatus:
        """Compares the locally installed AI-Brain version against the latest known version."""
        latest = self._repo.get_latest_brain_version()
        return build_version_status(BRAIN_VERSION, latest)

    def _resolve_task_profile(
        self, task: str | TaskProfileSpec | None
    ) -> TaskProfileSpec | None:
        if task is None:
            return None
        if isinstance(task, TaskProfileSpec):
            return task
        clean = str(task).strip().lower()
        if not clean:
            return None
        profile = self._repo.get_app_profile(self._caller_app.lower())
        if profile is None:
            return None
        return profile.effective_task(clean)

    @staticmethod
    def _format_task_tag(
        task_prof: TaskProfileSpec | None,
        task: str | TaskProfileSpec | None,
        *,
        source_scope: SourceScope | str | None = None,
    ) -> str:
        parts: list[str] = []
        if task_prof is not None:
            parts.append(task_prof.task_id)
        elif isinstance(task, str) and task.strip():
            parts.append(task.strip().lower())
        norm_scope = normalize_source_scope(source_scope)
        if norm_scope is not None:
            parts.append(f"scope={norm_scope.value}")
        return f"[{' · '.join(parts)}] " if parts else ""

    # --- Einheitliche Ausführungs-API für alle Anfragen ---
    def search(
        self,
        query: str,
        *,
        tier: BrainTier | str = BrainTier.FREE,
        language: str = "de",
        max_results: int = 8,
        allow_paid: bool | None = None,
        free_only: bool = False,
        use_maps: bool | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        task: str | TaskProfileSpec | None = None,
        source_scope: SourceScope | str | None = None,
        on_action: Callable[[str], None] | None = None,
        cancel_check: Callable[[], None] | None = None,
    ) -> BrainSearchResult:
        started = time.monotonic()
        tier_enum, eff_paid, eff_maps = self._resolve_call_policy(
            tier, allow_paid, for_search=True, use_maps=use_maps, free_only=free_only
        )
        task_prof = self._resolve_task_profile(task)
        eff_search_policy = (
            apply_source_scope(task_prof.search, source_scope)
            if task_prof is not None
            else None
        )
        if (
            eff_search_policy is not None
            and eff_search_policy.paid_search in {PaidSearchMode.FREE_FIRST, PaidSearchMode.ON}
            and tier_enum == BrainTier.PAID
        ):
            search_allow_paid = self._resolve_paid_availability(free_only=free_only)[0]
        else:
            search_allow_paid = False
        task_tag = self._format_task_tag(task_prof, task, source_scope=source_scope)
        reset_usage_accumulator()
        try:
            check_cancelled(cancel_check)
            res = execute_tiered_search(
                self._repo,
                self._secrets,
                query,
                tier_enum,
                language=language,
                max_results=max_results,
                runner=self._runner,
                allow_paid=search_allow_paid,
                use_maps=eff_maps,
                latitude=latitude,
                longitude=longitude,
                search_policy=eff_search_policy,
                source_scope=source_scope,
                on_action=on_action,
                cancel_check=cancel_check,
            )
        except BaseException as exc:
            snap = pop_usage_snapshot()
            self._record_usage_from_snapshot(action="search", tier=tier_enum.value, snap=snap)
            self._record_access(
                action="search",
                status="Cancelled" if is_cancel_exception(exc) else "Failed",
                tier=tier_enum.value,
                allow_paid=eff_paid or search_allow_paid,
                latency_ms=int((time.monotonic() - started) * 1000),
                input_tokens=snap.input_tokens,
                output_tokens=snap.output_tokens,
                estimated_cost_usd=snap.cost_usd,
                summary=f"{task_tag}{query[:60]} · {exc}",
            )
            raise
        snap = pop_usage_snapshot()
        self._record_usage_from_snapshot(action="search", tier=res.tier.value, snap=snap)
        used_paid = snap.cost_usd > 0.0 or any(ev.is_paid for ev in snap.events)
        self._record_access(
            action="search",
            status="Success",
            tier=res.tier.value,
            allow_paid=used_paid,
            latency_ms=res.latency_ms or int((time.monotonic() - started) * 1000),
            tools_used=res.tools_executed,
            result_count=len(res.citations),
            input_tokens=snap.input_tokens,
            output_tokens=snap.output_tokens,
            estimated_cost_usd=snap.cost_usd,
            summary=f"{task_tag}{len(res.citations)} Treffer · {query[:80]}",
        )
        return res

    def fetch_page(
        self,
        url: str,
        *,
        allow_paid: bool | None = None,
        free_only: bool = False,
        cancel_check: Callable[[], None] | None = None,
    ) -> BrainFetchedPage:
        _ = (allow_paid, free_only)
        started = time.monotonic()
        clean_url = (url or "").strip()
        if not clean_url:
            raise BrainValidationError("URL für fetch_page darf nicht leer sein.")
        safe_target = sanitize_url_for_log(clean_url)
        reset_usage_accumulator()
        try:
            check_cancelled(cancel_check)
            res = execute_tiered_fetch_page(
                self._repo,
                self._secrets,
                clean_url,
                allow_paid=False,
                cancel_check=cancel_check,
            )
        except BaseException as exc:
            snap = pop_usage_snapshot()
            self._record_usage_from_snapshot(action="fetch_page", tier="", snap=snap)
            self._record_access(
                action="fetch_page",
                status="Cancelled" if is_cancel_exception(exc) else "Failed",
                allow_paid=False,
                latency_ms=int((time.monotonic() - started) * 1000),
                input_tokens=snap.input_tokens,
                output_tokens=snap.output_tokens,
                estimated_cost_usd=snap.cost_usd,
                summary=f"{safe_target} · {exc}",
            )
            raise
        snap = pop_usage_snapshot()
        self._record_usage_from_snapshot(action="fetch_page", tier="", snap=snap)
        self._record_access(
            action="fetch_page",
            status="Success",
            allow_paid=False,
            latency_ms=res.latency_ms or int((time.monotonic() - started) * 1000),
            tools_used=[res.extractor_used] if res.extractor_used else [],
            result_count=len(res.text_content),
            input_tokens=snap.input_tokens,
            output_tokens=snap.output_tokens,
            estimated_cost_usd=snap.cost_usd,
            summary=f"{safe_target} ({len(res.text_content)} Zeichen)",
        )
        return res

    def generate_text(
        self,
        prompt: str,
        *,
        tier: BrainTier | str = BrainTier.FREE,
        system_instruction: str = "",
        allow_paid: bool | None = None,
        free_only: bool = False,
        probe_mode: bool = False,
        task: str | TaskProfileSpec | None = None,
        on_action: Callable[[str], None] | None = None,
        cancel_check: Callable[[], None] | None = None,
    ) -> BrainGenerationResult:
        started = time.monotonic()
        tier_enum, eff_paid, _ = self._resolve_call_policy(
            tier, allow_paid, for_search=False, free_only=free_only
        )
        task_prof = self._resolve_task_profile(task)
        task_tag = f"[{task_prof.task_id}] " if task_prof is not None else ""
        reset_usage_accumulator()
        try:
            check_cancelled(cancel_check)
            res = execute_tiered_text(
                self._repo,
                self._secrets,
                self._runner,
                prompt,
                tier=tier_enum,
                system_instruction=system_instruction,
                paid_allowed=eff_paid,
                probe_mode=probe_mode,
                task_profile=task_prof,
                on_action=on_action,
                cancel_check=cancel_check,
            )
        except BaseException as exc:
            snap = pop_usage_snapshot()
            self._record_usage_from_snapshot(action="generate_text", tier=tier_enum.value, snap=snap)
            self._record_access(
                action="generate_text",
                status="Cancelled" if is_cancel_exception(exc) else "Failed",
                tier=tier_enum.value,
                allow_paid=eff_paid,
                latency_ms=int((time.monotonic() - started) * 1000),
                input_tokens=snap.input_tokens,
                output_tokens=snap.output_tokens,
                estimated_cost_usd=snap.cost_usd,
                summary=f"{task_tag}Prompt ({len(prompt)} Zeichen) · {exc}",
            )
            raise
        snap = pop_usage_snapshot()
        self._record_usage_from_snapshot(action="generate_text", tier=res.tier.value, snap=snap)
        used_paid = res.budget_mode in {"paid", "hybrid"} or res.estimated_cost_usd > 0.0
        self._record_access(
            action="generate_text",
            status="Success",
            tier=res.tier.value,
            allow_paid=used_paid,
            budget_mode=res.budget_mode,
            latency_ms=res.latency_ms or int((time.monotonic() - started) * 1000),
            model_used=res.model_used,
            result_count=len(res.text),
            input_tokens=res.input_tokens or snap.input_tokens,
            output_tokens=res.output_tokens or snap.output_tokens,
            estimated_cost_usd=res.estimated_cost_usd or snap.cost_usd,
            summary=f"{task_tag}Antwort ({len(res.text)} Zeichen)",
        )
        return res

    def generate_structured(
        self,
        prompt: str,
        schema_cls: type[ModelT],
        *,
        tier: BrainTier | str = BrainTier.FREE,
        system_instruction: str = "",
        allow_paid: bool | None = None,
        free_only: bool = False,
        task: str | TaskProfileSpec | None = None,
        on_action: Callable[[str], None] | None = None,
        cancel_check: Callable[[], None] | None = None,
    ) -> tuple[ModelT, str]:
        started = time.monotonic()
        tier_enum, eff_paid, _ = self._resolve_call_policy(
            tier, allow_paid, for_search=False, free_only=free_only
        )
        task_prof = self._resolve_task_profile(task)
        task_tag = f"[{task_prof.task_id}] " if task_prof is not None else ""
        schema_name = getattr(schema_cls, "__name__", "Schema")
        reset_usage_accumulator()
        try:
            check_cancelled(cancel_check)
            extra_kw: dict[str, Any] = {"on_action": on_action} if on_action is not None else {}
            obj, model_used = execute_tiered_structured(
                self._repo,
                self._secrets,
                self._runner,
                prompt,
                schema_cls,
                tier=tier_enum,
                system_instruction=system_instruction,
                paid_allowed=eff_paid,
                task_profile=task_prof,
                cancel_check=cancel_check,
                **extra_kw,
            )
        except BaseException as exc:
            snap = pop_usage_snapshot()
            self._record_usage_from_snapshot(action="generate_structured", tier=tier_enum.value, snap=snap)
            self._record_access(
                action="generate_structured",
                status="Cancelled" if is_cancel_exception(exc) else "Failed",
                tier=tier_enum.value,
                allow_paid=eff_paid,
                latency_ms=int((time.monotonic() - started) * 1000),
                input_tokens=snap.input_tokens,
                output_tokens=snap.output_tokens,
                estimated_cost_usd=snap.cost_usd,
                summary=f"{task_tag}Schema: {schema_name} · {exc}",
            )
            raise
        snap = pop_usage_snapshot()
        self._record_usage_from_snapshot(action="generate_structured", tier=tier_enum.value, snap=snap)
        has_paid = snap.cost_usd > 0.0 or any(ev.is_paid for ev in snap.events)
        b_mode = (
            "hybrid"
            if (has_paid and any(not ev.is_paid for ev in snap.events))
            else ("paid" if has_paid else "free")
        )
        self._record_access(
            action="generate_structured",
            status="Success",
            tier=tier_enum.value,
            allow_paid=has_paid,
            budget_mode=b_mode,
            latency_ms=int((time.monotonic() - started) * 1000),
            model_used=model_used,
            result_count=1,
            input_tokens=snap.input_tokens,
            output_tokens=snap.output_tokens,
            estimated_cost_usd=snap.cost_usd,
            summary=f"{task_tag}Schema: {schema_name}",
        )
        return obj, model_used

    def generate_structured_with_details(
        self,
        prompt: str,
        schema_cls: type[ModelT],
        *,
        tier: BrainTier | str = BrainTier.FREE,
        system_instruction: str = "",
        allow_paid: bool | None = None,
        free_only: bool = False,
        probe_mode: bool = False,
        task: str | TaskProfileSpec | None = None,
        on_action: Callable[[str], None] | None = None,
        cancel_check: Callable[[], None] | None = None,
    ) -> BrainStructuredResult[ModelT]:
        """Erzeugt strukturiertes Pydantic-JSON inkl. direkter Token-, Thinking- & Kosten-Telemetrie."""
        started = time.monotonic()
        tier_enum, eff_paid, _ = self._resolve_call_policy(
            tier, allow_paid, for_search=False, free_only=free_only
        )
        task_prof = self._resolve_task_profile(task)
        task_tag = f"[{task_prof.task_id}] " if task_prof is not None else ""
        schema_name = getattr(schema_cls, "__name__", "Schema")
        reset_usage_accumulator()
        try:
            check_cancelled(cancel_check)
            extra_kw: dict[str, Any] = {"on_action": on_action} if on_action is not None else {}
            res = execute_tiered_structured_with_details(
                self._repo,
                self._secrets,
                self._runner,
                prompt,
                schema_cls,
                tier=tier_enum,
                system_instruction=system_instruction,
                paid_allowed=eff_paid,
                probe_mode=probe_mode,
                task_profile=task_prof,
                cancel_check=cancel_check,
                **extra_kw,
            )
        except BaseException as exc:
            snap = pop_usage_snapshot()
            self._record_usage_from_snapshot(action="generate_structured", tier=tier_enum.value, snap=snap)
            self._record_access(
                action="generate_structured",
                status="Cancelled" if is_cancel_exception(exc) else "Failed",
                tier=tier_enum.value,
                allow_paid=eff_paid,
                latency_ms=int((time.monotonic() - started) * 1000),
                input_tokens=snap.input_tokens,
                output_tokens=snap.output_tokens,
                estimated_cost_usd=snap.cost_usd,
                summary=f"{task_tag}Schema: {schema_name} · {exc}",
            )
            raise
        snap = pop_usage_snapshot()
        self._record_usage_from_snapshot(action="generate_structured", tier=res.tier.value, snap=snap)
        used_paid = res.budget_mode in {"paid", "hybrid"} or res.estimated_cost_usd > 0.0
        self._record_access(
            action="generate_structured",
            status="Success",
            tier=res.tier.value,
            allow_paid=used_paid,
            budget_mode=res.budget_mode,
            latency_ms=res.latency_ms or int((time.monotonic() - started) * 1000),
            model_used=res.model_used,
            result_count=1,
            input_tokens=res.input_tokens or snap.input_tokens,
            output_tokens=res.output_tokens or snap.output_tokens,
            estimated_cost_usd=res.estimated_cost_usd or snap.cost_usd,
            summary=f"{task_tag}Schema: {schema_name}",
        )
        return res

    def analyze_media_structured_with_details(
        self,
        source: str | Path | bytes,
        prompt: str,
        schema_cls: type[ModelT],
        *,
        media_kind: MediaKind,
        mime_type: str = "",
        tier: BrainTier | str = BrainTier.FREE,
        system_instruction: str = "",
        allow_paid: bool | None = None,
        free_only: bool = False,
        task: str | TaskProfileSpec | None = None,
        on_action: Callable[[str], None] | None = None,
    ) -> BrainMediaResult[ModelT]:
        """Analysiert Video/Audio/Bild multimodal via Gemini und liefert Schema + direkte Telemetrie."""
        started = time.monotonic()
        tier_enum, eff_paid, _ = self._resolve_call_policy(
            tier, allow_paid, for_search=False, free_only=free_only
        )
        task_prof = self._resolve_task_profile(task)
        task_tag = f"[{task_prof.task_id}] " if task_prof is not None else ""
        schema_name = getattr(schema_cls, "__name__", "Schema")
        file_label = (
            f"{media_kind.value}_bytes"
            if isinstance(source, (bytes, bytearray))
            else (Path(source).name[:40] or media_kind.value)
        )
        action_name = f"analyze_{media_kind.value}_structured"
        reset_usage_accumulator()
        try:
            if media_kind == MediaKind.VIDEO and isinstance(source, (str, Path)):
                res: BrainMediaResult[ModelT] = execute_tiered_video_structured_with_details(
                    self._repo,
                    self._secrets,
                    self._runner,
                    source,
                    prompt,
                    schema_cls,
                    mime_type=mime_type or DEFAULT_VIDEO_MIME_TYPE,
                    tier=tier_enum,
                    system_instruction=system_instruction,
                    paid_allowed=eff_paid,
                    task_profile=task_prof,
                    on_action=on_action,
                )
            else:
                res = execute_tiered_media_structured_with_details(
                    self._repo,
                    self._secrets,
                    self._runner,
                    source,
                    prompt,
                    schema_cls,
                    media_kind=media_kind,
                    mime_type=mime_type,
                    tier=tier_enum,
                    system_instruction=system_instruction,
                    paid_allowed=eff_paid,
                    task_profile=task_prof,
                    on_action=on_action,
                )
        except Exception as exc:
            snap = pop_usage_snapshot()
            self._record_usage_from_snapshot(action=action_name, tier=tier_enum.value, snap=snap)
            self._record_access(
                action=action_name,
                status="Failed",
                tier=tier_enum.value,
                allow_paid=eff_paid,
                latency_ms=int((time.monotonic() - started) * 1000),
                input_tokens=snap.input_tokens,
                output_tokens=snap.output_tokens,
                estimated_cost_usd=snap.cost_usd,
                summary=f"{task_tag}{file_label} ({schema_name}) · {exc}",
            )
            raise
        snap = pop_usage_snapshot()
        self._record_usage_from_snapshot(action=action_name, tier=res.tier.value, snap=snap)
        used_paid = res.budget_mode in {"paid", "hybrid"} or res.estimated_cost_usd > 0.0
        self._record_access(
            action=action_name,
            status="Success",
            tier=res.tier.value,
            allow_paid=used_paid,
            budget_mode=res.budget_mode,
            latency_ms=res.latency_ms or int((time.monotonic() - started) * 1000),
            model_used=res.model_used,
            result_count=1,
            input_tokens=res.input_tokens or snap.input_tokens,
            output_tokens=res.output_tokens or snap.output_tokens,
            estimated_cost_usd=res.estimated_cost_usd or snap.cost_usd,
            summary=f"{task_tag}{file_label} · Schema: {schema_name}",
        )
        return res

    def analyze_media_text(
        self,
        source: str | Path | bytes,
        prompt: str,
        *,
        media_kind: MediaKind,
        mime_type: str = "",
        tier: BrainTier | str = BrainTier.FREE,
        system_instruction: str = "",
        allow_paid: bool | None = None,
        free_only: bool = False,
        task: str | TaskProfileSpec | None = None,
        on_action: Callable[[str], None] | None = None,
    ) -> BrainGenerationResult:
        """Analysiert Video/Audio/Bild multimodal via Gemini und liefert freien Text."""
        started = time.monotonic()
        tier_enum, eff_paid, _ = self._resolve_call_policy(
            tier, allow_paid, for_search=False, free_only=free_only
        )
        task_prof = self._resolve_task_profile(task)
        task_tag = f"[{task_prof.task_id}] " if task_prof is not None else ""
        file_label = (
            f"{media_kind.value}_bytes"
            if isinstance(source, (bytes, bytearray))
            else (Path(source).name[:40] or media_kind.value)
        )
        action_name = f"analyze_{media_kind.value}_text"
        reset_usage_accumulator()
        try:
            if media_kind == MediaKind.VIDEO and isinstance(source, (str, Path)):
                res = execute_tiered_video_text(
                    self._repo,
                    self._secrets,
                    self._runner,
                    source,
                    prompt,
                    mime_type=mime_type or DEFAULT_VIDEO_MIME_TYPE,
                    tier=tier_enum,
                    system_instruction=system_instruction,
                    paid_allowed=eff_paid,
                    task_profile=task_prof,
                    on_action=on_action,
                )
            else:
                res = execute_tiered_media_text(
                    self._repo,
                    self._secrets,
                    self._runner,
                    source,
                    prompt,
                    media_kind=media_kind,
                    mime_type=mime_type,
                    tier=tier_enum,
                    system_instruction=system_instruction,
                    paid_allowed=eff_paid,
                    task_profile=task_prof,
                    on_action=on_action,
                )
        except Exception as exc:
            snap = pop_usage_snapshot()
            self._record_usage_from_snapshot(action=action_name, tier=tier_enum.value, snap=snap)
            self._record_access(
                action=action_name,
                status="Failed",
                tier=tier_enum.value,
                allow_paid=eff_paid,
                latency_ms=int((time.monotonic() - started) * 1000),
                input_tokens=snap.input_tokens,
                output_tokens=snap.output_tokens,
                estimated_cost_usd=snap.cost_usd,
                summary=f"{task_tag}{file_label} · {exc}",
            )
            raise
        snap = pop_usage_snapshot()
        self._record_usage_from_snapshot(action=action_name, tier=res.tier.value, snap=snap)
        used_paid = res.budget_mode in {"paid", "hybrid"} or res.estimated_cost_usd > 0.0
        self._record_access(
            action=action_name,
            status="Success",
            tier=res.tier.value,
            allow_paid=used_paid,
            budget_mode=res.budget_mode,
            latency_ms=res.latency_ms or int((time.monotonic() - started) * 1000),
            model_used=res.model_used,
            result_count=len(res.text),
            input_tokens=res.input_tokens or snap.input_tokens,
            output_tokens=res.output_tokens or snap.output_tokens,
            estimated_cost_usd=res.estimated_cost_usd or snap.cost_usd,
            summary=f"{task_tag}{file_label} ({len(res.text)} Zeichen)",
        )
        return res

    def analyze_video_structured_with_details(
        self,
        video_path: str | Path,
        prompt: str,
        schema_cls: type[ModelT],
        *,
        mime_type: str = DEFAULT_VIDEO_MIME_TYPE,
        tier: BrainTier | str = BrainTier.FREE,
        system_instruction: str = "",
        allow_paid: bool | None = None,
        free_only: bool = False,
        task: str | TaskProfileSpec | None = None,
        on_action: Callable[[str], None] | None = None,
    ) -> BrainVideoResult[ModelT]:
        """Analysiert eine Videodatei multimodal via Gemini und liefert Schema + direkte Telemetrie."""
        res = self.analyze_media_structured_with_details(
            video_path,
            prompt,
            schema_cls,
            media_kind=MediaKind.VIDEO,
            mime_type=mime_type,
            tier=tier,
            system_instruction=system_instruction,
            allow_paid=allow_paid,
            free_only=free_only,
            task=task,
            on_action=on_action,
        )
        return res if isinstance(res, BrainVideoResult) else BrainVideoResult(**res.model_dump())

    def analyze_video_structured(
        self,
        video_path: str | Path,
        prompt: str,
        schema_cls: type[ModelT],
        *,
        mime_type: str = DEFAULT_VIDEO_MIME_TYPE,
        tier: BrainTier | str = BrainTier.FREE,
        system_instruction: str = "",
        allow_paid: bool | None = None,
        free_only: bool = False,
        task: str | TaskProfileSpec | None = None,
        on_action: Callable[[str], None] | None = None,
    ) -> tuple[ModelT, str]:
        """Analysiert eine Videodatei multimodal über Gemini und liefert ein Pydantic-Schema."""
        res = self.analyze_video_structured_with_details(
            video_path,
            prompt,
            schema_cls,
            mime_type=mime_type,
            tier=tier,
            system_instruction=system_instruction,
            allow_paid=allow_paid,
            free_only=free_only,
            task=task,
            on_action=on_action,
        )
        return res.parsed, res.model_used

    def analyze_video_text(
        self,
        video_path: str | Path,
        prompt: str,
        *,
        mime_type: str = DEFAULT_VIDEO_MIME_TYPE,
        tier: BrainTier | str = BrainTier.FREE,
        system_instruction: str = "",
        allow_paid: bool | None = None,
        free_only: bool = False,
        task: str | TaskProfileSpec | None = None,
        on_action: Callable[[str], None] | None = None,
    ) -> BrainGenerationResult:
        """Analysiert eine Videodatei multimodal über Gemini und liefert freien Text."""
        return self.analyze_media_text(
            video_path,
            prompt,
            media_kind=MediaKind.VIDEO,
            mime_type=mime_type,
            tier=tier,
            system_instruction=system_instruction,
            allow_paid=allow_paid,
            free_only=free_only,
            task=task,
            on_action=on_action,
        )

    def analyze_audio_structured_with_details(
        self,
        source: str | Path | bytes,
        prompt: str,
        schema_cls: type[ModelT],
        *,
        mime_type: str = "",
        tier: BrainTier | str = BrainTier.FREE,
        system_instruction: str = "",
        allow_paid: bool | None = None,
        free_only: bool = False,
        task: str | TaskProfileSpec | None = None,
        on_action: Callable[[str], None] | None = None,
    ) -> BrainMediaResult[ModelT]:
        """Analysiert Audio (Pfad oder Bytes) multimodal via Gemini inkl. Telemetrie."""
        return self.analyze_media_structured_with_details(
            source,
            prompt,
            schema_cls,
            media_kind=MediaKind.AUDIO,
            mime_type=mime_type or DEFAULT_AUDIO_MIME_TYPE if isinstance(source, (bytes, bytearray)) else mime_type,
            tier=tier,
            system_instruction=system_instruction,
            allow_paid=allow_paid,
            free_only=free_only,
            task=task,
            on_action=on_action,
        )

    def analyze_audio_structured(
        self,
        source: str | Path | bytes,
        prompt: str,
        schema_cls: type[ModelT],
        *,
        mime_type: str = "",
        tier: BrainTier | str = BrainTier.FREE,
        system_instruction: str = "",
        allow_paid: bool | None = None,
        free_only: bool = False,
        task: str | TaskProfileSpec | None = None,
        on_action: Callable[[str], None] | None = None,
    ) -> tuple[ModelT, str]:
        """Analysiert Audio multimodal und liefert `(parsed, model_used)`."""
        res = self.analyze_audio_structured_with_details(
            source,
            prompt,
            schema_cls,
            mime_type=mime_type,
            tier=tier,
            system_instruction=system_instruction,
            allow_paid=allow_paid,
            free_only=free_only,
            task=task,
            on_action=on_action,
        )
        return res.parsed, res.model_used

    def analyze_audio_text(
        self,
        source: str | Path | bytes,
        prompt: str,
        *,
        mime_type: str = "",
        tier: BrainTier | str = BrainTier.FREE,
        system_instruction: str = "",
        allow_paid: bool | None = None,
        free_only: bool = False,
        task: str | TaskProfileSpec | None = None,
        on_action: Callable[[str], None] | None = None,
    ) -> BrainGenerationResult:
        """Analysiert Audio (Pfad oder Bytes) multimodal und liefert freien Text."""
        return self.analyze_media_text(
            source,
            prompt,
            media_kind=MediaKind.AUDIO,
            mime_type=mime_type or DEFAULT_AUDIO_MIME_TYPE if isinstance(source, (bytes, bytearray)) else mime_type,
            tier=tier,
            system_instruction=system_instruction,
            allow_paid=allow_paid,
            free_only=free_only,
            task=task,
            on_action=on_action,
        )

    def analyze_image_structured_with_details(
        self,
        source: str | Path | bytes,
        prompt: str,
        schema_cls: type[ModelT],
        *,
        mime_type: str = "",
        tier: BrainTier | str = BrainTier.FREE,
        system_instruction: str = "",
        allow_paid: bool | None = None,
        free_only: bool = False,
        task: str | TaskProfileSpec | None = None,
        on_action: Callable[[str], None] | None = None,
    ) -> BrainMediaResult[ModelT]:
        """Analysiert ein Bild (Pfad oder Bytes) multimodal via Gemini inkl. Telemetrie."""
        return self.analyze_media_structured_with_details(
            source,
            prompt,
            schema_cls,
            media_kind=MediaKind.IMAGE,
            mime_type=mime_type or DEFAULT_IMAGE_MIME_TYPE if isinstance(source, (bytes, bytearray)) else mime_type,
            tier=tier,
            system_instruction=system_instruction,
            allow_paid=allow_paid,
            free_only=free_only,
            task=task,
            on_action=on_action,
        )

    def analyze_image_structured(
        self,
        source: str | Path | bytes,
        prompt: str,
        schema_cls: type[ModelT],
        *,
        mime_type: str = "",
        tier: BrainTier | str = BrainTier.FREE,
        system_instruction: str = "",
        allow_paid: bool | None = None,
        free_only: bool = False,
        task: str | TaskProfileSpec | None = None,
        on_action: Callable[[str], None] | None = None,
    ) -> tuple[ModelT, str]:
        """Analysiert ein Bild multimodal und liefert `(parsed, model_used)`."""
        res = self.analyze_image_structured_with_details(
            source,
            prompt,
            schema_cls,
            mime_type=mime_type,
            tier=tier,
            system_instruction=system_instruction,
            allow_paid=allow_paid,
            free_only=free_only,
            task=task,
            on_action=on_action,
        )
        return res.parsed, res.model_used

    def analyze_image_text(
        self,
        source: str | Path | bytes,
        prompt: str,
        *,
        mime_type: str = "",
        tier: BrainTier | str = BrainTier.FREE,
        system_instruction: str = "",
        allow_paid: bool | None = None,
        free_only: bool = False,
        task: str | TaskProfileSpec | None = None,
        on_action: Callable[[str], None] | None = None,
    ) -> BrainGenerationResult:
        """Analysiert ein Bild (Pfad oder Bytes) multimodal und liefert freien Text."""
        return self.analyze_media_text(
            source,
            prompt,
            media_kind=MediaKind.IMAGE,
            mime_type=mime_type or DEFAULT_IMAGE_MIME_TYPE if isinstance(source, (bytes, bytearray)) else mime_type,
            tier=tier,
            system_instruction=system_instruction,
            allow_paid=allow_paid,
            free_only=free_only,
            task=task,
            on_action=on_action,
        )

    def preview_media_sequences(
        self,
        media_kind: MediaKind = MediaKind.VIDEO,
    ) -> dict[BrainTier, tuple[list[AIModelSpec], list[AIModelSpec]]]:
        """Liefert die aktuelle Slot-1- & Slot-2-Medienmodellreihenfolge je Tier."""
        return preview_media_sequences(
            self._repo.list_models(),
            self._repo.list_sequences(),
            media_kind=media_kind,
        )

    def ask(
        self,
        query: str,
        *,
        tier: BrainTier | str = BrainTier.FREE,
        language: str = "de",
        system_instruction: str = "",
        allow_paid: bool | None = None,
        free_only: bool = False,
        use_maps: bool | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        probe_mode: bool = False,
        task: str | TaskProfileSpec | None = None,
        source_scope: SourceScope | str | None = None,
        on_action: Callable[[str], None] | None = None,
        cancel_check: Callable[[], None] | None = None,
    ) -> BrainGenerationResult:
        started = time.monotonic()
        tier_enum, eff_paid, eff_maps = self._resolve_call_policy(
            tier, allow_paid, for_search=False, use_maps=use_maps, free_only=free_only
        )
        task_prof = self._resolve_task_profile(task)
        task_tag = self._format_task_tag(task_prof, task, source_scope=source_scope)
        reset_usage_accumulator()
        try:
            check_cancelled(cancel_check)
            res = execute_tiered_ask(
                self._repo,
                self._secrets,
                self._runner,
                query,
                tier=tier_enum,
                language=language,
                system_instruction=system_instruction,
                paid_allowed=eff_paid,
                use_maps=eff_maps,
                latitude=latitude,
                longitude=longitude,
                probe_mode=probe_mode,
                task_profile=task_prof,
                source_scope=source_scope,
                on_action=on_action,
                cancel_check=cancel_check,
            )
        except BaseException as exc:
            snap = pop_usage_snapshot()
            self._record_usage_from_snapshot(action="ask", tier=tier_enum.value, snap=snap)
            self._record_access(
                action="ask",
                status="Cancelled" if is_cancel_exception(exc) else "Failed",
                tier=tier_enum.value,
                allow_paid=eff_paid,
                latency_ms=int((time.monotonic() - started) * 1000),
                input_tokens=snap.input_tokens,
                output_tokens=snap.output_tokens,
                estimated_cost_usd=snap.cost_usd,
                summary=f"{task_tag}{query[:60]} · {exc}",
            )
            raise
        snap = pop_usage_snapshot()
        self._record_usage_from_snapshot(action="ask", tier=res.tier.value, snap=snap)
        used_paid = res.budget_mode in {"paid", "hybrid"} or res.estimated_cost_usd > 0.0
        self._record_access(
            action="ask",
            status="Success",
            tier=res.tier.value,
            allow_paid=used_paid,
            budget_mode=res.budget_mode,
            latency_ms=res.latency_ms or int((time.monotonic() - started) * 1000),
            model_used=res.model_used,
            tools_used=res.tools_executed,
            result_count=len(res.citations),
            input_tokens=res.input_tokens or snap.input_tokens,
            output_tokens=res.output_tokens or snap.output_tokens,
            estimated_cost_usd=res.estimated_cost_usd or snap.cost_usd,
            summary=f"{task_tag}{len(res.citations)} Quellen · {query[:75]}",
        )
        return res

    # --- Multi-Model Fan-Out & Master Merge ---
    def select_diverse_models(
        self,
        *,
        tier: BrainTier | str = BrainTier.FREE,
        count: int = 3,
        pinned_model_ids: Sequence[str] = (),
        pinned_merger_id: str = "",
    ) -> tuple[list[tuple[AIModelSpec, bool]], list[tuple[AIModelSpec, bool]], list[str]]:
        """Selects diverse healthy models plus ordered structured-output merger candidates."""
        tier_enum, eff_paid, _ = self._resolve_call_policy(tier, None, for_search=False)
        effective_tier = BrainTier.PAID if (tier_enum == BrainTier.PAID and eff_paid) else BrainTier.FREE
        seq = self._repo.get_sequence(effective_tier)
        policy = self._repo.get_paid_budget_policy()
        max_cost = policy.max_cost_per_query_usd if effective_tier == BrainTier.PAID else None
        return _select_diverse_models_impl(
            self._repo.list_models(),
            seq,
            self._secrets,
            tier=effective_tier,
            count=count,
            pinned_model_ids=pinned_model_ids,
            pinned_merger_id=pinned_merger_id,
            max_cost_per_query_usd=max_cost,
        )

    def _resolve_model_for_direct_call(
        self,
        model_id: str,
        tier: BrainTier | str,
        allow_paid: bool | None,
    ) -> tuple[AIModelSpec, BrainTier, bool]:
        tier_enum, eff_paid, _ = self._resolve_call_policy(tier, allow_paid, for_search=False)
        clean_id = (model_id or "").strip()
        model = next((m for m in self._repo.list_models() if m.id == clean_id), None)
        if model is None:
            raise BrainValidationError(f"Model '{clean_id}' not found in AI-Brain catalog.")
        use_paid = bool(eff_paid and (allow_paid is True or not model.is_free))
        if not model.is_free and not use_paid:
            raise BrainValidationError(f"Model '{clean_id}' requires Paid tier access.")
        return model, tier_enum, use_paid

    def run_model_text(
        self,
        model_id: str,
        prompt: str,
        *,
        tier: BrainTier | str = BrainTier.FREE,
        system_instruction: str = "",
        enable_native_grounding: bool = False,
        prefer_maps: bool = False,
        allow_paid: bool | None = None,
        task: str | TaskProfileSpec | None = None,
        timeout_seconds: float = 90.0,
        cancel_check: Callable[[], None] | None = None,
        on_action: Callable[[str], None] | None = None,
    ) -> BrainGenerationResult:
        """Runs a single specified model for text generation with optional native grounding."""
        started = time.monotonic()
        model, tier_enum, use_paid = self._resolve_model_for_direct_call(model_id, tier, allow_paid)
        task_prof = self._resolve_task_profile(task)
        task_tag = self._format_task_tag(task_prof, task)
        tools = (
            build_native_grounding_tools(model, prefer_maps=prefer_maps)
            if enable_native_grounding
            else None
        )
        override_thinking = resolve_task_thinking_level(task_prof, tier_enum) if task_prof is not None else ""
        gen_cfg = build_inference_generation_config(
            model, tier_enum, allow_paid=use_paid, override_level=override_thinking
        )
        if on_action is not None:
            on_action(f"Drafting with {model.name}...")
        reset_usage_accumulator()
        try:
            check_cancelled(cancel_check)
            text, citations = self._runner.run_text(
                model,
                prompt,
                system_instruction=system_instruction,
                timeout_seconds=timeout_seconds,
                tools=tools,
                allow_paid=use_paid,
                strict_paid_key=use_paid and not model.is_free,
                generation_config=gen_cfg,
                max_attempts=2,
                cancel_check=cancel_check,
            )
        except BaseException as exc:
            snap = pop_usage_snapshot()
            self._record_usage_from_snapshot(action="model_draft", tier=tier_enum.value, snap=snap)
            self._record_access(
                action="model_draft",
                status="Cancelled" if is_cancel_exception(exc) else "Failed",
                tier=tier_enum.value,
                allow_paid=use_paid,
                model_used=model.id,
                latency_ms=int((time.monotonic() - started) * 1000),
                input_tokens=snap.input_tokens,
                output_tokens=snap.output_tokens,
                estimated_cost_usd=snap.cost_usd,
                summary=f"{task_tag}{model.id} · {exc}",
            )
            raise
        snap = pop_usage_snapshot()
        self._record_usage_from_snapshot(action="model_draft", tier=tier_enum.value, snap=snap)
        latency_ms = int((time.monotonic() - started) * 1000)
        b_mode = "paid" if (use_paid or snap.cost_usd > 0.0) else "free"
        tools_used = [str(t.get("type", "")) for t in (tools or []) if t.get("type")]
        self._record_access(
            action="model_draft",
            status="Success",
            tier=tier_enum.value,
            allow_paid=(b_mode == "paid"),
            budget_mode=b_mode,
            latency_ms=latency_ms,
            model_used=model.id,
            tools_used=tools_used,
            result_count=len(citations),
            input_tokens=snap.input_tokens,
            output_tokens=snap.output_tokens,
            estimated_cost_usd=snap.cost_usd,
            summary=f"{task_tag}{model.id} ({len(text)} chars)",
        )
        return BrainGenerationResult(
            text=text,
            tier=tier_enum,
            model_used=model.id,
            models_used=[model.id],
            merge_strategy="fanout_draft",
            slot_results_count=1,
            citations=citations,
            tools_executed=tools_used,
            latency_ms=latency_ms,
            thinking_level=str((gen_cfg or {}).get("thinking_level") or ""),
            budget_mode=b_mode,
            input_tokens=snap.input_tokens,
            output_tokens=snap.output_tokens,
            thought_tokens=snap.thought_tokens,
            estimated_cost_usd=snap.cost_usd,
        )

    def run_model_structured(
        self,
        model_id: str,
        prompt: str,
        schema_cls: type[ModelT],
        *,
        tier: BrainTier | str = BrainTier.FREE,
        system_instruction: str = "",
        allow_paid: bool | None = None,
        task: str | TaskProfileSpec | None = None,
        timeout_seconds: float = 90.0,
        cancel_check: Callable[[], None] | None = None,
        on_action: Callable[[str], None] | None = None,
    ) -> BrainStructuredResult[ModelT]:
        """Runs a single specified model for structured Pydantic output (e.g. master merge)."""
        started = time.monotonic()
        model, tier_enum, use_paid = self._resolve_model_for_direct_call(model_id, tier, allow_paid)
        task_prof = self._resolve_task_profile(task)
        task_tag = self._format_task_tag(task_prof, task)
        schema_name = getattr(schema_cls, "__name__", "Schema")
        override_thinking = resolve_task_thinking_level(task_prof, tier_enum) if task_prof is not None else ""
        gen_cfg = build_inference_generation_config(
            model,
            tier_enum,
            allow_paid=use_paid,
            structured=True,
            merge=True,
            override_level=override_thinking,
        )
        if on_action is not None:
            on_action(f"Merging drafts with {model.name}...")
        reset_usage_accumulator()
        try:
            check_cancelled(cancel_check)
            parsed = self._runner.run_structured(
                model,
                prompt,
                schema_cls,
                system_instruction=system_instruction,
                timeout_seconds=timeout_seconds,
                allow_paid=use_paid,
                strict_paid_key=use_paid and not model.is_free,
                generation_config=gen_cfg,
                max_attempts=2,
                cancel_check=cancel_check,
            )
        except BaseException as exc:
            snap = pop_usage_snapshot()
            self._record_usage_from_snapshot(action="master_merge", tier=tier_enum.value, snap=snap)
            self._record_access(
                action="master_merge",
                status="Cancelled" if is_cancel_exception(exc) else "Failed",
                tier=tier_enum.value,
                allow_paid=use_paid,
                model_used=model.id,
                latency_ms=int((time.monotonic() - started) * 1000),
                input_tokens=snap.input_tokens,
                output_tokens=snap.output_tokens,
                estimated_cost_usd=snap.cost_usd,
                summary=f"{task_tag}{model.id} ({schema_name}) · {exc}",
            )
            raise
        snap = pop_usage_snapshot()
        self._record_usage_from_snapshot(action="master_merge", tier=tier_enum.value, snap=snap)
        latency_ms = int((time.monotonic() - started) * 1000)
        b_mode = "paid" if (use_paid or snap.cost_usd > 0.0) else "free"
        self._record_access(
            action="master_merge",
            status="Success",
            tier=tier_enum.value,
            allow_paid=(b_mode == "paid"),
            budget_mode=b_mode,
            latency_ms=latency_ms,
            model_used=model.id,
            result_count=1,
            input_tokens=snap.input_tokens,
            output_tokens=snap.output_tokens,
            estimated_cost_usd=snap.cost_usd,
            summary=f"{task_tag}{model.id} ({schema_name})",
        )
        return BrainStructuredResult(
            parsed=parsed,
            model_used=model.id,
            models_used=[model.id],
            merge_strategy="master_merge",
            slot_results_count=1,
            tier=tier_enum,
            budget_mode=b_mode,
            thinking_level=str((gen_cfg or {}).get("thinking_level") or ""),
            input_tokens=snap.input_tokens,
            output_tokens=snap.output_tokens,
            thought_tokens=snap.thought_tokens,
            estimated_cost_usd=snap.cost_usd,
            latency_ms=latency_ms,
        )

    # --- Decisions API (gemini-decision-2, 0 Output-Tokens) ---
    def _decision_client_or_none(self) -> Any:
        return self._genai_client if getattr(self._genai_client, "decisions", None) is not None else None

    def is_decision_api_available(self, *, tier: BrainTier | str = BrainTier.FREE) -> bool:
        """Returns True when `gemini-decision-2` is usable for the requested tier without active cooldown."""
        tier_enum = normalize_brain_tier(tier)
        return _is_decision_api_available_impl(
            client=self._decision_client_or_none(),
            secrets=self._secrets,
            allow_paid=(tier_enum == BrainTier.PAID),
        )

    def evaluate_decisions(
        self,
        input_data: Any,
        questions: Mapping[str, Mapping[str, Any]],
        *,
        tier: BrainTier | str = BrainTier.FREE,
        model: str = DEFAULT_DECISION_MODEL,
        timeout_seconds: float = DEFAULT_DECISION_TIMEOUT_SECONDS,
    ) -> DecisionBatchResult:
        """Evaluates multiple typed decision questions against shared input in one forward pass."""
        tier_enum = normalize_brain_tier(tier)
        return _evaluate_decisions_impl(
            input_data,
            questions,
            client=self._decision_client_or_none(),
            secrets=self._secrets,
            allow_paid=(tier_enum == BrainTier.PAID),
            model=model,
            timeout_seconds=timeout_seconds,
        )

    def decide_yes_no(
        self,
        input_data: Any,
        instructions: str,
        *,
        true_description: str = "",
        false_description: str = "",
        tier: BrainTier | str = BrainTier.FREE,
        model: str = DEFAULT_DECISION_MODEL,
        timeout_seconds: float = DEFAULT_DECISION_TIMEOUT_SECONDS,
    ) -> YesNoDecision:
        """Evaluates a binary yes/no (`noul`) question via Gemini Decisions API."""
        tier_enum = normalize_brain_tier(tier)
        return _decide_yes_no_impl(
            input_data,
            instructions,
            true_description=true_description,
            false_description=false_description,
            client=self._decision_client_or_none(),
            secrets=self._secrets,
            allow_paid=(tier_enum == BrainTier.PAID),
            model=model,
            timeout_seconds=timeout_seconds,
        )

    def decide_choice(
        self,
        input_data: Any,
        instructions: str,
        options: Mapping[str, str] | Sequence[str],
        *,
        tier: BrainTier | str = BrainTier.FREE,
        model: str = DEFAULT_DECISION_MODEL,
        timeout_seconds: float = DEFAULT_DECISION_TIMEOUT_SECONDS,
    ) -> ChoiceDecision:
        """Evaluates a single-select (`choice`) question via Gemini Decisions API."""
        tier_enum = normalize_brain_tier(tier)
        return _decide_choice_impl(
            input_data,
            instructions,
            options,
            client=self._decision_client_or_none(),
            secrets=self._secrets,
            allow_paid=(tier_enum == BrainTier.PAID),
            model=model,
            timeout_seconds=timeout_seconds,
        )

    def decide_score(
        self,
        input_data: Any,
        instructions: str,
        levels: Sequence[str],
        *,
        tier: BrainTier | str = BrainTier.FREE,
        model: str = DEFAULT_DECISION_MODEL,
        timeout_seconds: float = DEFAULT_DECISION_TIMEOUT_SECONDS,
    ) -> ScoreDecision:
        """Evaluates an ordinal rubric (`score`) question via Gemini Decisions API."""
        tier_enum = normalize_brain_tier(tier)
        return _decide_score_impl(
            input_data,
            instructions,
            levels,
            client=self._decision_client_or_none(),
            secrets=self._secrets,
            allow_paid=(tier_enum == BrainTier.PAID),
            model=model,
            timeout_seconds=timeout_seconds,
        )

    # --- Export / Import ---
    def export_snapshot(self) -> BrainConfigSnapshot:
        seqs = {t.value: cfg for t, cfg in self._repo.list_sequences().items()}
        return BrainConfigSnapshot(
            models=self._repo.list_models(),
            tools=self._repo.list_tools(),
            sequences=seqs,
            last_benchmark=self._repo.get_latest_benchmark(),
            exported_at=datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        )

    def export_snapshot_json(self) -> str:
        return self.export_snapshot().model_dump_json(indent=2)

    def export_snapshot_yaml(self) -> str:
        payload = self.export_snapshot().model_dump(mode="json")
        return yaml.safe_dump(payload, allow_unicode=True, sort_keys=False, default_flow_style=False)

    def import_snapshot_json(self, raw_json: str) -> None:
        snap = BrainConfigSnapshot.model_validate_json(raw_json)
        for m in snap.models:
            self.add_or_update_model(m)
        for t in snap.tools:
            self.add_or_update_tool(t)
        for seq in snap.sequences.values():
            self.update_sequence(seq)

    def close(self) -> None:
        self._repo.close()

    def __enter__(self) -> AIWebsearchBrain:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

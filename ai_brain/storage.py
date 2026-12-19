"""Persistenz-Repository für Modelle, Tools, Tier-Sequenzen und Testläufe."""

from __future__ import annotations

import datetime
import json
import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ai_brain.catalog import build_default_models, build_default_sequences, build_default_tools
from ai_brain.db_executors import BrainSqlExecutor, SqliteBrainExecutor, TursoBrainExecutor
from ai_brain.enums import BrainTier, normalize_brain_tier
from ai_brain.exceptions import BrainStorageError
from ai_brain.llm_runner import UsageEvent
from ai_brain.models import (
    AIModelSpec,
    AppBrainPolicy,
    BasicCheckReport,
    BenchmarkReport,
    BrainAccessLogEntry,
    PaidBudgetPolicy,
    PaidUsageRow,
    TierSequenceConfig,
    ToolSpec,
    default_app_policy,
)
from ai_brain.profiles import AppProfileSpec
from ai_brain.quotas import USAGE_QUOTAS_META_KEY, parse_usage_quotas
from ai_brain.security import validate_identifier
from ai_brain.version import LATEST_VERSION_META_KEY, is_version_newer

logger = logging.getLogger(__name__)

_INITIALIZED_BACKENDS: set[str] = set()
_INITIALIZED_LOCK = threading.Lock()
ACCESS_LOG_RETENTION_DAYS: int = 90
MAX_ACCESS_LOG_ENTRIES: int = 5000
APP_POLICIES_META_KEY: str = "app_policies"
APP_PROFILES_META_KEY: str = "app_profiles_v1"
LATEST_BASIC_CHECK_META_KEY: str = "latest_basic_check_v1"
PAID_BUDGET_POLICY_META_KEY: str = "paid_budget_policy_v1"


@dataclass(frozen=True)
class BrainDashboardState:
    """Gebündelter Lese-Snapshot für schnelle UI-Darstellung in einer einzigen DB-Batch-Abfrage."""

    models: list[AIModelSpec]
    tools: list[ToolSpec]
    sequences: dict[BrainTier, TierSequenceConfig]
    latest_benchmark: BenchmarkReport | None
    secret_timestamps: dict[str, str]
    excluded_model_ids: tuple[str, ...] = ()
    excluded_model_reasons: dict[str, str] = field(default_factory=dict)
    usage_quotas: dict[str, dict[str, dict[str, Any]]] = field(default_factory=lambda: {"tools": {}, "models": {}})
    fleet_client: dict[str, Any] | None = None
    access_logs: list[BrainAccessLogEntry] = field(default_factory=list)
    latest_basic_check: BasicCheckReport | None = None
    usage_daily: list[PaidUsageRow] = field(default_factory=list)
    paid_budget_policy: PaidBudgetPolicy = field(default_factory=PaidBudgetPolicy)
    app_profiles: list[AppProfileSpec] = field(default_factory=list)
    latest_brain_version: str = ""


_SCHEMA_SQL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS brain_models (
        id TEXT PRIMARY KEY,
        payload_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_tools (
        id TEXT PRIMARY KEY,
        payload_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_sequences (
        tier TEXT PRIMARY KEY,
        payload_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_benchmark_runs (
        run_id TEXT PRIMARY KEY,
        started_at TEXT NOT NULL,
        payload_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_secrets (
        env_name TEXT PRIMARY KEY,
        encrypted_value TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_app_clients (
        app_id TEXT PRIMARY KEY,
        token_hash TEXT NOT NULL,
        enabled INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL,
        last_used_at TEXT NOT NULL DEFAULT ''
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_access_logs (
        id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL,
        caller_app TEXT NOT NULL,
        environment TEXT NOT NULL,
        action TEXT NOT NULL,
        tier TEXT NOT NULL DEFAULT '',
        budget_mode TEXT NOT NULL DEFAULT 'free',
        status TEXT NOT NULL,
        latency_ms INTEGER NOT NULL DEFAULT 0,
        model_used TEXT NOT NULL DEFAULT '',
        tools_used TEXT NOT NULL DEFAULT '',
        result_count INTEGER NOT NULL DEFAULT 0,
        input_tokens INTEGER NOT NULL DEFAULT 0,
        output_tokens INTEGER NOT NULL DEFAULT 0,
        estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
        summary TEXT NOT NULL DEFAULT ''
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_brain_access_logs_created_at
    ON brain_access_logs (created_at DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_usage_daily (
        usage_date TEXT NOT NULL,
        caller_app TEXT NOT NULL,
        provider TEXT NOT NULL,
        model_id TEXT NOT NULL,
        tier TEXT NOT NULL DEFAULT '',
        action TEXT NOT NULL DEFAULT '',
        budget_kind TEXT NOT NULL DEFAULT 'paid',
        call_count INTEGER NOT NULL DEFAULT 0,
        input_tokens INTEGER NOT NULL DEFAULT 0,
        output_tokens INTEGER NOT NULL DEFAULT 0,
        thought_tokens INTEGER NOT NULL DEFAULT 0,
        estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (usage_date, caller_app, provider, model_id, tier, action, budget_kind)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_brain_usage_daily_date
    ON brain_usage_daily (usage_date DESC)
    """,
)

_ACCESS_LOG_EXTRA_COLUMNS: tuple[tuple[str, str], ...] = (
    ("input_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("output_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("estimated_cost_usd", "REAL NOT NULL DEFAULT 0.0"),
)


def _row_to_access_log(row: dict[str, Any]) -> BrainAccessLogEntry:
    raw_tools = str(row.get("tools_used") or "").strip()
    tools = [t.strip() for t in raw_tools.split(",") if t.strip()] if raw_tools else []
    return BrainAccessLogEntry(
        id=str(row.get("id") or ""),
        created_at=str(row.get("created_at") or ""),
        caller_app=str(row.get("caller_app") or ""),
        environment=str(row.get("environment") or ""),
        action=str(row.get("action") or ""),
        tier=str(row.get("tier") or ""),
        budget_mode=str(row.get("budget_mode") or "free"),
        status=str(row.get("status") or "Success"),
        latency_ms=int(row.get("latency_ms") or 0),
        model_used=str(row.get("model_used") or ""),
        tools_used=tools,
        result_count=int(row.get("result_count") or 0),
        input_tokens=int(row.get("input_tokens") or 0),
        output_tokens=int(row.get("output_tokens") or 0),
        estimated_cost_usd=round(float(row.get("estimated_cost_usd") or 0.0), 6),
        summary=str(row.get("summary") or ""),
    )


def _row_to_usage_daily(row: dict[str, Any]) -> PaidUsageRow:
    return PaidUsageRow(
        usage_date=str(row.get("usage_date") or ""),
        caller_app=str(row.get("caller_app") or ""),
        provider=str(row.get("provider") or ""),
        model_id=str(row.get("model_id") or ""),
        tier=str(row.get("tier") or ""),
        action=str(row.get("action") or ""),
        budget_kind=str(row.get("budget_kind") or "paid"),
        call_count=int(row.get("call_count") or 0),
        input_tokens=int(row.get("input_tokens") or 0),
        output_tokens=int(row.get("output_tokens") or 0),
        thought_tokens=int(row.get("thought_tokens") or 0),
        estimated_cost_usd=round(float(row.get("estimated_cost_usd") or 0.0), 6),
    )


def compute_paid_spend_totals(
    rows: Sequence[PaidUsageRow],
    *,
    now: datetime.datetime | None = None,
) -> tuple[float, float, float, float]:
    """Berechnet `(today_usd, month_usd, last_30d_usd, total_usd)` aus Paid-Rollup-Zeilen."""
    ts = now or datetime.datetime.now(datetime.UTC)
    today_key = ts.strftime("%Y-%m-%d")
    month_prefix = ts.strftime("%Y-%m")
    cutoff_30d = (ts - datetime.timedelta(days=29)).strftime("%Y-%m-%d")
    today_usd = 0.0
    month_usd = 0.0
    last_30d_usd = 0.0
    total_usd = 0.0
    for row in rows:
        if row.budget_kind != "paid":
            continue
        cost = max(0.0, float(row.estimated_cost_usd or 0.0))
        total_usd += cost
        if row.usage_date == today_key:
            today_usd += cost
        if row.usage_date.startswith(month_prefix):
            month_usd += cost
        if row.usage_date >= cutoff_30d:
            last_30d_usd += cost
    return (
        round(today_usd, 6),
        round(month_usd, 6),
        round(last_30d_usd, 6),
        round(total_usd, 6),
    )


def _infer_provider_from_model_slug(model_id: str) -> str:
    low = (model_id or "").strip().lower()
    if low.startswith("or/"):
        return "openrouter"
    if low.startswith("groq/"):
        return "groq"
    if low.startswith("deepseek/") or "deepseek" in low:
        return "deepseek"
    if "gemini" in low or "gemma" in low or "deep-research" in low:
        return "gemini"
    return "openai_compat"


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def _parse_excluded_payload(raw: str) -> tuple[set[str], set[str]]:
    try:
        data = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return set(), set()
    models = {str(x).strip().lower() for x in data.get("models", []) if str(x).strip()}
    tools = {str(x).strip().lower() for x in data.get("tools", []) if str(x).strip()}
    return models, tools


def _parse_reasons_payload(raw: str) -> tuple[dict[str, str], dict[str, str]]:
    try:
        data = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}, {}
    m_raw = data.get("models") if isinstance(data.get("models"), dict) else {}
    t_raw = data.get("tools") if isinstance(data.get("tools"), dict) else {}
    m_reasons = {str(k).strip().lower(): str(v).strip() for k, v in m_raw.items() if str(k).strip() and str(v).strip()}
    t_reasons = {str(k).strip().lower(): str(v).strip() for k, v in t_raw.items() if str(k).strip() and str(v).strip()}
    return m_reasons, t_reasons


class BrainRepository:
    """Einheitliches Repository (SQLite & Turso) für den dynamischen Brain-Zustand."""

    def __init__(self, executor: BrainSqlExecutor, seed_defaults: bool = True) -> None:
        self._executor = executor
        self._cache_key = (
            f"turso:{executor._pipeline_url}"  # noqa: SLF001
            if isinstance(executor, TursoBrainExecutor)
            else ""
        )
        already_ready = False
        if self._cache_key:
            with _INITIALIZED_LOCK:
                already_ready = self._cache_key in _INITIALIZED_BACKENDS
        if not already_ready:
            self._init_schema()
            if seed_defaults:
                self.ensure_seeded()
            if self._cache_key:
                with _INITIALIZED_LOCK:
                    _INITIALIZED_BACKENDS.add(self._cache_key)

    @property
    def backend_name(self) -> str:
        return self._executor.backend_name

    def _init_schema(self) -> None:
        self._executor.execute_batch([(sql, ()) for sql in _SCHEMA_SQL])
        self._ensure_access_logs_columns()

    def _ensure_access_logs_columns(self) -> None:
        """Ergänzt neue Token-/Kosten-Spalten auf bestehenden SQLite-/Turso-DBs ohne Datenverlust."""
        for col_name, col_def in _ACCESS_LOG_EXTRA_COLUMNS:
            try:
                self._executor.execute(f"ALTER TABLE brain_access_logs ADD COLUMN {col_name} {col_def}")
            except BrainStorageError as exc:
                msg = str(exc).lower()
                if "duplicate column" in msg or "already exists" in msg:
                    continue
                raise

    def get_meta(self, key: str, default: str = "") -> str:
        res = self._executor.execute("SELECT value FROM brain_meta WHERE key = ?", (key,))
        return str(res.rows[0]["value"]) if res.rows else default

    def set_meta(self, key: str, value: str) -> None:
        self._executor.execute(
            """
            INSERT INTO brain_meta (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )

    def ensure_seeded(self) -> None:
        if self.get_meta("seeded_v1") == "1":
            if self.get_meta("catalog_v2_healed") != "1" or self.get_meta("catalog_v3_resilient") != "1":
                self._reconcile_catalog_v2()
            elif self.get_meta("paid_value_v1") != "1" or self.get_meta("hybrid_dual_v1") != "1":
                self._refresh_auto_sequences_for_paid_value()
            if self.get_meta("cost_cap_v1_pruned") != "1":
                policy = self.get_paid_budget_policy()
                self.prune_models_above_cost(policy.max_cost_per_query_usd)
                self.set_meta("cost_cap_v1_pruned", "1")
            if self.get_meta("two_tier_v1") != "1":
                self._migrate_to_two_tiers()
            if self.get_meta("grounding_tools_healed_v1") != "1":
                self._reconcile_grounding_tools_v1()
            if self.get_meta("usage_daily_backfilled_v1") != "1":
                self._backfill_usage_daily_from_logs()
            if self.get_meta("providers_deepseek_v1") != "1":
                self._migrate_remove_cerebras_mistral_v1()
            self.prune_expired_access_logs()
            return
        now = _utc_now_iso()
        stmts: list[tuple[str, tuple[str, ...]]] = [
            (
                "INSERT OR IGNORE INTO brain_models (id, payload_json, updated_at) VALUES (?, ?, ?)",
                (model.id, model.model_dump_json(), now),
            )
            for model in build_default_models()
        ]
        stmts.extend(
            (
                "INSERT OR IGNORE INTO brain_tools (id, payload_json, updated_at) VALUES (?, ?, ?)",
                (tool.id, tool.model_dump_json(), now),
            )
            for tool in build_default_tools()
        )
        stmts.extend(
            (
                "INSERT OR IGNORE INTO brain_sequences (tier, payload_json, updated_at) VALUES (?, ?, ?)",
                (tier.value, seq.model_copy(update={"updated_at": seq.updated_at or now}).model_dump_json(), now),
            )
            for tier, seq in build_default_sequences().items()
        )
        stmts.append(("INSERT OR REPLACE INTO brain_meta (key, value) VALUES (?, ?)", ("seeded_v1", "1")))
        stmts.append(("INSERT OR REPLACE INTO brain_meta (key, value) VALUES (?, ?)", ("catalog_v2_healed", "1")))
        stmts.append(("INSERT OR REPLACE INTO brain_meta (key, value) VALUES (?, ?)", ("catalog_v3_resilient", "1")))
        stmts.append(("INSERT OR REPLACE INTO brain_meta (key, value) VALUES (?, ?)", ("paid_value_v1", "1")))
        stmts.append(("INSERT OR REPLACE INTO brain_meta (key, value) VALUES (?, ?)", ("hybrid_dual_v1", "1")))
        stmts.append(("INSERT OR REPLACE INTO brain_meta (key, value) VALUES (?, ?)", ("cost_cap_v1_pruned", "1")))
        stmts.append(("INSERT OR REPLACE INTO brain_meta (key, value) VALUES (?, ?)", ("two_tier_v1", "1")))
        stmts.append(("INSERT OR REPLACE INTO brain_meta (key, value) VALUES (?, ?)", ("grounding_tools_healed_v1", "1")))
        stmts.append(("INSERT OR REPLACE INTO brain_meta (key, value) VALUES (?, ?)", ("usage_daily_backfilled_v1", "1")))
        stmts.append(("INSERT OR REPLACE INTO brain_meta (key, value) VALUES (?, ?)", ("providers_deepseek_v1", "1")))
        self._executor.execute_batch(stmts)

    def _migrate_to_two_tiers(self) -> None:
        """Einmalige Migration bestehender DBs von Fast/Standard/Deep auf die 2 Modi `free` & `paid`."""
        from ai_brain.optimizer import optimize_tier_sequences

        self._executor.execute("DELETE FROM brain_sequences WHERE tier NOT IN ('free', 'paid')")
        models = self.list_models()
        if models:
            self.upsert_models_batch(models)
        policies = self.load_app_policies()
        if policies:
            payload = {k: p.model_dump(mode="json") for k, p in sorted(policies.items())}
            self.set_meta(APP_POLICIES_META_KEY, json.dumps(payload))
        seqs = optimize_tier_sequences(
            models,
            self.list_tools(),
            self.list_sequences(),
            force_overwrite=False,
            usage_state=self.load_usage_quotas(),
        )
        for seq in seqs.values():
            self.upsert_sequence(seq)
        self.set_meta("two_tier_v1", "1")

    def _refresh_auto_sequences_for_paid_value(self) -> None:
        """Aktualisiert einmalig nicht-manuelle Sequenzen auf Dual-Slot- & Merge-Sequenzen."""
        from ai_brain.optimizer import optimize_tier_sequences

        refreshed = optimize_tier_sequences(
            self.list_models(),
            self.list_tools(),
            self.list_sequences(),
            force_overwrite=False,
            usage_state=self.load_usage_quotas(),
        )
        for seq in refreshed.values():
            if not seq.manual_override:
                self.upsert_sequence(seq)
        self.set_meta("paid_value_v1", "1")
        self.set_meta("hybrid_dual_v1", "1")

    def _reconcile_grounding_tools_v1(self) -> None:
        """Einmalige Heilung: stellt versehentlich ausgeschlossene Builtin-Grounding-Tools wieder her."""
        from ai_brain.optimizer import optimize_tier_sequences

        target_ids = {"gemini_google_search", "gemini_google_maps"}
        excl_m, excl_t = self.list_excluded_ids()
        m_reasons, t_reasons = self.list_excluded_reasons()
        existing_by_id = {t.id: t for t in self.list_tools()}
        healed_tools: list[ToolSpec] = []
        excl_changed = False

        for builtin in build_default_tools():
            if builtin.id not in target_ids:
                continue
            if builtin.id in excl_t:
                if t_reasons.get(builtin.id) == "manual":
                    continue
                excl_t.discard(builtin.id)
                t_reasons.pop(builtin.id, None)
                excl_changed = True
            if builtin.id not in existing_by_id:
                healed_tools.append(builtin)

        if healed_tools:
            self.upsert_tools_batch(healed_tools)
        if excl_changed:
            self._save_excluded_ids(excl_m, excl_t)
            self._save_excluded_reasons(m_reasons, t_reasons)
        if healed_tools or excl_changed:
            seqs = optimize_tier_sequences(
                self.list_models(),
                self.list_tools(),
                self.list_sequences(),
                force_overwrite=False,
                usage_state=self.load_usage_quotas(),
            )
            for seq in seqs.values():
                if not seq.manual_override:
                    self.upsert_sequence(seq)
        self.set_meta("grounding_tools_healed_v1", "1")

    def _migrate_remove_cerebras_mistral_v1(self) -> None:
        """One-time migration removing retired Cerebras and Mistral secrets and direct models."""
        from ai_brain.optimizer import optimize_tier_sequences

        removed_envs = (
            "CEREBRAS_API_KEY",
            "CEREBRAS_PAID_API_KEY",
            "MISTRAL_API_KEY",
            "MISTRAL_PAID_API_KEY",
        )
        removed_env_set = set(removed_envs)
        removed_hosts = ("api.cerebras.ai", "api.mistral.ai")
        self._executor.execute_batch(
            [("DELETE FROM brain_secrets WHERE env_name = ?", (env_name,)) for env_name in removed_envs]
        )
        removed_any_model = False
        for model in self.list_models():
            base_low = (model.base_url or "").lower()
            is_removed = (
                model.api_key_env.strip().upper() in removed_env_set
                or model.paid_api_key_env.strip().upper() in removed_env_set
                or any(host in base_low for host in removed_hosts)
            )
            if is_removed and self.delete_model(model.id):
                removed_any_model = True
        if removed_any_model:
            seqs = optimize_tier_sequences(
                self.list_models(),
                self.list_tools(),
                self.list_sequences(),
                force_overwrite=False,
                usage_state=self.load_usage_quotas(),
            )
            for seq in seqs.values():
                if not seq.manual_override:
                    self.upsert_sequence(seq)
        self.set_meta("providers_deepseek_v1", "1")

    def _backfill_usage_daily_from_logs(self) -> None:
        """Überträgt bestehende Paid-Log-Einträge einmalig in `brain_usage_daily`."""
        try:
            res = self._executor.execute(
                "SELECT created_at, caller_app, action, tier, model_used, "
                "input_tokens, output_tokens, estimated_cost_usd "
                "FROM brain_access_logs WHERE estimated_cost_usd > 0"
            )
        except BrainStorageError:
            self.set_meta("usage_daily_backfilled_v1", "1")
            return
        models_map = {m.id: m for m in self.list_models()}
        now_iso = _utc_now_iso()
        grouped: dict[tuple[str, str, str, str, str, str, str], list[float | int]] = {}
        for r in res.rows:
            c_at = str(r.get("created_at") or "")
            u_date = c_at[:10] if len(c_at) >= 10 else now_iso[:10]
            app = str(r.get("caller_app") or "Fleet-App")[:40]
            action = str(r.get("action") or "unknown")[:32]
            tier = str(r.get("tier") or "")[:16]
            raw_model = str(r.get("model_used") or "").split("+", 1)[0].strip()[:80] or "unknown"
            spec = models_map.get(raw_model)
            prov = (
                "openrouter"
                if (spec and "openrouter" in f"{spec.id} {spec.base_url}".lower())
                else (_infer_provider_from_model_slug(raw_model) if spec is None else ("gemini" if spec.provider.value != "openai_compatible" else _infer_provider_from_model_slug(raw_model)))
            )
            key = (u_date, app, prov, raw_model, tier, action, "paid")
            cur = grouped.setdefault(key, [0, 0, 0, 0.0])
            cur[0] = int(cur[0]) + 1
            cur[1] = int(cur[1]) + max(0, int(r.get("input_tokens") or 0))
            cur[2] = int(cur[2]) + max(0, int(r.get("output_tokens") or 0))
            cur[3] = float(cur[3]) + max(0.0, float(r.get("estimated_cost_usd") or 0.0))

        stmts = [
            (
                """
                INSERT INTO brain_usage_daily (
                    usage_date, caller_app, provider, model_id, tier, action, budget_kind,
                    call_count, input_tokens, output_tokens, thought_tokens, estimated_cost_usd, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                ON CONFLICT(usage_date, caller_app, provider, model_id, tier, action, budget_kind)
                DO UPDATE SET
                    call_count = brain_usage_daily.call_count + excluded.call_count,
                    input_tokens = brain_usage_daily.input_tokens + excluded.input_tokens,
                    output_tokens = brain_usage_daily.output_tokens + excluded.output_tokens,
                    estimated_cost_usd = brain_usage_daily.estimated_cost_usd + excluded.estimated_cost_usd,
                    updated_at = excluded.updated_at
                """,
                (*key, int(vals[0]), int(vals[1]), int(vals[2]), round(float(vals[3]), 6), now_iso),
            )
            for key, vals in grouped.items()
        ]
        if stmts:
            self._executor.execute_batch(stmts)
        self.set_meta("usage_daily_backfilled_v1", "1")

    def _reconcile_catalog_v2(self) -> None:
        """Einmalige Heilung bestehender DBs: ergänzt Gemini 4/3/Gemma 4 Builtins & heilt alte Probe-Fehler."""
        from ai_brain.enums import ProbeStatus
        from ai_brain.optimizer import optimize_tier_sequences

        excl_m, excl_t = self.list_excluded_ids()
        m_reasons, t_reasons = self.list_excluded_reasons()
        existing_by_id = {m.id: m for m in self.list_models()}
        healed_models: list[AIModelSpec] = []
        excl_changed = False

        for builtin in build_default_models():
            if builtin.id in excl_m:
                if m_reasons.get(builtin.id) == "manual":
                    continue
                excl_m.discard(builtin.id)
                m_reasons.pop(builtin.id, None)
                excl_changed = True
            cur = existing_by_id.get(builtin.id)
            if cur is None:
                healed_models.append(builtin)
            elif cur.source != "custom" and cur.last_status in {ProbeStatus.ERROR, ProbeStatus.QUOTA_LIMITED}:
                healed_models.append(
                    cur.model_copy(
                        update={
                            "is_free": builtin.is_free,
                            "free_quota_period": builtin.free_quota_period,
                            "paid_api_key_env": builtin.paid_api_key_env,
                            "supports_google_search": builtin.supports_google_search,
                            "supports_url_context": builtin.supports_url_context,
                            "last_status": ProbeStatus.UNTESTED,
                            "last_error": "",
                        }
                    )
                )

        if healed_models:
            self.upsert_models_batch(healed_models)
        if excl_changed:
            self._save_excluded_ids(excl_m, excl_t)
            self._save_excluded_reasons(m_reasons, t_reasons)

        seqs = optimize_tier_sequences(
            self.list_models(),
            self.list_tools(),
            self.list_sequences(),
            force_overwrite=False,
            usage_state=self.load_usage_quotas(),
        )
        for seq in seqs.values():
            self.upsert_sequence(seq)
        self.set_meta("catalog_v2_healed", "1")
        self.set_meta("catalog_v3_resilient", "1")
        self.set_meta("paid_value_v1", "1")
        self.set_meta("hybrid_dual_v1", "1")

    def list_excluded_ids(self) -> tuple[set[str], set[str]]:
        """Liefert persistent ausgeschlossene (gelöschte/defekte) Modell- und Tool-IDs."""
        return _parse_excluded_payload(self.get_meta("excluded_ids", "{}"))

    def list_excluded_reasons(self) -> tuple[dict[str, str], dict[str, str]]:
        """Liefert optionale Ausschlussgründe (`manual`, `quota_limited`, `error`, `preview`)."""
        return _parse_reasons_payload(self.get_meta("excluded_reasons", "{}"))

    def _save_excluded_ids(self, models: set[str], tools: set[str]) -> None:
        self.set_meta(
            "excluded_ids",
            json.dumps({"models": sorted(models), "tools": sorted(tools)}),
        )

    def _save_excluded_reasons(self, m_reasons: dict[str, str], t_reasons: dict[str, str]) -> None:
        self.set_meta(
            "excluded_reasons",
            json.dumps({"models": dict(sorted(m_reasons.items())), "tools": dict(sorted(t_reasons.items()))}),
        )

    def add_excluded_ids(
        self,
        *,
        model_ids: list[str] | set[str] | tuple[str, ...] = (),
        tool_ids: list[str] | set[str] | tuple[str, ...] = (),
        reason: str = "",
        model_reasons: dict[str, str] | None = None,
        tool_reasons: dict[str, str] | None = None,
    ) -> None:
        """Markiert entfernte oder nicht funktionierende IDs dauerhaft inkl. Ausschlussgrund."""
        clean_m = {str(x).strip().lower() for x in model_ids if str(x).strip()}
        clean_t = {str(x).strip().lower() for x in tool_ids if str(x).strip()}
        if not clean_m and not clean_t:
            return
        models, tools = self.list_excluded_ids()
        updated_m = models | clean_m
        updated_t = tools | clean_t
        if updated_m != models or updated_t != tools:
            self._save_excluded_ids(updated_m, updated_t)

        m_res_map, t_res_map = self.list_excluded_reasons()
        orig_m, orig_t = dict(m_res_map), dict(t_res_map)
        clean_default = reason.strip()
        for mid in clean_m:
            r = (model_reasons or {}).get(mid, clean_default).strip()
            if r:
                m_res_map[mid] = r
        for tid in clean_t:
            r = (tool_reasons or {}).get(tid, clean_default).strip()
            if r:
                t_res_map[tid] = r
        if m_res_map != orig_m or t_res_map != orig_t:
            self._save_excluded_reasons(m_res_map, t_res_map)

    def remove_excluded_id(self, *, model_id: str = "", tool_id: str = "") -> None:
        """Hebt den Auto-Sync-Ausschluss bei expliziter Wiederaufnahme wieder auf."""
        models, tools = self.list_excluded_ids()
        m_reasons, t_reasons = self.list_excluded_reasons()
        ids_changed = False
        reasons_changed = False
        clean_m = model_id.strip().lower()
        clean_t = tool_id.strip().lower()
        if clean_m and clean_m in models:
            models.discard(clean_m)
            ids_changed = True
        if clean_t and clean_t in tools:
            tools.discard(clean_t)
            ids_changed = True
        if clean_m and m_reasons.pop(clean_m, None) is not None:
            reasons_changed = True
        if clean_t and t_reasons.pop(clean_t, None) is not None:
            reasons_changed = True
        if ids_changed:
            self._save_excluded_ids(models, tools)
        if reasons_changed:
            self._save_excluded_reasons(m_reasons, t_reasons)

    def reset_to_defaults(self) -> None:
        self._executor.execute_batch(
            [
                ("DELETE FROM brain_models", ()),
                ("DELETE FROM brain_tools", ()),
                ("DELETE FROM brain_sequences", ()),
                (
                    "DELETE FROM brain_meta WHERE key IN ('seeded_v1', 'excluded_ids', 'excluded_reasons')",
                    (),
                ),
            ]
        )
        self.ensure_seeded()

    def list_models(self, enabled_only: bool = False) -> list[AIModelSpec]:
        res = self._executor.execute("SELECT payload_json FROM brain_models ORDER BY id ASC")
        items = [AIModelSpec.model_validate_json(str(r["payload_json"])) for r in res.rows]
        return [m for m in items if m.enabled] if enabled_only else items

    def get_model(self, model_id: str) -> AIModelSpec | None:
        clean_id = validate_identifier(model_id, "Modell-ID")
        res = self._executor.execute("SELECT payload_json FROM brain_models WHERE id = ?", (clean_id,))
        return AIModelSpec.model_validate_json(str(res.rows[0]["payload_json"])) if res.rows else None

    def upsert_model(self, spec: AIModelSpec) -> AIModelSpec:
        clean_id = validate_identifier(spec.id, "Modell-ID")
        normalized = spec.model_copy(update={"id": clean_id})
        self._executor.execute(
            """
            INSERT INTO brain_models (id, payload_json, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET payload_json = excluded.payload_json, updated_at = excluded.updated_at
            """,
            (clean_id, normalized.model_dump_json(), _utc_now_iso()),
        )
        return normalized

    def upsert_models_batch(self, specs: list[AIModelSpec]) -> None:
        if not specs:
            return
        now = _utc_now_iso()
        sql = """
            INSERT INTO brain_models (id, payload_json, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET payload_json = excluded.payload_json, updated_at = excluded.updated_at
        """
        stmts = []
        for spec in specs:
            clean_id = validate_identifier(spec.id, "Modell-ID")
            normalized = spec.model_copy(update={"id": clean_id})
            stmts.append((sql, (clean_id, normalized.model_dump_json(), now)))
        self._executor.execute_batch(stmts)

    def delete_model(self, model_id: str) -> bool:
        clean_id = validate_identifier(model_id, "Modell-ID")
        res = self._executor.execute("DELETE FROM brain_models WHERE id = ?", (clean_id,))
        return res.affected_rows > 0

    def prune_models_above_cost(self, max_cost_per_query_usd: float) -> list[str]:
        """Entfernt Modelle oberhalb der Kostenobergrenze je Abfrage und bereinigt alle Sequenzen."""
        from ai_brain.optimizer import optimize_tier_sequences
        from ai_brain.pricing import exceeds_query_cost_limit

        if max_cost_per_query_usd <= 0.0:
            return []
        removed = [
            m.id
            for m in self.list_models()
            if exceeds_query_cost_limit(m, max_cost_per_query_usd) and self.delete_model(m.id)
        ]
        if not removed:
            return []
        self.add_excluded_ids(
            model_ids=removed,
            model_reasons={mid: "too_expensive" for mid in removed},
        )
        drop_set = set(removed)
        for seq in self.list_sequences().values():
            new_m = [mid for mid in seq.model_sequence if mid not in drop_set]
            new_pm = [mid for mid in seq.paid_model_sequence if mid not in drop_set]
            new_s1 = [mid for mid in seq.slot1_model_sequence if mid not in drop_set]
            new_s2 = [mid for mid in seq.slot2_model_sequence if mid not in drop_set]
            new_mg = [mid for mid in seq.merge_model_sequence if mid not in drop_set]
            if (
                new_m != seq.model_sequence
                or new_pm != seq.paid_model_sequence
                or new_s1 != seq.slot1_model_sequence
                or new_s2 != seq.slot2_model_sequence
                or new_mg != seq.merge_model_sequence
            ):
                self.upsert_sequence(
                    seq.model_copy(
                        update={
                            "model_sequence": new_m,
                            "paid_model_sequence": new_pm,
                            "slot1_model_sequence": new_s1,
                            "slot2_model_sequence": new_s2,
                            "merge_model_sequence": new_mg,
                        }
                    )
                )
        refreshed = optimize_tier_sequences(
            self.list_models(),
            self.list_tools(),
            self.list_sequences(),
            force_overwrite=False,
            usage_state=self.load_usage_quotas(),
        )
        for seq in refreshed.values():
            if not seq.manual_override:
                self.upsert_sequence(seq)
        return removed

    def list_tools(self, enabled_only: bool = False) -> list[ToolSpec]:
        res = self._executor.execute("SELECT payload_json FROM brain_tools ORDER BY id ASC")
        items = [ToolSpec.model_validate_json(str(r["payload_json"])) for r in res.rows]
        return [t for t in items if t.enabled] if enabled_only else items

    def get_tool(self, tool_id: str) -> ToolSpec | None:
        clean_id = validate_identifier(tool_id, "Tool-ID")
        res = self._executor.execute("SELECT payload_json FROM brain_tools WHERE id = ?", (clean_id,))
        return ToolSpec.model_validate_json(str(res.rows[0]["payload_json"])) if res.rows else None

    def upsert_tool(self, spec: ToolSpec) -> ToolSpec:
        clean_id = validate_identifier(spec.id, "Tool-ID")
        normalized = spec.model_copy(update={"id": clean_id})
        self._executor.execute(
            """
            INSERT INTO brain_tools (id, payload_json, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET payload_json = excluded.payload_json, updated_at = excluded.updated_at
            """,
            (clean_id, normalized.model_dump_json(), _utc_now_iso()),
        )
        return normalized

    def upsert_tools_batch(self, specs: list[ToolSpec]) -> None:
        if not specs:
            return
        now = _utc_now_iso()
        sql = """
            INSERT INTO brain_tools (id, payload_json, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET payload_json = excluded.payload_json, updated_at = excluded.updated_at
        """
        stmts = []
        for spec in specs:
            clean_id = validate_identifier(spec.id, "Tool-ID")
            normalized = spec.model_copy(update={"id": clean_id})
            stmts.append((sql, (clean_id, normalized.model_dump_json(), now)))
        self._executor.execute_batch(stmts)

    def delete_tool(self, tool_id: str) -> bool:
        clean_id = validate_identifier(tool_id, "Tool-ID")
        res = self._executor.execute("DELETE FROM brain_tools WHERE id = ?", (clean_id,))
        return res.affected_rows > 0

    def list_sequences(self) -> dict[BrainTier, TierSequenceConfig]:
        res = self._executor.execute("SELECT tier, payload_json FROM brain_sequences")
        defaults = build_default_sequences()
        valid_tiers = {t.value for t in BrainTier}
        for row in res.rows:
            raw_tier = str(row["tier"]).strip().lower()
            if raw_tier not in valid_tiers:
                continue
            tier = BrainTier(raw_tier)
            defaults[tier] = TierSequenceConfig.model_validate_json(str(row["payload_json"]))
        return defaults

    def get_sequence(self, tier: BrainTier | str) -> TierSequenceConfig:
        target = normalize_brain_tier(tier)
        res = self._executor.execute("SELECT payload_json FROM brain_sequences WHERE tier = ?", (target.value,))
        if res.rows:
            return TierSequenceConfig.model_validate_json(str(res.rows[0]["payload_json"]))
        return build_default_sequences()[target]

    def upsert_sequence(self, config: TierSequenceConfig) -> TierSequenceConfig:
        now = _utc_now_iso()
        updated = config.model_copy(update={"updated_at": now})
        self._executor.execute(
            """
            INSERT INTO brain_sequences (tier, payload_json, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(tier) DO UPDATE SET payload_json = excluded.payload_json, updated_at = excluded.updated_at
            """,
            (updated.tier.value, updated.model_dump_json(), now),
        )
        return updated

    def save_benchmark_run(self, report: BenchmarkReport) -> None:
        self._executor.execute(
            """
            INSERT INTO brain_benchmark_runs (run_id, started_at, payload_json) VALUES (?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET started_at = excluded.started_at, payload_json = excluded.payload_json
            """,
            (report.run_id, report.started_at, report.model_dump_json()),
        )

    def get_latest_benchmark(self) -> BenchmarkReport | None:
        runs = self.list_benchmark_runs(limit=1)
        return runs[0] if runs else None

    def list_benchmark_runs(self, limit: int = 10) -> list[BenchmarkReport]:
        safe_limit = max(1, min(int(limit), 50))
        res = self._executor.execute(
            "SELECT payload_json FROM brain_benchmark_runs ORDER BY started_at DESC LIMIT ?",
            (safe_limit,),
        )
        return [BenchmarkReport.model_validate_json(str(r["payload_json"])) for r in res.rows]

    def upsert_encrypted_secret(self, env_name: str, encrypted_value: str) -> str:
        from ai_brain.secrets_vault import validate_secret_env_name

        clean_name = validate_secret_env_name(env_name)
        now = _utc_now_iso()
        self._executor.execute(
            """
            INSERT INTO brain_secrets (env_name, encrypted_value, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(env_name) DO UPDATE SET
                encrypted_value = excluded.encrypted_value,
                updated_at = excluded.updated_at
            """,
            (clean_name, encrypted_value, now),
        )
        return now

    def delete_encrypted_secret(self, env_name: str) -> bool:
        from ai_brain.secrets_vault import validate_secret_env_name

        clean_name = validate_secret_env_name(env_name)
        res = self._executor.execute("DELETE FROM brain_secrets WHERE env_name = ?", (clean_name,))
        return res.affected_rows > 0

    def list_secret_timestamps(self) -> dict[str, str]:
        res = self._executor.execute("SELECT env_name, updated_at FROM brain_secrets ORDER BY env_name ASC")
        return {str(r["env_name"]): str(r["updated_at"]) for r in res.rows}

    def load_decrypted_secrets(self, passphrase: str = "") -> dict[str, str]:
        from ai_brain.secrets_vault import decrypt_secret_value

        res = self._executor.execute("SELECT env_name, encrypted_value FROM brain_secrets")
        decrypted: dict[str, str] = {}
        for row in res.rows:
            val = decrypt_secret_value(str(row["encrypted_value"]), passphrase=passphrase)
            if val:
                decrypted[str(row["env_name"])] = val
        return decrypted

    def get_turso_connection_credentials(self) -> tuple[str, str]:
        """Liefert `(turso_url, turso_token)` falls Turso Cloud aktiv ist, sonst `('', '')`."""
        getter = getattr(self._executor, "_connection_credentials", None)
        return getter() if callable(getter) else ("", "")

    def upsert_fleet_client(self, token_hash: str, *, enabled: bool = True) -> str:
        from ai_brain.access import FLEET_CLIENT_ID

        now = _utc_now_iso()
        self._executor.execute(
            """
            INSERT INTO brain_app_clients (app_id, token_hash, enabled, created_at, last_used_at)
            VALUES (?, ?, ?, ?, '')
            ON CONFLICT(app_id) DO UPDATE SET
                token_hash = excluded.token_hash,
                enabled = excluded.enabled,
                created_at = excluded.created_at
            """,
            (FLEET_CLIENT_ID, token_hash, 1 if enabled else 0, now),
        )
        return now

    def set_fleet_client_enabled(self, enabled: bool) -> bool:
        from ai_brain.access import FLEET_CLIENT_ID

        res = self._executor.execute(
            "UPDATE brain_app_clients SET enabled = ? WHERE app_id = ?",
            (1 if enabled else 0, FLEET_CLIENT_ID),
        )
        return res.affected_rows > 0

    def revoke_fleet_client(self) -> bool:
        from ai_brain.access import FLEET_CLIENT_ID

        res = self._executor.execute("DELETE FROM brain_app_clients WHERE app_id = ?", (FLEET_CLIENT_ID,))
        return res.affected_rows > 0

    def get_fleet_client_record(self) -> dict[str, Any] | None:
        from ai_brain.access import FLEET_CLIENT_ID

        res = self._executor.execute(
            "SELECT app_id, token_hash, enabled, created_at, last_used_at FROM brain_app_clients WHERE app_id = ?",
            (FLEET_CLIENT_ID,),
        )
        if not res.rows:
            return None
        r = res.rows[0]
        return {
            "app_id": str(r["app_id"]),
            "token_hash": str(r["token_hash"]),
            "enabled": bool(int(r["enabled"])),
            "created_at": str(r["created_at"]),
            "last_used_at": str(r["last_used_at"]),
        }

    def touch_fleet_client_last_used(self) -> None:
        from ai_brain.access import FLEET_CLIENT_ID

        self._executor.execute(
            "UPDATE brain_app_clients SET last_used_at = ? WHERE app_id = ?",
            (_utc_now_iso(), FLEET_CLIENT_ID),
        )

    def load_usage_quotas(self) -> dict[str, dict[str, dict[str, Any]]]:
        """Lädt periodenbezogene Free-Kontingent-Zähler aus `brain_meta`."""
        return parse_usage_quotas(self.get_meta(USAGE_QUOTAS_META_KEY, "{}"))

    def reset_usage_quotas(self) -> None:
        """Setzt gespeicherte Verbrauchs-Zähler zurück."""
        self.set_meta(USAGE_QUOTAS_META_KEY, json.dumps({"tools": {}, "models": {}}))

    def load_app_policies(self) -> dict[str, AppBrainPolicy]:
        """Lädt gespeicherte Tier-/Budget-Optionen aller Apps aus `brain_meta`."""
        try:
            raw = json.loads(self.get_meta(APP_POLICIES_META_KEY, "{}") or "{}")
        except json.JSONDecodeError:
            return {}
        if not isinstance(raw, dict):
            return {}
        parsed: dict[str, AppBrainPolicy] = {}
        for key, val in raw.items():
            clean_key = str(key).strip().lower()
            if clean_key and isinstance(val, dict):
                try:
                    parsed[clean_key] = AppBrainPolicy.model_validate(val)
                except ValueError:
                    continue
        return parsed

    def get_app_policy(self, app_name: str) -> AppBrainPolicy:
        """Liefert die gespeicherte App-Policy (oder den kostenfreien Standard-Default)."""
        key = (app_name or "default").strip().lower()
        return self.load_app_policies().get(key) or default_app_policy(app_name)

    def save_app_policy(self, app_name: str, policy: AppBrainPolicy) -> AppBrainPolicy:
        """Speichert die Tier-/Budget-Optionen einer App dauerhaft in Turso/SQLite."""
        key = (app_name or "default").strip().lower()
        all_policies = self.load_app_policies()
        all_policies[key] = policy
        payload = {k: p.model_dump(mode="json") for k, p in sorted(all_policies.items())}
        self.set_meta(APP_POLICIES_META_KEY, json.dumps(payload))
        return policy

    @staticmethod
    def _parse_app_profiles_payload(raw_json: str) -> dict[str, AppProfileSpec]:
        try:
            raw = json.loads(raw_json or "{}")
        except json.JSONDecodeError as exc:
            logger.debug("Skipping malformed app_profiles payload: %s", exc)
            return {}
        if not isinstance(raw, dict):
            return {}
        parsed: dict[str, AppProfileSpec] = {}
        for key, val in raw.items():
            clean_key = str(key).strip().lower()
            if clean_key and isinstance(val, dict):
                try:
                    parsed[clean_key] = AppProfileSpec.model_validate(val)
                except ValueError as exc:
                    logger.debug("Skipping invalid app profile '%s': %s", clean_key, exc)
        return parsed

    def _load_app_profiles_map(self) -> dict[str, AppProfileSpec]:
        return self._parse_app_profiles_payload(self.get_meta(APP_PROFILES_META_KEY, "{}"))

    def load_app_profiles(self) -> list[AppProfileSpec]:
        """Loads all registered app profiles sorted by display name."""
        return sorted(
            self._load_app_profiles_map().values(),
            key=lambda p: (p.display_name or p.app_id).strip().lower(),
        )

    def get_app_profile(self, app_id: str) -> AppProfileSpec | None:
        """Returns a registered app profile by normalized app_id, or None."""
        key = (app_id or "").strip().lower()
        if not key:
            return None
        return self._load_app_profiles_map().get(key)

    def save_app_profile(self, profile: AppProfileSpec) -> AppProfileSpec:
        """Persists an app profile into brain_meta."""
        key = (profile.app_id or "").strip().lower()
        normalized = profile.model_copy(update={"app_id": key})
        all_profiles = self._load_app_profiles_map()
        all_profiles[key] = normalized
        payload = {k: p.model_dump(mode="json") for k, p in sorted(all_profiles.items())}
        self.set_meta(APP_PROFILES_META_KEY, json.dumps(payload))
        return normalized

    def delete_app_profile(self, app_id: str) -> bool:
        """Deletes a registered app profile by app_id."""
        key = (app_id or "").strip().lower()
        all_profiles = self._load_app_profiles_map()
        if key not in all_profiles:
            return False
        del all_profiles[key]
        payload = {k: p.model_dump(mode="json") for k, p in sorted(all_profiles.items())}
        self.set_meta(APP_PROFILES_META_KEY, json.dumps(payload))
        return True

    def get_latest_brain_version(self) -> str:
        """Returns the latest known AI-Brain version recorded by the dashboard."""
        return self.get_meta(LATEST_VERSION_META_KEY, "").strip()

    def publish_latest_brain_version(self, version: str) -> str:
        """Updates latest_brain_version_v1 if candidate is strictly newer (never downgrades)."""
        clean = (version or "").strip()
        stored = self.get_latest_brain_version()
        if is_version_newer(clean, stored):
            self.set_meta(LATEST_VERSION_META_KEY, clean)
            return clean
        return stored or clean

    @staticmethod
    def _retention_cutoff_iso(retention_days: int = ACCESS_LOG_RETENTION_DAYS) -> str:
        safe_days = max(1, int(retention_days))
        cutoff = datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=safe_days)
        return cutoff.isoformat(timespec="seconds")

    def prune_expired_access_logs(self, *, retention_days: int = ACCESS_LOG_RETENTION_DAYS) -> int:
        """Entfernt automatisch alle Zugriffs-Logs, die älter als `retention_days` (Standard: 90 Tage) sind."""
        cutoff_iso = self._retention_cutoff_iso(retention_days)
        try:
            res = self._executor.execute("DELETE FROM brain_access_logs WHERE created_at < ?", (cutoff_iso,))
            return res.affected_rows
        except BrainStorageError as exc:
            msg = str(exc).lower()
            if "no such table" in msg or "no such column" in msg:
                self._init_schema()
                return 0
            raise

    def append_access_log(
        self,
        entry: BrainAccessLogEntry,
        *,
        max_entries: int = MAX_ACCESS_LOG_ENTRIES,
        retention_days: int = ACCESS_LOG_RETENTION_DAYS,
    ) -> None:
        """Speichert einen Zugriffs-Log-Eintrag, löscht automatisch Einträge >90 Tage und kappt auf `max_entries`."""
        limit = max(20, min(int(max_entries), MAX_ACCESS_LOG_ENTRIES))
        cutoff_iso = self._retention_cutoff_iso(retention_days)
        stmts = [
            (
                """
                INSERT INTO brain_access_logs (
                    id, created_at, caller_app, environment, action, tier,
                    budget_mode, status, latency_ms, model_used, tools_used,
                    result_count, input_tokens, output_tokens, estimated_cost_usd, summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.id,
                    entry.created_at,
                    entry.caller_app,
                    entry.environment,
                    entry.action,
                    entry.tier,
                    entry.budget_mode,
                    entry.status,
                    entry.latency_ms,
                    entry.model_used,
                    ", ".join(entry.tools_used),
                    entry.result_count,
                    entry.input_tokens,
                    entry.output_tokens,
                    entry.estimated_cost_usd,
                    entry.summary,
                ),
            ),
            (
                "DELETE FROM brain_access_logs WHERE created_at < ?",
                (cutoff_iso,),
            ),
            (
                """
                DELETE FROM brain_access_logs
                WHERE id NOT IN (
                    SELECT id FROM brain_access_logs ORDER BY created_at DESC, rowid DESC, id DESC LIMIT ?
                )
                """,
                (limit,),
            ),
        ]
        try:
            self._executor.execute_batch(stmts)
        except BrainStorageError as exc:
            msg = str(exc).lower()
            if "no such table" not in msg and "no such column" not in msg:
                raise
            self._init_schema()
            self._executor.execute_batch(stmts)

    def list_access_logs(
        self,
        *,
        limit: int = 200,
        caller_app: str = "",
        status: str = "",
    ) -> list[BrainAccessLogEntry]:
        """Liefert die neuesten Zugriffs-Logs innerhalb der 90-Tage-Frist (optional gefiltert)."""
        safe_limit = max(1, min(int(limit), MAX_ACCESS_LOG_ENTRIES))
        clean_caller = caller_app.strip()
        clean_status = status.strip()
        cutoff_iso = self._retention_cutoff_iso(ACCESS_LOG_RETENTION_DAYS)
        sql = (
            "SELECT id, created_at, caller_app, environment, action, tier, "
            "budget_mode, status, latency_ms, model_used, tools_used, result_count, "
            "input_tokens, output_tokens, estimated_cost_usd, summary "
            "FROM brain_access_logs "
            "WHERE created_at >= ? AND (? = '' OR caller_app = ?) AND (? = '' OR status = ?) "
            "ORDER BY created_at DESC, rowid DESC, id DESC LIMIT ?"
        )
        params = (cutoff_iso, clean_caller, clean_caller, clean_status, clean_status, safe_limit)
        try:
            res = self._executor.execute(sql, params)
        except BrainStorageError as exc:
            msg = str(exc).lower()
            if "no such table" not in msg and "no such column" not in msg:
                raise
            self._init_schema()
            res = self._executor.execute(sql, params)
        return [_row_to_access_log(r) for r in res.rows]

    def clear_access_logs(self) -> int:
        """Löscht alle gespeicherten Zugriffs-Logs aus der Brain-Datenbank."""
        try:
            res = self._executor.execute("DELETE FROM brain_access_logs")
            return res.affected_rows
        except BrainStorageError as exc:
            if "no such table" not in str(exc).lower():
                raise
            self._init_schema()
            return 0

    def get_paid_budget_policy(self) -> PaidBudgetPolicy:
        """Lädt die globale Paid-Steuerung & monatliche Budgetgrenze aus `brain_meta`."""
        raw = self.get_meta(PAID_BUDGET_POLICY_META_KEY, "")
        if not raw:
            return PaidBudgetPolicy()
        try:
            return PaidBudgetPolicy.model_validate_json(raw)
        except Exception:  # noqa: BLE001
            return PaidBudgetPolicy()

    def save_paid_budget_policy(self, policy: PaidBudgetPolicy) -> PaidBudgetPolicy:
        """Speichert die globale Paid-Steuerung & monatliche Budgetgrenze dauerhaft."""
        updated = policy.model_copy(update={"updated_at": _utc_now_iso()})
        self.set_meta(PAID_BUDGET_POLICY_META_KEY, updated.model_dump_json())
        return updated

    def record_usage_events(
        self,
        *,
        caller_app: str,
        tier: str,
        action: str,
        events: Sequence[UsageEvent],
        now: datetime.datetime | None = None,
    ) -> None:
        """Aggregiert Einzel-Events tagesaktuell und atomar in `brain_usage_daily`."""
        if not events:
            return
        ts = now or datetime.datetime.now(datetime.UTC)
        usage_date = ts.strftime("%Y-%m-%d")
        now_iso = ts.isoformat(timespec="seconds")
        clean_app = (caller_app or "Fleet-App").strip()[:40] or "Fleet-App"
        clean_tier = (tier or "").strip()[:16]
        clean_action = (action or "unknown").strip()[:32] or "unknown"

        grouped: dict[tuple[str, str, str, str, str, str, str], list[int | float]] = {}
        for ev in events:
            b_kind = "paid" if ev.is_paid else "free"
            key = (
                usage_date,
                clean_app,
                (ev.provider or "unknown")[:32],
                (ev.model_id or "unknown")[:80],
                clean_tier,
                clean_action,
                b_kind,
            )
            bucket = grouped.setdefault(key, [0, 0, 0, 0, 0.0])
            bucket[0] = int(bucket[0]) + 1
            bucket[1] = int(bucket[1]) + max(0, int(ev.input_tokens))
            bucket[2] = int(bucket[2]) + max(0, int(ev.output_tokens))
            bucket[3] = int(bucket[3]) + max(0, int(ev.thought_tokens))
            bucket[4] = float(bucket[4]) + (max(0.0, float(ev.cost_usd)) if ev.is_paid else 0.0)

        sql = """
            INSERT INTO brain_usage_daily (
                usage_date, caller_app, provider, model_id, tier, action, budget_kind,
                call_count, input_tokens, output_tokens, thought_tokens, estimated_cost_usd, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(usage_date, caller_app, provider, model_id, tier, action, budget_kind)
            DO UPDATE SET
                call_count = brain_usage_daily.call_count + excluded.call_count,
                input_tokens = brain_usage_daily.input_tokens + excluded.input_tokens,
                output_tokens = brain_usage_daily.output_tokens + excluded.output_tokens,
                thought_tokens = brain_usage_daily.thought_tokens + excluded.thought_tokens,
                estimated_cost_usd = brain_usage_daily.estimated_cost_usd + excluded.estimated_cost_usd,
                updated_at = excluded.updated_at
        """
        stmts = [
            (
                sql,
                (
                    *key,
                    int(vals[0]),
                    int(vals[1]),
                    int(vals[2]),
                    int(vals[3]),
                    round(float(vals[4]), 6),
                    now_iso,
                ),
            )
            for key, vals in grouped.items()
        ]
        try:
            self._executor.execute_batch(stmts)
        except BrainStorageError as exc:
            if "no such table" not in str(exc).lower():
                raise
            self._init_schema()
            self._executor.execute_batch(stmts)

    def list_usage_daily(
        self,
        *,
        days: int | None = None,
        budget_kind: str = "",
        limit: int = 2000,
    ) -> list[PaidUsageRow]:
        """Liefert tagesbasierte Verbrauchs-Rollups (optional nach Zeitraum und Free/Paid gefiltert)."""
        safe_limit = max(1, min(int(limit), 5000))
        clean_kind = budget_kind.strip().lower()
        cutoff_date = ""
        if days is not None and days > 0:
            cutoff_date = (datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=int(days) - 1)).strftime(
                "%Y-%m-%d"
            )
        sql = (
            "SELECT usage_date, caller_app, provider, model_id, tier, action, budget_kind, "
            "call_count, input_tokens, output_tokens, thought_tokens, estimated_cost_usd "
            "FROM brain_usage_daily "
            "WHERE (? = '' OR usage_date >= ?) AND (? = '' OR budget_kind = ?) "
            "ORDER BY usage_date DESC, estimated_cost_usd DESC LIMIT ?"
        )
        params = (cutoff_date, cutoff_date, clean_kind, clean_kind, safe_limit)
        try:
            res = self._executor.execute(sql, params)
        except BrainStorageError as exc:
            if "no such table" not in str(exc).lower():
                raise
            self._init_schema()
            return []
        return [_row_to_usage_daily(r) for r in res.rows]

    def get_paid_spend_totals(
        self, *, now: datetime.datetime | None = None
    ) -> tuple[float, float, float, float]:
        """Liefert `(today_usd, month_usd, last_30d_usd, total_usd)` für alle Paid-Calls."""
        rows = self.list_usage_daily(budget_kind="paid", limit=5000)
        return compute_paid_spend_totals(rows, now=now)

    def save_basic_check_report(self, report: BasicCheckReport) -> None:
        """Speichert das jüngste Ergebnis des automatischen Basic-Checks in `brain_meta`."""
        self.set_meta(LATEST_BASIC_CHECK_META_KEY, report.model_dump_json())

    def get_latest_basic_check(self) -> BasicCheckReport | None:
        """Lädt das jüngste Ergebnis des automatischen Basic-Checks (falls vorhanden)."""
        raw = self.get_meta(LATEST_BASIC_CHECK_META_KEY, "")
        if not raw:
            return None
        try:
            return BasicCheckReport.model_validate_json(raw)
        except Exception:  # noqa: BLE001
            return None

    def load_dashboard_state(self) -> BrainDashboardState:
        """Lädt Modelle, Tools, Sequenzen, Benchmark, Basic-Check, Secrets, Kontingente, Flotten-Key & Logs in einem Batch."""
        from ai_brain.access import FLEET_CLIENT_ID

        cutoff_iso = self._retention_cutoff_iso(ACCESS_LOG_RETENTION_DAYS)
        stmts = [
            ("SELECT payload_json FROM brain_models ORDER BY id ASC", ()),
            ("SELECT payload_json FROM brain_tools ORDER BY id ASC", ()),
            ("SELECT tier, payload_json FROM brain_sequences", ()),
            ("SELECT payload_json FROM brain_benchmark_runs ORDER BY started_at DESC LIMIT 1", ()),
            ("SELECT env_name, updated_at FROM brain_secrets ORDER BY env_name ASC", ()),
            (
                "SELECT key, value FROM brain_meta WHERE key IN (?, ?, ?, ?, ?, ?, ?)",
                (
                    "excluded_ids",
                    "excluded_reasons",
                    USAGE_QUOTAS_META_KEY,
                    LATEST_BASIC_CHECK_META_KEY,
                    PAID_BUDGET_POLICY_META_KEY,
                    APP_PROFILES_META_KEY,
                    LATEST_VERSION_META_KEY,
                ),
            ),
            ("SELECT app_id, token_hash, enabled, created_at, last_used_at FROM brain_app_clients WHERE app_id = ?", (FLEET_CLIENT_ID,)),
            (
                "SELECT id, created_at, caller_app, environment, action, tier, "
                "budget_mode, status, latency_ms, model_used, tools_used, result_count, "
                "input_tokens, output_tokens, estimated_cost_usd, summary "
                "FROM brain_access_logs WHERE created_at >= ? ORDER BY created_at DESC, rowid DESC, id DESC LIMIT 500",
                (cutoff_iso,),
            ),
            (
                "SELECT usage_date, caller_app, provider, model_id, tier, action, budget_kind, "
                "call_count, input_tokens, output_tokens, thought_tokens, estimated_cost_usd "
                "FROM brain_usage_daily ORDER BY usage_date DESC, estimated_cost_usd DESC LIMIT 2000",
                (),
            ),
        ]
        try:
            res_m, res_t, res_s, res_b, res_sec, res_meta, res_fleet, res_logs, res_usage = self._executor.execute_batch(stmts)
        except BrainStorageError as exc:
            msg = str(exc).lower()
            if "no such table" not in msg and "no such column" not in msg:
                raise
            if self._cache_key:
                with _INITIALIZED_LOCK:
                    _INITIALIZED_BACKENDS.discard(self._cache_key)
            self._init_schema()
            self.ensure_seeded()
            if self._cache_key:
                with _INITIALIZED_LOCK:
                    _INITIALIZED_BACKENDS.add(self._cache_key)
            res_m, res_t, res_s, res_b, res_sec, res_meta, res_fleet, res_logs, res_usage = self._executor.execute_batch(stmts)

        models = [AIModelSpec.model_validate_json(str(r["payload_json"])) for r in res_m.rows]
        tools = [ToolSpec.model_validate_json(str(r["payload_json"])) for r in res_t.rows]
        seqs = build_default_sequences()
        valid_tiers = {t.value for t in BrainTier}
        for row in res_s.rows:
            raw_tier = str(row["tier"]).strip().lower()
            if raw_tier not in valid_tiers:
                continue
            seqs[BrainTier(raw_tier)] = TierSequenceConfig.model_validate_json(str(row["payload_json"]))
        latest = BenchmarkReport.model_validate_json(str(res_b.rows[0]["payload_json"])) if res_b.rows else None
        sec_ts = {str(r["env_name"]): str(r["updated_at"]) for r in res_sec.rows}
        meta_map = {str(r["key"]): str(r["value"]) for r in res_meta.rows}
        excl_m, _ = _parse_excluded_payload(meta_map.get("excluded_ids", "{}"))
        reasons_m, _ = _parse_reasons_payload(meta_map.get("excluded_reasons", "{}"))
        quotas = parse_usage_quotas(meta_map.get(USAGE_QUOTAS_META_KEY, "{}"))
        latest_basic: BasicCheckReport | None = None
        raw_basic = meta_map.get(LATEST_BASIC_CHECK_META_KEY, "")
        if raw_basic:
            try:
                latest_basic = BasicCheckReport.model_validate_json(raw_basic)
            except Exception:  # noqa: BLE001
                latest_basic = None
        paid_budget = PaidBudgetPolicy()
        raw_budget = meta_map.get(PAID_BUDGET_POLICY_META_KEY, "")
        if raw_budget:
            try:
                paid_budget = PaidBudgetPolicy.model_validate_json(raw_budget)
            except Exception:  # noqa: BLE001
                paid_budget = PaidBudgetPolicy()
        fleet_client: dict[str, Any] | None = None
        if res_fleet.rows:
            r = res_fleet.rows[0]
            fleet_client = {
                "app_id": str(r["app_id"]),
                "token_hash": str(r["token_hash"]),
                "enabled": bool(int(r["enabled"])),
                "created_at": str(r["created_at"]),
                "last_used_at": str(r["last_used_at"]),
            }
        access_logs = [_row_to_access_log(r) for r in res_logs.rows]
        usage_daily = [_row_to_usage_daily(r) for r in res_usage.rows]
        app_profiles = sorted(
            self._parse_app_profiles_payload(meta_map.get(APP_PROFILES_META_KEY, "{}")).values(),
            key=lambda p: (p.display_name or p.app_id).strip().lower(),
        )
        latest_brain_version = str(meta_map.get(LATEST_VERSION_META_KEY, "") or "").strip()
        return BrainDashboardState(
            models=models,
            tools=tools,
            sequences=seqs,
            latest_benchmark=latest,
            secret_timestamps=sec_ts,
            excluded_model_ids=tuple(sorted(excl_m)),
            excluded_model_reasons={mid: reasons_m[mid] for mid in excl_m if mid in reasons_m},
            usage_quotas=quotas,
            fleet_client=fleet_client,
            access_logs=access_logs,
            latest_basic_check=latest_basic,
            usage_daily=usage_daily,
            paid_budget_policy=paid_budget,
            app_profiles=app_profiles,
            latest_brain_version=latest_brain_version,
        )

    def close(self) -> None:
        self._executor.close()


def create_brain_repository(
    turso_url: str = "",
    turso_auth_token: str = "",
    sqlite_path: str | Path = "data/ai_brain.db",
    base_dir: Path | None = None,
    seed_defaults: bool = True,
) -> BrainRepository:
    """Erstellt ein Brain-Repository mit Turso Cloud oder lokalem SQLite-Fallback."""
    clean_url = (turso_url or "").strip()
    clean_tok = (turso_auth_token or "").strip()
    if clean_url and clean_tok:
        executor: BrainSqlExecutor = TursoBrainExecutor(clean_url, clean_tok)
    else:
        executor = SqliteBrainExecutor(sqlite_path, base_dir=base_dir)
    return BrainRepository(executor=executor, seed_defaults=seed_defaults)

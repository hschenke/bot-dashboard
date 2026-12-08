"""Einheitliches Dashboard-Repository für Check-Protokolle auf SQLite & Turso."""

from __future__ import annotations

import json
import logging
import threading
import uuid
from datetime import UTC, datetime

from src.config.constants import (
    DEFAULT_TURSO_STORAGE_LIMIT_MB,
    DEFAULT_TURSO_STORAGE_WARN_PCT,
    MAX_CHECK_LOG_HISTORY,
)
from src.config.settings import PROJECT_ROOT, AppSettings
from src.domain.exceptions import StorageError
from src.domain.models import (
    AppFleetSnapshot,
    DbStorageLimitPolicy,
    FleetCheckLog,
    StorageAlertDispatchState,
)
from src.security.sanitization import resolve_safe_sqlite_path
from src.storage.executor import SqlExecutor, StatementResult
from src.storage.schema import DDL_STATEMENTS
from src.storage.sqlite_executor import SqliteExecutor
from src.storage.turso_executor import TursoExecutor

logger = logging.getLogger(__name__)
_INITIALIZED_BACKENDS: set[str] = set()
_INIT_LOCK = threading.Lock()
_STORAGE_POLICY_SETTING_KEY = "turso_storage_limit_policy"
_STORAGE_ALERT_STATE_KEY = "turso_storage_alert_state"
_AI_BUDGET_ALERT_STATE_KEY = "ai_budget_alert_state"


def _sanitize_email_value(raw: object) -> str:
    clean = str(raw or "").replace("\r", "").replace("\n", "").strip()
    return clean[:254]


def _normalize_storage_limit_policy(
    limit_mb: object,
    warning_threshold_pct: object,
    warnings_enabled: object,
    email_enabled: object = False,
    alert_email: object = "",
) -> DbStorageLimitPolicy:
    try:
        parsed_mb = float(limit_mb) if limit_mb is not None else DEFAULT_TURSO_STORAGE_LIMIT_MB
    except (TypeError, ValueError):
        parsed_mb = DEFAULT_TURSO_STORAGE_LIMIT_MB
    try:
        parsed_pct = (
            int(warning_threshold_pct)
            if warning_threshold_pct is not None
            else DEFAULT_TURSO_STORAGE_WARN_PCT
        )
    except (TypeError, ValueError):
        parsed_pct = DEFAULT_TURSO_STORAGE_WARN_PCT
    return DbStorageLimitPolicy(
        limit_mb=max(0.0, min(100000.0, parsed_mb)),
        warning_threshold_pct=max(10, min(100, parsed_pct)),
        warnings_enabled=bool(warnings_enabled),
        email_enabled=bool(email_enabled),
        alert_email=_sanitize_email_value(alert_email),
    )


def utc_now_iso() -> str:
    """Aktueller UTC-Zeitstempel im ISO-8601-Format."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


class SqlDashboardRepository:
    """Speichert und lädt historische Flotten-Checks mit 100 % parametrisierten Queries."""

    def __init__(self, executor: SqlExecutor) -> None:
        self._executor = executor
        self._cache_key = (
            f"turso:{executor._pipeline_url}"  # noqa: SLF001
            if isinstance(executor, TursoExecutor)
            else ""
        )
        already_ready = False
        if self._cache_key:
            with _INIT_LOCK:
                already_ready = self._cache_key in _INITIALIZED_BACKENDS
        if not already_ready:
            self.init_schema()
            if self._cache_key:
                with _INIT_LOCK:
                    _INITIALIZED_BACKENDS.add(self._cache_key)

    @property
    def backend_name(self) -> str:
        return self._executor.backend_name

    def init_schema(self) -> None:
        self._executor.execute_batch([(ddl, ()) for ddl in DDL_STATEMENTS])

    def _run_with_schema_recovery(
        self, sql: str, params: tuple[object, ...]
    ) -> StatementResult:
        try:
            return self._executor.execute(sql, params)
        except StorageError as exc:
            if "no such table" not in str(exc).lower():
                raise
            if self._cache_key:
                with _INIT_LOCK:
                    _INITIALIZED_BACKENDS.discard(self._cache_key)
            self.init_schema()
            if self._cache_key:
                with _INIT_LOCK:
                    _INITIALIZED_BACKENDS.add(self._cache_key)
            return self._executor.execute(sql, params)

    def record_snapshot(self, snapshot: AppFleetSnapshot) -> FleetCheckLog:
        """Speichert einen neuen Prüflauf für eine überwachte App."""
        entry = FleetCheckLog(
            id=uuid.uuid4().hex[:12],
            app_id=str(snapshot.spec.app_id),
            overall_status=snapshot.overall_status.value,
            url_status=snapshot.url_check.status.value,
            url_latency_ms=snapshot.url_check.latency_ms,
            workflow_state=snapshot.workflow_check.state.value,
            db_status=snapshot.db_check.status.value,
            db_total_rows=snapshot.db_check.total_rows,
            summary_text=(
                f"URL: {snapshot.url_check.message} | "
                f"Worker: {snapshot.workflow_check.message} | "
                f"DB: {snapshot.db_check.message}"
            )[:400],
            created_at=snapshot.checked_at or utc_now_iso(),
        )
        self._run_with_schema_recovery(
            """
            INSERT INTO fleet_check_logs (
                id, app_id, overall_status, url_status, url_latency_ms,
                workflow_state, db_status, db_total_rows, summary_text, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry.id,
                entry.app_id,
                entry.overall_status,
                entry.url_status,
                entry.url_latency_ms,
                entry.workflow_state,
                entry.db_status,
                entry.db_total_rows,
                entry.summary_text,
                entry.created_at,
            ),
        )
        return entry

    def list_recent_logs(
        self,
        app_id: str | None = None,
        limit: int = MAX_CHECK_LOG_HISTORY,
    ) -> list[FleetCheckLog]:
        """Lädt die jüngsten Prüfprotokolle optional gefiltert nach `app_id`."""
        safe_limit = max(1, min(200, int(limit)))
        if app_id:
            res = self._run_with_schema_recovery(
                """
                SELECT * FROM fleet_check_logs
                WHERE app_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (app_id.strip(), safe_limit),
            )
        else:
            res = self._run_with_schema_recovery(
                """
                SELECT * FROM fleet_check_logs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (safe_limit,),
            )
        return [
            FleetCheckLog(
                id=str(row.get("id", "")),
                app_id=str(row.get("app_id", "")),
                overall_status=str(row.get("overall_status", "")),
                url_status=str(row.get("url_status", "")),
                url_latency_ms=int(row.get("url_latency_ms", 0) or 0),
                workflow_state=str(row.get("workflow_state", "")),
                db_status=str(row.get("db_status", "")),
                db_total_rows=int(row.get("db_total_rows", 0) or 0),
                summary_text=str(row.get("summary_text", "")),
                created_at=str(row.get("created_at", "")),
            )
            for row in res.rows
        ]

    def _get_json_setting(self, setting_key: str) -> dict[str, object]:
        res = self._run_with_schema_recovery(
            "SELECT setting_value FROM dashboard_settings WHERE setting_key = ?",
            (setting_key,),
        )
        if not res.rows:
            return {}
        raw_json = str(res.rows[0].get("setting_value", "") or "").strip()
        if not raw_json:
            return {}
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError:
            return {}
        return payload if isinstance(payload, dict) else {}

    def _set_json_setting(self, setting_key: str, payload: dict[str, object]) -> None:
        self._run_with_schema_recovery(
            """
            INSERT INTO dashboard_settings (setting_key, setting_value)
            VALUES (?, ?)
            ON CONFLICT(setting_key) DO UPDATE SET setting_value = excluded.setting_value
            """,
            (setting_key, json.dumps(payload)),
        )

    def get_storage_limit_policy(self) -> DbStorageLimitPolicy:
        """Lädt die konfigurierte Turso-Speicherlimit-Regel (mit sicheren Defaults)."""
        payload = self._get_json_setting(_STORAGE_POLICY_SETTING_KEY)
        if not payload:
            return DbStorageLimitPolicy()
        return _normalize_storage_limit_policy(
            payload.get("limit_mb", DEFAULT_TURSO_STORAGE_LIMIT_MB),
            payload.get("warning_threshold_pct", DEFAULT_TURSO_STORAGE_WARN_PCT),
            payload.get("warnings_enabled", True),
            payload.get("email_enabled", False),
            payload.get("alert_email", ""),
        )

    def set_storage_limit_policy(self, policy: DbStorageLimitPolicy) -> DbStorageLimitPolicy:
        """Speichert die Turso-Speicherlimit-Regel parametrisiert in `dashboard_settings`."""
        normalized = _normalize_storage_limit_policy(
            policy.limit_mb,
            policy.warning_threshold_pct,
            policy.warnings_enabled,
            policy.email_enabled,
            policy.alert_email,
        )
        self._set_json_setting(
            _STORAGE_POLICY_SETTING_KEY,
            {
                "limit_mb": normalized.limit_mb,
                "warning_threshold_pct": normalized.warning_threshold_pct,
                "warnings_enabled": normalized.warnings_enabled,
                "email_enabled": normalized.email_enabled,
                "alert_email": normalized.alert_email,
            },
        )
        return normalized

    def _get_alert_state(self, setting_key: str) -> StorageAlertDispatchState:
        payload = self._get_json_setting(setting_key)
        if not payload:
            return StorageAlertDispatchState()
        return StorageAlertDispatchState(
            last_sent_at=str(payload.get("last_sent_at", "") or "").strip(),
            last_level=str(payload.get("last_level", "") or "").strip().lower(),
        )

    def _set_alert_state(self, setting_key: str, state: StorageAlertDispatchState) -> None:
        self._set_json_setting(
            setting_key,
            {
                "last_sent_at": (state.last_sent_at or "").strip(),
                "last_level": (state.last_level or "").strip().lower(),
            },
        )

    def get_storage_alert_state(self) -> StorageAlertDispatchState:
        """Lädt den zuletzt gespeicherten E-Mail-Warnzustand für Turso-Speicherlimits."""
        return self._get_alert_state(_STORAGE_ALERT_STATE_KEY)

    def set_storage_alert_state(self, state: StorageAlertDispatchState) -> None:
        """Speichert Zeitstempel & Warnstufe des letzten Turso-E-Mail-Versands."""
        self._set_alert_state(_STORAGE_ALERT_STATE_KEY, state)

    def get_ai_budget_alert_state(self) -> StorageAlertDispatchState:
        """Lädt den zuletzt gespeicherten E-Mail-Warnzustand für AI-Budgetlimits."""
        return self._get_alert_state(_AI_BUDGET_ALERT_STATE_KEY)

    def set_ai_budget_alert_state(self, state: StorageAlertDispatchState) -> None:
        """Speichert Zeitstempel & Warnstufe des letzten AI-Budget-E-Mail-Versands."""
        self._set_alert_state(_AI_BUDGET_ALERT_STATE_KEY, state)

    def close(self) -> None:
        self._executor.close()


def create_dashboard_repository(settings: AppSettings) -> SqlDashboardRepository:
    """Erstellt ein `SqlDashboardRepository` (Turso Cloud mit lokalem SQLite-Fallback)."""
    if settings.has_turso_configured:
        try:
            executor: SqlExecutor = TursoExecutor(
                database_url=settings.turso_url,
                auth_token=settings.turso_auth_token,
            )
            return SqlDashboardRepository(executor)
        except Exception as exc:
            logger.warning("Turso für Dashboard nicht erreichbar (%s) – nutze SQLite.", exc)

    if settings.sqlite_path == ":memory:":
        return SqlDashboardRepository(SqliteExecutor(":memory:"))

    safe_path = resolve_safe_sqlite_path(PROJECT_ROOT, settings.sqlite_path)
    return SqlDashboardRepository(SqliteExecutor(safe_path))

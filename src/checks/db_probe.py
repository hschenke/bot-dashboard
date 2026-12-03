"""Generischer Datenbank-Inspektor für beliebige App-Datenbanken (Turso Cloud & SQLite)."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

from src.checks.db_generic_inspector import (
    GenericDbInspectionDetails,
    discover_database_tables,
    inspect_generic_database_details,
)
from src.config.settings import PROJECT_ROOT
from src.domain.enums import HealthStatus
from src.domain.exceptions import StorageError, ValidationError
from src.domain.models import (
    DatabaseHealthSummary,
    DatabaseIssue,
    DatabaseTableMetric,
    ManagedAppSpec,
)
from src.security.sanitization import quote_sql_identifier, resolve_safe_sqlite_path
from src.storage.executor import SqlExecutor
from src.storage.sqlite_executor import SqliteExecutor
from src.storage.turso_executor import TursoExecutor


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _open_app_executor(spec: ManagedAppSpec, base_dir: Path) -> SqlExecutor:
    """Öffnet bevorzugt die Turso-Cloud-Datenbank einer App, sonst lokales Read-Only-SQLite."""
    if spec.has_turso_credentials:
        return TursoExecutor(database_url=spec.turso_url, auth_token=spec.turso_auth_token)

    if spec.local_sqlite_path:
        safe_sqlite = resolve_safe_sqlite_path(
            base_dir,
            spec.local_sqlite_path,
            allow_workspace_parent=True,
        )
        return SqliteExecutor(safe_sqlite, read_only=True)

    raise StorageError("Weder Turso-Zugangsdaten noch lokaler SQLite-Pfad konfiguriert.")


def _collect_table_metrics(executor: SqlExecutor) -> list[DatabaseTableMetric]:
    """Entdeckt alle Benutzertabellen dynamisch und zählt deren Zeilen fehlertolerant."""
    metrics: list[DatabaseTableMetric] = []
    for table_name in discover_database_tables(executor):
        q_table = quote_sql_identifier(table_name)
        try:
            res = executor.execute(f"SELECT COUNT(*) AS cnt FROM {q_table}")  # noqa: S608
            count = int(res.rows[0].get("cnt", 0) or 0) if res.rows else 0
            metrics.append(DatabaseTableMetric(table_name=table_name, row_count=count))
        except StorageError:
            metrics.append(DatabaseTableMetric(table_name=table_name, row_count=0))
    return metrics


def _collect_storage_bytes(executor: SqlExecutor) -> int:
    """Ermittelt den Datenbank-Speicherverbrauch in Bytes via `PRAGMA page_count` * `page_size`."""
    try:
        results = executor.execute_batch([("PRAGMA page_count", ()), ("PRAGMA page_size", ())])
        if len(results) < 2 or not results[0].rows or not results[1].rows:
            return 0
        page_count = int(next(iter(results[0].rows[0].values()), 0) or 0)
        page_size = int(next(iter(results[1].rows[0].values()), 0) or 0)
        return max(0, page_count * page_size)
    except (StorageError, ValueError, TypeError):
        return 0


def _format_db_status_message(
    total_rows: int,
    details: GenericDbInspectionDetails,
) -> str:
    if details.error_count <= 0:
        return f"Verbindung OK ({total_rows} Zeilen)"
    preview = details.issues[0].title if details.issues else "App-Daten"
    return (
        f"DB erreichbar ({total_rows} Zeilen) — "
        f"{details.error_count} Fehler in App-Daten ({preview})"
    )


class BotDatabaseInspector:
    """Inspiziert den Gesundheitszustand und die Inhalte angebundener App-Datenbanken generisch."""

    def __init__(self, base_dir: Path = PROJECT_ROOT) -> None:
        self._base_dir = base_dir

    def inspect_bot_database(
        self,
        spec: ManagedAppSpec,
        executor_override: SqlExecutor | None = None,
    ) -> DatabaseHealthSummary:
        """Prüft Tabellen, Zeilenanzahlen, Fehlerbefunde und jüngste Einträge einer App."""
        checked_at = _utc_now_iso()
        if executor_override is None and not spec.has_database_configured:
            return DatabaseHealthSummary(
                app_id=spec.app_id,
                backend_label="Keine DB angebunden",
                status=HealthStatus.UNKNOWN,
                latency_ms=0,
                message="Keine Datenbank konfiguriert.",
                checked_at=checked_at,
                is_configured=False,
            )

        start_ts = time.perf_counter()
        owns_executor = executor_override is None
        executor: SqlExecutor | None = executor_override

        try:
            if executor is None:
                executor = _open_app_executor(spec, self._base_dir)
            metrics = _collect_table_metrics(executor)
            details = inspect_generic_database_details(executor, metrics)
            storage_bytes = _collect_storage_bytes(executor)

            latency_ms = int((time.perf_counter() - start_ts) * 1000)
            total_rows = sum(m.row_count for m in metrics)
            status = HealthStatus.DEGRADED if details.error_count > 0 else HealthStatus.ONLINE
            msg = _format_db_status_message(total_rows, details)

            return DatabaseHealthSummary(
                app_id=spec.app_id,
                backend_label=executor.backend_name,
                status=status,
                latency_ms=latency_ms,
                table_metrics=tuple(metrics),
                recent_items=details.items,
                active_count=details.active_count,
                error_count=details.error_count,
                last_activity_at=details.last_activity,
                message=msg,
                checked_at=checked_at,
                issues=details.issues,
                is_configured=True,
                storage_bytes=storage_bytes,
            )
        except (StorageError, ValidationError) as exc:
            latency_ms = int((time.perf_counter() - start_ts) * 1000)
            err_issue = DatabaseIssue(
                source="DB-Verbindung",
                title=spec.title,
                status="Offline",
                detail=str(exc)[:220],
                timestamp=checked_at,
            )
            return DatabaseHealthSummary(
                app_id=spec.app_id,
                backend_label="Nicht verbunden",
                status=HealthStatus.OFFLINE,
                latency_ms=latency_ms,
                message=str(exc),
                checked_at=checked_at,
                issues=(err_issue,),
                is_configured=True,
            )
        finally:
            if owns_executor and executor is not None:
                executor.close()

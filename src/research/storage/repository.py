"""Repository and factory for the standalone Research Orchestrator Turso/SQLite database."""

from __future__ import annotations

import json
import logging
import threading
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from src.config.settings import PROJECT_ROOT
from src.research.constants import (
    DEFAULT_JOBS_LIST_LIMIT,
    DEFAULT_REPORTS_LIST_LIMIT,
    DEFAULT_STALE_JOB_MINUTES,
)
from src.research.domain_config import DomainConfig
from src.research.domain_loader import load_default_domain_config, merge_domain_config
from src.research.enums import JobPhase, JobStatus
from src.research.models import ProgressLogEntry, ResearchJob, ResearchReport, ResearchRequest
from src.research.settings import ResearchSettings
from src.research.storage.config_store import DEFAULT_CONFIG_KEY, DomainConfigStore
from src.research.storage.job_lifecycle_store import JobLifecycleStore
from src.research.storage.report_store import ReportStore
from src.research.storage.row_mapper import map_row_to_job, map_row_to_report
from src.research.storage.schema import MIGRATION_STATEMENTS, SCHEMA_STATEMENTS
from src.storage.executor import SqlExecutor
from src.storage.sqlite_executor import SqliteExecutor
from src.storage.turso_executor import TursoExecutor

logger = logging.getLogger(__name__)
_INITIALIZED_RESEARCH_BACKENDS: set[str] = set()
_RESEARCH_INIT_LOCK = threading.Lock()


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _parse_config_overrides(rows: Sequence[dict[str, object]]) -> dict[str, object]:
    if not rows:
        return {}
    raw = str(rows[0].get("config_json") or "{}")
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError as exc:
        logger.warning("Invalid JSON in app_domain_config: %s", exc)
        return {}


def _stale_cutoff_iso(stale_timeout_minutes: int) -> str:
    return (datetime.now(UTC) - timedelta(minutes=max(1, stale_timeout_minutes))).isoformat()


class SqlResearchRepository:
    """Parameterized SQL repository shared by both Turso Cloud and local SQLite."""

    def __init__(self, executor: SqlExecutor) -> None:
        self._executor = executor
        self._report_store = ReportStore(executor)
        self._lifecycle_store = JobLifecycleStore(executor)
        self._config_store = DomainConfigStore(executor)

    @property
    def backend_name(self) -> str:
        return self._executor.backend_name

    @property
    def cache_identity(self) -> str | None:
        val = getattr(self._executor, "cache_identity", None)
        return val if isinstance(val, str) and val else None

    @property
    def is_remote(self) -> bool:
        return bool(getattr(self._executor, "is_remote", False))

    def initialize_schema(self) -> None:
        identity = self.cache_identity
        if identity and identity.startswith("turso:"):
            with _RESEARCH_INIT_LOCK:
                if identity in _INITIALIZED_RESEARCH_BACKENDS:
                    return
        self._executor.execute_batch([(stmt, ()) for stmt in SCHEMA_STATEMENTS])
        for alter_sql in MIGRATION_STATEMENTS:
            try:
                self._executor.execute(alter_sql, ())
            except Exception as exc:
                logger.debug("Research migration skipped (%s): %s", alter_sql, exc)
        self.cleanup_stuck_cancellations()
        if identity and identity.startswith("turso:"):
            with _RESEARCH_INIT_LOCK:
                _INITIALIZED_RESEARCH_BACKENDS.add(identity)

    def create_job(self, request: ResearchRequest) -> ResearchJob:
        job_id = uuid.uuid4().hex[:12]
        now_iso = _utc_now_iso()
        initial_log = [
            ProgressLogEntry(
                timestamp_iso=now_iso,
                phase=JobPhase.QUEUED,
                message="Job created and queued.",
            ).model_dump()
        ]
        self._executor.execute(
            """
            INSERT INTO research_jobs (
                id, topic, focus_instructions, depth, report_format, language, notify_email,
                status, phase, progress_percent, status_message, progress_log_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                request.topic,
                request.focus_instructions,
                request.depth.value,
                request.report_format,
                request.language,
                request.notify_email,
                JobStatus.QUEUED.value,
                JobPhase.QUEUED.value,
                0,
                "Waiting for worker...",
                json.dumps(initial_log, ensure_ascii=False),
                now_iso,
            ),
        )
        created = self.get_job(job_id)
        if created is None:
            raise RuntimeError(f"Newly created research job '{job_id}' could not be read.")
        return created

    def get_job(self, job_id: str) -> ResearchJob | None:
        res = self._executor.execute(
            "SELECT * FROM research_jobs WHERE id = ? LIMIT 1",
            (job_id.strip(),),
        )
        return map_row_to_job(res.rows[0]) if res.rows else None

    def list_jobs(
        self,
        statuses: tuple[JobStatus, ...] | None = None,
        limit: int = DEFAULT_JOBS_LIST_LIMIT,
    ) -> list[ResearchJob]:
        safe_limit = max(1, min(limit, 200))
        if statuses:
            placeholders = ", ".join("?" for _ in statuses)
            sql = (
                f"SELECT * FROM research_jobs WHERE status IN ({placeholders}) "  # noqa: S608
                "ORDER BY created_at DESC LIMIT ?"
            )
            params: tuple[str | int, ...] = tuple(s.value for s in statuses) + (safe_limit,)
        else:
            sql = "SELECT * FROM research_jobs ORDER BY created_at DESC LIMIT ?"
            params = (safe_limit,)
        res = self._executor.execute(sql, params)
        return [map_row_to_job(row) for row in res.rows]

    def count_jobs(self, statuses: tuple[JobStatus, ...] | None = None) -> int:
        if statuses:
            placeholders = ", ".join("?" for _ in statuses)
            sql = f"SELECT COUNT(*) AS cnt FROM research_jobs WHERE status IN ({placeholders})"  # noqa: S608
            params: tuple[str, ...] = tuple(s.value for s in statuses)
        else:
            sql = "SELECT COUNT(*) AS cnt FROM research_jobs"
            params = ()
        res = self._executor.execute(sql, params)
        return int(res.rows[0].get("cnt") or 0) if res.rows else 0

    def find_claimable_job_ids(
        self,
        stale_timeout_minutes: int = DEFAULT_STALE_JOB_MINUTES,
        limit: int = 5,
    ) -> list[str]:
        cutoff = _stale_cutoff_iso(stale_timeout_minutes)
        res = self._executor.execute(
            """
            SELECT id FROM research_jobs
            WHERE cancel_requested = 0
              AND (
                  status = 'queued'
                  OR (status = 'running' AND (heartbeat_at IS NULL OR heartbeat_at < ?))
              )
            ORDER BY created_at ASC
            LIMIT ?
            """,
            (cutoff, max(1, limit)),
        )
        return [str(row["id"]) for row in res.rows]

    def claim_job(
        self,
        job_id: str,
        worker_id: str,
        stale_timeout_minutes: int = DEFAULT_STALE_JOB_MINUTES,
    ) -> bool:
        now_iso = _utc_now_iso()
        cutoff = _stale_cutoff_iso(stale_timeout_minutes)
        res = self._executor.execute(
            """
            UPDATE research_jobs
            SET status = 'running',
                worker_id = ?,
                started_at = COALESCE(started_at, ?),
                heartbeat_at = ?
            WHERE id = ?
              AND cancel_requested = 0
              AND (
                  status = 'queued'
                  OR (status = 'running' AND (heartbeat_at IS NULL OR heartbeat_at < ?))
              )
            """,
            (worker_id, now_iso, now_iso, job_id.strip(), cutoff),
        )
        return res.affected_rows == 1

    def update_progress(
        self,
        job_id: str,
        phase: JobPhase,
        progress_percent: int,
        message: str,
        live_status_override: str | None = None,
    ) -> None:
        self._lifecycle_store.append_progress_update(
            existing=self.get_job(job_id),
            job_id=job_id,
            phase=phase,
            progress_percent=progress_percent,
            message=message,
            live_status_override=live_status_override,
        )

    def update_live_action(
        self,
        job_id: str,
        action_message: str,
        progress_percent: int | None = None,
    ) -> None:
        self._lifecycle_store.update_live_action(job_id, action_message, progress_percent)

    def touch_heartbeat(self, job_id: str) -> None:
        self._executor.execute(
            "UPDATE research_jobs SET heartbeat_at = ? WHERE id = ? AND cancel_requested = 0 AND status = 'running'",
            (_utc_now_iso(), job_id.strip()),
        )

    def request_cancellation(self, job_id: str) -> bool:
        return self._lifecycle_store.cancel_immediately(self.get_job(job_id), job_id)

    def cleanup_stuck_cancellations(self) -> int:
        return self._lifecycle_store.cleanup_stuck_cancellations()

    def requeue_job(self, job_id: str) -> bool:
        return self._lifecycle_store.requeue_job(job_id)

    def is_cancellation_requested(self, job_id: str) -> bool:
        return self._lifecycle_store.is_cancellation_requested(job_id)

    def mark_job_completed(
        self,
        job_id: str,
        report: ResearchReport,
        status_note: str | None = None,
    ) -> None:
        self._report_store.persist_completed_report(job_id, report, status_note=status_note)

    def mark_job_email_sent(self, job_id: str) -> None:
        self._executor.execute(
            "UPDATE research_jobs SET email_sent = 1 WHERE id = ?",
            (job_id.strip(),),
        )

    def mark_job_failed(self, job_id: str, error_message: str) -> None:
        self._lifecycle_store.mark_failed(job_id, error_message)

    def mark_job_cancelled(self, job_id: str) -> None:
        self._lifecycle_store.mark_cancelled(job_id)

    def get_report(self, job_id: str) -> ResearchReport | None:
        return self._report_store.get_report(job_id)

    def get_report_costs(self, job_ids: Sequence[str]) -> dict[str, float]:
        return self._report_store.get_report_costs(job_ids)

    def get_report_model_counts(self, job_ids: Sequence[str]) -> dict[str, tuple[int, int]]:
        return self._report_store.get_report_model_counts(job_ids)

    def list_reports(
        self,
        search_query: str = "",
        limit: int = DEFAULT_REPORTS_LIST_LIMIT,
    ) -> list[ResearchReport]:
        return self._report_store.list_reports(search_query=search_query, limit=limit)

    def delete_job_and_report(self, job_id: str) -> bool:
        return self._report_store.delete_job_and_report(job_id)

    def delete_jobs_by_status(
        self,
        statuses: tuple[JobStatus, ...] = (JobStatus.CANCELLED, JobStatus.FAILED),
    ) -> int:
        return self._lifecycle_store.delete_by_statuses(statuses)

    def get_domain_config(self) -> DomainConfig:
        return self._config_store.load_domain_config()

    def has_custom_domain_config(self) -> bool:
        return self._config_store.has_custom_overrides()

    def save_domain_config(self, config: DomainConfig) -> DomainConfig:
        return self._config_store.save_domain_config(config)

    def reset_domain_config(self) -> DomainConfig:
        return self._config_store.reset_domain_config()

    def load_ui_snapshot(
        self,
        *,
        active_limit: int = 50,
        recent_limit: int = 10,
        reports_limit: int = 50,
    ) -> tuple[
        DomainConfig,
        bool,
        list[ResearchJob],
        list[ResearchJob],
        list[ResearchReport],
        dict[str, float],
        dict[str, tuple[int, int]],
    ]:
        """Loads jobs, reports, and domain config in a single batch HTTP round-trip."""
        safe_active = max(1, min(active_limit, 200))
        safe_recent = max(1, min(recent_limit, 200))
        safe_reports = max(1, min(reports_limit, 200))
        act_res, rec_res, rep_res, cfg_res = self._executor.execute_batch(
            [
                (
                    "SELECT * FROM research_jobs WHERE status IN ('running', 'queued') "
                    "ORDER BY created_at DESC LIMIT ?",
                    (safe_active,),
                ),
                (
                    "SELECT * FROM research_jobs WHERE status IN ('failed', 'cancelled', 'completed') "
                    "ORDER BY created_at DESC LIMIT ?",
                    (safe_recent,),
                ),
                (
                    "SELECT * FROM research_reports ORDER BY created_at DESC LIMIT ?",
                    (safe_reports,),
                ),
                (
                    "SELECT config_json FROM app_domain_config WHERE config_key = ? LIMIT 1",
                    (DEFAULT_CONFIG_KEY,),
                ),
            ]
        )
        active_jobs = [map_row_to_job(row) for row in act_res.rows]
        recent_jobs = [map_row_to_job(row) for row in rec_res.rows]
        reports = [map_row_to_report(row) for row in rep_res.rows]
        overrides = _parse_config_overrides(cfg_res.rows)
        domain_config = merge_domain_config(load_default_domain_config(), overrides)
        costs: dict[str, float] = {
            r.job_id: max(0.0, float(r.estimated_cost_usd))
            for r in reports
            if r.estimated_cost_usd is not None
        }
        model_counts: dict[str, tuple[int, int]] = {
            r.job_id: (max(0, int(r.models_succeeded)), max(0, int(r.models_attempted)))
            for r in reports
            if r.models_attempted > 0
        }
        completed_ids = [j.id for j in recent_jobs if j.status == JobStatus.COMPLETED]
        missing_costs = [jid for jid in completed_ids if jid not in costs]
        missing_counts = [jid for jid in completed_ids if jid not in model_counts]
        if missing_costs:
            costs.update(self._report_store.get_report_costs(missing_costs))
        if missing_counts:
            model_counts.update(self._report_store.get_report_model_counts(missing_counts))
        return (
            domain_config,
            bool(overrides),
            active_jobs,
            recent_jobs,
            reports,
            costs,
            model_counts,
        )

    def close(self) -> None:
        self._executor.close()


def create_research_repository(
    settings: ResearchSettings,
    *,
    initialize: bool = True,
) -> SqlResearchRepository:
    """Creates a Turso Cloud or local SQLite repository strictly for Research-Bot."""
    if settings.has_turso_configured:
        executor: SqlExecutor = TursoExecutor(
            database_url=settings.turso_url,
            auth_token=settings.turso_auth_token,
        )
    else:
        raw_path = Path(settings.sqlite_path)
        db_path = raw_path if raw_path.is_absolute() else (PROJECT_ROOT / raw_path)
        executor = SqliteExecutor(db_path=db_path)

    repo = SqlResearchRepository(executor)
    if initialize:
        repo.initialize_schema()
    return repo

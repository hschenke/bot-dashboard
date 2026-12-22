"""Job dispatcher routing Free jobs locally and Paid jobs to GitHub Actions (with fallback)."""

from __future__ import annotations

import logging
import threading
import time
from datetime import UTC, datetime, timedelta

from src.research.constants import AUTO_RECOVERY_CHECK_INTERVAL_SECONDS
from src.research.enums import JobStatus, ResearchDepth, WorkerMode
from src.research.exceptions import DispatchError
from src.research.settings import ResearchSettings
from src.research.storage.repository import SqlResearchRepository
from src.research.worker.github_dispatcher import GitHubActionsDispatcher
from src.research.worker.local_runner import get_shared_local_runner

logger = logging.getLogger(__name__)
_RECOVERY_LOCK = threading.Lock()
_LAST_RECOVERY_MONO: float = 0.0


def resolve_effective_worker_mode(settings: ResearchSettings) -> WorkerMode:
    if settings.worker_mode == WorkerMode.LOCAL:
        return WorkerMode.LOCAL
    if settings.worker_mode == WorkerMode.GITHUB:
        return WorkerMode.GITHUB
    if settings.has_github_worker_configured and settings.has_turso_configured:
        return WorkerMode.GITHUB
    return WorkerMode.LOCAL


def _is_queued_too_long(created_at_iso: str, min_age_seconds: int = 120) -> bool:
    if not created_at_iso:
        return True
    try:
        dt = datetime.fromisoformat(created_at_iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return datetime.now(UTC) - dt > timedelta(seconds=min_age_seconds)
    except ValueError:
        return True


class JobDispatcher:
    """Dispatches, stops, and recovers background research jobs."""

    def __init__(self, settings: ResearchSettings) -> None:
        self._settings = settings
        self._gh = GitHubActionsDispatcher(settings)

    def dispatch(self, job_id: str, depth: ResearchDepth | None = None) -> str:
        # AUTO mode: Free runs immediately in-process (zero cold start).
        if self._settings.worker_mode == WorkerMode.AUTO and depth == ResearchDepth.FREE:
            get_shared_local_runner(self._settings).submit_job(job_id)
            return "Local background worker (instant start)"

        if resolve_effective_worker_mode(self._settings) == WorkerMode.GITHUB:
            try:
                self._gh.trigger_workflow(job_id)
                return "GitHub Actions worker (on-demand)"
            except DispatchError as exc:
                if self._settings.worker_mode == WorkerMode.GITHUB:
                    raise
                logger.warning("GitHub dispatch failed (%s); falling back to local worker.", exc)

        get_shared_local_runner(self._settings).submit_job(job_id)
        return "Local background worker"

    def stop_job_execution(
        self,
        job_id: str,
        worker_id: str = "",
        async_remote: bool = True,
    ) -> str | None:
        get_shared_local_runner(self._settings).cancel_job(job_id)
        if not worker_id.startswith("gh-run-"):
            return None
        if not self._settings.has_github_worker_configured:
            return "GitHub token/repo missing; worker stops via DB cancel flag." if not async_remote else None
        if async_remote:
            threading.Thread(
                target=self._gh.cancel_workflow_for_worker_with_status,
                args=(worker_id,),
                daemon=True,
                name=f"rgh-cancel-{job_id}",
            ).start()
            return None
        ok, msg = self._gh.cancel_workflow_for_worker_with_status(worker_id)
        return None if ok else msg

    def auto_recover_stale_jobs(self, repository: SqlResearchRepository) -> int:
        global _LAST_RECOVERY_MONO
        now_mono = time.monotonic()
        with _RECOVERY_LOCK:
            if now_mono - _LAST_RECOVERY_MONO < AUTO_RECOVERY_CHECK_INTERVAL_SECONDS:
                return 0
            _LAST_RECOVERY_MONO = now_mono

        repository.cleanup_stuck_cancellations()
        stale_minutes = repository.get_domain_config().stale_job_timeout_minutes
        claimable = repository.find_claimable_job_ids(stale_timeout_minutes=stale_minutes, limit=3)
        if not claimable:
            return 0
        runner = get_shared_local_runner(self._settings)
        recovered = 0
        for cid in claimable:
            if runner.is_job_active_locally(cid):
                continue
            job = repository.get_job(cid)
            if job is None or job.cancel_requested:
                continue
            if job.status == JobStatus.QUEUED and not _is_queued_too_long(job.created_at):
                continue
            try:
                self.dispatch(job.id, depth=job.depth)
                recovered += 1
            except DispatchError as exc:
                logger.warning("Auto-recovery failed for '%s': %s", job.id, exc)
        return recovered

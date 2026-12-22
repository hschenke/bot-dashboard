"""In-process ThreadPool background runner with fast cancellation for Research jobs."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor

from src.research.brain_client import connect_research_brain
from src.research.notifications.notifier import EmailNotifier
from src.research.orchestrator import ResearchOrchestrator
from src.research.settings import ResearchSettings
from src.research.storage.repository import create_research_repository

logger = logging.getLogger(__name__)


class LocalBackgroundRunner:
    """Runs research jobs asynchronously in a process-wide ThreadPool."""

    def __init__(self, settings: ResearchSettings) -> None:
        self._settings = settings
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, settings.max_concurrent_local_jobs),
            thread_name_prefix="research-worker",
        )
        self._lock = threading.Lock()
        self._submitted: set[str] = set()
        self._cancel_events: dict[str, threading.Event] = {}
        self._futures: dict[str, Future[None]] = {}

    def is_job_active_locally(self, job_id: str) -> bool:
        with self._lock:
            return job_id.strip() in self._submitted

    def submit_job(self, job_id: str) -> bool:
        clean_id = job_id.strip()
        with self._lock:
            if clean_id in self._submitted:
                return False
            cancel_event = threading.Event()
            self._submitted.add(clean_id)
            self._cancel_events[clean_id] = cancel_event
            self._futures[clean_id] = self._executor.submit(
                self._run_isolated_job, clean_id, cancel_event
            )
        logger.info("Research job '%s' submitted to local worker.", clean_id)
        return True

    def cancel_job(self, job_id: str) -> bool:
        clean_id = job_id.strip()
        with self._lock:
            event = self._cancel_events.get(clean_id)
            future = self._futures.get(clean_id)
            if event is not None:
                event.set()
            if future is not None:
                future.cancel()
            return event is not None or future is not None

    def _run_isolated_job(self, job_id: str, cancel_event: threading.Event) -> None:
        if cancel_event.is_set():
            self._cleanup_tracking(job_id)
            return
        repo = create_research_repository(self._settings, initialize=False)
        brain = None
        try:
            if cancel_event.is_set() or repo.is_cancellation_requested(job_id):
                repo.mark_job_cancelled(job_id)
                return
            brain = connect_research_brain()
            orchestrator = ResearchOrchestrator(
                settings=self._settings,
                repository=repo,
                brain=brain,
                notifier=EmailNotifier(self._settings),
                external_cancel_event=cancel_event,
            )
            orchestrator.execute_job(job_id=job_id, worker_id="local-thread")
        except Exception as exc:
            if not cancel_event.is_set() and not repo.is_cancellation_requested(job_id):
                logger.exception("Local research worker failed for '%s'", job_id)
                repo.mark_job_failed(job_id, str(exc))
            else:
                repo.mark_job_cancelled(job_id)
        finally:
            if brain is not None and callable(getattr(brain, "close", None)):
                try:
                    brain.close()
                except Exception as exc:
                    logger.debug("Error closing AI-Brain handle: %s", exc)
            repo.close()
            self._cleanup_tracking(job_id)

    def _cleanup_tracking(self, job_id: str) -> None:
        with self._lock:
            self._submitted.discard(job_id)
            self._cancel_events.pop(job_id, None)
            self._futures.pop(job_id, None)


_GLOBAL_LOCK = threading.Lock()
_GLOBAL_RUNNER: LocalBackgroundRunner | None = None


def get_shared_local_runner(settings: ResearchSettings) -> LocalBackgroundRunner:
    global _GLOBAL_RUNNER
    with _GLOBAL_LOCK:
        if _GLOBAL_RUNNER is None:
            _GLOBAL_RUNNER = LocalBackgroundRunner(settings)
        return _GLOBAL_RUNNER

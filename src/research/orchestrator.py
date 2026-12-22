"""Top-level 3-model Research Orchestrator coordinating search, fan-out, merge, and notify."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Protocol

from src.research.constants import CANCEL_WATCH_INTERVAL_SECONDS, HEARTBEAT_INTERVAL_SECONDS
from src.research.enums import JobPhase
from src.research.evidence_pool import gather_shared_evidence
from src.research.exceptions import JobCancelledError, ResearchBotError
from src.research.fanout_engine import run_three_model_fanout
from src.research.master_merger import merge_model_drafts_into_report
from src.research.models import ModelDraft, ResearchJob, ResearchReport
from src.research.settings import ResearchSettings
from src.research.storage.repository import SqlResearchRepository

logger = logging.getLogger(__name__)


class ReportNotifier(Protocol):
    def notify_report_ready(self, job: ResearchJob, report: ResearchReport) -> bool: ...


def _elapsed_seconds(started_at_iso: str | None) -> int:
    if not started_at_iso:
        return 1
    try:
        dt = datetime.fromisoformat(started_at_iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return max(1, int((datetime.now(UTC) - dt).total_seconds()))
    except ValueError:
        return 1


class ResearchOrchestrator:
    """Claims a job and runs: Shared Web Search -> 3-Model Fan-Out -> Master Merge -> Notify."""

    def __init__(
        self,
        settings: ResearchSettings,
        repository: SqlResearchRepository,
        brain: Any,
        notifier: ReportNotifier | None = None,
        external_cancel_event: threading.Event | None = None,
        on_remote_cancel: Callable[[str], None] | None = None,
    ) -> None:
        self._settings = settings
        self._repo = repository
        self._brain = brain
        self._notifier = notifier
        self._cancel_event = external_cancel_event
        self._on_remote_cancel = on_remote_cancel
        self._job_cancel_event = threading.Event()
        self._cancel_lock = threading.Lock()
        self._last_db_cancel_check: float = 0.0

    def execute_job(self, job_id: str, worker_id: str = "worker") -> ResearchReport | None:
        self._job_cancel_event.clear()
        with self._cancel_lock:
            self._last_db_cancel_check = 0.0
        domain_cfg = self._repo.get_domain_config()
        claimed = self._repo.claim_job(
            job_id=job_id,
            worker_id=worker_id,
            stale_timeout_minutes=domain_cfg.stale_job_timeout_minutes,
        )
        if not claimed:
            logger.info("Research job '%s' already claimed or inactive.", job_id)
            return None

        stop_hb = threading.Event()
        hb_thread = threading.Thread(
            target=self._heartbeat_loop, args=(job_id, stop_hb), daemon=True, name=f"rhb-{job_id}"
        )
        hb_thread.start()
        try:
            job = self._repo.get_job(job_id)
            if job is None:
                return None
            report = self._run_pipeline(job)
            self._send_notification(job.id, report)
            return report
        except JobCancelledError:
            logger.info("Research job '%s' cancelled by user.", job_id)
            self._repo.mark_job_cancelled(job_id)
            return None
        except ResearchBotError as exc:
            if self._is_cancelled_fast(job_id):
                self._repo.mark_job_cancelled(job_id)
                return None
            logger.error("Research job '%s' failed: %s", job_id, exc)
            self._repo.mark_job_failed(job_id, str(exc))
            return None
        except Exception as exc:
            if self._is_cancelled_fast(job_id):
                self._repo.mark_job_cancelled(job_id)
                return None
            logger.exception("Unexpected error in research job '%s'", job_id)
            self._repo.mark_job_failed(job_id, f"Internal error ({type(exc).__name__}).")
            return None
        finally:
            stop_hb.set()
            hb_thread.join(timeout=1.0)

    def _heartbeat_loop(self, job_id: str, stop_event: threading.Event) -> None:
        last_hb = time.monotonic()
        while not stop_event.wait(timeout=CANCEL_WATCH_INTERVAL_SECONDS):
            try:
                if self._is_cancelled_fast(job_id):
                    self._job_cancel_event.set()
                    self._repo.mark_job_cancelled(job_id)
                    if self._on_remote_cancel is not None:
                        self._on_remote_cancel(job_id)
                    return
                now = time.monotonic()
                if now - last_hb >= HEARTBEAT_INTERVAL_SECONDS:
                    self._repo.touch_heartbeat(job_id)
                    last_hb = now
            except Exception as exc:
                logger.debug("Heartbeat skipped for '%s': %s", job_id, exc)

    def _is_cancelled_fast(self, job_id: str) -> bool:
        if (self._cancel_event is not None and self._cancel_event.is_set()) or self._job_cancel_event.is_set():
            return True
        if self._repo.is_cancellation_requested(job_id):
            self._job_cancel_event.set()
            return True
        return False

    def _check_cancelled(self, job_id: str) -> None:
        if (self._cancel_event is not None and self._cancel_event.is_set()) or self._job_cancel_event.is_set():
            raise JobCancelledError(f"Job '{job_id}' cancelled.")
        now = time.monotonic()
        should_query = False
        with self._cancel_lock:
            if now - self._last_db_cancel_check >= CANCEL_WATCH_INTERVAL_SECONDS:
                self._last_db_cancel_check = now
                should_query = True
        if should_query and self._repo.is_cancellation_requested(job_id):
            self._job_cancel_event.set()
            raise JobCancelledError(f"Job '{job_id}' cancelled.")

    def _emit_action(self, job_id: str, msg: str) -> None:
        self._check_cancelled(job_id)
        self._repo.update_live_action(job_id, msg)

    def _run_pipeline(self, job: ResearchJob) -> ResearchReport:
        cfg = self._repo.get_domain_config()
        cancel_fn = lambda: self._check_cancelled(job.id)  # noqa: E731
        action_fn = lambda msg: self._emit_action(job.id, msg)  # noqa: E731

        self._repo.update_progress(
            job.id, JobPhase.SEARCHING, 15,
            "Gathering shared web search evidence...",
            live_status_override="Searching shared web evidence...",
        )
        evidence = gather_shared_evidence(
            self._brain, job, cfg, cancel_check=cancel_fn, on_action=action_fn
        )

        self._check_cancelled(job.id)
        self._repo.update_progress(
            job.id, JobPhase.DRAFTING, 35,
            f"Shared evidence ready ({len(evidence.citations)} sources, {len(evidence.excerpts)} pages). Launching parallel models...",
            live_status_override="Running 3 diverse models in parallel...",
        )

        def _on_model_done(done: int, total: int, draft: ModelDraft) -> None:
            pct = 35 + int((done / max(1, total)) * 40)
            status_lbl = "OK" if draft.status == "ok" else "Failed"
            self._repo.update_progress(
                job.id, JobPhase.DRAFTING, pct,
                f"Model {done}/{total} finished: {draft.model_id} ({status_lbl}, {draft.duration_ms / 1000:.1f}s)",
            )

        fanout = run_three_model_fanout(
            self._brain, job, evidence, cfg,
            cancel_check=cancel_fn, on_action=action_fn, on_model_done=_on_model_done,
        )

        self._check_cancelled(job.id)
        self._repo.update_progress(
            job.id, JobPhase.MERGING, 82,
            f"Merging {len(fanout.successful_drafts)}/{len(fanout.drafts)} drafts into final report...",
            live_status_override="Chief-Editor master merge running...",
        )
        refreshed = self._repo.get_job(job.id) or job
        report = merge_model_drafts_into_report(
            self._brain, refreshed, evidence, fanout, cfg,
            duration_seconds=_elapsed_seconds(refreshed.started_at),
            cancel_check=cancel_fn, on_action=action_fn,
        )
        final_report = report.model_copy(
            update={"duration_seconds": _elapsed_seconds(refreshed.started_at)}
        )
        self._check_cancelled(job.id)
        note = (
            f"Completed ({final_report.models_succeeded}/{final_report.models_attempted} models merged)."
        )
        self._repo.mark_job_completed(job.id, final_report, status_note=note)
        return final_report

    def _send_notification(self, job_id: str, report: ResearchReport) -> None:
        if self._notifier is None or self._is_cancelled_fast(job_id):
            return
        completed = self._repo.get_job(job_id)
        if completed is None:
            return
        recipient = completed.notify_email or self._settings.email_to
        if recipient and self._notifier.notify_report_ready(completed, report):
            self._repo.mark_job_email_sent(job_id)

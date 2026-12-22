"""CLI entrypoint for on-demand GitHub Actions research worker (`python -m src.research.worker.cli_worker`)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading

from src.research.brain_client import connect_research_brain, is_research_brain_available
from src.research.constants import CLI_CANCEL_HARD_EXIT_GRACE_SECONDS
from src.research.enums import JobStatus
from src.research.notifications.notifier import EmailNotifier
from src.research.orchestrator import ResearchOrchestrator
from src.research.settings import load_research_settings
from src.research.storage.repository import create_research_repository


def _configure_logging() -> None:
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="On-demand Research Orchestrator worker.")
    parser.add_argument("--job-id", type=str, default="", help="Specific job ID to execute.")
    parser.add_argument("--max-jobs", type=int, default=3, help="Max queued jobs to process.")
    return parser.parse_args(argv)


def run_worker_cli(argv: list[str] | None = None) -> int:
    _configure_logging()
    args = _parse_args(argv)
    logger = logging.getLogger("src.research.worker.cli_worker")

    settings = load_research_settings()
    if not is_research_brain_available():
        logger.error("Aborting: AI-Brain is not configured (set AI_BRAIN_KEY or dashboard vault secrets).")
        return 1

    repo = create_research_repository(settings, initialize=True)
    worker_id = f"gh-run-{os.getenv('GITHUB_RUN_ID', 'cli')}"
    brain = None
    exit_timer: threading.Timer | None = None
    timer_lock = threading.Lock()

    def _on_remote_cancel(cancelled_id: str) -> None:
        nonlocal exit_timer
        logger.warning("Remote cancel detected for job '%s'; stopping worker.", cancelled_id)
        if "PYTEST_CURRENT_TEST" in os.environ:
            return
        with timer_lock:
            if exit_timer is None:
                exit_timer = threading.Timer(
                    CLI_CANCEL_HARD_EXIT_GRACE_SECONDS,
                    lambda: os._exit(0),
                )
                exit_timer.daemon = True
                exit_timer.start()

    try:
        raw_ids = (
            [args.job_id.strip()]
            if args.job_id.strip()
            else repo.find_claimable_job_ids(
                stale_timeout_minutes=repo.get_domain_config().stale_job_timeout_minutes,
                limit=max(1, args.max_jobs),
            )
        )
        active_ids: list[str] = []
        for cid in raw_ids:
            job = repo.get_job(cid)
            if job is None or job.cancel_requested or job.status not in {JobStatus.QUEUED, JobStatus.RUNNING}:
                logger.info("Skipping inactive or cancelled job '%s'.", cid)
                continue
            active_ids.append(cid)

        if not active_ids:
            logger.info("No queued or active research jobs found.")
            return 0

        brain = connect_research_brain()
        orchestrator = ResearchOrchestrator(
            settings=settings,
            repository=repo,
            brain=brain,
            notifier=EmailNotifier(settings),
            on_remote_cancel=_on_remote_cancel,
        )
        for current_id in active_ids:
            logger.info("Processing research job '%s' (worker=%s)...", current_id, worker_id)
            orchestrator.execute_job(job_id=current_id, worker_id=worker_id)
        return 0
    finally:
        with timer_lock:
            if exit_timer is not None:
                exit_timer.cancel()
        if brain is not None and callable(getattr(brain, "close", None)):
            try:
                brain.close()
            except Exception as exc:
                logger.debug("Error closing AI-Brain handle: %s", exc)
        repo.close()


if __name__ == "__main__":
    raise SystemExit(run_worker_cli())

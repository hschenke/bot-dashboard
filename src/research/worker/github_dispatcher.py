"""On-demand GitHub Actions dispatcher for Paid research jobs (`run_research.yaml`)."""

from __future__ import annotations

import logging

import requests

from src.research.constants import GITHUB_API_TIMEOUT_SECONDS, GITHUB_CANCEL_TIMEOUT_SECONDS
from src.research.exceptions import DispatchError
from src.research.settings import ResearchSettings

logger = logging.getLogger(__name__)


class GitHubActionsDispatcher:
    """Dispatches and cancels `.github/workflows/run_research.yaml` via GitHub REST API."""

    def __init__(self, settings: ResearchSettings) -> None:
        self._settings = settings

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._settings.github_token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "BotDashboard-Research/0.49",
        }

    def trigger_workflow(self, job_id: str) -> None:
        if not self._settings.has_github_worker_configured:
            raise DispatchError("GitHub Actions worker not configured (token or repo missing).")
        repo = self._settings.github_repo.strip("/")
        workflow = self._settings.github_workflow_file.strip()
        endpoint = f"https://api.github.com/repos/{repo}/actions/workflows/{workflow}/dispatches"
        try:
            resp = requests.post(
                endpoint,
                headers=self._headers(),
                json={"ref": self._settings.github_branch, "inputs": {"job_id": job_id.strip()}},
                timeout=GITHUB_API_TIMEOUT_SECONDS,
            )
        except requests.RequestException as exc:
            raise DispatchError(f"GitHub Actions API unreachable: {exc}") from exc
        if resp.status_code != 204:
            raise DispatchError(
                f"GitHub Actions dispatch rejected (HTTP {resp.status_code}). Check workflow and token permissions."
            )
        logger.info("Triggered GitHub Actions workflow '%s' for job '%s'.", workflow, job_id)

    def cancel_workflow_for_worker_with_status(
        self,
        worker_id: str,
        timeout_seconds: float = GITHUB_CANCEL_TIMEOUT_SECONDS,
    ) -> tuple[bool, str]:
        if not self._settings.has_github_worker_configured:
            return False, "GitHub token/repo missing for remote cancel."
        clean = (worker_id or "").strip()
        if not clean.startswith("gh-run-"):
            return False, "Not a GitHub Actions worker ID."
        run_id = clean.removeprefix("gh-run-").strip()
        if not run_id.isdigit():
            return False, f"Invalid GitHub run ID '{run_id}'."
        repo = self._settings.github_repo.strip("/")
        endpoint = f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/cancel"
        try:
            resp = requests.post(endpoint, headers=self._headers(), timeout=timeout_seconds)
            if resp.status_code in {202, 409}:
                return True, ""
            return False, f"GitHub run cancel HTTP {resp.status_code}; worker will stop via DB flag."
        except requests.RequestException as exc:
            return False, f"GitHub run cancel failed: {exc}"

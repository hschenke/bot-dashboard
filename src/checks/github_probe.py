"""GitHub Actions Workflow-Auto-Discovery, Monitor & 1-Klick-Trigger über die GitHub REST API."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import requests

from src.config.constants import CI_WORKFLOW_FILENAMES, GITHUB_API_TIMEOUT_SECONDS
from src.domain.enums import WorkflowRunState
from src.domain.exceptions import ProbeError, ValidationError
from src.domain.models import ManagedAppSpec, WorkflowRunSummary
from src.security.sanitization import validate_github_repo_slug, validate_workflow_filename

_STATE_PRIORITY: dict[WorkflowRunState, int] = {
    WorkflowRunState.FAILURE: 5,
    WorkflowRunState.RUNNING: 4,
    WorkflowRunState.QUEUED: 3,
    WorkflowRunState.SUCCESS: 2,
    WorkflowRunState.CANCELLED: 1,
    WorkflowRunState.UNKNOWN: 0,
}


def _map_workflow_state(status: str, conclusion: str) -> tuple[WorkflowRunState, str]:
    clean_status = (status or "").strip().lower()
    clean_conclusion = (conclusion or "").strip().lower()

    if clean_status == "in_progress":
        return WorkflowRunState.RUNNING, "Running"
    if clean_status in {"queued", "waiting", "requested", "pending"}:
        return WorkflowRunState.QUEUED, "Queued"
    if clean_status == "completed":
        if clean_conclusion == "success":
            return WorkflowRunState.SUCCESS, "Success"
        if clean_conclusion == "timed_out":
            return WorkflowRunState.FAILURE, "Timed out"
        if clean_conclusion in {"failure", "startup_failure"}:
            return WorkflowRunState.FAILURE, (
                "Failed" if clean_conclusion == "failure" else "Startup failure"
            )
        if clean_conclusion in {"cancelled", "skipped"}:
            return WorkflowRunState.CANCELLED, clean_conclusion.capitalize()
    return WorkflowRunState.UNKNOWN, clean_status.capitalize() if clean_status else "Unknown"


def _unknown_summary(
    spec: ManagedAppSpec,
    workflow_file: str,
    status_label: str,
    message: str,
    workflow_name: str = "",
) -> WorkflowRunSummary:
    return WorkflowRunSummary(
        app_id=spec.app_id,
        workflow_file=workflow_file,
        workflow_name=workflow_name,
        state=WorkflowRunState.UNKNOWN,
        status_label=status_label,
        conclusion="",
        run_url=spec.github_actions_url,
        branch="main",
        started_at="",
        updated_at="",
        message=message,
    )


def empty_workflow_summary(spec: ManagedAppSpec) -> WorkflowRunSummary:
    """Neutraler Platzhalter für Apps ohne eigene GitHub-Actions-Worker."""
    return _unknown_summary(spec, "", "None", "Kein GitHub-Actions-Worker vorhanden.")


def aggregate_workflow_summaries(
    spec: ManagedAppSpec,
    summaries: tuple[WorkflowRunSummary, ...],
) -> WorkflowRunSummary:
    """Fasst mehrere Non-CI-Workflows einer App zu einem primären Status-Objekt zusammen."""
    if not summaries:
        return empty_workflow_summary(spec)
    if len(summaries) == 1:
        return summaries[0]
    return max(summaries, key=lambda item: _STATE_PRIORITY.get(item.state, 0))


def _is_ci_workflow(filename: str) -> bool:
    return filename.strip().lower() in CI_WORKFLOW_FILENAMES


class GitHubWorkflowProbe:
    """Erkennt aktive Non-CI-Workflows, prüft deren Status und startet Läufe per Dispatch."""

    def __init__(
        self,
        github_token: str = "",
        session: requests.Session | None = None,
    ) -> None:
        self._token = github_token.strip()
        self._session = session or requests.Session()
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "BotDashboard-GitHubProbe/0.23",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        self._session.headers.update(headers)

    @property
    def has_token(self) -> bool:
        return bool(self._token)

    def discover_worker_workflows(self, spec: ManagedAppSpec) -> list[tuple[str, str]] | None:
        """Ermittelt alle aktiven Non-CI-Workflows eines GitHub-Repos (`None` bei API-Fehler)."""
        if not spec.github_repo.strip():
            return []
        try:
            repo_slug = validate_github_repo_slug(spec.github_repo)
        except ValidationError:
            return []

        api_url = f"https://api.github.com/repos/{repo_slug}/actions/workflows?per_page=50"
        try:
            resp = self._session.get(api_url, timeout=GITHUB_API_TIMEOUT_SECONDS)
            if resp.status_code == 404:
                return []
            if resp.status_code != 200:
                return None
            data: dict[str, Any] = resp.json()
        except (requests.RequestException, ValueError):
            return None

        raw_wfs = data.get("workflows", [])
        if not isinstance(raw_wfs, list):
            return []

        found: dict[str, str] = {}
        for item in raw_wfs:
            if not isinstance(item, dict) or str(item.get("state", "")).lower() != "active":
                continue
            raw_path = str(item.get("path", "") or "").strip()
            filename = raw_path.rsplit("/", 1)[-1] if "/" in raw_path else raw_path
            try:
                safe_name = validate_workflow_filename(filename)
            except ValidationError:
                continue
            if _is_ci_workflow(safe_name):
                continue
            found[safe_name] = str(item.get("name", "") or safe_name).strip()

        ordered = sorted(found.items(), key=lambda pair: pair[0].lower())
        if spec.primary_workflow.strip():
            try:
                override = validate_workflow_filename(spec.primary_workflow)
                ordered = [(override, found.get(override, override))] + [
                    pair for pair in ordered if pair[0] != override
                ]
            except ValidationError:
                pass
        return ordered

    def check_app_workflows(self, spec: ManagedAppSpec) -> tuple[WorkflowRunSummary, ...]:
        """Prüft alle automatisch erkannten Non-CI-Workflows einer App."""
        discovered = self.discover_worker_workflows(spec)
        if discovered is None:
            fallback_files = [
                wf
                for wf in (spec.primary_workflow, *spec.secondary_workflows)
                if wf.strip()
            ]
            discovered = [(wf, wf) for wf in dict.fromkeys(fallback_files)]
        if not discovered:
            return ()
        return tuple(
            self.check_workflow(spec, wf_file, workflow_name=wf_name)
            for wf_file, wf_name in discovered
        )

    def check_primary_workflow(self, spec: ManagedAppSpec) -> WorkflowRunSummary:
        """Prüft den primären Workflow einer App (oder aggregiert automatisch erkannte Workflows)."""
        if spec.primary_workflow.strip():
            return self.check_workflow(spec, spec.primary_workflow)
        return aggregate_workflow_summaries(spec, self.check_app_workflows(spec))

    def check_workflow(
        self,
        spec: ManagedAppSpec,
        workflow_file: str,
        *,
        workflow_name: str = "",
    ) -> WorkflowRunSummary:
        """Fragt den jüngsten Workflow-Run für `workflow_file` im Repository der App ab."""
        try:
            repo_slug = validate_github_repo_slug(spec.github_repo)
            wf_name = validate_workflow_filename(workflow_file)
        except ValidationError as exc:
            return _unknown_summary(spec, workflow_file, "Config Error", str(exc), workflow_name)

        api_url = (
            f"https://api.github.com/repos/{repo_slug}/actions/workflows/{wf_name}/runs?per_page=1"
        )
        try:
            resp = self._session.get(api_url, timeout=GITHUB_API_TIMEOUT_SECONDS)
            if resp.status_code != 200:
                return _unknown_summary(
                    spec,
                    wf_name,
                    f"GitHub HTTP {resp.status_code}",
                    f"GitHub API antwortete mit Status {resp.status_code}.",
                    workflow_name,
                )
            data: dict[str, Any] = resp.json()
        except (requests.RequestException, ValueError) as exc:
            return _unknown_summary(
                spec,
                wf_name,
                "API Offline",
                f"GitHub API Fehler: {exc.__class__.__name__}",
                workflow_name,
            )

        runs = data.get("workflow_runs", [])
        if not isinstance(runs, list) or not runs:
            return _unknown_summary(
                spec,
                wf_name,
                "No Runs",
                f"Keine Ausführungen für {wf_name} gefunden.",
                workflow_name,
            )

        latest = runs[0]
        raw_status = str(latest.get("status", "") or "")
        raw_conclusion = str(latest.get("conclusion", "") or "")
        state, label = _map_workflow_state(raw_status, raw_conclusion)

        return WorkflowRunSummary(
            app_id=spec.app_id,
            workflow_file=wf_name,
            workflow_name=workflow_name or str(latest.get("name", "") or ""),
            state=state,
            status_label=label,
            conclusion=raw_conclusion,
            run_url=str(latest.get("html_url", "") or spec.github_actions_url),
            branch=str(latest.get("head_branch", "main") or "main"),
            started_at=str(latest.get("run_started_at", "") or latest.get("created_at", "") or ""),
            updated_at=str(latest.get("updated_at", "") or ""),
            message=f"{wf_name}: {label}",
        )

    def wait_for_triggered_run(
        self,
        spec: ManagedAppSpec,
        prev_run_url: str,
        prev_started_at: str,
        wait_timeout_seconds: float = 6.0,
        poll_interval_seconds: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        *,
        workflow_file: str | None = None,
    ) -> WorkflowRunSummary | None:
        """Wartet kurz nach Dispatch, bis der neue Run als Queued/Running/Completed erscheint."""
        if wait_timeout_seconds <= 0 or poll_interval_seconds <= 0:
            return None
        target_wf = (workflow_file or spec.primary_workflow).strip()
        if not target_wf:
            return None
        elapsed = 0.0
        latest: WorkflowRunSummary | None = None
        while elapsed < wait_timeout_seconds:
            step = min(poll_interval_seconds, wait_timeout_seconds - elapsed)
            sleep_fn(step)
            elapsed += step
            latest = self.check_workflow(spec, target_wf)
            if (
                latest.run_url != prev_run_url
                or latest.started_at != prev_started_at
                or latest.state in {WorkflowRunState.QUEUED, WorkflowRunState.RUNNING}
            ):
                return latest
        return latest

    def trigger_workflow_dispatch(
        self,
        spec: ManagedAppSpec,
        workflow_file: str | None = None,
        branch: str = "main",
        inputs: dict[str, str] | None = None,
    ) -> str:
        """Startet einen GitHub Actions Workflow per `workflow_dispatch`."""
        if not self._token:
            raise ProbeError("Kein GITHUB_TOKEN für Workflow-Dispatch konfiguriert.")

        repo_slug = validate_github_repo_slug(spec.github_repo)
        wf_name = validate_workflow_filename(workflow_file or spec.primary_workflow)
        api_url = (
            f"https://api.github.com/repos/{repo_slug}/actions/workflows/{wf_name}/dispatches"
        )
        payload: dict[str, Any] = {"ref": branch.strip() or "main"}
        if inputs:
            payload["inputs"] = inputs

        try:
            resp = self._session.post(api_url, json=payload, timeout=GITHUB_API_TIMEOUT_SECONDS)
        except requests.RequestException as exc:
            raise ProbeError(f"GitHub Dispatch fehlgeschlagen: {exc}") from exc

        if resp.status_code not in {200, 201, 204}:
            raise ProbeError(
                f"GitHub Dispatch abgelehnt (HTTP {resp.status_code}). Prüfe Token-Rechte (Actions: Write)."
            )
        return f"Workflow '{wf_name}' gestartet."

"""Aufgeschlüsselte Gesundheits-Diagnosen für Web-App, Worker & Datenbank."""

from __future__ import annotations

from src.domain.enums import HealthStatus, WorkflowRunState
from src.domain.models import (
    AppFleetSnapshot,
    DatabaseHealthSummary,
    DatabaseIssue,
    HealthDiagnostic,
    UrlCheckResult,
    WorkflowRunSummary,
)

_ISSUE_STATES: frozenset[HealthStatus] = frozenset(
    {HealthStatus.DEGRADED, HealthStatus.OFFLINE, HealthStatus.ASLEEP}
)


def _format_db_issue_line(issue: DatabaseIssue) -> str:
    head = f"{issue.source}: {issue.title} [{issue.status}]"
    return f"{head} — {issue.detail}" if issue.detail else head


def _diagnose_url(url_check: UrlCheckResult) -> HealthDiagnostic:
    return HealthDiagnostic(
        component="Web-App",
        status=url_check.status,
        summary=url_check.message or url_check.status.value,
    )


def _diagnose_workers(workflows: tuple[WorkflowRunSummary, ...]) -> HealthDiagnostic | None:
    if not workflows:
        return None
    failed = [wf for wf in workflows if wf.state == WorkflowRunState.FAILURE]
    if failed:
        details = tuple(
            f"{wf.workflow_file}: {wf.message or wf.status_label or 'Failed'}" for wf in failed
        )
        summary = (
            f"Failed ({failed[0].workflow_file}): {failed[0].message or failed[0].status_label or 'Failed'}"
            if len(failed) == 1
            else f"{len(failed)} Worker fehlgeschlagen ({', '.join(wf.workflow_file for wf in failed)})"
        )
        return HealthDiagnostic(
            component="Worker",
            status=HealthStatus.DEGRADED,
            summary=summary,
            details=details if len(failed) > 1 else (),
        )
    healthy = [
        wf
        for wf in workflows
        if wf.state in {WorkflowRunState.SUCCESS, WorkflowRunState.RUNNING, WorkflowRunState.QUEUED}
    ]
    if healthy:
        first = healthy[0]
        label = first.status_label or first.state.value
        return HealthDiagnostic(
            component="Worker",
            status=HealthStatus.ONLINE,
            summary=f"{label} ({first.workflow_file})",
        )
    first = workflows[0]
    return HealthDiagnostic(
        component="Worker",
        status=HealthStatus.UNKNOWN,
        summary=first.message or first.status_label or "Unknown",
    )


def _diagnose_db(db: DatabaseHealthSummary) -> HealthDiagnostic | None:
    if not db.is_configured:
        return None
    issue_lines = tuple(_format_db_issue_line(item) for item in db.issues)
    if db.status == HealthStatus.DEGRADED:
        if db.error_count > 0:
            summary = (
                f"Verbindung Online ({db.backend_label}, {db.latency_ms} ms), "
                f"aber {db.error_count} Fehler in App-Daten"
            )
        else:
            summary = db.message or f"Degraded ({db.backend_label})"
        return HealthDiagnostic(
            component="Datenbank",
            status=HealthStatus.DEGRADED,
            summary=summary,
            details=issue_lines,
        )
    if db.status == HealthStatus.OFFLINE:
        return HealthDiagnostic(
            component="Datenbank",
            status=HealthStatus.OFFLINE,
            summary=db.message or "Datenbank nicht erreichbar",
            details=issue_lines,
        )
    return HealthDiagnostic(
        component="Datenbank",
        status=db.status,
        summary=db.message or f"Online ({db.backend_label})",
    )


def collect_health_diagnostics(
    url_check: UrlCheckResult,
    workflow_checks: WorkflowRunSummary | tuple[WorkflowRunSummary, ...],
    db_check: DatabaseHealthSummary,
) -> tuple[HealthDiagnostic, ...]:
    """Liefert den aufgeschlüsselten Gesundheitszustand für aktive Komponenten einer App."""
    workflows = (
        workflow_checks
        if isinstance(workflow_checks, tuple)
        else ((workflow_checks,) if workflow_checks.workflow_file.strip() else ())
    )
    items: list[HealthDiagnostic] = [_diagnose_url(url_check)]
    worker_diag = _diagnose_workers(workflows)
    if worker_diag is not None:
        items.append(worker_diag)
    db_diag = _diagnose_db(db_check)
    if db_diag is not None:
        items.append(db_diag)
    return tuple(items)


def get_issue_diagnostics(snapshot: AppFleetSnapshot) -> list[HealthDiagnostic]:
    """Filtert nur die Komponenten heraus, die aktuell `Degraded`, `Offline` oder `Sleeping` sind."""
    diagnostics = collect_health_diagnostics(
        snapshot.url_check,
        snapshot.effective_workflows,
        snapshot.db_check,
    )
    return [diag for diag in diagnostics if diag.status in _ISSUE_STATES]


def format_degraded_cause_short(snapshot: AppFleetSnapshot) -> str:
    """Erstellt ein kurzes kompaktes Ursachen-Label für Karten & Logs."""
    parts: list[str] = []
    if snapshot.url_check.status in {HealthStatus.DEGRADED, HealthStatus.OFFLINE}:
        url_tag = "Offline" if snapshot.url_check.status == HealthStatus.OFFLINE else "/_stcore/health"
        parts.append(f"URL: {url_tag}")
    failed_wfs = [wf for wf in snapshot.effective_workflows if wf.state == WorkflowRunState.FAILURE]
    if failed_wfs:
        parts.append("Worker: Failed")
    if snapshot.db_check.is_configured:
        if snapshot.db_check.status == HealthStatus.OFFLINE:
            parts.append("DB: Offline")
        elif snapshot.db_check.status == HealthStatus.DEGRADED:
            if snapshot.db_check.error_count > 0:
                parts.append(f"DB: {snapshot.db_check.error_count} Fehler")
            else:
                parts.append("DB: Degraded")
    return " · ".join(parts)

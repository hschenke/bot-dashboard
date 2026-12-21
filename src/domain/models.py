"""Unveränderliche Datenmodelle (`@dataclass(frozen=True)`) für alle Dashboard-Checks."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.config.constants import (
    DEFAULT_TURSO_STORAGE_LIMIT_MB,
    DEFAULT_TURSO_STORAGE_WARN_PCT,
)
from src.domain.enums import HealthStatus, WorkflowRunState


@dataclass(frozen=True)
class ManagedAppSpec:
    """Dynamische Definition und optionale Verbindungsdaten einer überwachten Streamlit-App."""

    app_id: str
    title: str
    streamlit_url: str
    github_repo: str = ""
    primary_workflow: str = ""
    secondary_workflows: tuple[str, ...] = ()
    turso_url: str = ""
    turso_auth_token: str = field(default="", repr=False)
    description: str = ""
    icon: str = ""
    is_integrated: bool = False

    @property
    def has_turso_credentials(self) -> bool:
        return bool(self.turso_url.strip() and self.turso_auth_token.strip())

    @property
    def has_database_configured(self) -> bool:
        return self.has_turso_credentials

    @property
    def github_repo_url(self) -> str:
        clean = self.github_repo.strip().strip("/")
        return f"https://github.com/{clean}" if clean else ""

    @property
    def github_actions_url(self) -> str:
        base = self.github_repo_url
        return f"{base}/actions" if base else ""


@dataclass(frozen=True)
class UrlCheckResult:
    """Ergebnis eines HTTP- & Streamlit-Health-Checks für eine Web-App."""

    app_id: str
    target_url: str
    health_endpoint_url: str
    status: HealthStatus
    http_status_code: int
    latency_ms: int
    is_streamlit_awake: bool
    health_endpoint_ok: bool
    message: str
    checked_at: str


@dataclass(frozen=True)
class WorkflowRunSummary:
    """Zusammenfassung des jüngsten GitHub Actions Laufs eines Workflows."""

    app_id: str
    workflow_file: str
    state: WorkflowRunState
    status_label: str
    conclusion: str
    run_url: str
    branch: str
    started_at: str
    updated_at: str
    message: str
    workflow_name: str = ""


@dataclass(frozen=True)
class DatabaseTableMetric:
    """Tabellenname und Zeilenanzahl einer einzelnen App-Datenbanktabelle."""

    table_name: str
    row_count: int


@dataclass(frozen=True)
class DatabaseRecentItem:
    """Kompakter Vorschaueintrag aus einer App-Datenbank."""

    category: str
    title: str
    subtitle: str
    status: str
    timestamp: str
    url: str = ""


@dataclass(frozen=True)
class DatabaseIssue:
    """Konkreter Befund oder Fehler innerhalb einer inspizierten App-Datenbank."""

    source: str
    title: str
    status: str
    detail: str = ""
    timestamp: str = ""
    url: str = ""


@dataclass(frozen=True)
class HealthDiagnostic:
    """Aufgeschlüsselter Einzelbefund für den Gesamtstatus (Web-App, Worker oder DB)."""

    component: str
    status: HealthStatus
    summary: str
    details: tuple[str, ...] = ()


@dataclass(frozen=True)
class DatabaseHealthSummary:
    """Ergebnis der Datenbank-Inspektion (Turso Cloud) einer App."""

    app_id: str
    backend_label: str
    status: HealthStatus
    latency_ms: int
    table_metrics: tuple[DatabaseTableMetric, ...] = ()
    recent_items: tuple[DatabaseRecentItem, ...] = ()
    active_count: int = 0
    error_count: int = 0
    last_activity_at: str = ""
    message: str = ""
    checked_at: str = ""
    issues: tuple[DatabaseIssue, ...] = ()
    is_configured: bool = True
    storage_bytes: int = 0

    @property
    def total_rows(self) -> int:
        return sum(metric.row_count for metric in self.table_metrics)


@dataclass(frozen=True)
class DbStorageLimitPolicy:
    """Konfigurierbare Warnschwellen für das gemeinsame Turso-Speicherlimit."""

    limit_mb: float = DEFAULT_TURSO_STORAGE_LIMIT_MB
    warning_threshold_pct: int = DEFAULT_TURSO_STORAGE_WARN_PCT
    warnings_enabled: bool = True
    email_enabled: bool = False
    alert_email: str = ""


@dataclass(frozen=True)
class StorageAlertDispatchState:
    """Persistierter Versandzustand für Anti-Spam-Cooldowns bei Speicherwarnungen."""

    last_sent_at: str = ""
    last_level: str = ""


@dataclass(frozen=True)
class StorageLimitEvaluation:
    """Ergebnis der Turso-Speicherauswertung gegen das konfigurierte Limit."""

    total_bytes: int
    limit_bytes: int
    usage_pct: float
    level: str
    top_app_title: str = ""
    top_app_bytes: int = 0


@dataclass(frozen=True)
class AppFleetSnapshot:
    """Gesamtbild einer einzelnen überwachten App (URL, Worker & Datenbank)."""

    spec: ManagedAppSpec
    overall_status: HealthStatus
    url_check: UrlCheckResult
    workflow_check: WorkflowRunSummary
    db_check: DatabaseHealthSummary
    checked_at: str
    workflow_checks: tuple[WorkflowRunSummary, ...] = ()

    @property
    def effective_workflows(self) -> tuple[WorkflowRunSummary, ...]:
        """Liefert alle erkannten Non-CI-Workflows der App (leer, falls kein Worker existiert)."""
        if self.workflow_checks:
            return self.workflow_checks
        if self.workflow_check.workflow_file.strip():
            return (self.workflow_check,)
        return ()


@dataclass(frozen=True)
class FleetCheckLog:
    """Persistierter Historieneintrag eines Flotten-Prüflaufs im Dashboard-Speicher."""

    id: str
    app_id: str
    overall_status: str
    url_status: str
    url_latency_ms: int
    workflow_state: str
    db_status: str
    db_total_rows: int
    summary_text: str
    created_at: str

"""Koordinator für parallele Flotten-Prüfungen aller dynamisch erkannten Streamlit-Apps."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from src.checks.db_probe import BotDatabaseInspector
from src.checks.github_probe import (
    GitHubWorkflowProbe,
    aggregate_workflow_summaries,
)
from src.checks.streamlit_discovery import StreamlitCloudDiscovery
from src.checks.url_probe import SafeUrlProbe
from src.config.settings import AppSettings, resolve_env_app_overrides
from src.domain.enums import HealthStatus, WorkflowRunState
from src.domain.exceptions import ProbeError
from src.domain.models import (
    AppFleetSnapshot,
    DatabaseHealthSummary,
    ManagedAppSpec,
    UrlCheckResult,
    WorkflowRunSummary,
)
from src.storage.repository import SqlDashboardRepository

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _wake_targets(snapshots: list[AppFleetSnapshot]) -> list[AppFleetSnapshot]:
    return [
        s
        for s in snapshots
        if s.spec.streamlit_url.strip()
        and not s.url_check.is_streamlit_awake
        and s.url_check.status in {HealthStatus.ASLEEP, HealthStatus.DEGRADED}
    ]


def derive_overall_health(
    url_check: UrlCheckResult,
    workflow_checks: WorkflowRunSummary | tuple[WorkflowRunSummary, ...],
    db_check: DatabaseHealthSummary,
) -> HealthStatus:
    """Aggregiert URL-, Worker- und optionale DB-Status zu einem Gesamtzustand der App."""
    workflows = (
        workflow_checks
        if isinstance(workflow_checks, tuple)
        else ((workflow_checks,) if workflow_checks.workflow_file.strip() else ())
    )
    has_wf_failure = any(wf.state == WorkflowRunState.FAILURE for wf in workflows)
    db_active = db_check.is_configured

    if url_check.status == HealthStatus.OFFLINE and (not db_active or db_check.status == HealthStatus.OFFLINE):
        return HealthStatus.OFFLINE
    if url_check.status == HealthStatus.ASLEEP:
        return HealthStatus.ASLEEP
    if (
        url_check.status in {HealthStatus.OFFLINE, HealthStatus.DEGRADED}
        or (db_active and db_check.status in {HealthStatus.OFFLINE, HealthStatus.DEGRADED})
        or has_wf_failure
    ):
        return HealthStatus.DEGRADED
    if url_check.status == HealthStatus.ONLINE or (db_active and db_check.status == HealthStatus.ONLINE):
        return HealthStatus.ONLINE
    return HealthStatus.UNKNOWN


class FleetCheckCoordinator:
    """Führt Discovery, URL-, GitHub-Worker- und optionale DB-Prüfungen für alle Apps durch."""

    def __init__(
        self,
        settings: AppSettings,
        url_probe: SafeUrlProbe | None = None,
        github_probe: GitHubWorkflowProbe | None = None,
        db_inspector: BotDatabaseInspector | None = None,
        discovery: StreamlitCloudDiscovery | None = None,
    ) -> None:
        self._settings = settings
        self._url_probe = url_probe or SafeUrlProbe()
        self._github_probe = github_probe or GitHubWorkflowProbe(settings.github_token)
        self._db_inspector = db_inspector or BotDatabaseInspector()
        self._discovery = discovery or StreamlitCloudDiscovery(settings)
        self._cached_specs: tuple[ManagedAppSpec, ...] = settings.managed_apps
        self.last_discovery_error: str = ""

    @property
    def github_probe(self) -> GitHubWorkflowProbe:
        return self._github_probe

    @property
    def url_probe(self) -> SafeUrlProbe:
        return self._url_probe

    def resolve_apps(self, *, refresh: bool = False) -> tuple[ManagedAppSpec, ...]:
        """Ermittelt die aktuellen Apps über `share.streamlit.io` (mit Fallback auf Cache/Settings)."""
        if self._settings.managed_apps and not self._settings.streamlit_cloud_user.strip() and not refresh:
            return self._settings.managed_apps
        if not refresh and self._cached_specs:
            return self._cached_specs
        try:
            discovered = self._discovery.discover_apps()
            self.last_discovery_error = ""
            if discovered:
                self._cached_specs = discovered
                return discovered
            return self._settings.managed_apps
        except ProbeError as exc:
            self.last_discovery_error = str(exc)
            logger.warning("Streamlit App-Discovery fehlgeschlagen: %s", exc)
            return self._cached_specs or self._settings.managed_apps

    def check_dashboard_url(self) -> UrlCheckResult | None:
        """Prüft die eigene Streamlit-URL des Dashboards (`STREAMLIT_APP_URL`)."""
        raw = self._settings.streamlit_app_url.strip()
        return self._url_probe.check_url(raw, app_id="dashboard") if raw else None

    def wake_sleeping_apps(self, snapshots: list[AppFleetSnapshot]) -> list[tuple[str, bool, str]]:
        """Sendet Wakeup-Signale parallel an alle nicht wachen überwachten Streamlit Cloud Apps."""
        targets = _wake_targets(snapshots)
        if not targets:
            return []
        with ThreadPoolExecutor(max_workers=len(targets)) as pool:
            return list(
                pool.map(
                    lambda s: (s.spec.title, *self._url_probe.wake_app(s.spec.streamlit_url.strip())),
                    targets,
                )
            )

    def _wait_until_specs_awake(
        self,
        specs: list[ManagedAppSpec],
        wait_timeout_seconds: float,
        poll_interval_seconds: float,
        sleep_fn: Callable[[float], None],
        on_progress: Callable[[float, str], None] | None = None,
    ) -> None:
        if not specs or wait_timeout_seconds <= 0 or poll_interval_seconds <= 0:
            return
        total = len(specs)
        pending, elapsed = list(specs), 0.0
        while pending and elapsed < wait_timeout_seconds:
            step = min(poll_interval_seconds, wait_timeout_seconds - elapsed)
            sleep_fn(step)
            elapsed += step
            with ThreadPoolExecutor(max_workers=len(pending)) as pool:
                url_results = list(pool.map(self._safe_check_app_url, pending))
            pending = [
                spec
                for spec, res in zip(pending, url_results, strict=True)
                if res is None or not res.is_streamlit_awake
            ]
            if on_progress:
                awake_cnt = total - len(pending)
                time_ratio = min(1.0, elapsed / wait_timeout_seconds)
                frac = min(0.88, 0.20 + 0.68 * max(awake_cnt / total, time_ratio * 0.75))
                if pending:
                    names = ", ".join(s.title for s in pending)
                    on_progress(
                        frac,
                        f"Waking Apps ({awake_cnt}/{total} Awake) — Booting: {names} ({int(elapsed)}s / {int(wait_timeout_seconds)}s)...",
                    )
                else:
                    on_progress(0.88, f"All {total} woken App(s) report Awake — verifying status...")

    def _safe_check_app_url(self, spec: ManagedAppSpec) -> UrlCheckResult | None:
        try:
            return self._url_probe.check_app_url(spec)
        except Exception:  # noqa: BLE001
            return None

    def wake_and_refresh_apps(
        self,
        snapshots: list[AppFleetSnapshot],
        repository: SqlDashboardRepository | None = None,
        wait_timeout_seconds: float = 90.0,
        poll_interval_seconds: float = 3.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        on_progress: Callable[[float, str], None] | None = None,
    ) -> tuple[list[tuple[str, bool, str]], list[AppFleetSnapshot]]:
        """Weckt schlafende Apps, wartet bis alle wach sind und aktualisiert alle Snapshots."""
        targets = _wake_targets(snapshots)
        if on_progress:
            names = ", ".join(s.spec.title for s in targets)
            msg = f"Sending wakeup signals ({names})..." if names else "Checking sleeping Apps..."
            on_progress(0.10, msg)
        wake_results = self.wake_sleeping_apps(snapshots)
        ok_titles = {title for title, ok, _ in wake_results if ok}
        poll_specs = [snap.spec for snap in targets if snap.spec.title in ok_titles]
        if poll_specs:
            if on_progress:
                names = ", ".join(s.title for s in poll_specs)
                on_progress(0.20, f"Wakeup sent — waiting for Apps to come Online ({names})...")
            self._wait_until_specs_awake(
                poll_specs,
                wait_timeout_seconds,
                poll_interval_seconds,
                sleep_fn,
                on_progress=on_progress,
            )
        if on_progress:
            on_progress(0.92, "Refreshing status of all Apps, Workers & DBs...")
        refreshed = self.check_all_apps(repository=repository, refresh_apps=False)
        if on_progress:
            on_progress(1.0, "Wake All completed.")
        return wake_results, refreshed

    def wake_and_refresh_single_app(
        self,
        spec: ManagedAppSpec,
        repository: SqlDashboardRepository | None = None,
        wait_timeout_seconds: float = 9.0,
        poll_interval_seconds: float = 3.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> tuple[bool, str, AppFleetSnapshot]:
        """Weckt eine einzelne App auf, wartet kurz auf den Start und aktualisiert ihren Snapshot."""
        ok, msg = self._url_probe.wake_app(spec.streamlit_url.strip())
        if ok:
            self._wait_until_specs_awake([spec], wait_timeout_seconds, poll_interval_seconds, sleep_fn)
        return ok, msg, self.check_single_app(spec, repository=repository)

    def trigger_and_refresh_worker(
        self,
        snapshot: AppFleetSnapshot,
        repository: SqlDashboardRepository | None = None,
        wait_timeout_seconds: float = 6.0,
        poll_interval_seconds: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        *,
        workflow_file: str | None = None,
    ) -> tuple[str, AppFleetSnapshot]:
        """Startet den gewählten GitHub Actions Worker, wartet kurz und aktualisiert den Snapshot."""
        workflows = snapshot.effective_workflows
        target_wf = (
            (workflow_file or "").strip()
            or (workflows[0].workflow_file if workflows else "")
            or snapshot.spec.primary_workflow.strip()
        )
        prev = next((w for w in workflows if w.workflow_file == target_wf), snapshot.workflow_check)
        msg = self._github_probe.trigger_workflow_dispatch(snapshot.spec, workflow_file=target_wf)
        self._github_probe.wait_for_triggered_run(
            snapshot.spec,
            prev.run_url,
            prev.started_at,
            wait_timeout_seconds,
            poll_interval_seconds,
            sleep_fn,
            workflow_file=target_wf,
        )
        return msg, self.check_single_app(snapshot.spec, repository=repository)

    def _build_integrated_db_specs(self) -> tuple[ManagedAppSpec, ...]:
        """Returns integrated modules (Alert-Bot, Research-Bot) with standalone Turso DBs."""
        integrated_defs: tuple[tuple[str, str, str, str], ...] = (
            ("alert_bot", "Alert-Bot", "🔔", "Integrated Alerts module (standalone Turso DB)"),
            ("research_bot", "Research-Bot", "🔬", "Integrated Research Orchestrator (standalone Turso DB)"),
        )
        specs: list[ManagedAppSpec] = []
        for app_id, title, icon, description in integrated_defs:
            overrides = resolve_env_app_overrides(app_id)
            turso_url = overrides.get("turso_url", "").strip()
            turso_key = overrides.get("turso_auth_token", "").strip()
            if not turso_url or not turso_key:
                continue
            specs.append(
                ManagedAppSpec(
                    app_id=app_id,
                    title=title,
                    streamlit_url="",
                    github_repo=self._settings.dashboard_repo,
                    turso_url=turso_url,
                    turso_auth_token=turso_key,
                    description=description,
                    icon=icon,
                    is_integrated=True,
                )
            )
        return tuple(specs)

    def check_single_app(
        self,
        spec: ManagedAppSpec,
        repository: SqlDashboardRepository | None = None,
        *,
        cached_workflows: tuple[WorkflowRunSummary, ...] | None = None,
    ) -> AppFleetSnapshot:
        """Prüft URL, alle Non-CI GitHub Actions Worker und optionale DB einer einzelnen App."""
        checked_at = _utc_now_iso()
        if spec.is_integrated:
            url_res = UrlCheckResult(
                app_id=spec.app_id,
                target_url="",
                health_endpoint_url="",
                status=HealthStatus.ONLINE,
                http_status_code=200,
                latency_ms=0,
                is_streamlit_awake=True,
                health_endpoint_ok=True,
                message="Integrated module",
                checked_at=checked_at,
            )
            wf_checks: tuple[WorkflowRunSummary, ...] = ()
            wf_primary = aggregate_workflow_summaries(spec, wf_checks)
            db_res = self._db_inspector.inspect_bot_database(spec)
            overall = (
                db_res.status
                if db_res.is_configured and db_res.status in {HealthStatus.OFFLINE, HealthStatus.DEGRADED}
                else HealthStatus.ONLINE
            )
            snapshot = AppFleetSnapshot(
                spec=spec,
                overall_status=overall,
                url_check=url_res,
                workflow_check=wf_primary,
                workflow_checks=wf_checks,
                db_check=db_res,
                checked_at=checked_at,
            )
            if repository is not None:
                repository.record_snapshot(snapshot)
            return snapshot

        url_res = self._url_probe.check_app_url(spec)
        if cached_workflows is not None:
            wf_checks = cached_workflows
        else:
            wf_checks = self._github_probe.check_app_workflows(spec)
        wf_primary = aggregate_workflow_summaries(spec, wf_checks)
        db_res = self._db_inspector.inspect_bot_database(spec)
        snapshot = AppFleetSnapshot(
            spec=spec,
            overall_status=derive_overall_health(url_res, wf_checks, db_res),
            url_check=url_res,
            workflow_check=wf_primary,
            workflow_checks=wf_checks,
            db_check=db_res,
            checked_at=checked_at,
        )
        if repository is not None:
            repository.record_snapshot(snapshot)
        return snapshot

    def refresh_quiet_all(self, current: list[AppFleetSnapshot]) -> list[AppFleetSnapshot]:
        """Hintergrund-Refresh: prüft URLs/DBs (und Workflows falls GitHub-Token aktiv ist)."""
        if not current:
            return self.check_all_apps(repository=None, refresh_apps=False)
        has_token = bool(getattr(self._github_probe, "has_token", True))
        with ThreadPoolExecutor(max_workers=len(current)) as pool:
            return list(
                pool.map(
                    lambda s: self.check_single_app(
                        s.spec,
                        None,
                        cached_workflows=None if has_token else s.effective_workflows,
                    ),
                    current,
                )
            )

    def check_all_apps(
        self,
        repository: SqlDashboardRepository | None = None,
        *,
        refresh_apps: bool = True,
    ) -> list[AppFleetSnapshot]:
        """Prüft alle dynamisch erkannten Apps plus integrierte DB-Module parallel."""
        discovered = list(self.resolve_apps(refresh=refresh_apps))
        seen_ids = {spec.app_id for spec in discovered}
        for int_spec in self._build_integrated_db_specs():
            if int_spec.app_id not in seen_ids:
                discovered.append(int_spec)
                seen_ids.add(int_spec.app_id)
        if not discovered:
            return []
        with ThreadPoolExecutor(max_workers=len(discovered)) as pool:
            snapshots = list(pool.map(lambda spec: self.check_single_app(spec, None), discovered))
        if repository is not None:
            for snap in snapshots:
                repository.record_snapshot(snap)
        return snapshots

"""Configuration loader for the integrated Research Orchestrator (standalone Turso/SQLite DB)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.config.settings import (
    PROJECT_ROOT,
    _load_local_secrets_mapping,
    get_secret_or_env,
)
from src.config.settings import (
    AppSettings as DashboardSettings,
)
from src.research.constants import (
    DEFAULT_MAX_CONCURRENT_LOCAL_JOBS,
    DEFAULT_SQLITE_REL_PATH,
    DEFAULT_STALE_JOB_MINUTES,
)
from src.research.enums import EmailProvider, ResearchDepth, WorkerMode

logger = logging.getLogger(__name__)
DEFAULT_RESEARCH_YAML: Path = PROJECT_ROOT / "config" / "research_settings.yaml"
DEFAULT_RESEARCH_EMAIL_FROM: str = "Research Bot <onboarding@resend.dev>"
DEFAULT_RESEARCH_GITHUB_REPO: str = "hschenke/bot-dashboard"
DEFAULT_RESEARCH_WORKFLOW_FILE: str = "run_research.yaml"


def _load_yaml_defaults(yaml_path: Path | None = None) -> dict[str, Any]:
    target = yaml_path or DEFAULT_RESEARCH_YAML
    if not target.is_file():
        return {}
    try:
        parsed = yaml.safe_load(target.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("Could not read research settings YAML (%s): %s", target, exc)
        return {}


def _is_placeholder(val: str) -> bool:
    clean = (val or "").strip().lower()
    return (
        not clean
        or clean.startswith("your_")
        or clean.startswith("dein_")
        or clean.startswith("re_your_")
        or clean.startswith("re_dein_")
        or "deine-datenbank" in clean
    )


def _clean_secret(key: str, local_secrets: dict[str, Any] | None = None) -> str:
    raw = get_secret_or_env(key, local_secrets=local_secrets)
    return "" if _is_placeholder(raw) else raw.strip()


def _parse_enum(enum_cls: Any, raw_value: str, fallback: Any) -> Any:
    cleaned = raw_value.strip().lower()
    for member in enum_cls:
        if member.value == cleaned:
            return member
    return fallback


def _resolve_research_db_credentials(local_secrets: dict[str, Any]) -> tuple[str, str]:
    """Resolves strictly Research-Bot's own Turso credentials without touching dashboard TURSO_URL."""
    turso_url = (
        get_secret_or_env("RESEARCH_BOT_TURSO_URL", local_secrets=local_secrets)
        or get_secret_or_env("RESEARCH_BOT_TURSO_DATABASE_URL", local_secrets=local_secrets)
    )
    turso_key = (
        get_secret_or_env("RESEARCH_BOT_TURSO_KEY", local_secrets=local_secrets)
        or get_secret_or_env("RESEARCH_BOT_TURSO_AUTH_TOKEN", local_secrets=local_secrets)
    )
    if _is_placeholder(turso_url) or _is_placeholder(turso_key):
        return "", ""
    return turso_url.strip(), turso_key.strip()


@dataclass(frozen=True)
class ResearchSettings:
    """Standalone Research Orchestrator settings (`repr=False` on all secrets)."""

    turso_url: str = ""
    turso_auth_token: str = field(default="", repr=False)
    sqlite_path: str = DEFAULT_SQLITE_REL_PATH

    worker_mode: WorkerMode = WorkerMode.AUTO
    github_token: str = field(default="", repr=False)
    github_repo: str = DEFAULT_RESEARCH_GITHUB_REPO
    github_branch: str = "main"
    github_workflow_file: str = DEFAULT_RESEARCH_WORKFLOW_FILE
    max_concurrent_local_jobs: int = DEFAULT_MAX_CONCURRENT_LOCAL_JOBS
    stale_job_timeout_minutes: int = DEFAULT_STALE_JOB_MINUTES

    email_provider: EmailProvider = EmailProvider.RESEND
    resend_api_key: str = field(default="", repr=False)
    email_to: str = ""
    email_from: str = DEFAULT_RESEARCH_EMAIL_FROM

    app_password: str = field(default="", repr=False)
    streamlit_app_url: str = ""
    default_language: str = "de"
    default_depth: ResearchDepth = ResearchDepth.FREE

    @property
    def has_turso_configured(self) -> bool:
        return bool(
            self.turso_url.strip()
            and self.turso_auth_token.strip()
            and not _is_placeholder(self.turso_url)
            and not _is_placeholder(self.turso_auth_token)
        )

    @property
    def has_github_worker_configured(self) -> bool:
        return bool(
            self.github_token.strip()
            and not _is_placeholder(self.github_token)
            and "/" in self.github_repo
        )

    @property
    def has_email_configured(self) -> bool:
        return bool(
            self.email_provider == EmailProvider.RESEND
            and self.resend_api_key.strip()
            and not _is_placeholder(self.resend_api_key)
        )


def load_research_settings(
    yaml_path: Path | None = None,
    dashboard_settings: DashboardSettings | None = None,
) -> ResearchSettings:
    """Loads standalone Research Orchestrator settings from ENV, `st.secrets`, and YAML."""
    yaml_cfg = _load_yaml_defaults(yaml_path)
    local_secrets = _load_local_secrets_mapping()
    turso_url, turso_key = _resolve_research_db_credentials(local_secrets)

    dash_repo = dashboard_settings.dashboard_repo.strip() if dashboard_settings else ""
    github_repo = (
        get_secret_or_env("RESEARCH_BOT_GITHUB_REPO", local_secrets=local_secrets).strip()
        or os.getenv("GITHUB_REPOSITORY", "").strip()
        or dash_repo
        or DEFAULT_RESEARCH_GITHUB_REPO
    )
    email_from = (
        get_secret_or_env("RESEARCH_BOT_EMAIL_FROM", local_secrets=local_secrets).strip()
        or get_secret_or_env("EMAIL_FROM", DEFAULT_RESEARCH_EMAIL_FROM, local_secrets=local_secrets).strip()
        or DEFAULT_RESEARCH_EMAIL_FROM
    )
    email_to = (
        get_secret_or_env("RESEARCH_BOT_EMAIL_TO", local_secrets=local_secrets).strip()
        or get_secret_or_env("EMAIL_TO", local_secrets=local_secrets).strip()
    )
    sqlite_path = (
        get_secret_or_env("RESEARCH_BOT_SQLITE_PATH", local_secrets=local_secrets).strip()
        or DEFAULT_SQLITE_REL_PATH
    )
    app_password = (
        dashboard_settings.app_password
        if dashboard_settings is not None and dashboard_settings.app_password
        else get_secret_or_env("APP_PASSWORD", local_secrets=local_secrets)
    )
    streamlit_url = (
        dashboard_settings.streamlit_app_url
        if dashboard_settings is not None and dashboard_settings.streamlit_app_url
        else get_secret_or_env("STREAMLIT_APP_URL", local_secrets=local_secrets)
    ).rstrip("/")
    raw_depth = str(yaml_cfg.get("default_depth", "free")).strip().lower()
    default_depth = ResearchDepth.PAID if raw_depth in {"paid", "deep", "standard"} else ResearchDepth.FREE

    return ResearchSettings(
        turso_url=turso_url,
        turso_auth_token=turso_key,
        sqlite_path=sqlite_path,
        worker_mode=_parse_enum(
            WorkerMode,
            get_secret_or_env("RESEARCH_BOT_WORKER_MODE", "", local_secrets=local_secrets)
            or get_secret_or_env("WORKER_MODE", "auto", local_secrets=local_secrets),
            WorkerMode.AUTO,
        ),
        github_token=(
            _clean_secret("GITHUB_TOKEN", local_secrets)
            or (dashboard_settings.github_token if dashboard_settings is not None else "")
        ),
        github_repo=github_repo,
        github_branch=get_secret_or_env("RESEARCH_BOT_GITHUB_BRANCH", "main", local_secrets=local_secrets),
        github_workflow_file=get_secret_or_env(
            "RESEARCH_BOT_WORKFLOW_FILE",
            DEFAULT_RESEARCH_WORKFLOW_FILE,
            local_secrets=local_secrets,
        ),
        max_concurrent_local_jobs=int(
            yaml_cfg.get("max_concurrent_local_jobs", DEFAULT_MAX_CONCURRENT_LOCAL_JOBS)
        ),
        stale_job_timeout_minutes=int(
            yaml_cfg.get("stale_job_timeout_minutes", DEFAULT_STALE_JOB_MINUTES)
        ),
        email_provider=_parse_enum(
            EmailProvider,
            get_secret_or_env("EMAIL_PROVIDER", "resend", local_secrets=local_secrets),
            EmailProvider.RESEND,
        ),
        resend_api_key=(
            _clean_secret("RESEND_API_KEY", local_secrets)
            or (dashboard_settings.resend_api_key if dashboard_settings is not None else "")
        ),
        email_to=email_to,
        email_from=email_from,
        app_password=app_password,
        streamlit_app_url=streamlit_url,
        default_language=str(yaml_cfg.get("default_language", "de")),
        default_depth=default_depth,
    )

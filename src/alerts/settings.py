"""Configuration loader for the integrated Alert-Bot module (standalone Turso/SQLite DB)."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from src.alerts.constants import (
    CANDIDATE_MODELS,
    DEFAULT_CHECK_INTERVAL_MINUTES,
    DEFAULT_COOLDOWN_MINUTES,
    DEFAULT_DECISION_PREFILTER_CONFIDENCE,
    DEFAULT_DECISION_PREFILTER_ENABLED,
    DEFAULT_DEEP_MODEL,
    DEFAULT_FAST_MODEL,
    DEFAULT_LOCAL_POLL_SECONDS,
    DEFAULT_MAX_LOCAL_WORKERS,
    DEFAULT_RULE_LOCK_SECONDS,
    DEFAULT_SQLITE_REL_PATH,
    MAX_CHECK_INTERVAL_MINUTES,
    MIN_CHECK_INTERVAL_MINUTES,
)
from src.alerts.enums import WorkerMode
from src.config.settings import (
    PROJECT_ROOT,
    _load_local_secrets_mapping,
    get_secret_or_env,
)
from src.config.settings import (
    AppSettings as DashboardSettings,
)

logger = logging.getLogger(__name__)
DEFAULT_ALERT_SETTINGS_YAML: Path = PROJECT_ROOT / "config" / "alert_settings.yaml"
DEFAULT_ALERT_EMAIL_FROM: str = "Alert Bot <onboarding@resend.dev>"
DEFAULT_ALERT_GITHUB_REPO: str = "hschenke/bot-dashboard"
DEFAULT_ALERT_WORKFLOW_FILE: str = "check_alerts.yaml"

MIN_DECISION_PREFILTER_CONFIDENCE: float = 0.50
MAX_DECISION_PREFILTER_CONFIDENCE: float = 0.99
MIN_COOLDOWN_MINUTES: int = 0
MAX_COOLDOWN_MINUTES: int = 10080

EDITABLE_ALERT_SETTING_KEYS: frozenset[str] = frozenset(
    {
        "decision_prefilter_enabled",
        "decision_prefilter_confidence",
        "default_check_interval_minutes",
        "default_cooldown_minutes",
    }
)


def _load_yaml_defaults(yaml_path: Path | None = None) -> dict[str, Any]:
    target = yaml_path or DEFAULT_ALERT_SETTINGS_YAML
    if not target.is_file():
        return {}
    try:
        parsed = yaml.safe_load(target.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("Could not read alert settings YAML (%s): %s", target, exc)
        return {}


def _parse_enum(enum_cls: Any, raw_value: str, fallback: Any) -> Any:
    cleaned = raw_value.strip().lower()
    for member in enum_cls:
        if member.value == cleaned:
            return member
    return fallback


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


def _clean_secret(
    key: str,
    local_secrets: dict[str, Any] | None = None,
) -> str:
    raw = get_secret_or_env(key, local_secrets=local_secrets)
    return "" if _is_placeholder(raw) else raw.strip()


def _parse_bool(raw_value: Any, fallback: bool) -> bool:
    if isinstance(raw_value, bool):
        return raw_value
    clean = str(raw_value or "").strip().lower()
    if clean in {"1", "true", "yes", "on"}:
        return True
    if clean in {"0", "false", "no", "off"}:
        return False
    return fallback


def _parse_confidence(raw_value: Any, fallback: float) -> float:
    clean = str(raw_value or "").strip()
    if not clean:
        return fallback
    try:
        parsed = float(clean)
    except ValueError:
        return fallback
    return min(MAX_DECISION_PREFILTER_CONFIDENCE, max(MIN_DECISION_PREFILTER_CONFIDENCE, parsed))


def _parse_int_clamped(raw_value: Any, fallback: int, minimum: int, maximum: int) -> int:
    if isinstance(raw_value, bool) or raw_value is None:
        return fallback
    clean = str(raw_value).strip()
    if not clean:
        return fallback
    try:
        parsed = int(float(clean))
    except (TypeError, ValueError):
        return fallback
    return min(maximum, max(minimum, parsed))


def merge_runtime_settings(
    base: AlertSettings,
    overrides: Mapping[str, Any] | None,
) -> AlertSettings:
    """Applies allowlisted DB runtime setting overrides onto a base AlertSettings instance."""
    if not overrides:
        return base
    updates: dict[str, Any] = {}
    for key, raw_value in overrides.items():
        if key not in EDITABLE_ALERT_SETTING_KEYS:
            continue
        if key == "decision_prefilter_enabled":
            updates[key] = _parse_bool(raw_value, base.decision_prefilter_enabled)
        elif key == "decision_prefilter_confidence":
            updates[key] = _parse_confidence(raw_value, base.decision_prefilter_confidence)
        elif key == "default_check_interval_minutes":
            updates[key] = _parse_int_clamped(
                raw_value,
                base.default_check_interval_minutes,
                MIN_CHECK_INTERVAL_MINUTES,
                MAX_CHECK_INTERVAL_MINUTES,
            )
        elif key == "default_cooldown_minutes":
            updates[key] = _parse_int_clamped(
                raw_value,
                base.default_cooldown_minutes,
                MIN_COOLDOWN_MINUTES,
                MAX_COOLDOWN_MINUTES,
            )
    return replace(base, **updates) if updates else base


def apply_db_settings_overrides(base: AlertSettings, repository: Any) -> AlertSettings:
    """Loads runtime settings from the repository and merges allowlisted overrides onto base."""
    getter = getattr(repository, "get_all_settings", None)
    if not callable(getter):
        return base
    try:
        raw_overrides = getter()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not load alert runtime settings from DB: %s", exc)
        return base
    if not isinstance(raw_overrides, Mapping):
        return base
    return merge_runtime_settings(base, raw_overrides)


@dataclass(frozen=True)
class PromptSettings:
    """System prompts for AI compiler, web search, metric extraction, and page-change checks."""

    compiler_system_prompt: str = ""
    web_search_system_prompt: str = ""
    metric_extract_system_prompt: str = ""
    page_change_system_prompt: str = ""


@dataclass(frozen=True)
class AlertSettings:
    """Standalone Alert-Bot configuration (`repr=False` on all secrets)."""

    gemini_api_key: str = field(default="", repr=False)
    gemini_fast_model: str = DEFAULT_FAST_MODEL
    gemini_deep_model: str = DEFAULT_DEEP_MODEL
    allowed_models: tuple[str, ...] = CANDIDATE_MODELS
    decision_prefilter_enabled: bool = DEFAULT_DECISION_PREFILTER_ENABLED
    decision_prefilter_confidence: float = DEFAULT_DECISION_PREFILTER_CONFIDENCE

    # Dedicated Alert-Bot database (never shares bot-dashboard's TURSO_URL/TURSO_KEY).
    turso_url: str = ""
    turso_auth_token: str = field(default="", repr=False)
    sqlite_path: str = DEFAULT_SQLITE_REL_PATH

    worker_mode: WorkerMode = WorkerMode.AUTO
    github_token: str = field(default="", repr=False)
    github_repo: str = DEFAULT_ALERT_GITHUB_REPO
    github_branch: str = "main"
    github_workflow_file: str = DEFAULT_ALERT_WORKFLOW_FILE
    local_scheduler_poll_seconds: int = DEFAULT_LOCAL_POLL_SECONDS
    max_concurrent_local_checks: int = DEFAULT_MAX_LOCAL_WORKERS
    rule_lock_seconds: int = DEFAULT_RULE_LOCK_SECONDS

    resend_api_key: str = field(default="", repr=False)
    email_to: str = ""
    email_from: str = DEFAULT_ALERT_EMAIL_FROM

    app_password: str = field(default="", repr=False)
    streamlit_app_url: str = ""
    default_language: str = "de"
    default_check_interval_minutes: int = DEFAULT_CHECK_INTERVAL_MINUTES
    default_cooldown_minutes: int = DEFAULT_COOLDOWN_MINUTES
    prompts: PromptSettings = field(default_factory=PromptSettings)

    @property
    def has_turso_configured(self) -> bool:
        return bool(
            self.turso_url.strip()
            and self.turso_auth_token.strip()
            and not _is_placeholder(self.turso_url)
            and not _is_placeholder(self.turso_auth_token)
        )

    @property
    def has_gemini_configured(self) -> bool:
        return bool(self.gemini_api_key.strip() and not _is_placeholder(self.gemini_api_key))

    @property
    def has_github_worker_configured(self) -> bool:
        return bool(
            self.github_token.strip()
            and not _is_placeholder(self.github_token)
            and "/" in self.github_repo
        )

    @property
    def has_email_configured(self) -> bool:
        return bool(self.resend_api_key.strip() and not _is_placeholder(self.resend_api_key))


# Alias for 1:1 compatibility with ported alert-bot modules.
AppSettings = AlertSettings


def _build_prompt_settings(yaml_cfg: dict[str, Any]) -> PromptSettings:
    raw_prompts = yaml_cfg.get("prompts")
    data = raw_prompts if isinstance(raw_prompts, dict) else {}
    return PromptSettings(
        compiler_system_prompt=str(data.get("compiler_system_prompt", "")).strip(),
        web_search_system_prompt=str(data.get("web_search_system_prompt", "")).strip(),
        metric_extract_system_prompt=str(data.get("metric_extract_system_prompt", "")).strip(),
        page_change_system_prompt=str(data.get("page_change_system_prompt", "")).strip(),
    )


def _resolve_alert_db_credentials(local_secrets: dict[str, Any]) -> tuple[str, str]:
    """Resolves strictly Alert-Bot's own Turso credentials without touching dashboard TURSO_URL."""
    turso_url = (
        get_secret_or_env("ALERT_BOT_TURSO_URL", local_secrets=local_secrets)
        or get_secret_or_env("ALERT_BOT_TURSO_DATABASE_URL", local_secrets=local_secrets)
    )
    turso_key = (
        get_secret_or_env("ALERT_BOT_TURSO_KEY", local_secrets=local_secrets)
        or get_secret_or_env("ALERT_BOT_TURSO_AUTH_TOKEN", local_secrets=local_secrets)
    )
    if _is_placeholder(turso_url) or _is_placeholder(turso_key):
        return "", ""
    return turso_url.strip(), turso_key.strip()


def load_alert_settings(
    yaml_path: Path | None = None,
    dashboard_settings: DashboardSettings | None = None,
) -> AlertSettings:
    """Loads standalone Alert-Bot settings from ENV, `st.secrets`, `.streamlit/secrets.toml` & YAML."""
    yaml_cfg = _load_yaml_defaults(yaml_path)
    local_secrets = _load_local_secrets_mapping()
    turso_url, turso_key = _resolve_alert_db_credentials(local_secrets)

    raw_models = yaml_cfg.get("allowed_models")
    models = (
        tuple(str(m).strip() for m in raw_models if str(m).strip())
        if isinstance(raw_models, list) and raw_models
        else CANDIDATE_MODELS
    )

    gemini_key = (
        _clean_secret("GEMINI_API_KEY", local_secrets)
        or _clean_secret("GEMINI_FREE_API_KEY", local_secrets)
        or _clean_secret("GEMINI_PAID_API_KEY", local_secrets)
    )
    if not gemini_key and dashboard_settings is not None:
        gemini_key = (
            dashboard_settings.gemini_api_key
            or dashboard_settings.gemini_free_api_key
            or dashboard_settings.gemini_paid_api_key
        )

    dash_repo = dashboard_settings.dashboard_repo.strip() if dashboard_settings else ""
    github_repo = (
        get_secret_or_env("ALERT_BOT_GITHUB_REPO", local_secrets=local_secrets).strip()
        or os.getenv("GITHUB_REPOSITORY", "").strip()
        or dash_repo
        or DEFAULT_ALERT_GITHUB_REPO
    )
    email_from = (
        get_secret_or_env("ALERT_BOT_EMAIL_FROM", local_secrets=local_secrets).strip()
        or get_secret_or_env("EMAIL_FROM", DEFAULT_ALERT_EMAIL_FROM, local_secrets=local_secrets).strip()
        or DEFAULT_ALERT_EMAIL_FROM
    )
    email_to = (
        get_secret_or_env("ALERT_BOT_EMAIL_TO", local_secrets=local_secrets).strip()
        or get_secret_or_env("EMAIL_TO", local_secrets=local_secrets).strip()
    )
    sqlite_path = (
        get_secret_or_env("ALERT_BOT_SQLITE_PATH", local_secrets=local_secrets).strip()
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

    raw_prefilter_enabled = get_secret_or_env(
        "ALERT_DECISION_PREFILTER_ENABLED", "", local_secrets=local_secrets
    )
    prefilter_enabled = _parse_bool(
        raw_prefilter_enabled if raw_prefilter_enabled.strip() else yaml_cfg.get("decision_prefilter_enabled"),
        DEFAULT_DECISION_PREFILTER_ENABLED,
    )
    raw_prefilter_conf = get_secret_or_env(
        "ALERT_DECISION_PREFILTER_CONFIDENCE", "", local_secrets=local_secrets
    )
    prefilter_conf = _parse_confidence(
        raw_prefilter_conf if raw_prefilter_conf.strip() else yaml_cfg.get("decision_prefilter_confidence"),
        DEFAULT_DECISION_PREFILTER_CONFIDENCE,
    )

    return AlertSettings(
        gemini_api_key=gemini_key,
        gemini_fast_model=get_secret_or_env("GEMINI_MODEL", DEFAULT_FAST_MODEL, local_secrets=local_secrets),
        gemini_deep_model=get_secret_or_env("GEMINI_DEEP_MODEL", DEFAULT_DEEP_MODEL, local_secrets=local_secrets),
        allowed_models=models,
        decision_prefilter_enabled=prefilter_enabled,
        decision_prefilter_confidence=prefilter_conf,
        turso_url=turso_url,
        turso_auth_token=turso_key,
        sqlite_path=sqlite_path,
        worker_mode=_parse_enum(
            WorkerMode,
            get_secret_or_env("ALERT_BOT_WORKER_MODE", "", local_secrets=local_secrets)
            or get_secret_or_env("WORKER_MODE", "auto", local_secrets=local_secrets),
            WorkerMode.AUTO,
        ),
        github_token=(
            _clean_secret("GITHUB_TOKEN", local_secrets)
            or (dashboard_settings.github_token if dashboard_settings is not None else "")
        ),
        github_repo=github_repo,
        github_branch=get_secret_or_env("ALERT_BOT_GITHUB_BRANCH", "main", local_secrets=local_secrets),
        github_workflow_file=get_secret_or_env(
            "ALERT_BOT_WORKFLOW_FILE",
            DEFAULT_ALERT_WORKFLOW_FILE,
            local_secrets=local_secrets,
        ),
        local_scheduler_poll_seconds=int(
            yaml_cfg.get("local_scheduler_poll_seconds", DEFAULT_LOCAL_POLL_SECONDS)
        ),
        max_concurrent_local_checks=int(
            yaml_cfg.get("max_concurrent_local_checks", DEFAULT_MAX_LOCAL_WORKERS)
        ),
        rule_lock_seconds=int(yaml_cfg.get("rule_lock_seconds", DEFAULT_RULE_LOCK_SECONDS)),
        resend_api_key=(
            _clean_secret("RESEND_API_KEY", local_secrets)
            or (dashboard_settings.resend_api_key if dashboard_settings is not None else "")
        ),
        email_to=email_to,
        email_from=email_from,
        app_password=app_password,
        streamlit_app_url=streamlit_url,
        default_language=str(yaml_cfg.get("default_language", "de")),
        default_check_interval_minutes=int(
            yaml_cfg.get("default_check_interval_minutes", DEFAULT_CHECK_INTERVAL_MINUTES)
        ),
        default_cooldown_minutes=int(
            yaml_cfg.get("default_cooldown_minutes", DEFAULT_COOLDOWN_MINUTES)
        ),
        prompts=_build_prompt_settings(yaml_cfg),
    )


def load_app_settings(yaml_path: Path | None = None) -> AlertSettings:
    """Alias for `load_alert_settings` for clean 1:1 compatibility with ported worker modules."""
    return load_alert_settings(yaml_path=yaml_path)

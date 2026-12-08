"""Sicheres Laden der Dashboard-Konfiguration aus ENV, Streamlit Secrets und YAML."""

from __future__ import annotations

import logging
import os
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from src.config.constants import (
    DEFAULT_BRAIN_SQLITE_REL_PATH,
    DEFAULT_SMTP_PORT,
    DEFAULT_SQLITE_REL_PATH,
)
from src.domain.models import ManagedAppSpec

if not os.getenv("PYTEST_CURRENT_TEST") and "pytest" not in sys.modules:
    load_dotenv()
logger = logging.getLogger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
_GIT_GITHUB_REMOTE_RE = re.compile(
    r"github\.com[:/](?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+?)(?:\.git)?/?$"
)


def _lookup_in_mapping(mapping: Any, key: str) -> str | None:
    """Sucht Schlüssel flach oder verschachtelt (`FOO_BAR` -> `[foo] bar`) in Mappings."""
    if not mapping or not hasattr(mapping, "get"):
        return None
    for cand in (key, key.lower()):
        val = mapping.get(cand)
        if val is not None:
            return str(val).strip()
    parts = key.split("_")
    for idx in range(1, len(parts)):
        prefix = "_".join(parts[:idx])
        suffix = "_".join(parts[idx:])
        for p_cand in (prefix, prefix.lower()):
            sec = mapping.get(p_cand)
            if hasattr(sec, "get"):
                for s_cand in (suffix, suffix.lower()):
                    s_val = sec.get(s_cand)
                    if s_val is not None:
                        return str(s_val).strip()
    return None


def _load_local_secrets_mapping() -> dict[str, Any]:
    """Liest `.streamlit/secrets.toml` genau einmal als Mapping ein (Performance)."""
    target = PROJECT_ROOT / ".streamlit" / "secrets.toml"
    if not target.is_file():
        return {}
    try:
        parsed = tomllib.loads(target.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, tomllib.TOMLDecodeError) as exc:
        logger.debug("Fehler beim Lesen von %s: %s", target, exc)
        return {}


def _read_local_secrets_toml(key: str, local_secrets: dict[str, Any] | None = None) -> str | None:
    data = local_secrets if local_secrets is not None else _load_local_secrets_mapping()
    return _lookup_in_mapping(data, key) if data else None


def _read_streamlit_secret(key: str) -> str | None:
    try:
        import streamlit as st

        if hasattr(st, "secrets"):
            return _lookup_in_mapping(st.secrets, key)
    except Exception as exc:
        logger.debug("Streamlit Secret '%s' nicht lesbar: %s", key, exc)
    return None


def get_secret_or_env(
    key: str,
    default: str = "",
    *,
    local_secrets: dict[str, Any] | None = None,
) -> str:
    """Ermittelt Konfigurationswert priorisiert aus ENV, `st.secrets` & `secrets.toml`."""
    env_val = os.getenv(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    return (
        _read_streamlit_secret(key)
        or _read_local_secrets_toml(key, local_secrets=local_secrets)
        or default
    )


def _load_yaml_defaults(yaml_path: Path | None = None) -> dict[str, Any]:
    target = yaml_path or (PROJECT_ROOT / "config" / "settings.yaml")
    if not target.is_file():
        return {}
    try:
        parsed = yaml.safe_load(target.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("Konnte settings.yaml nicht lesen (%s): %s", target, exc)
        return {}


def _is_placeholder(val: str) -> bool:
    clean = val.strip().lower()
    return (
        not clean
        or clean.startswith("your_")
        or clean.startswith("dein_")
        or "deine-datenbank" in clean
        or val.strip() == "AIzaSy..."
    )


def _clean_secret(key: str, local_secrets: dict[str, Any] | None = None) -> str:
    raw = get_secret_or_env(key, local_secrets=local_secrets)
    return "" if _is_placeholder(raw) else raw.strip()


def _detect_git_origin_repo(project_root: Path = PROJECT_ROOT) -> str:
    """Liest den eigenen GitHub-Repo-Slug (`owner/repo`) ohne Subprozess aus `.git/config`."""
    git_cfg = project_root / ".git" / "config"
    if not git_cfg.is_file():
        return ""
    try:
        in_origin = False
        for raw_line in git_cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if line.startswith("["):
                in_origin = line.lower() == '[remote "origin"]'
                continue
            if in_origin and line.lower().startswith("url"):
                _, _, value = line.partition("=")
                match = _GIT_GITHUB_REMOTE_RE.search(value.strip())
                if match:
                    return f"{match.group('owner')}/{match.group('repo')}"
    except OSError:
        return ""
    return ""


def _parse_excluded_apps(yaml_data: dict[str, Any], local_secrets: dict[str, Any]) -> tuple[str, ...]:
    raw_yaml = yaml_data.get("excluded_apps", [])
    items: list[str] = (
        [str(x).strip() for x in raw_yaml if str(x).strip()] if isinstance(raw_yaml, list) else []
    )
    raw_env = get_secret_or_env("EXCLUDED_STREAMLIT_APPS", local_secrets=local_secrets)
    if raw_env:
        items.extend(part.strip() for part in raw_env.split(",") if part.strip())
    return tuple(dict.fromkeys(items))


def resolve_env_app_overrides(
    app_id: str,
    local_secrets: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Liest optionale App-spezifische ENV/Secret-Werte dynamisch über `<APP_ID>_*`."""
    prefix = re.sub(r"[^A-Z0-9]+", "_", (app_id or "").strip().upper()).strip("_")
    if not prefix:
        return {"turso_url": "", "turso_auth_token": "", "primary_workflow": ""}
    secrets_map = local_secrets if local_secrets is not None else _load_local_secrets_mapping()
    turso_url = get_secret_or_env(f"{prefix}_TURSO_URL", local_secrets=secrets_map)
    turso_key = get_secret_or_env(f"{prefix}_TURSO_KEY", local_secrets=secrets_map)
    return {
        "turso_url": "" if _is_placeholder(turso_url) else turso_url.strip(),
        "turso_auth_token": "" if _is_placeholder(turso_key) else turso_key.strip(),
        "primary_workflow": get_secret_or_env(
            f"{prefix}_WORKFLOW", local_secrets=secrets_map
        ).strip(),
    }


@dataclass(frozen=True)
class AppSettings:
    """Zentrales Konfigurationsobjekt (`repr=False` auf allen Geheimnissen)."""

    gemini_api_key: str = field(default="", repr=False)
    gemini_free_api_key: str = field(default="", repr=False)
    gemini_paid_api_key: str = field(default="", repr=False)
    browserbase_api_key: str = field(default="", repr=False)
    browserbase_project_id: str = ""
    brave_search_api_key: str = field(default="", repr=False)
    tavily_api_key: str = field(default="", repr=False)
    serper_api_key: str = field(default="", repr=False)
    firecrawl_api_key: str = field(default="", repr=False)
    reddit_client_id: str = field(default="", repr=False)
    reddit_client_secret: str = field(default="", repr=False)
    groq_api_key: str = field(default="", repr=False)
    groq_paid_api_key: str = field(default="", repr=False)
    openrouter_api_key: str = field(default="", repr=False)
    openrouter_paid_api_key: str = field(default="", repr=False)
    cerebras_api_key: str = field(default="", repr=False)
    cerebras_paid_api_key: str = field(default="", repr=False)
    mistral_api_key: str = field(default="", repr=False)
    mistral_paid_api_key: str = field(default="", repr=False)

    github_token: str = field(default="", repr=False)
    turso_url: str = ""
    turso_auth_token: str = field(default="", repr=False)
    sqlite_path: str = DEFAULT_SQLITE_REL_PATH
    brain_turso_url: str = ""
    brain_turso_auth_token: str = field(default="", repr=False)
    brain_secret_key: str = field(default="", repr=False)
    brain_sqlite_path: str = DEFAULT_BRAIN_SQLITE_REL_PATH

    app_password: str = field(default="", repr=False)
    streamlit_app_url: str = ""
    streamlit_cloud_user: str = ""
    dashboard_repo: str = ""
    excluded_apps: tuple[str, ...] = ()
    default_language: str = "de"
    managed_apps: tuple[ManagedAppSpec, ...] = ()
    alert_smtp_host: str = ""
    alert_smtp_port: int = DEFAULT_SMTP_PORT
    alert_smtp_user: str = field(default="", repr=False)
    alert_smtp_password: str = field(default="", repr=False)
    alert_email_from: str = ""
    alert_email_to: str = ""
    alert_smtp_use_ssl: bool = False

    @property
    def has_gemini_configured(self) -> bool:
        return any(
            not _is_placeholder(k)
            for k in (self.gemini_free_api_key, self.gemini_paid_api_key, self.gemini_api_key)
        )

    @property
    def has_any_ai_key_configured(self) -> bool:
        return any(
            not _is_placeholder(k)
            for k in (
                self.gemini_api_key,
                self.gemini_free_api_key,
                self.gemini_paid_api_key,
                self.groq_api_key,
                self.groq_paid_api_key,
                self.openrouter_api_key,
                self.openrouter_paid_api_key,
                self.cerebras_api_key,
                self.cerebras_paid_api_key,
                self.mistral_api_key,
                self.mistral_paid_api_key,
            )
        )

    @property
    def has_github_token(self) -> bool:
        return not _is_placeholder(self.github_token)

    @property
    def has_turso_configured(self) -> bool:
        return not _is_placeholder(self.turso_url) and not _is_placeholder(self.turso_auth_token)

    @property
    def has_alert_smtp_configured(self) -> bool:
        return bool(
            self.alert_smtp_host.strip()
            and self.alert_smtp_user.strip()
            and self.alert_smtp_password.strip()
        )

    def get_app_spec(self, app_id: str) -> ManagedAppSpec:
        for spec in self.managed_apps:
            if spec.app_id == app_id:
                return spec
        raise KeyError(f"Unbekannte App-ID: {app_id}")


def _parse_smtp_port(raw_port: str) -> int:
    try:
        parsed = int((raw_port or "").strip())
    except ValueError:
        return DEFAULT_SMTP_PORT
    return parsed if 1 <= parsed <= 65535 else DEFAULT_SMTP_PORT


def _parse_bool_flag(raw: str) -> bool:
    return (raw or "").strip().lower() in {"1", "true", "yes", "on"}


def load_app_settings(
    yaml_path: Path | None = None,
    allow_sibling_env_fallback: bool = False,  # noqa: ARG001
) -> AppSettings:
    """Lädt und validiert die Dashboard-Konfiguration generisch aus ENV, Secrets & YAML."""
    data = _load_yaml_defaults(yaml_path)
    local_secrets = _load_local_secrets_mapping()

    dashboard_repo = (
        get_secret_or_env("GITHUB_REPOSITORY", local_secrets=local_secrets).strip()
        or _detect_git_origin_repo()
    )
    repo_owner = dashboard_repo.split("/", 1)[0].strip() if "/" in dashboard_repo else ""
    cloud_user = (
        get_secret_or_env(
            "STREAMLIT_CLOUD_USER",
            str(data.get("streamlit_cloud_user", "") or "").strip(),
            local_secrets=local_secrets,
        ).strip()
        or get_secret_or_env("GITHUB_REPOSITORY_OWNER", local_secrets=local_secrets).strip()
        or repo_owner
    )

    return AppSettings(
        gemini_api_key=_clean_secret("GEMINI_API_KEY", local_secrets),
        gemini_free_api_key=_clean_secret("GEMINI_FREE_API_KEY", local_secrets),
        gemini_paid_api_key=_clean_secret("GEMINI_PAID_API_KEY", local_secrets),
        browserbase_api_key=_clean_secret("BROWSERBASE_API_KEY", local_secrets),
        browserbase_project_id=get_secret_or_env(
            "BROWSERBASE_PROJECT_ID", local_secrets=local_secrets
        ),
        brave_search_api_key=(
            _clean_secret("BRAVE_SEARCH_API_KEY", local_secrets)
            or _clean_secret("BRAVE_API_KEY", local_secrets)
        ),
        tavily_api_key=_clean_secret("TAVILY_API_KEY", local_secrets),
        serper_api_key=_clean_secret("SERPER_API_KEY", local_secrets),
        firecrawl_api_key=_clean_secret("FIRECRAWL_API_KEY", local_secrets),
        reddit_client_id=_clean_secret("REDDIT_CLIENT_ID", local_secrets),
        reddit_client_secret=_clean_secret("REDDIT_CLIENT_SECRET", local_secrets),
        groq_api_key=_clean_secret("GROQ_API_KEY", local_secrets),
        groq_paid_api_key=_clean_secret("GROQ_PAID_API_KEY", local_secrets),
        openrouter_api_key=_clean_secret("OPENROUTER_API_KEY", local_secrets),
        openrouter_paid_api_key=_clean_secret("OPENROUTER_PAID_API_KEY", local_secrets),
        cerebras_api_key=_clean_secret("CEREBRAS_API_KEY", local_secrets),
        cerebras_paid_api_key=_clean_secret("CEREBRAS_PAID_API_KEY", local_secrets),
        mistral_api_key=_clean_secret("MISTRAL_API_KEY", local_secrets),
        mistral_paid_api_key=_clean_secret("MISTRAL_PAID_API_KEY", local_secrets),
        github_token=_clean_secret("GITHUB_TOKEN", local_secrets),
        turso_url=get_secret_or_env("TURSO_URL", local_secrets=local_secrets),
        turso_auth_token=get_secret_or_env("TURSO_KEY", local_secrets=local_secrets),
        sqlite_path=get_secret_or_env(
            "SQLITE_PATH", DEFAULT_SQLITE_REL_PATH, local_secrets=local_secrets
        ),
        brain_turso_url=get_secret_or_env("BRAIN_TURSO_URL", local_secrets=local_secrets),
        brain_turso_auth_token=get_secret_or_env("BRAIN_TURSO_KEY", local_secrets=local_secrets),
        brain_secret_key=_clean_secret("BRAIN_SECRET_KEY", local_secrets),
        brain_sqlite_path=get_secret_or_env(
            "BRAIN_SQLITE_PATH", DEFAULT_BRAIN_SQLITE_REL_PATH, local_secrets=local_secrets
        ),
        app_password=get_secret_or_env("APP_PASSWORD", local_secrets=local_secrets),
        streamlit_app_url=get_secret_or_env("STREAMLIT_APP_URL", local_secrets=local_secrets),
        streamlit_cloud_user=cloud_user,
        dashboard_repo=dashboard_repo,
        excluded_apps=_parse_excluded_apps(data, local_secrets),
        default_language=str(data.get("default_language", "de")),
        alert_smtp_host=get_secret_or_env("ALERT_SMTP_HOST", local_secrets=local_secrets),
        alert_smtp_port=_parse_smtp_port(
            get_secret_or_env("ALERT_SMTP_PORT", local_secrets=local_secrets)
        ),
        alert_smtp_user=_clean_secret("ALERT_SMTP_USER", local_secrets),
        alert_smtp_password=_clean_secret("ALERT_SMTP_PASSWORD", local_secrets),
        alert_email_from=get_secret_or_env("ALERT_EMAIL_FROM", local_secrets=local_secrets),
        alert_email_to=get_secret_or_env("ALERT_EMAIL_TO", local_secrets=local_secrets),
        alert_smtp_use_ssl=_parse_bool_flag(
            get_secret_or_env("ALERT_SMTP_USE_SSL", local_secrets=local_secrets)
        ),
    )

"""Whitelist-Validierung, Pfadschutz und Sanitization für Ausgaben und Parameter."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlparse

from src.config.constants import ALLOWED_URL_SCHEMES
from src.domain.exceptions import ValidationError

_GITHUB_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}/[A-Za-z0-9_.-]{1,64}$")
_WORKFLOW_FILE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}\.ya?ml$")
_SQL_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_STREAMLIT_USER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_NON_SLUG_RE = re.compile(r"[^a-z0-9]+")


def validate_sql_identifier(identifier: str) -> str:
    """Validiert Tabellen- und Spaltennamen strikt gegen SQL-Injection."""
    cleaned = (identifier or "").strip()
    if not _SQL_IDENTIFIER_RE.match(cleaned):
        raise ValidationError(f"Ungültiger SQL-Bezeichner: '{identifier}'.")
    return cleaned


def quote_sql_identifier(identifier: str) -> str:
    """Validiert und umschließt einen SQL-Bezeichner sicher mit doppelten Anführungszeichen."""
    return f'"{validate_sql_identifier(identifier)}"'


def validate_streamlit_username(username: str) -> str:
    """Validiert einen GitHub-/Streamlit-Cloud-Benutzernamen für Profil-API-Pfade."""
    cleaned = (username or "").strip()
    if not _STREAMLIT_USER_RE.match(cleaned):
        raise ValidationError(f"Ungültiger Streamlit-Cloud-Benutzername: '{username}'.")
    return cleaned


def normalize_app_id(raw_value: str) -> str:
    """Erzeugt eine deterministische, sichere App-ID im `snake_case`-Format."""
    slug = _NON_SLUG_RE.sub("_", (raw_value or "").strip().lower()).strip("_")
    return slug[:64] or "app"


def validate_github_repo_slug(repo: str) -> str:
    """Validiert ein GitHub-Repository im Format `owner/repo`."""
    cleaned = (repo or "").strip().strip("/")
    if not _GITHUB_REPO_RE.match(cleaned):
        raise ValidationError(f"Ungültiges GitHub-Repository-Format: '{repo}'.")
    return cleaned


def validate_workflow_filename(filename: str) -> str:
    """Validiert den Dateinamen eines GitHub Actions Workflows (`*.yaml` / `*.yml`)."""
    cleaned = (filename or "").strip()
    if not _WORKFLOW_FILE_RE.match(cleaned):
        raise ValidationError(f"Ungültiger Workflow-Dateiname: '{filename}'.")
    return cleaned


def sanitize_display_url(url: str) -> str:
    """Erlaubt ausschließlich sichere `http`/`https`-Links für die UI-Darstellung."""
    cleaned = (url or "").strip()
    if not cleaned:
        return "#"
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ALLOWED_URL_SCHEMES or not parsed.netloc:
        return "#"
    return cleaned


def resolve_safe_sqlite_path(
    base_dir: Path, raw_path: str, allow_workspace_parent: bool = False
) -> Path:
    """
    Löst einen SQLite-Dateipfad sicher gegen Path-Traversal auf.
    Für eigene DBs gilt `base_dir`, für Nachbar-Apps optional `base_dir.parent`.
    """
    cleaned = (raw_path or "").strip()
    if not cleaned:
        raise ValidationError("Leerer SQLite-Dateipfad.")

    anchor = base_dir.parent.resolve() if allow_workspace_parent else base_dir.resolve()
    candidate = (base_dir / cleaned).resolve()
    if not candidate.is_relative_to(anchor):
        raise ValidationError(
            f"Sicherheitsverletzung: Pfad '{raw_path}' liegt außerhalb des erlaubten Bereichs."
        )
    return candidate

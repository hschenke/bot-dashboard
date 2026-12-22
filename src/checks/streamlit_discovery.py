"""Automatische App-Erkennung über das öffentliche Streamlit Community Cloud Profil."""

from __future__ import annotations

import json
import logging
import re
from typing import Any
from urllib.parse import urlparse

import requests

from src.config.constants import (
    GITHUB_API_TIMEOUT_SECONDS,
    HTTP_TIMEOUT_TUPLE,
    MAX_RESPONSE_BYTES,
    STREAMLIT_PROFILE_API_BASE,
)
from src.config.settings import AppSettings, resolve_env_app_overrides
from src.domain.exceptions import ProbeError, SSRFBlockedError, ValidationError
from src.domain.models import ManagedAppSpec
from src.security.sanitization import (
    normalize_app_id,
    sanitize_display_url,
    validate_github_repo_slug,
    validate_streamlit_username,
)
from src.security.ssrf_guard import DnsResolver, validate_safe_external_url

logger = logging.getLogger(__name__)
_GITHUB_URL_REPO_RE = re.compile(r"^/([^/]+)/([^/]+?)(?:\.git)?/?$")
_BUILTIN_EXCLUDED_APPS: frozenset[str] = frozenset(
    {"alert_bot", "alert-bot", "research_bot", "research-bot"}
)


def normalize_url_key(url: str) -> str:
    """Normalisiert eine URL zum zuverlässigen Vergleich (ohne trailing Slash/Case)."""
    cleaned = (url or "").strip().lower().rstrip("/")
    return cleaned


def extract_github_repo_slug(github_url: str) -> str:
    """Extrahiert und validiert `owner/repo` aus einer GitHub-URL."""
    raw = (github_url or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    if (parsed.hostname or "").lower() not in {"github.com", "www.github.com"}:
        return ""
    match = _GITHUB_URL_REPO_RE.match(parsed.path or "")
    if not match:
        return ""
    candidate = f"{match.group(1)}/{match.group(2)}"
    try:
        return validate_github_repo_slug(candidate)
    except ValidationError:
        return ""


def clean_streamlit_app_title(raw_title: str, github_repo: str = "", app_url: str = "") -> str:
    """Bereinigt den Streamlit-Titel auf den Kurznamen vor `|` mit lesbarem Fallback."""
    primary = (raw_title or "").split("|", 1)[0].strip()
    if primary and primary.lower() != "streamlit":
        return primary[:80]
    fallback_seed = github_repo.rsplit("/", 1)[-1] if "/" in github_repo else ""
    if not fallback_seed and app_url:
        host = (urlparse(app_url).hostname or "").split(".", 1)[0]
        fallback_seed = host
    words = [w for w in re.split(r"[-_\s]+", fallback_seed) if w]
    return " ".join(w.capitalize() for w in words)[:80] or "Streamlit App"


def _derive_app_id(github_repo: str, app_url: str, title: str) -> str:
    if "/" in github_repo:
        return normalize_app_id(github_repo.rsplit("/", 1)[-1])
    host_prefix = (urlparse(app_url).hostname or "").split(".", 1)[0]
    return normalize_app_id(host_prefix or title)


def _is_excluded_app(
    *,
    app_id: str,
    github_repo: str,
    app_url: str,
    settings: AppSettings,
) -> bool:
    norm_url = normalize_url_key(app_url)
    dash_url = normalize_url_key(settings.streamlit_app_url)
    if dash_url and norm_url == dash_url:
        return True

    norm_repo = github_repo.strip().lower()
    dash_repo = settings.dashboard_repo.strip().lower()
    if dash_repo and norm_repo and norm_repo == dash_repo:
        return True

    repo_name = norm_repo.rsplit("/", 1)[-1] if "/" in norm_repo else ""
    if app_id.lower() in _BUILTIN_EXCLUDED_APPS or repo_name in _BUILTIN_EXCLUDED_APPS:
        return True
    for raw_ex in settings.excluded_apps:
        ex = raw_ex.strip().lower()
        if not ex:
            continue
        if ex in {app_id.lower(), norm_repo, repo_name, norm_url} or normalize_app_id(ex) == app_id:
            return True
    return False


def _read_bounded_json(resp: requests.Response) -> dict[str, Any]:
    chunks: list[bytes] = []
    total = 0
    for chunk in resp.iter_content(chunk_size=16_384):
        if not chunk:
            continue
        total += len(chunk)
        if total > MAX_RESPONSE_BYTES:
            chunks.append(chunk[: MAX_RESPONSE_BYTES - (total - len(chunk))])
            break
        chunks.append(chunk)
    decoded = b"".join(chunks).decode(resp.encoding or "utf-8", errors="replace")
    parsed = json.loads(decoded)
    return parsed if isinstance(parsed, dict) else {}


class StreamlitCloudDiscovery:
    """Liest alle öffentlichen Apps eines Streamlit Community Cloud Profils dynamisch aus."""

    def __init__(
        self,
        settings: AppSettings,
        session: requests.Session | None = None,
        dns_resolver: DnsResolver | None = None,
        local_secrets: dict[str, Any] | None = None,
    ) -> None:
        self._settings = settings
        self._session = session or requests.Session()
        self._session.headers.update({"User-Agent": "BotDashboard-Discovery/0.23"})
        self._dns_resolver = dns_resolver
        self._local_secrets = local_secrets

    def _validate_url(self, url: str) -> str:
        if self._dns_resolver is not None:
            return validate_safe_external_url(url, dns_resolver=self._dns_resolver)
        return validate_safe_external_url(url)

    def _resolve_username(self) -> str:
        if self._settings.streamlit_cloud_user.strip():
            return validate_streamlit_username(self._settings.streamlit_cloud_user)
        if not self._settings.has_github_token:
            raise ProbeError(
                "Kein Streamlit-Cloud-Benutzername ermittelbar. Bitte STREAMLIT_CLOUD_USER setzen."
            )
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {self._settings.github_token}",
        }
        try:
            resp = self._session.get(
                "https://api.github.com/user",
                headers=headers,
                timeout=GITHUB_API_TIMEOUT_SECONDS,
            )
            if resp.status_code == 200:
                login = str(resp.json().get("login", "") or "").strip()
                if login:
                    return validate_streamlit_username(login)
        except (requests.RequestException, ValueError, ValidationError) as exc:
            logger.debug("GitHub /user Fallback fehlgeschlagen: %s", exc)
        raise ProbeError(
            "Kein Streamlit-Cloud-Benutzername ermittelbar. Bitte STREAMLIT_CLOUD_USER setzen."
        )

    def discover_apps(self) -> tuple[ManagedAppSpec, ...]:
        """Ruft `share.streamlit.io/api/v2/profiles/<user>` ab und erstellt `ManagedAppSpec`s."""
        try:
            username = self._resolve_username()
            profile_url = self._validate_url(f"{STREAMLIT_PROFILE_API_BASE}/{username}")
        except (ValidationError, SSRFBlockedError) as exc:
            raise ProbeError(f"Ungültiges Streamlit-Profil: {exc}") from exc

        try:
            resp = self._session.get(
                profile_url,
                timeout=HTTP_TIMEOUT_TUPLE,
                allow_redirects=False,
                stream=True,
            )
            try:
                if resp.status_code != 200:
                    raise ProbeError(
                        f"Streamlit-Profil API antwortete mit HTTP {resp.status_code}."
                    )
                payload = _read_bounded_json(resp)
            finally:
                resp.close()
        except (requests.RequestException, ValueError) as exc:
            raise ProbeError(f"Streamlit-Profil konnte nicht geladen werden: {exc}") from exc

        raw_apps = payload.get("apps", [])
        if not isinstance(raw_apps, list):
            return ()

        specs: list[ManagedAppSpec] = []
        seen_urls: set[str] = set()
        seen_ids: set[str] = set()
        for entry in raw_apps:
            if not isinstance(entry, dict):
                continue
            app_url = sanitize_display_url(str(entry.get("appUrl", "") or ""))
            if app_url == "#":
                continue
            norm_url = normalize_url_key(app_url)
            if norm_url in seen_urls:
                continue
            github_repo = extract_github_repo_slug(str(entry.get("gitHubUrl", "") or ""))
            title = clean_streamlit_app_title(
                str(entry.get("title", "") or ""), github_repo=github_repo, app_url=app_url
            )
            app_id = _derive_app_id(github_repo, app_url, title)
            if _is_excluded_app(
                app_id=app_id,
                github_repo=github_repo,
                app_url=app_url,
                settings=self._settings,
            ):
                continue
            unique_id = app_id
            suffix = 2
            while unique_id in seen_ids:
                unique_id = f"{app_id}_{suffix}"
                suffix += 1
            seen_urls.add(norm_url)
            seen_ids.add(unique_id)

            overrides = resolve_env_app_overrides(unique_id, local_secrets=self._local_secrets)
            specs.append(
                ManagedAppSpec(
                    app_id=unique_id,
                    title=title,
                    streamlit_url=app_url,
                    github_repo=github_repo,
                    primary_workflow=overrides["primary_workflow"],
                    turso_url=overrides["turso_url"],
                    turso_auth_token=overrides["turso_auth_token"],
                )
            )

        specs.sort(key=lambda item: (item.title.casefold(), item.app_id))
        return tuple(specs)

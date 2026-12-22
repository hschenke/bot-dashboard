"""Zentrale, benannte Konstanten ohne Magic Numbers oder Magic Strings."""

from __future__ import annotations

# HTTP & Netzwerk-Timeouts (DoS-Prävention)
HTTP_CONNECT_TIMEOUT_SECONDS: float = 4.0
HTTP_READ_TIMEOUT_SECONDS: float = 10.0
HTTP_TIMEOUT_TUPLE: tuple[float, float] = (
    HTTP_CONNECT_TIMEOUT_SECONDS,
    HTTP_READ_TIMEOUT_SECONDS,
)
MAX_HTTP_REDIRECTS: int = 5
MAX_RESPONSE_BYTES: int = 512 * 1024  # 512 KB reichen für Health- & Profil-Checks

# Streamlit Community Cloud Discovery
STREAMLIT_PROFILE_API_BASE: str = "https://share.streamlit.io/api/v2/profiles"

# Turso & Datenbank-Grenzwerte
TURSO_HTTP_TIMEOUT_SECONDS: float = 10.0
TURSO_BATCH_SIZE: int = 20
DEFAULT_HTTP_RETRIES: int = 2
RETRY_BACKOFF_BASE_SECONDS: float = 0.6
SQLITE_TIMEOUT_SECONDS: float = 10.0
MAX_INSPECTED_TABLES_PER_DB: int = 40
MAX_SAMPLED_TABLES_PER_DB: int = 8
DEFAULT_TURSO_STORAGE_LIMIT_MB: float = 5120.0
DEFAULT_TURSO_STORAGE_WARN_PCT: int = 80

# GitHub API Grenzwerte & CI-Ausschlussliste
GITHUB_API_TIMEOUT_SECONDS: float = 10.0
CI_WORKFLOW_FILENAMES: frozenset[str] = frozenset(
    {
        "ci.yaml",
        "ci.yml",
        "test.yaml",
        "test.yml",
        "tests.yaml",
        "tests.yml",
        "lint.yaml",
        "lint.yml",
        "codeql.yaml",
        "codeql.yml",
        "dependabot.yaml",
        "dependabot.yml",
    }
)

# SSRF-Whitelist
ALLOWED_URL_SCHEMES: frozenset[str] = frozenset({"http", "https"})
ALLOWED_HTTP_PORTS: frozenset[int] = frozenset({80, 443, 8080, 8443})

# Persistenz & Grenzwerte
DEFAULT_SQLITE_REL_PATH: str = "data/bot_dashboard.db"
DEFAULT_BRAIN_SQLITE_REL_PATH: str = "data/ai_brain.db"
MAX_RECENT_ITEMS_PER_APP: int = 8
MAX_DB_ISSUES_PER_APP: int = 10
MAX_CHECK_LOG_HISTORY: int = 60

# Auth, 30-Tage-Cookie & Brute-Force-Schutz
AUTH_COOKIE_NAME: str = "bot_dashboard_auth_token"
AUTH_COOKIE_MAX_AGE_SECONDS: int = 30 * 24 * 3600  # 30 Tage
ADMIN_TOKEN_MAX_AGE_SECONDS: int = 30 * 24 * 3600  # 30 Tage
AUTH_SESSION_CACHE_TTL_SECONDS: float = 60.0
CLOCK_SKEW_TOLERANCE_SECONDS: int = 120
MAX_FAILED_LOGIN_ATTEMPTS: int = 5
LOGIN_LOCKOUT_SECONDS: int = 300

# Fleet-Cache, Frische-Anzeige & Live-Polling
FLEET_CACHE_TTL_SECONDS: float = 300.0
FLEET_STALE_BADGE_SECONDS: float = 900.0
FAST_POLL_INTERVAL_SECONDS: int = 6
STEADY_POLL_INTERVAL_SECONDS: int = 300
STEADY_TICK_INTERVAL_SECONDS: int = 30
STEADY_RETRY_BACKOFF_SECONDS: float = 60.0

# AI-Brain UI-Cache, Frische-Anzeige & Live-Polling (Verbrauch & Logs)
AI_UI_CACHE_TTL_SECONDS: float = 30.0
AI_STALE_BADGE_SECONDS: float = 180.0
AI_SWR_POLL_INTERVAL_SECONDS: int = 2
AI_LIVE_POLL_INTERVAL_SECONDS: int = 30
AI_FRESHNESS_RERUN_SECONDS: float = 55.0

# Alerts, Research & Turso DB UI-Caches (SWR)
ALERTS_UI_CACHE_TTL_SECONDS: float = 30.0
RESEARCH_UI_CACHE_TTL_SECONDS: float = 20.0
DB_STORAGE_POLICY_CACHE_TTL_SECONDS: float = 60.0
RESEARCH_PREVIEW_CACHE_TTL_SECONDS: float = 60.0
UI_SWR_POLL_INTERVAL_SECONDS: int = 2

# Resend E-Mail-Benachrichtigungen für Speicherlimits
RESEND_API_URL: str = "https://api.resend.com/emails"
RESEND_TIMEOUT_SECONDS: float = 15.0
DEFAULT_ALERT_EMAIL_FROM: str = "Holli Dashboard <onboarding@resend.dev>"
STORAGE_ALERT_EMAIL_COOLDOWN_HOURS: int = 24

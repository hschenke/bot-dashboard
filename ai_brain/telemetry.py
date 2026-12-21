"""Automatische Herkunfts-Erkennung (Wer/Wo) & datensparsame Zugriffs-Telemetrie für `ai_brain`."""

from __future__ import annotations

import datetime
import itertools
import os
import re
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

from ai_brain.models import BrainAccessLogEntry

_KNOWN_CALLER_PATTERNS: tuple[tuple[str, str], ...] = (
    ("alert-bot", "Alert-Bot"),
    ("alert_bot", "Alert-Bot"),
    ("news-bot", "News-Bot"),
    ("news_bot", "News-Bot"),
    ("research-bot", "Research-Bot"),
    ("research_bot", "Research-Bot"),
    ("youtube-upload-bot", "YouTube-Upload-Bot"),
    ("youtube_upload_bot", "YouTube-Upload-Bot"),
    ("bot-dashboard", "Dashboard"),
    ("bot_dashboard", "Dashboard"),
)
_SECRET_SNIPPET_RE = re.compile(
    r"(?:(?:aib_|kib_|gsk_|sk-or-v1-|sk-or-|sk-|fc-)[A-Za-z0-9_\-]{8,}|AIza[A-Za-z0-9_\-]{12,}|tvly-[A-Za-z0-9_\-]{10,}|Bearer\s+\S+)",
    re.IGNORECASE,
)
_WS_RE = re.compile(r"\s+")
MAX_LOG_SUMMARY_CHARS: int = 160
_LOG_ID_SEQ = itertools.count(1)


def normalize_caller_label(raw: str) -> str:
    """Ordnet einen rohen App-/Repo-/URL-Namen einem sauberen Anzeigenamen zu."""
    cleaned = _WS_RE.sub(" ", (raw or "").strip())
    if not cleaned:
        return ""
    lower = cleaned.lower()
    for needle, label in _KNOWN_CALLER_PATTERNS:
        if needle in lower:
            return label
    if "/" in cleaned and not cleaned.startswith(("http://", "https://")):
        cleaned = cleaned.rsplit("/", 1)[-1].strip()
    return cleaned[:40]


def detect_caller_app(*, explicit_caller: str = "", is_admin: bool = False) -> str:
    """Erkennt automatisch, welche App (`Alert-Bot`, `News-Bot`, `Research-Bot`, `Dashboard`) zugreift."""
    explicit_label = normalize_caller_label(explicit_caller)
    if explicit_label:
        return explicit_label
    if is_admin:
        return "Dashboard"
    env_label = normalize_caller_label(os.getenv("BRAIN_CALLER", ""))
    if env_label:
        return env_label

    candidates = (
        os.getenv("GITHUB_REPOSITORY", ""),
        os.getenv("GITHUB_REPO", ""),
        os.getenv("STREAMLIT_APP_URL", ""),
        str(Path.cwd()),
    )
    for cand in candidates:
        lower = (cand or "").lower()
        for needle, label in _KNOWN_CALLER_PATTERNS:
            if needle in lower:
                return label

    gh_repo = os.getenv("GITHUB_REPOSITORY", "").strip()
    if gh_repo:
        return normalize_caller_label(gh_repo) or "Fleet-App"
    return "Fleet-App"


def detect_runtime_environment() -> str:
    """Erkennt die Laufzeitumgebung (`GitHub Actions`, `Streamlit Cloud`, `Streamlit (Local)`, `Local / CLI`)."""
    if os.getenv("GITHUB_ACTIONS", "").strip().lower() == "true":
        wf = _WS_RE.sub(" ", os.getenv("GITHUB_WORKFLOW", "").strip())
        if wf and len(wf) <= 24:
            return f"GitHub Actions · {wf}"
        return "GitHub Actions"

    cwd_norm = str(Path.cwd()).replace("\\", "/").lower()
    if os.getenv("STREAMLIT_SHARING_MODE") or "/mount/src/" in cwd_norm:
        return "Streamlit Cloud"
    if "STREAMLIT_SERVER_PORT" in os.environ or "streamlit" in sys.modules:
        return "Streamlit (Local)"
    return "Local / CLI"


def sanitize_log_summary(raw_text: str, *, max_len: int = MAX_LOG_SUMMARY_CHARS) -> str:
    """Bereinigt Log-Details von Steuerzeichen und maskiert versehentliche Secret-Muster."""
    compact = _WS_RE.sub(" ", (raw_text or "").strip())
    if not compact:
        return ""
    masked = _SECRET_SNIPPET_RE.sub("[REDACTED]", compact)
    if len(masked) > max_len:
        return masked[: max_len - 1].rstrip() + "…"
    return masked


def sanitize_url_for_log(raw_url: str) -> str:
    """Kürzt eine URL auf Host + Pfad (entfernt Query-Strings mit möglichen Tokens)."""
    try:
        parsed = urlparse((raw_url or "").strip())
    except ValueError:
        return sanitize_log_summary(raw_url, max_len=110)
    if parsed.netloc:
        path = parsed.path if parsed.path and parsed.path != "/" else ""
        return sanitize_log_summary(f"{parsed.netloc}{path}", max_len=110)
    return sanitize_log_summary(raw_url, max_len=110)


def build_access_log_entry(
    *,
    caller_app: str,
    environment: str,
    action: str,
    status: str,
    tier: str = "",
    allow_paid: bool = False,
    budget_mode: str = "",
    latency_ms: int = 0,
    model_used: str = "",
    tools_used: list[str] | tuple[str, ...] = (),
    result_count: int = 0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    estimated_cost_usd: float = 0.0,
    summary: str = "",
) -> BrainAccessLogEntry:
    """Erstellt einen normalisierten, unveränderlichen Zugriffs-Log-Eintrag inkl. Token- & Kostenverbrauch."""
    now_iso = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    clean_tools = [str(t).strip() for t in tools_used if str(t).strip()][:8]
    clean_mode = (budget_mode or "").strip().lower()
    if clean_mode not in {"free", "hybrid", "paid"}:
        clean_mode = "paid" if allow_paid else "free"
    has_paid_spend = clean_mode in {"paid", "hybrid"} or allow_paid
    safe_cost = round(max(0.0, float(estimated_cost_usd)), 6) if has_paid_spend else 0.0
    return BrainAccessLogEntry(
        id=f"{time.time_ns()}_{next(_LOG_ID_SEQ):06d}_{uuid.uuid4().hex[:6]}",
        created_at=now_iso,
        caller_app=caller_app[:40] or "Fleet-App",
        environment=environment[:48] or "Local / CLI",
        action=action[:32] or "unknown",
        tier=tier[:16],
        budget_mode=clean_mode,
        status=status if status in {"Success", "Cancelled", "Failed"} else "Failed",
        latency_ms=max(0, int(latency_ms)),
        model_used=model_used[:80],
        tools_used=clean_tools,
        result_count=max(0, int(result_count)),
        input_tokens=max(0, int(input_tokens)),
        output_tokens=max(0, int(output_tokens)),
        estimated_cost_usd=safe_cost,
        summary=sanitize_log_summary(summary),
    )

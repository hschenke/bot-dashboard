"""Input validation and URL/Markdown sanitization for Research Orchestrator."""

from __future__ import annotations

import re

from src.research.constants import MAX_FOCUS_LENGTH, MAX_TOPIC_LENGTH
from src.research.enums import ResearchDepth
from src.research.exceptions import InputValidationError
from src.research.models import ResearchRequest
from src.security.sanitization import sanitize_display_url

__all__ = [
    "sanitize_display_url",
    "sanitize_markdown_links",
    "validate_email_address",
    "validate_research_request",
]

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_FORMAT_KEY_RE = re.compile(r"^[a-z0-9_]{1,40}$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]*)\]\(([^)\s]+)\)")


def sanitize_markdown_links(markdown_text: str) -> str:
    """Sanitizes Markdown link targets against javascript:/data: XSS schemes."""

    def _replace(match: re.Match[str]) -> str:
        label = match.group(1)
        safe_url = sanitize_display_url(match.group(2))
        if safe_url == "#":
            return label
        return f"[{label}]({safe_url})"

    return _MARKDOWN_LINK_RE.sub(_replace, markdown_text or "")


def _strip_control_chars(value: str) -> str:
    return _CONTROL_CHARS_RE.sub("", value or "").strip()


def validate_email_address(raw_email: str) -> str:
    """Validates and normalizes an email recipient address."""
    cleaned = _strip_control_chars(raw_email)
    if not cleaned or len(cleaned) > 254 or not _EMAIL_RE.fullmatch(cleaned):
        raise InputValidationError("Invalid email address.")
    return cleaned


def validate_research_request(
    *,
    topic: str,
    focus_instructions: str = "",
    depth: ResearchDepth = ResearchDepth.FREE,
    language: str = "de",
    notify_email: str = "",
    report_format: str = "compact",
) -> ResearchRequest:
    """Validates user input and returns an immutable `ResearchRequest`."""
    clean_topic = _strip_control_chars(topic)
    if len(clean_topic) < 3:
        raise InputValidationError("Please enter a topic with at least 3 characters.")
    if len(clean_topic) > MAX_TOPIC_LENGTH:
        raise InputValidationError(f"Topic must be at most {MAX_TOPIC_LENGTH} characters.")

    clean_focus = _strip_control_chars(focus_instructions)[:MAX_FOCUS_LENGTH]
    clean_lang = (language or "de").strip().lower()
    if clean_lang not in {"de", "en"}:
        raise InputValidationError("Language must be 'de' or 'en'.")

    clean_format = (report_format or "compact").strip().lower()
    if not _FORMAT_KEY_RE.fullmatch(clean_format):
        clean_format = "compact"

    clean_email = validate_email_address(notify_email) if (notify_email or "").strip() else ""
    return ResearchRequest(
        topic=clean_topic,
        focus_instructions=clean_focus,
        depth=depth,
        report_format=clean_format,
        language=clean_lang,
        notify_email=clean_email,
    )

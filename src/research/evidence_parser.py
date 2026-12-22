"""Citation deduplication, inline URL discovery, and bullet extraction helpers."""

from __future__ import annotations

import re

from src.research.models import SourceCitation
from src.research.sanitization import sanitize_display_url

_INLINE_URL_PATTERN = re.compile(r"https?://[^\s\)\]>\"']+")
_BULLET_LINE_PATTERN = re.compile(r"^\s*(?:[-*•]|\d+\.)\s+(.+)$")


def merge_citations(*citation_lists: list[SourceCitation]) -> list[SourceCitation]:
    """Deduplicates and merges multiple citation lists by sanitized URL."""
    merged: list[SourceCitation] = []
    seen: set[str] = set()
    for items in citation_lists:
        for item in items:
            safe_url = sanitize_display_url(item.url)
            if safe_url == "#" or safe_url in seen:
                continue
            seen.add(safe_url)
            merged.append(
                SourceCitation(
                    url=safe_url,
                    title=item.title.strip() or safe_url,
                    snippet=item.snippet.strip(),
                )
            )
    return merged


def extract_inline_urls_as_citations(text: str) -> list[SourceCitation]:
    """Extracts inline HTTP(S) URLs from generated Markdown text as citations."""
    found: list[SourceCitation] = []
    seen: set[str] = set()
    for match in _INLINE_URL_PATTERN.findall(text or ""):
        cleaned = match.rstrip(".,;:!?")
        safe = sanitize_display_url(cleaned)
        if safe == "#" or safe in seen:
            continue
        seen.add(safe)
        found.append(SourceCitation(url=safe, title=safe))
    return found


def extract_bullet_facts(markdown_text: str, fallback_title: str, max_facts: int = 5) -> list[str]:
    """Extracts concise bullet facts from a Markdown draft for fallback summaries."""
    facts: list[str] = []
    for line in (markdown_text or "").splitlines():
        match = _BULLET_LINE_PATTERN.match(line)
        if match:
            cleaned = match.group(1).strip()
            if 12 <= len(cleaned) <= 320:
                facts.append(cleaned)
        if len(facts) >= max_facts:
            break
    if facts:
        return facts
    first_para = next((p.strip() for p in (markdown_text or "").splitlines() if len(p.strip()) > 25), "")
    return [first_para[:240]] if first_para else [fallback_title]

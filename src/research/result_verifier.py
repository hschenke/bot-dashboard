"""Source diversity verification summary for research reports."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlparse

from src.research.models import SourceCitation


@dataclass(frozen=True)
class SourceVerificationSummary:
    """Breakdown of source types and unique domains."""

    total_sources: int
    web_sources_count: int
    community_sources_count: int
    academic_sources_count: int
    distinct_domains_count: int
    verified_platforms: list[str]


def analyze_source_diversity(citations: list[SourceCitation]) -> SourceVerificationSummary:
    """Classifies citations into web, community, and academic/encyclopedia buckets."""
    web_cnt = comm_cnt = acad_cnt = 0
    domains: set[str] = set()
    platforms: set[str] = set()

    for cite in citations:
        domain = urlparse(cite.url).netloc.lower().removeprefix("www.")
        if domain:
            domains.add(domain)
        low_title = cite.title.lower()
        low_url = cite.url.lower()
        if "reddit.com" in low_url or "reddit:" in low_title:
            comm_cnt += 1
            platforms.add("Reddit")
        elif "ycombinator.com" in low_url or "hacker news:" in low_title:
            comm_cnt += 1
            platforms.add("Hacker News")
        elif "wikipedia.org" in low_url or "wikipedia:" in low_title:
            acad_cnt += 1
            platforms.add("Wikipedia")
        elif "arxiv.org" in low_url or "arxiv:" in low_title:
            acad_cnt += 1
            platforms.add("arXiv")
        else:
            web_cnt += 1
            platforms.add("Web")

    return SourceVerificationSummary(
        total_sources=len(citations),
        web_sources_count=web_cnt,
        community_sources_count=comm_cnt,
        academic_sources_count=acad_cnt,
        distinct_domains_count=len(domains),
        verified_platforms=sorted(platforms),
    )


def build_verification_markdown_section(
    citations: list[SourceCitation],
    language: str = "de",
) -> str:
    """Formats a compact source verification section when at least 2 citations exist."""
    if len(citations) < 2:
        return ""
    summary = analyze_source_diversity(citations)
    parts: list[str] = []
    if summary.web_sources_count:
        parts.append(f"{summary.web_sources_count}× Web")
    if summary.community_sources_count:
        parts.append(f"{summary.community_sources_count}× Community")
    if summary.academic_sources_count:
        lbl = "Forschung/Wiki" if language == "de" else "Academic/Wiki"
        parts.append(f"{summary.academic_sources_count}× {lbl}")

    if language == "de":
        return (
            "## 🛡️ Quellenprüfung\n\n"
            f"- **Abdeckung:** {summary.total_sources} Quellen aus **{summary.distinct_domains_count} unabhängigen Domains** "
            f"({', '.join(parts)})\n"
            f"- **Plattformen:** {', '.join(summary.verified_platforms)}"
        )
    return (
        "## 🛡️ Source Verification\n\n"
        f"- **Coverage:** {summary.total_sources} sources across **{summary.distinct_domains_count} independent domains** "
        f"({', '.join(parts)})\n"
        f"- **Platforms:** {', '.join(summary.verified_platforms)}"
    )

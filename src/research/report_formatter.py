"""Markdown assembly for merged super-reports, briefing block, warnings, and sources."""

from __future__ import annotations

import re

from src.research.domain_config import DomainConfig
from src.research.models import ModelDraft, ResearchJob, SourceCitation
from src.research.result_verifier import build_verification_markdown_section
from src.research.sanitization import sanitize_markdown_links
from src.research.table_extractor import auto_generate_top_x_table

_LEADING_H1_PATTERN = re.compile(r"^\s*#\s+[^\n]+\n*")


def _has_markdown_table(text: str) -> bool:
    lines = text.splitlines()
    for i in range(len(lines) - 1):
        if "|" in lines[i] and re.match(r"^\s*\|?\s*:?-+:?", lines[i + 1]):
            return True
    return False


def build_sources_section(
    citations: list[SourceCitation],
    language: str,
    cfg: DomainConfig,
    omit_when_empty: bool,
) -> str:
    if not cfg.style.include_sources_section:
        return ""
    heading = cfg.style.sources_heading_de if language == "de" else cfg.style.sources_heading_en
    if not citations:
        if omit_when_empty:
            return ""
        empty_note = (
            "_Keine externen Direkt-URLs extrahiert._"
            if language == "de"
            else "_No external direct URLs extracted._"
        )
        return f"{heading}\n\n{empty_note}"
    lines = [heading, ""]
    for idx, cite in enumerate(citations, start=1):
        label = cite.title.replace("[", "(").replace("]", ")")
        lines.append(f"{idx}. [{label}]({cite.url})")
    return "\n".join(lines)


def build_briefing_block(
    job: ResearchJob | None,
    drafts: list[ModelDraft],
    merger_model_id: str,
    language: str,
) -> str:
    if job is None and not drafts:
        return ""
    de = language == "de"
    header = "> [!NOTE] **Research Brief & Orchestration:**" if not de else "> [!NOTE] **Recherche-Auftrag & Multi-Modell-Merge:**"
    lines = [header]
    if job is not None:
        lines.append(f"> - **{'Thema' if de else 'Topic'}:** {job.topic.strip()}")
        if job.focus_instructions.strip():
            lines.append(f"> - **{'Vorgaben' if de else 'Focus'}:** {job.focus_instructions.strip()}")
    if drafts:
        ok_models = [d.model_id for d in drafts if d.status == "ok"]
        summary_label = f"{len(ok_models)}/{len(drafts)} {'Modelle' if de else 'models'}"
        models_str = ", ".join(ok_models) if ok_models else "-"
        merge_str = f" → Merge: `{merger_model_id}`" if merger_model_id else ""
        lines.append(f"> - **Orchestrator ({summary_label}):** {models_str}{merge_str}")
    return "\n".join(lines)


def build_warnings_notice(warnings: list[str] | None, language: str) -> str:
    cleaned = [w.strip() for w in (warnings or []) if w and w.strip()]
    if not cleaned:
        return ""
    header = (
        "> [!WARNING] **Hinweise während der Recherche:**"
        if language == "de"
        else "> [!WARNING] **Notices during research:**"
    )
    return "\n".join([header, *(f"> - {w}" for w in cleaned)])


def assemble_report_markdown(
    *,
    report_title: str,
    body_markdown: str,
    citations: list[SourceCitation],
    language: str,
    cfg: DomainConfig,
    omit_wrapper_sections: bool,
    warnings: list[str] | None = None,
    job: ResearchJob | None = None,
    drafts: list[ModelDraft] | None = None,
    merger_model_id: str = "",
) -> str:
    """Assembles the final sanitized Markdown report."""
    briefing = build_briefing_block(job, list(drafts or []), merger_model_id, language)
    warn_notice = build_warnings_notice(warnings, language)
    cleaned_body = _LEADING_H1_PATTERN.sub("", (body_markdown or "").strip()).strip()
    topic_str = job.topic if job else ""
    focus_str = job.focus_instructions if job else ""
    if cfg.is_top_x_query(topic_str, focus_str) and cleaned_body and not _has_markdown_table(cleaned_body):
        auto_table = auto_generate_top_x_table(cleaned_body)
        if auto_table:
            lbl = "## 🏆 Top-Übersicht & Vergleich" if language == "de" else "## 🏆 Top Overview & Comparison"
            first_h2 = cleaned_body.find("## ")
            cleaned_body = (
                f"{cleaned_body[:first_h2]}{lbl}\n\n{auto_table}\n\n{cleaned_body[first_h2:]}"
                if first_h2 != -1
                else f"{lbl}\n\n{auto_table}\n\n{cleaned_body}"
            )

    sections = [f"# {report_title.strip()}"]
    if briefing:
        sections.extend(["", briefing])
    if warn_notice:
        sections.extend(["", warn_notice])
    if cleaned_body:
        sections.extend(["", cleaned_body])
    if not omit_wrapper_sections:
        verif = build_verification_markdown_section(citations, language)
        if verif:
            sections.extend(["", verif])
    sources_md = build_sources_section(citations, language, cfg, omit_when_empty=omit_wrapper_sections)
    if sources_md:
        sections.extend(["", sources_md])
    return sanitize_markdown_links("\n".join(sections).strip())

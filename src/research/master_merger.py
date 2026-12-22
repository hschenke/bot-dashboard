"""Chief-Editor master merge combining all surviving model drafts into one super-report."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from ai_brain import BrainTier
from pydantic import BaseModel, Field

from src.research.brain_client import TASK_MASTER_MERGE
from src.research.domain_config import DomainConfig
from src.research.domain_loader import render_prompt_template
from src.research.enums import ResearchDepth
from src.research.evidence_parser import extract_bullet_facts
from src.research.evidence_pool import SharedEvidencePool
from src.research.exceptions import JobCancelledError
from src.research.fanout_engine import FanoutResult
from src.research.models import ModelDraft, ResearchJob, ResearchReport
from src.research.report_formatter import assemble_report_markdown
from src.research.sanitization import sanitize_markdown_links

logger = logging.getLogger(__name__)


class _SynthesizedReportSchema(BaseModel):
    report_title: str = Field(description="Short, precise report title.")
    executive_summary: str = Field(description="1-2 concise sentences summarizing key findings.")
    key_takeaways: list[str] = Field(default_factory=list, description="Concise factual bullets.")
    body_markdown: str = Field(
        default="",
        description="Complete merged Markdown body without H1 title or trailing sources list.",
    )


def _build_merge_prompts(
    job: ResearchJob,
    drafts: list[ModelDraft],
    evidence: SharedEvidencePool,
    cfg: DomainConfig,
) -> tuple[str, str, bool]:
    _fmt_key, fmt_preset = cfg.resolve_effective_format(
        job.topic, job.focus_instructions, job.report_format
    )
    profile = cfg.get_depth_profile(job.depth)
    lang_name = "Deutsch" if job.language == "de" else "US English"
    focus_block = (
        f"Fokus- & Formatvorgaben des Nutzers:\n{job.focus_instructions.strip()}"
        if job.focus_instructions.strip()
        else "Keine zusätzlichen Vorgaben."
    )
    if cfg.is_top_x_query(job.topic, job.focus_instructions):
        focus_block += (
            "\n\nTOP-X / RANKING: Starte `body_markdown` zwingend mit einer sauberen, "
            "sortierbaren Vergleichstabelle (5-6 Spalten inkl. anklickbarer Links `[Name](URL)`), "
            "gefolgt von kurzen einheitlichen Steckbriefen."
        )
    max_chars = cfg.limits.max_draft_chars_in_merge
    draft_blocks = [
        f"### Entwurf {idx} ({draft.model_id})\n{draft.draft_markdown[:max_chars]}"
        for idx, draft in enumerate(drafts, start=1)
    ]
    sources_lines = [
        f"- [{c.title or c.url}]({c.url})" for c in evidence.citations[:12]
    ]
    sources_summary = "\n".join(sources_lines) if sources_lines else "(Siehe Inline-Links in den Entwürfen.)"

    sys_prompt = render_prompt_template(
        cfg.prompts.master_merge_system_prompt,
        {
            "language": lang_name,
            "style_rules": cfg.style.global_style_rules,
            "format_override_rules": cfg.style.format_override_rules,
        },
    )
    user_prompt = render_prompt_template(
        cfg.prompts.master_merge_user_prompt,
        {
            "topic": job.topic,
            "focus_block": focus_block,
            "format_label": fmt_preset.label,
            "format_instructions": fmt_preset.instructions,
            "target_word_range": profile.target_word_range,
            "drafts_count": len(drafts),
            "drafts_block": "\n\n---\n\n".join(draft_blocks),
            "sources_summary": sources_summary,
            "max_takeaways": cfg.limits.max_takeaways_count,
        },
    )
    return sys_prompt, user_prompt, fmt_preset.omit_wrapper_sections


def _build_deterministic_fallback(
    job: ResearchJob,
    drafts: list[ModelDraft],
    max_takeaways: int,
) -> _SynthesizedReportSchema:
    best = max(drafts, key=lambda d: len(d.draft_markdown))
    takeaways = extract_bullet_facts(best.draft_markdown, job.topic, max_facts=max_takeaways)
    summary = takeaways[0][:220] if takeaways else job.topic
    return _SynthesizedReportSchema(
        report_title=job.topic[:100],
        executive_summary=summary,
        key_takeaways=takeaways,
        body_markdown=best.draft_markdown,
    )


def merge_model_drafts_into_report(
    brain: Any,
    job: ResearchJob,
    evidence: SharedEvidencePool,
    fanout: FanoutResult,
    cfg: DomainConfig,
    *,
    duration_seconds: int,
    cancel_check: Callable[[], None] | None = None,
    on_action: Callable[[str], None] | None = None,
) -> ResearchReport:
    """Fuses all surviving model drafts into a single structured `ResearchReport`."""
    ok_drafts = fanout.successful_drafts
    sys_prompt, user_prompt, omit_wrapper = _build_merge_prompts(job, ok_drafts, evidence, cfg)
    tier = BrainTier.PAID if job.depth == ResearchDepth.PAID else BrainTier.FREE
    warnings = list(fanout.warnings)

    synthesized: _SynthesizedReportSchema | None = None
    merger_model_id = ""
    merge_in_tok = merge_out_tok = merge_thought_tok = 0
    merge_cost = 0.0

    for model_spec, use_paid in fanout.merger_candidates:
        if cancel_check is not None:
            cancel_check()
        if on_action is not None:
            on_action(f"Master-merging {len(ok_drafts)} drafts via {model_spec.name}...")
        try:
            res = brain.run_model_structured(
                model_spec.id,
                user_prompt,
                _SynthesizedReportSchema,
                tier=tier,
                system_instruction=sys_prompt,
                allow_paid=use_paid,
                task=TASK_MASTER_MERGE,
                timeout_seconds=float(cfg.orchestrator.per_model_timeout_seconds),
                cancel_check=cancel_check,
            )
            synthesized = res.parsed
            merger_model_id = model_spec.id
            merge_in_tok = int(getattr(res, "input_tokens", 0) or 0)
            merge_out_tok = int(getattr(res, "output_tokens", 0) or 0)
            merge_thought_tok = int(getattr(res, "thought_tokens", 0) or 0)
            merge_cost = float(getattr(res, "estimated_cost_usd", 0.0) or 0.0)
            break
        except JobCancelledError:
            raise
        except Exception as exc:
            logger.warning("Master merge via '%s' failed: %s", model_spec.id, exc)
            warnings.append(f"Merge via `{model_spec.id}` failed: {str(exc)[:120]}")

    if synthesized is None:
        warnings.append("Used best single draft fallback because structured merge failed.")
        synthesized = _build_deterministic_fallback(job, ok_drafts, cfg.limits.max_takeaways_count)
        merger_model_id = "fallback-best-draft"

    title = synthesized.report_title.strip() or job.topic
    full_markdown = assemble_report_markdown(
        report_title=title,
        body_markdown=synthesized.body_markdown,
        citations=fanout.all_citations,
        language=job.language,
        cfg=cfg,
        omit_wrapper_sections=omit_wrapper,
        warnings=warnings,
        job=job,
        drafts=fanout.drafts,
        merger_model_id=merger_model_id,
    )

    total_in = sum(d.input_tokens for d in fanout.drafts) + merge_in_tok
    total_out = sum(d.output_tokens for d in fanout.drafts) + merge_out_tok
    total_thought = sum(d.thought_tokens for d in fanout.drafts) + merge_thought_tok
    total_cost = round(sum(d.estimated_cost_usd for d in fanout.drafts) + merge_cost, 6)
    max_tk = cfg.limits.max_takeaways_count

    return ResearchReport(
        job_id=job.id,
        title=title,
        topic=job.topic,
        depth=job.depth,
        language=job.language,
        executive_summary=sanitize_markdown_links(synthesized.executive_summary.strip()),
        key_takeaways=[t.strip() for t in synthesized.key_takeaways[:max_tk] if t.strip()],
        content_markdown=full_markdown,
        citations=fanout.all_citations,
        duration_seconds=max(1, duration_seconds),
        estimated_cost_usd=total_cost,
        input_tokens=total_in,
        output_tokens=total_out,
        thought_tokens=total_thought,
        created_at=datetime.now(UTC).isoformat(),
        model_drafts=fanout.drafts,
        merger_model_id=merger_model_id,
        models_succeeded=len(ok_drafts),
        models_attempted=len(fanout.drafts),
    )

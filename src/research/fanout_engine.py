"""Parallel 3-model grounded fan-out runner with graceful partial failure handling."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from ai_brain import BrainTier
from ai_brain.llm_runner import infer_usage_provider

from src.research.brain_client import TASK_MODEL_DRAFT, convert_brain_citations
from src.research.domain_config import DomainConfig
from src.research.domain_loader import render_prompt_template
from src.research.enums import ResearchDepth
from src.research.evidence_parser import extract_inline_urls_as_citations, merge_citations
from src.research.evidence_pool import SharedEvidencePool
from src.research.exceptions import JobCancelledError, LLMProviderError
from src.research.models import ModelDraft, ResearchJob, SourceCitation

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FanoutResult:
    """Consolidated outcome of the parallel multi-model research fan-out."""

    drafts: list[ModelDraft] = field(default_factory=list)
    merger_candidates: list[tuple[Any, bool]] = field(default_factory=list)
    all_citations: list[SourceCitation] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def successful_drafts(self) -> list[ModelDraft]:
        return [d for d in self.drafts if d.status == "ok" and d.draft_markdown.strip()]


def _build_draft_prompts(
    job: ResearchJob,
    evidence: SharedEvidencePool,
    cfg: DomainConfig,
) -> tuple[str, str]:
    _fmt_key, fmt_preset = cfg.resolve_effective_format(
        job.topic, job.focus_instructions, job.report_format
    )
    lang_name = "Deutsch" if job.language == "de" else "US English"
    focus_block = (
        f"Spezifische Fokus- & Formatvorgaben:\n{job.focus_instructions.strip()}"
        if job.focus_instructions.strip()
        else "Keine zusätzlichen Einschränkungen."
    )
    sys_prompt = render_prompt_template(
        cfg.prompts.model_research_system_prompt,
        {
            "language": lang_name,
            "style_rules": cfg.style.global_style_rules,
            "format_override_rules": cfg.style.format_override_rules,
        },
    )
    user_prompt = render_prompt_template(
        cfg.prompts.model_research_user_prompt,
        {
            "topic": job.topic,
            "focus_block": focus_block,
            "format_label": fmt_preset.label,
            "format_instructions": fmt_preset.instructions,
            "evidence_block": evidence.format_for_prompt(cfg.limits.max_evidence_chars_in_context),
        },
    )
    return sys_prompt, user_prompt


def _run_single_model_draft(
    brain: Any,
    model_spec: Any,
    use_paid: bool,
    *,
    tier: BrainTier,
    sys_prompt: str,
    user_prompt: str,
    enable_native_grounding: bool,
    prefer_maps: bool,
    timeout_seconds: float,
    cancel_check: Callable[[], None] | None,
) -> ModelDraft:
    started = time.monotonic()
    provider = infer_usage_provider(model_spec)
    try:
        res = brain.run_model_text(
            model_spec.id,
            user_prompt,
            tier=tier,
            system_instruction=sys_prompt,
            enable_native_grounding=enable_native_grounding,
            prefer_maps=prefer_maps,
            allow_paid=use_paid,
            task=TASK_MODEL_DRAFT,
            timeout_seconds=timeout_seconds,
            cancel_check=cancel_check,
        )
        text = str(getattr(res, "text", "") or "").strip()
        if not text:
            raise LLMProviderError(f"Model '{model_spec.id}' returned empty draft.")
        model_cites = merge_citations(
            convert_brain_citations(getattr(res, "citations", ())),
            extract_inline_urls_as_citations(text),
        )
        tools_used = list(getattr(res, "tools_executed", ()) or ())
        return ModelDraft(
            model_id=model_spec.id,
            model_name=model_spec.name,
            provider=provider,
            status="ok",
            used_native_grounding=any("google_" in t for t in tools_used),
            used_paid=(getattr(res, "budget_mode", "free") == "paid" or use_paid),
            duration_ms=int(getattr(res, "latency_ms", 0) or (time.monotonic() - started) * 1000),
            input_tokens=int(getattr(res, "input_tokens", 0) or 0),
            output_tokens=int(getattr(res, "output_tokens", 0) or 0),
            thought_tokens=int(getattr(res, "thought_tokens", 0) or 0),
            estimated_cost_usd=float(getattr(res, "estimated_cost_usd", 0.0) or 0.0),
            draft_markdown=text,
            citations=model_cites,
        )
    except JobCancelledError:
        raise
    except Exception as exc:
        logger.warning("Fan-out model '%s' failed: %s", model_spec.id, exc)
        return ModelDraft(
            model_id=model_spec.id,
            model_name=model_spec.name,
            provider=provider,
            status="failed",
            used_paid=use_paid,
            duration_ms=int((time.monotonic() - started) * 1000),
            error_message=str(exc)[:240],
        )


def run_three_model_fanout(
    brain: Any,
    job: ResearchJob,
    evidence: SharedEvidencePool,
    cfg: DomainConfig,
    *,
    cancel_check: Callable[[], None] | None = None,
    on_action: Callable[[str], None] | None = None,
    on_model_done: Callable[[int, int, ModelDraft], None] | None = None,
) -> FanoutResult:
    """Runs up to 3 diverse AI-Brain models in parallel against the shared evidence pool."""
    tier = BrainTier.PAID if job.depth == ResearchDepth.PAID else BrainTier.FREE
    selected, merger_candidates, warnings = brain.select_diverse_models(
        tier=tier,
        count=cfg.orchestrator.fanout_model_count,
        pinned_model_ids=cfg.orchestrator.pinned_model_ids,
        pinned_merger_id=cfg.orchestrator.pinned_merger_model_id,
    )
    if not selected:
        raise LLMProviderError(
            f"No healthy AI-Brain models available for tier '{tier.value}'. Check AI-Brain vault/models."
        )

    sys_prompt, user_prompt = _build_draft_prompts(job, evidence, cfg)
    model_names = ", ".join(m.id for m, _ in selected)
    if on_action is not None:
        on_action(f"Running {len(selected)} models in parallel ({model_names})...")

    drafts_by_id: dict[str, ModelDraft] = {}
    done_count = 0
    with ThreadPoolExecutor(max_workers=len(selected)) as pool:
        future_map = {
            pool.submit(
                _run_single_model_draft,
                brain,
                model_spec,
                use_paid,
                tier=tier,
                sys_prompt=sys_prompt,
                user_prompt=user_prompt,
                enable_native_grounding=cfg.orchestrator.enable_native_grounding_bonus,
                prefer_maps=evidence.prefer_maps,
                timeout_seconds=float(cfg.orchestrator.per_model_timeout_seconds),
                cancel_check=cancel_check,
            ): model_spec.id
            for model_spec, use_paid in selected
        }
        for future in as_completed(future_map):
            draft = future.result()
            drafts_by_id[draft.model_id] = draft
            done_count += 1
            if on_model_done is not None:
                on_model_done(done_count, len(selected), draft)

    ordered_drafts = [drafts_by_id[m.id] for m, _ in selected if m.id in drafts_by_id]
    all_warnings = list(evidence.warnings) + list(warnings)
    for draft in ordered_drafts:
        if draft.status == "failed" and draft.error_message:
            all_warnings.append(f"Model `{draft.model_id}` failed: {draft.error_message[:140]}")

    merged_cites = merge_citations(
        evidence.citations,
        *(d.citations for d in ordered_drafts if d.status == "ok"),
    )
    ok_count = sum(1 for d in ordered_drafts if d.status == "ok" and d.draft_markdown.strip())
    if ok_count == 0:
        raise LLMProviderError(
            "All parallel research models failed: " + "; ".join(all_warnings[-3:])
        )
    if ok_count < len(ordered_drafts):
        all_warnings.append(
            f"Partial fan-out: {ok_count}/{len(ordered_drafts)} models succeeded."
        )

    return FanoutResult(
        drafts=ordered_drafts,
        merger_candidates=merger_candidates,
        all_citations=merged_cites,
        warnings=all_warnings,
    )

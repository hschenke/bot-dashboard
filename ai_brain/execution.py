"""Stufengesteuerte, parallelisierte Ausführungs-Pipeline für Websearch, Extraktion & AI-Synthese."""

from __future__ import annotations

import datetime
import logging
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, TypeVar

from pydantic import BaseModel

from ai_brain.enums import (
    BrainTier,
    ModelProvider,
    PaidSearchMode,
    ProbeStatus,
    ScrapeMode,
    SourceScope,
    ToolCategory,
)
from ai_brain.exceptions import BrainProviderError, BrainSSRFError
from ai_brain.llm_runner import (
    UnifiedLLMRunner,
    UsageSnapshot,
    check_cancelled,
    is_cancel_exception,
    is_quota_error,
    is_timeout_error,
    merge_usage_snapshot,
    peek_usage_snapshot,
    pop_last_grounding_counts,
    pop_usage_snapshot,
    record_tool_usage_cost,
    reraise_if_cancelled,
    reset_usage_accumulator,
)
from ai_brain.merger import (
    SlotOutcome,
    compute_budget_mode,
    merge_citations,
    merge_structured_outcomes,
    merge_text_outcomes,
    run_parallel_slots,
)
from ai_brain.models import (
    AIModelSpec,
    BrainCitation,
    BrainFetchedPage,
    BrainGenerationResult,
    BrainSearchResult,
    BrainSecrets,
    BrainStructuredResult,
    TierSequenceConfig,
    ToolSpec,
)
from ai_brain.optimizer import _demote_duplicate_model, compute_tool_quality
from ai_brain.profile_resolver import (
    apply_source_scope,
    resolve_task_plan,
    select_tools_for_search_policy,
)
from ai_brain.profiles import SearchPolicySpec, TaskProfileSpec
from ai_brain.quotas import (
    evaluate_model_quota,
    evaluate_tool_quota,
    is_geo_or_maps_query,
    record_quota_usage,
    select_grounding_model,
)
from ai_brain.storage import BrainRepository
from ai_brain.thinking import build_inference_generation_config, build_probe_generation_config
from ai_brain.tools.registry import (
    execute_extractor_tool,
    execute_search_tool,
    is_extractor_capable,
    is_search_capable,
)

logger = logging.getLogger(__name__)
ModelT = TypeVar("ModelT", bound=BaseModel)
_AI_GROUNDING_SEARCH = frozenset({"gemini_google_search", "gemini_google_maps"})
FREE_SLOT_BUDGET_SECONDS: float = 120.0
PAID_SLOT_BUDGET_SECONDS: float = 240.0
SECONDARY_SLOT_GRACE_SECONDS: float = 45.0
_GROUNDING_TOOL_MAP: tuple[tuple[str, str], ...] = (
    ("google_search", "gemini_google_search"),
    ("google_maps", "gemini_google_maps"),
)
_UNSCRAPEABLE_URL_MARKERS: tuple[str, ...] = (
    "google.com/maps",
    "maps.google.",
    "maps.app.goo.gl",
    "vertexaisearch.cloud.google.com",
    "facebook.com",
    "instagram.com",
    "tiktok.com",
    "youtube.com",
    "youtu.be",
)
_RERANK_STOPWORDS: frozenset[str] = frozenset(
    {
        "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem",
        "einer", "und", "oder", "für", "mit", "von", "zu", "im", "in", "am", "an",
        "auf", "ist", "sind", "war", "waren", "wie", "was", "wer", "wo", "wann",
        "welche", "welcher", "welchem", "top", "best", "beste", "besten", "near",
        "the", "and", "for", "with", "of", "to", "on", "is", "are", "what",
        "where", "when", "which",
    }
)


def _rerank_citations_globally(
    query: str,
    citations: list[BrainCitation],
    tool_rank: dict[str, int],
) -> list[BrainCitation]:
    """Deterministically ranks all collected citations without dropping zero-overlap items."""
    if len(citations) <= 1:
        return citations
    tokens = {
        tok
        for tok in re.findall(r"[a-z0-9äöüß]+", (query or "").lower())
        if len(tok) >= 3 and tok not in _RERANK_STOPWORDS
    }
    scored: list[tuple[int, int, int, int, BrainCitation]] = []
    for idx, c in enumerate(citations):
        haystack = f"{c.title} {c.snippet} {c.url}".lower()
        tok_hits = sum(1 for tok in tokens if tok in haystack) if tokens else 0
        rich_bonus = 1 if (c.source_tool in _AI_GROUNDING_SEARCH or len((c.snippet or "").strip()) >= 40) else 0
        t_rank = tool_rank.get(c.source_tool, 999)
        scored.append((-tok_hits, -rich_bonus, t_rank, idx, c))
    scored.sort(key=lambda item: item[:4])
    return [item[4] for item in scored]


def _has_sufficient_early_stop_hits(citations: list[BrainCitation], min_hits: int) -> bool:
    if min_hits <= 0:
        return False
    quality_hits = sum(
        1
        for c in citations
        if c.source_tool in _AI_GROUNDING_SEARCH or len((c.snippet or "").strip()) >= 40
    )
    return quality_hits >= min_hits


def _should_scrape_pages(policy: SearchPolicySpec, citations: list[BrainCitation]) -> bool:
    if not citations or policy.scrape_mode == ScrapeMode.OFF or policy.max_pages_to_scrape <= 0:
        return False
    if policy.scrape_mode == ScrapeMode.ALWAYS:
        return True
    if len(citations) < 3:
        return True
    top_snippets = [len((c.snippet or "").strip()) for c in citations[:3]]
    return (sum(top_snippets) / len(top_snippets)) < 140.0


def _pick_scrapeable_urls(citations: list[BrainCitation], max_pages: int) -> list[str]:
    """Wählt bis zu `max_pages` scrapeable URLs unter Auslassung von Maps-/Social-/Redirect-Shells."""
    picked: list[str] = []
    for cite in citations:
        low = (cite.url or "").strip().lower()
        if not low.startswith(("http://", "https://")):
            continue
        if any(marker in low for marker in _UNSCRAPEABLE_URL_MARKERS):
            continue
        picked.append(cite.url)
        if len(picked) >= max_pages:
            break
    return picked


def _resolve_timeout_seconds(tier: BrainTier, *, allow_paid: bool) -> float:
    if tier == BrainTier.PAID and allow_paid:
        return 180.0
    return 45.0


def _resolve_slot_budget_seconds(use_paid: bool) -> float:
    return PAID_SLOT_BUDGET_SECONDS if use_paid else FREE_SLOT_BUDGET_SECONDS


def _order_candidates_for_runner(
    runner: Any,
    candidates: list[AIModelSpec],
    *,
    use_paid: bool,
) -> list[AIModelSpec]:
    order_fn = getattr(runner, "order_candidates_with_cooldown", None)
    if callable(order_fn):
        ordered = order_fn(candidates, paid=use_paid)
        if isinstance(ordered, list):
            return ordered
    return list(candidates)


def _record_slot_failure(
    model_id: str,
    exc: Exception,
    *,
    runner: Any,
    use_paid: bool,
    failed_models: set[str] | None,
    failed_lock: threading.Lock | None,
) -> None:
    if failed_models is not None:
        if failed_lock is not None:
            with failed_lock:
                failed_models.add(model_id)
        else:
            failed_models.add(model_id)
    if is_timeout_error(exc):
        mark_fn = getattr(runner, "mark_model_timeout", None)
        if callable(mark_fn):
            mark_fn(model_id, paid=use_paid)


def _build_default_system_instruction(tier: BrainTier, *, allow_paid: bool) -> str:
    if tier == BrainTier.PAID and allow_paid:
        return (
            "Erstelle eine klar strukturierte, tiefgehende Analyse: "
            "1) Kurzes Fazit (Executive Summary), 2) Zentrale Fakten, Zahlen & Zeitbezug, "
            "3) Einordnung & konkrete Implikationen. Belege Aussagen inline als `[Titel](URL)`."
        )
    return "Beantworte die Anfrage strukturiert, präzise, faktenbasiert und zitiere relevante Quellen als `[Titel](URL)`."


def _build_passive_tool_update(
    tool: ToolSpec,
    *,
    ok: bool,
    latency_ms: int,
    result_count: int = 0,
    text_chars: int = 0,
    exc: Exception | None = None,
) -> ToolSpec | None:
    """Erstellt ein passives Health-Update aus produktivem Traffic (0 Extra-Calls)."""
    now = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    if ok:
        quality = compute_tool_quality(ProbeStatus.OK, latency_ms, result_count, text_chars=text_chars)
        prev_rel = tool.reliability_score or 100.0
        reliability = round(0.6 * 100.0 + 0.4 * prev_rel, 1) if tool.last_tested_at else 100.0
        return tool.model_copy(
            update={
                "last_status": ProbeStatus.OK,
                "last_latency_ms": max(1, int(latency_ms)),
                "last_result_count": max(0, int(result_count)),
                "reliability_score": reliability,
                "quality_score": quality,
                "last_tested_at": now,
                "last_error": "",
            }
        )
    if exc is not None and is_quota_error(exc):
        prev_rel = tool.reliability_score or 20.0
        reliability = round(0.6 * 20.0 + 0.4 * prev_rel, 1) if tool.last_tested_at else 20.0
        return tool.model_copy(
            update={
                "last_status": ProbeStatus.QUOTA_LIMITED,
                "last_latency_ms": max(0, int(latency_ms)),
                "reliability_score": reliability,
                "quality_score": compute_tool_quality(ProbeStatus.QUOTA_LIMITED, latency_ms, 0),
                "last_tested_at": now,
                "last_error": str(exc)[:380],
            }
        )
    return None


def _persist_passive_tool_health(repo: BrainRepository, updates: list[ToolSpec]) -> None:
    if not updates:
        return
    try:
        repo.upsert_tools_batch(updates)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Passives Tool-Health-Update übersprungen: %s", exc)


def _health_sort_rank(status: ProbeStatus) -> int:
    if status == ProbeStatus.OK:
        return 4
    if status == ProbeStatus.UNTESTED:
        return 3
    if status == ProbeStatus.QUOTA_LIMITED:
        return 2
    if status in {ProbeStatus.BLOCKED, ProbeStatus.ERROR}:
        return 1
    return 0


def _ordered_models(
    repo: BrainRepository,
    tier: BrainTier,
    *,
    allow_paid: bool = False,
    usage_state: dict[str, Any] | None = None,
) -> list[AIModelSpec]:
    eff_paid = bool(allow_paid and tier == BrainTier.PAID)
    enabled = repo.list_models(enabled_only=True)
    allowed = {
        m.id: m
        for m in enabled
        if not m.is_deep_agent
        and (eff_paid or (m.is_free and evaluate_model_quota(m, usage_state).is_free_available))
    }
    seq = repo.get_sequence(tier)
    seq_ids = seq.paid_model_sequence if (eff_paid and seq.paid_model_sequence) else seq.model_sequence
    ordered = [allowed[mid] for mid in seq_ids if mid in allowed]
    seen = {m.id for m in ordered}
    trailing = sorted(
        (m for m in allowed.values() if m.id not in seen),
        key=lambda m: (_health_sort_rank(m.last_status), m.quality_score),
        reverse=True,
    )
    ordered.extend(trailing)
    return ordered


def _ordered_tools(
    repo: BrainRepository,
    seq: TierSequenceConfig,
    capability_fn: Callable[[ToolSpec], bool],
    *,
    is_search: bool = True,
    allow_paid: bool = False,
    usage_state: dict[str, Any] | None = None,
) -> list[ToolSpec]:
    enabled = [t for t in repo.list_tools(enabled_only=True) if capability_fn(t)]
    allowed = {
        t.id: t
        for t in enabled
        if allow_paid or (t.is_free and evaluate_tool_quota(t, usage_state).is_free_available)
    }
    seq_ids = (
        (seq.paid_search_tool_sequence if (allow_paid and seq.paid_search_tool_sequence) else seq.search_tool_sequence)
        if is_search
        else (
            seq.paid_extractor_tool_sequence
            if (allow_paid and seq.paid_extractor_tool_sequence)
            else seq.extractor_tool_sequence
        )
    )
    ordered = [allowed[tid] for tid in seq_ids if tid in allowed]
    seen = {t.id for t in ordered}
    trailing = sorted(
        (t for t in allowed.values() if t.id not in seen),
        key=lambda t: (_health_sort_rank(t.last_status), t.quality_score),
        reverse=True,
    )
    ordered.extend(trailing)
    return ordered


_UNHEALTHY_TOOL_STATUSES: frozenset[ProbeStatus] = frozenset(
    {ProbeStatus.QUOTA_LIMITED, ProbeStatus.BLOCKED, ProbeStatus.ERROR}
)


def _prioritize_maps_tools(
    candidates: list[ToolSpec],
    *,
    wants_maps: bool,
    max_search_tools: int,
    allow_paid: bool = False,
) -> list[ToolSpec]:
    maps_tools = [t for t in candidates if t.executor_type.strip().lower() == "gemini_google_maps"]
    others = [t for t in candidates if t.executor_type.strip().lower() != "gemini_google_maps"]
    if not wants_maps or not maps_tools:
        return others
    healthy_maps = [
        t for t in maps_tools if allow_paid or t.last_status not in _UNHEALTHY_TOOL_STATUSES
    ]
    unhealthy_maps = [t for t in maps_tools if t not in healthy_maps]
    if not healthy_maps:
        return [*others, *unhealthy_maps]
    insert_at = 0 if (max_search_tools <= 1 or not others) else 1
    return [*others[:insert_at], *healthy_maps, *others[insert_at:], *unhealthy_maps]


def _resolve_tool_usage_delta(tool: ToolSpec) -> int:
    etype = tool.executor_type.strip().lower()
    if etype in _AI_GROUNDING_SEARCH:
        counts = pop_last_grounding_counts()
        key = "google_maps" if etype == "gemini_google_maps" else "google_search"
        raw = int(counts.get(key, 0))
        return max(1, raw) if tool.free_quota_limit > 0 else raw
    return 1 if tool.free_quota_limit > 0 else 0


def _run_single_search_tool(
    tool: ToolSpec,
    clean_q: str,
    *,
    language: str,
    secrets: BrainSecrets,
    runner: Any,
    grounding_model: AIModelSpec | None,
    latitude: float | None,
    longitude: float | None,
    allow_paid: bool,
    isolate_usage: bool = False,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[ToolSpec, list[BrainCitation], int, int, BaseException | None, UsageSnapshot]:
    if isolate_usage:
        reset_usage_accumulator()
    etype = tool.executor_type.strip().lower()
    if etype in _AI_GROUNDING_SEARCH:
        pop_last_grounding_counts()
    t_call = time.monotonic()
    cancel_kw: dict[str, Any] = {"cancel_check": cancel_check} if cancel_check is not None else {}
    try:
        check_cancelled(cancel_check)
        if etype in _AI_GROUNDING_SEARCH:
            hits = execute_search_tool(
                tool,
                clean_q,
                language=language,
                secrets=secrets,
                limit=tool.max_results,
                runner=runner,
                grounding_model=grounding_model,
                latitude=latitude,
                longitude=longitude,
                allow_paid=allow_paid,
                **cancel_kw,
            )
        else:
            extra_kw: dict[str, Any] = {"allow_paid": True} if allow_paid else {}
            hits = execute_search_tool(
                tool, clean_q, language=language, secrets=secrets, limit=tool.max_results, **extra_kw
            )
        call_ms = int((time.monotonic() - t_call) * 1000)
        delta = _resolve_tool_usage_delta(tool)
        usage_delta = pop_usage_snapshot() if isolate_usage else UsageSnapshot()
        return tool, hits, call_ms, delta, None, usage_delta
    except BaseException as exc:  # noqa: BLE001
        if etype in _AI_GROUNDING_SEARCH:
            pop_last_grounding_counts()
        call_ms = int((time.monotonic() - t_call) * 1000)
        usage_delta = pop_usage_snapshot() if isolate_usage else UsageSnapshot()
        return tool, [], call_ms, 0, exc, usage_delta


def execute_tiered_search(
    repo: BrainRepository,
    secrets: BrainSecrets,
    query: str,
    tier: BrainTier = BrainTier.FREE,
    *,
    language: str = "de",
    max_results: int = 8,
    runner: Any = None,
    allow_paid: bool = False,
    use_maps: bool | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    search_policy: SearchPolicySpec | None = None,
    source_scope: SourceScope | str | None = None,
    on_action: Callable[[str], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> BrainSearchResult:
    """Durchsucht Tools parallelisiert in optimierter Sequenz (0%-Standard oder Paid Precision)."""
    check_cancelled(cancel_check)
    t0 = time.monotonic()
    clean_q = " ".join((query or "").split())[:240]
    if not clean_q:
        return BrainSearchResult(query="", tier=tier, latency_ms=0)

    seq = repo.get_sequence(tier)
    usage_state = repo.load_usage_quotas()
    eff_policy: SearchPolicySpec | None = None
    if search_policy is not None or source_scope is not None:
        base_policy = search_policy or SearchPolicySpec(
            enabled=True,
            max_search_tools=seq.max_search_tools,
            allow_trailing_tools=True,
            maps_mode="auto",
            paid_search=PaidSearchMode.ON if allow_paid else PaidSearchMode.OFF,
        )
        eff_policy = apply_source_scope(base_policy.resolve_for_tier(allow_paid=allow_paid), source_scope)
        if not eff_policy.enabled or eff_policy.max_search_tools <= 0:
            return BrainSearchResult(query=clean_q, tier=tier, latency_ms=int((time.monotonic() - t0) * 1000))
        max_tools = eff_policy.max_search_tools
        early_stop_min_hits = eff_policy.early_stop_min_hits
        eff_use_maps: bool | None = (
            use_maps
            if use_maps is not None
            else (True if eff_policy.maps_mode == "always" else (False if eff_policy.maps_mode == "off" else None))
        )
        ordered = select_tools_for_search_policy(
            repo.list_tools(enabled_only=True),
            seq,
            eff_policy,
            allow_paid=allow_paid,
            usage_state=usage_state,
        )
    else:
        max_tools = seq.max_search_tools
        early_stop_min_hits = 0
        eff_use_maps = use_maps
        ordered = _ordered_tools(repo, seq, is_search_capable, is_search=True, allow_paid=allow_paid, usage_state=usage_state)

    wants_maps = (eff_use_maps is True) or (
        eff_use_maps is None and (is_geo_or_maps_query(clean_q) or (latitude is not None and longitude is not None))
    )
    candidates = _prioritize_maps_tools(
        ordered, wants_maps=wants_maps, max_search_tools=max_tools, allow_paid=allow_paid
    )
    enabled_models = repo.list_models(enabled_only=True)

    eligible: list[tuple[ToolSpec, AIModelSpec | None, bool]] = []
    for tool in candidates:
        etype = tool.executor_type.strip().lower()
        is_ai_grounding = etype in _AI_GROUNDING_SEARCH
        free_ok = (
            not is_ai_grounding
            and tool.is_free
            and evaluate_tool_quota(tool, usage_state).is_free_available
            and (not tool.requires_api_key or secrets.has_tool_key(tool, allow_paid=False))
        )
        use_free_first = eff_policy is not None and eff_policy.paid_search == PaidSearchMode.FREE_FIRST
        if is_ai_grounding and allow_paid and secrets.has_tool_key(tool, allow_paid=True):
            tool_paid = True
        else:
            tool_paid = False if (not allow_paid or (use_free_first and free_ok)) else allow_paid
        if tool.requires_api_key and not secrets.has_tool_key(tool, allow_paid=tool_paid):
            continue
        g_model: AIModelSpec | None = None
        if is_ai_grounding:
            g_model = select_grounding_model(enabled_models, secrets, executor_type=etype, allow_paid=tool_paid)
            if g_model is None:
                continue
        eligible.append((tool, g_model, tool_paid))

    citations: list[BrainCitation] = []
    seen_urls: set[str] = set()
    executed: list[str] = []
    errors: dict[str, str] = {}
    usage_deltas: dict[str, int] = {}
    health_updates: list[ToolSpec] = []
    tools_with_hits = 0
    cursor = 0

    while cursor < len(eligible) and tools_with_hits < max_tools:
        check_cancelled(cancel_check)
        needed = max_tools - tools_with_hits
        wave = eligible[cursor : cursor + needed]
        cursor += len(wave)
        if not wave:
            break
        if on_action:
            names = ", ".join(t.name for t, _, _ in wave[:3])
            on_action(f"🔎 Suche parallel via {names}...")

        if len(wave) == 1:
            t_one, gm_one, tp_one = wave[0]
            wave_results = [
                _run_single_search_tool(
                    t_one, clean_q, language=language, secrets=secrets, runner=runner,
                    grounding_model=gm_one, latitude=latitude, longitude=longitude,
                    allow_paid=tp_one, isolate_usage=False, cancel_check=cancel_check,
                )
            ]
        else:
            pool = ThreadPoolExecutor(max_workers=min(6, len(wave)))
            cancelled = False
            wave_results = []
            try:
                futs = [
                    pool.submit(
                        _run_single_search_tool,
                        tool, clean_q, language=language, secrets=secrets, runner=runner,
                        grounding_model=gm, latitude=latitude, longitude=longitude,
                        allow_paid=tp, isolate_usage=True, cancel_check=cancel_check,
                    )
                    for tool, gm, tp in wave
                ]
                for fut in as_completed(futs):
                    res_item = fut.result()
                    worker_exc = res_item[4]
                    worker_usage = res_item[5]
                    if (
                        worker_exc is not None
                        and (is_cancel_exception(worker_exc) or not isinstance(worker_exc, Exception))
                    ):
                        if (
                            worker_usage.input_tokens
                            or worker_usage.output_tokens
                            or worker_usage.cost_usd > 0.0
                            or worker_usage.events
                        ):
                            merge_usage_snapshot(worker_usage)
                        cancelled = True
                        for other in futs:
                            if other is not fut:
                                other.cancel()
                        pool.shutdown(wait=False, cancel_futures=True)
                        raise worker_exc
                    wave_results.append(res_item)
                    try:
                        check_cancelled(cancel_check)
                    except BaseException:
                        cancelled = True
                        for other in futs:
                            other.cancel()
                        pool.shutdown(wait=False, cancel_futures=True)
                        raise
            finally:
                if not cancelled:
                    pool.shutdown(wait=True)

        wave_paid_map = {w_tool.id: w_paid for w_tool, _, w_paid in wave}
        for tool, hits, call_ms, delta, exc, worker_usage in wave_results:
            if (
                worker_usage.input_tokens
                or worker_usage.output_tokens
                or worker_usage.cost_usd > 0.0
                or worker_usage.events
            ):
                merge_usage_snapshot(worker_usage)
            executed.append(tool.id)
            if (
                exc is not None
                and isinstance(exc, Exception)
                and allow_paid
                and not wave_paid_map.get(tool.id, False)
                and is_quota_error(exc)
                and (not tool.requires_api_key or secrets.has_tool_key(tool, allow_paid=True))
            ):
                check_cancelled(cancel_check)
                r_etype = tool.executor_type.strip().lower()
                r_gm = (
                    select_grounding_model(enabled_models, secrets, executor_type=r_etype, allow_paid=True)
                    if r_etype in _AI_GROUNDING_SEARCH
                    else None
                )
                if r_etype not in _AI_GROUNDING_SEARCH or r_gm is not None:
                    _, hits, call_ms, delta, exc, retry_usage = _run_single_search_tool(
                        tool, clean_q, language=language, secrets=secrets, runner=runner,
                        grounding_model=r_gm, latitude=latitude, longitude=longitude,
                        allow_paid=True, isolate_usage=True, cancel_check=cancel_check,
                    )
                    if (
                        retry_usage.input_tokens
                        or retry_usage.output_tokens
                        or retry_usage.cost_usd > 0.0
                        or retry_usage.events
                    ):
                        merge_usage_snapshot(retry_usage)
            if exc is not None:
                reraise_if_cancelled(exc, cancel_check)
                upd = _build_passive_tool_update(
                    tool, ok=False, latency_ms=call_ms, exc=exc if isinstance(exc, Exception) else None
                )
                if upd is not None:
                    health_updates.append(upd)
                errors[tool.id] = str(exc)[:220]
                continue
            if delta > 0:
                usage_deltas[tool.id] = usage_deltas.get(tool.id, 0) + delta
            if allow_paid and tool.paid_cost_per_1k > 0:
                billable = _compute_billable_tool_units(tool, max(1, delta), usage_state)
                if billable > 0:
                    record_tool_usage_cost(
                        (tool.paid_cost_per_1k * billable) / 1000.0,
                        tool_id=tool.id,
                        provider=("gemini" if tool.category == ToolCategory.AI_GROUNDING else tool.id),
                    )
            if hits:
                upd = _build_passive_tool_update(tool, ok=True, latency_ms=call_ms, result_count=len(hits))
                if upd is not None:
                    health_updates.append(upd)
            added_here = 0
            for hit in hits:
                if hit.url not in seen_urls:
                    seen_urls.add(hit.url)
                    citations.append(hit)
                    added_here += 1
            if added_here > 0:
                tools_with_hits += 1
        if early_stop_min_hits > 0 and _has_sufficient_early_stop_hits(citations, early_stop_min_hits):
            break

    if usage_deltas:
        record_quota_usage(repo, tool_counts=usage_deltas)
    _persist_passive_tool_health(repo, health_updates)

    tool_rank = {t.id: idx for idx, t in enumerate(ordered)}
    ranked_citations = _rerank_citations_globally(clean_q, citations, tool_rank)
    return BrainSearchResult(
        query=clean_q,
        tier=tier,
        citations=ranked_citations[:max_results],
        tools_executed=executed,
        tool_errors=errors,
        latency_ms=int((time.monotonic() - t0) * 1000),
    )


def execute_tiered_fetch_page(
    repo: BrainRepository,
    secrets: BrainSecrets,
    url: str,
    *,
    allow_paid: bool = False,
    cancel_check: Callable[[], None] | None = None,
) -> BrainFetchedPage:
    """Extrahiert Seiteninhalt über die priorisierte Extractor-Sequenz (Standard: 0% Kosten)."""
    check_cancelled(cancel_check)
    seq = repo.get_sequence(BrainTier.PAID if allow_paid else BrainTier.FREE)
    usage_state = repo.load_usage_quotas()
    candidates = _ordered_tools(
        repo, seq, is_extractor_capable, is_search=False, allow_paid=allow_paid, usage_state=usage_state
    )
    last_exc: Exception | None = None
    health_updates: list[ToolSpec] = []
    for tool in candidates:
        check_cancelled(cancel_check)
        if tool.requires_api_key and not secrets.has_tool_key(tool, allow_paid=allow_paid):
            continue
        t_call = time.monotonic()
        try:
            page = execute_extractor_tool(tool, url, secrets=secrets)
            call_ms = int((time.monotonic() - t_call) * 1000)
            if tool.free_quota_limit > 0:
                record_quota_usage(repo, tool_counts={tool.id: 1})
            if allow_paid and tool.paid_cost_per_1k > 0 and not evaluate_tool_quota(tool, usage_state).is_free_available:
                record_tool_usage_cost(
                    tool.paid_cost_per_1k / 1000.0,
                    tool_id=tool.id,
                    provider=("gemini" if tool.category == ToolCategory.AI_GROUNDING else tool.id),
                )
            upd = _build_passive_tool_update(
                tool, ok=True, latency_ms=call_ms, result_count=1, text_chars=len(page.text_content)
            )
            if upd is not None:
                health_updates.append(upd)
            _persist_passive_tool_health(repo, health_updates)
            return page
        except BrainSSRFError:
            _persist_passive_tool_health(repo, health_updates)
            raise
        except Exception as exc:
            reraise_if_cancelled(exc, cancel_check)
            call_ms = int((time.monotonic() - t_call) * 1000)
            upd = _build_passive_tool_update(tool, ok=False, latency_ms=call_ms, exc=exc)
            if upd is not None:
                health_updates.append(upd)
            last_exc = exc
    _persist_passive_tool_health(repo, health_updates)
    raise BrainProviderError(f"Alle Seiten-Extraktoren für '{url}' fehlgeschlagen: {last_exc}")


def _fetch_pages_parallel(
    repo: BrainRepository,
    secrets: BrainSecrets,
    urls: list[str],
    *,
    allow_paid: bool = False,
    on_action: Callable[[str], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> list[BrainFetchedPage]:
    check_cancelled(cancel_check)
    clean_urls = [u for u in urls if u.strip()]
    if not clean_urls:
        return []
    if on_action:
        on_action(f"📄 Extrahiere {len(clean_urls)} Quellen parallel...")
    if len(clean_urls) == 1:
        try:
            return [
                execute_tiered_fetch_page(
                    repo, secrets, clean_urls[0], allow_paid=allow_paid, cancel_check=cancel_check
                )
            ]
        except Exception as exc:  # noqa: BLE001
            reraise_if_cancelled(exc, cancel_check)
            return []

    def _safe_fetch(target_url: str) -> tuple[BrainFetchedPage | None, UsageSnapshot, BaseException | None]:
        reset_usage_accumulator()
        try:
            page = execute_tiered_fetch_page(
                repo, secrets, target_url, allow_paid=allow_paid, cancel_check=cancel_check
            )
            return page, pop_usage_snapshot(), None
        except BaseException as exc:  # noqa: BLE001
            snap = pop_usage_snapshot()
            if is_cancel_exception(exc) or not isinstance(exc, Exception):
                return None, snap, exc
            return None, snap, None

    pool = ThreadPoolExecutor(max_workers=min(5, len(clean_urls)))
    cancelled = False
    pages: list[BrainFetchedPage] = []
    try:
        futs = [pool.submit(_safe_fetch, target_url) for target_url in clean_urls]
        for fut in as_completed(futs):
            page, worker_usage, cancel_exc = fut.result()
            if (
                worker_usage.input_tokens
                or worker_usage.output_tokens
                or worker_usage.cost_usd > 0.0
                or worker_usage.events
            ):
                merge_usage_snapshot(worker_usage)
            if cancel_exc is not None:
                cancelled = True
                for other in futs:
                    if other is not fut:
                        other.cancel()
                pool.shutdown(wait=False, cancel_futures=True)
                raise cancel_exc
            if page is not None:
                pages.append(page)
            try:
                check_cancelled(cancel_check)
            except BaseException:
                cancelled = True
                for other in futs:
                    other.cancel()
                pool.shutdown(wait=False, cancel_futures=True)
                raise
    finally:
        if not cancelled:
            pool.shutdown(wait=True)
    return pages


def _build_heuristic_answer(
    query: str,
    tier: BrainTier,
    citations: list[BrainCitation],
    pages: list[BrainFetchedPage],
    warnings: list[str],
    latency_ms: int,
    tools_executed: list[str],
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    thought_tokens: int = 0,
    estimated_cost_usd: float = 0.0,
) -> BrainGenerationResult:
    if not citations and not pages:
        text = (
            f"Für **{query}** ist aktuell kein aktives AI-Modell verfügbar "
            "und es konnten keine externen Webquellen abgerufen werden."
        )
    else:
        lines = [f"### Recherche-Ergebnis ({tier.value.upper()}) zu: {query}", ""]
        for c in citations[:8]:
            snip = f": {c.snippet}" if c.snippet else ""
            lines.append(f"- **[{c.title or c.url}]({c.url})** (`{c.source_tool}`){snip}")
        if pages:
            lines.extend(["", "#### Extrahierte Auszüge"])
            for p in pages[:2]:
                lines.append(f"**{p.title}** (`{p.extractor_used}`):\n{p.text_content[:500]}...")
        text = "\n".join(lines)
    return BrainGenerationResult(
        text=text,
        tier=tier,
        model_used="heuristic-extractive",
        models_used=["heuristic-extractive"],
        merge_strategy="heuristic",
        slot_results_count=0,
        citations=citations,
        tools_executed=tools_executed,
        pages_fetched=len(pages),
        latency_ms=latency_ms,
        budget_mode="paid" if estimated_cost_usd > 0.0 else "free",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        thought_tokens=thought_tokens,
        estimated_cost_usd=estimated_cost_usd,
        warnings=warnings,
        used_heuristic_fallback=True,
    )


def _can_try_free_first(
    model: AIModelSpec,
    secrets: BrainSecrets,
    *,
    allow_paid: bool,
    usage_state: dict[str, Any] | None,
    has_paid_only_tools: bool = False,
) -> bool:
    """Prüft, ob ein Free/Paid-Hybridmodell zuerst kostenfrei ($0) genutzt werden kann."""
    if not allow_paid or not model.is_free or has_paid_only_tools:
        return False
    if not evaluate_model_quota(model, usage_state).is_free_available:
        return False
    return secrets.has_model_key(model, allow_paid=False)


def _filter_slot_candidates(
    by_id: dict[str, AIModelSpec],
    seq_ids: list[str],
    *,
    for_paid: bool,
    paid_allowed: bool,
    secrets: BrainSecrets,
    usage_state: dict[str, Any] | None,
    require_structured: bool,
) -> list[AIModelSpec]:
    def _eligible(m: AIModelSpec) -> bool:
        if m.is_deep_agent:
            return False
        if require_structured and not m.supports_structured_output:
            return False
        if for_paid:
            return paid_allowed and secrets.has_paid_only_key(m)
        return (
            m.is_free
            and evaluate_model_quota(m, usage_state).is_free_available
            and secrets.has_model_key(m, allow_paid=False)
        )

    ordered = [by_id[mid] for mid in seq_ids if mid in by_id and _eligible(by_id[mid])]
    seen = {m.id for m in ordered}
    trailing = sorted(
        (m for m in by_id.values() if m.id not in seen and _eligible(m)),
        key=lambda m: (_health_sort_rank(m.last_status), m.quality_score),
        reverse=True,
    )
    ordered.extend(trailing)
    return ordered


def _build_merge_candidates(
    by_id: dict[str, AIModelSpec],
    seq: TierSequenceConfig,
    *,
    tier: BrainTier,
    paid_allowed: bool,
    secrets: BrainSecrets,
    usage_state: dict[str, Any] | None,
    require_structured: bool,
) -> list[tuple[AIModelSpec, bool]]:
    if tier == BrainTier.FREE:
        return []
    merge_ids = list(
        seq.merge_model_sequence
        or ([*seq.slot2_model_sequence, *seq.slot1_model_sequence] if paid_allowed else seq.model_sequence)
    )
    ordered_ids: list[str] = []
    for mid in merge_ids:
        if mid in by_id and mid not in ordered_ids:
            ordered_ids.append(mid)
    for m in sorted(by_id.values(), key=lambda x: (_health_sort_rank(x.last_status), x.quality_score), reverse=True):
        if m.id not in ordered_ids:
            ordered_ids.append(m.id)

    free_cands: list[tuple[AIModelSpec, bool]] = []
    paid_cands: list[tuple[AIModelSpec, bool]] = []
    for mid in ordered_ids:
        m = by_id[mid]
        if m.is_deep_agent or (require_structured and not m.supports_structured_output):
            continue
        can_free = (
            m.is_free
            and evaluate_model_quota(m, usage_state).is_free_available
            and secrets.has_model_key(m, allow_paid=False)
        )
        can_paid = paid_allowed and secrets.has_paid_only_key(m)
        if can_free:
            free_cands.append((m, False))
        if can_paid:
            paid_cands.append((m, True))

    combined: list[tuple[AIModelSpec, bool]] = []
    if free_cands:
        combined.append(free_cands[0])
    combined.extend(paid_cands)
    combined.extend(free_cands[1:])
    return combined


def resolve_tier_slot_plans(
    repo: BrainRepository,
    secrets: BrainSecrets,
    tier: BrainTier,
    *,
    paid_allowed: bool,
    require_structured: bool = False,
    usage_state: dict[str, Any] | None = None,
) -> tuple[list[AIModelSpec], bool, list[AIModelSpec], bool, list[tuple[AIModelSpec, bool]]]:
    """Löst `(slot1_models, slot1_paid, slot2_models, slot2_paid, merge_candidates)` für Free/Paid auf."""
    enabled = repo.list_models(enabled_only=True)
    by_id = {m.id: m for m in enabled}
    seq = repo.get_sequence(tier)

    slot1_ids = seq.slot1_model_sequence or seq.model_sequence
    slot1 = _filter_slot_candidates(
        by_id,
        slot1_ids,
        for_paid=False,
        paid_allowed=False,
        secrets=secrets,
        usage_state=usage_state,
        require_structured=require_structured,
    )
    if tier == BrainTier.FREE:
        return slot1, False, [], False, []

    merge_cands = _build_merge_candidates(
        by_id,
        seq,
        tier=tier,
        paid_allowed=paid_allowed,
        secrets=secrets,
        usage_state=usage_state,
        require_structured=require_structured,
    )
    slot2: list[AIModelSpec] = []
    slot2_paid = False
    if paid_allowed:
        slot2_ids = seq.slot2_model_sequence or seq.paid_model_sequence
        slot2_raw = _filter_slot_candidates(
            by_id,
            slot2_ids,
            for_paid=True,
            paid_allowed=True,
            secrets=secrets,
            usage_state=usage_state,
            require_structured=require_structured,
        )
        slot2 = _demote_duplicate_model(slot2_raw, slot1[0] if slot1 else None)
        slot2_paid = bool(slot2)
    if not slot1 and slot2:
        return slot2, True, [], False, merge_cands
    return slot1, False, slot2, slot2_paid, merge_cands


_GROUNDING_ACTIVATION_HINT: str = (
    "\n\n[Live-Grounding aktiv: Die oben gelisteten Suchtreffer sind nur ein Vorab-Auszug. "
    "Nutze deine aktiven Google Search / Maps Grounding-Tools aktiv, um Details zu verifizieren "
    "und weitere passende Treffer, Bewertungen, Preise, Adressen sowie direkte Links zu finden.]"
)


def _run_text_with_grounding_fallback(
    runner: UnifiedLLMRunner,
    model: AIModelSpec,
    prompt: str,
    *,
    system_instruction: str,
    timeout_seconds: float,
    synth_tools: list[dict[str, Any]] | None,
    use_paid: bool,
    gen_cfg: dict[str, Any] | None,
    warnings: list[str],
    cancel_check: Callable[[], None] | None = None,
) -> tuple[str, list[BrainCitation], list[dict[str, Any]] | None]:
    """Führt `run_text` mit gestuftem Grounding-Fallback (Kombi -> google_search -> ohne Tools) aus."""
    cancel_kw: dict[str, Any] = {"cancel_check": cancel_check} if cancel_check is not None else {}
    call_prompt = f"{prompt}{_GROUNDING_ACTIVATION_HINT}" if synth_tools else prompt
    try:
        text, citations = runner.run_text(
            model, call_prompt, system_instruction=system_instruction,
            timeout_seconds=timeout_seconds, tools=synth_tools, allow_paid=use_paid,
            strict_paid_key=use_paid, generation_config=gen_cfg, **cancel_kw,
        )
        return text, citations, synth_tools
    except Exception as exc:
        reraise_if_cancelled(exc, cancel_check)
        if not synth_tools or is_quota_error(exc) or (use_paid and is_timeout_error(exc)):
            raise
        gs_only = [t for t in synth_tools if t.get("type") == "google_search"]
        if len(synth_tools) > 1 and gs_only:
            logger.warning("Kombi-Grounding (%s) fehlgeschlagen (%s) – Fallback auf google_search.", model.id, str(exc)[:120])
            warnings.append(f"{model.id}: Kombi-Grounding-Fallback auf google_search ({str(exc)[:100]})")
            check_cancelled(cancel_check)
            try:
                text, citations = runner.run_text(
                    model, call_prompt, system_instruction=system_instruction,
                    timeout_seconds=timeout_seconds, tools=gs_only, allow_paid=use_paid,
                    strict_paid_key=use_paid, generation_config=gen_cfg, **cancel_kw,
                )
                return text, citations, gs_only
            except Exception as exc2:
                reraise_if_cancelled(exc2, cancel_check)
                if is_quota_error(exc2) or (use_paid and is_timeout_error(exc2)):
                    raise
                exc = exc2
        logger.warning("Grounding (%s) fehlgeschlagen (%s) – Fallback ohne Tools.", model.id, str(exc)[:120])
        warnings.append(f"{model.id}: Grounding-Fallback ohne Tools ({str(exc)[:100]})")
        check_cancelled(cancel_check)
        text, citations = runner.run_text(
            model, prompt, system_instruction=system_instruction,
            timeout_seconds=timeout_seconds, tools=None, allow_paid=use_paid,
            strict_paid_key=use_paid, generation_config=gen_cfg, **cancel_kw,
        )
        return text, citations, None


def _execute_text_slot_chain(
    repo: BrainRepository,
    runner: UnifiedLLMRunner,
    candidates: list[AIModelSpec],
    *,
    slot_name: str,
    use_paid: bool,
    prompt: str,
    tier: BrainTier,
    system_instruction: str,
    timeout_seconds: float,
    tools_fn: Callable[[AIModelSpec], list[dict[str, Any]] | None] | None = None,
    probe_mode: bool = False,
    thinking_override: str = "",
    on_action: Callable[[str], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
    failed_models: set[str] | None = None,
    failed_lock: threading.Lock | None = None,
    stop_event: threading.Event | None = None,
    slot_budget_seconds: float | None = None,
) -> SlotOutcome:
    warnings: list[str] = []
    ordered = _order_candidates_for_runner(runner, candidates, use_paid=use_paid)
    chain_start = time.monotonic()
    tried = 0
    for model in ordered:
        check_cancelled(cancel_check)
        if model.is_deep_agent:
            continue
        if stop_event is not None and stop_event.is_set():
            break
        if tried > 0 and slot_budget_seconds is not None and (time.monotonic() - chain_start) >= slot_budget_seconds:
            warnings.append(f"{slot_name} Zeitbudget ({int(slot_budget_seconds)}s) ausgeschöpft.")
            break
        tried += 1
        gen_cfg = (
            build_probe_generation_config(model)
            if probe_mode
            else build_inference_generation_config(model, tier, allow_paid=use_paid, override_level=thinking_override)
        )
        thinking = str((gen_cfg or {}).get("thinking_level") or "")
        synth_tools = tools_fn(model) if tools_fn is not None else None
        if on_action:
            t_lbl = f" · thinking={thinking}" if thinking else ""
            b_lbl = "Paid" if use_paid else "Free"
            on_action(f"🤖 {slot_name} ({b_lbl}) via {model.name}{t_lbl}...")
        t_start = time.monotonic()
        try:
            text, citations, synth_tools = _run_text_with_grounding_fallback(
                runner, model, prompt, system_instruction=system_instruction,
                timeout_seconds=timeout_seconds, synth_tools=synth_tools,
                use_paid=use_paid, gen_cfg=gen_cfg, warnings=warnings, cancel_check=cancel_check,
            )
            grounding_tools_used: tuple[str, ...] = ()
            if synth_tools:
                grounding_tools_used = _record_synthesis_grounding_usage(
                    repo, synth_tools=synth_tools, citations=citations, use_paid=use_paid
                )
            if model.free_quota_limit > 0:
                record_quota_usage(repo, model_counts={model.id: 1})
            return SlotOutcome(
                slot_name=slot_name,
                value=text,
                model_id=model.id,
                model_name=model.name,
                used_paid=use_paid,
                citations=tuple(citations),
                thinking_level=thinking,
                latency_ms=int((time.monotonic() - t_start) * 1000),
                warnings=tuple(warnings),
                used_grounding=bool(synth_tools),
                grounding_tools_used=grounding_tools_used,
            )
        except Exception as exc:  # noqa: BLE001
            reraise_if_cancelled(exc, cancel_check)
            _record_slot_failure(
                model.id,
                exc,
                runner=runner,
                use_paid=use_paid,
                failed_models=failed_models,
                failed_lock=failed_lock,
            )
            kind = "Quota 429" if is_quota_error(exc) else "Fehler"
            warnings.append(f"{model.id}: {kind} ({str(exc)[:120]})")
    raise BrainProviderError(f"{slot_name} fehlgeschlagen: {'; '.join(warnings)}")


def _execute_structured_slot_chain(
    repo: BrainRepository,
    runner: UnifiedLLMRunner,
    candidates: list[AIModelSpec],
    *,
    slot_name: str,
    use_paid: bool,
    prompt: str,
    schema_cls: type[ModelT],
    tier: BrainTier,
    system_instruction: str,
    timeout_seconds: float,
    probe_mode: bool = False,
    thinking_override: str = "",
    on_action: Callable[[str], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
    failed_models: set[str] | None = None,
    failed_lock: threading.Lock | None = None,
    stop_event: threading.Event | None = None,
    slot_budget_seconds: float | None = None,
) -> SlotOutcome:
    warnings: list[str] = []
    cancel_kw: dict[str, Any] = {"cancel_check": cancel_check} if cancel_check is not None else {}
    ordered = _order_candidates_for_runner(runner, candidates, use_paid=use_paid)
    chain_start = time.monotonic()
    tried = 0
    for model in ordered:
        check_cancelled(cancel_check)
        if not model.supports_structured_output:
            continue
        if stop_event is not None and stop_event.is_set():
            break
        if tried > 0 and slot_budget_seconds is not None and (time.monotonic() - chain_start) >= slot_budget_seconds:
            warnings.append(f"{slot_name} Zeitbudget ({int(slot_budget_seconds)}s) ausgeschöpft.")
            break
        tried += 1
        gen_cfg = (
            build_probe_generation_config(model)
            if probe_mode
            else build_inference_generation_config(
                model, tier, allow_paid=use_paid, structured=True, override_level=thinking_override
            )
        )
        thinking = str((gen_cfg or {}).get("thinking_level") or "")
        if on_action:
            t_lbl = f" · thinking={thinking}" if thinking else ""
            b_lbl = "Paid" if use_paid else "Free"
            on_action(f"🧩 {slot_name} ({b_lbl}) via {model.name}{t_lbl}...")
        t_start = time.monotonic()
        try:
            parsed = runner.run_structured(
                model,
                prompt,
                schema_cls,
                system_instruction=system_instruction,
                timeout_seconds=timeout_seconds,
                allow_paid=use_paid,
                strict_paid_key=use_paid,
                generation_config=gen_cfg,
                **cancel_kw,
            )
            if model.free_quota_limit > 0:
                record_quota_usage(repo, model_counts={model.id: 1})
            return SlotOutcome(
                slot_name=slot_name,
                value=parsed,
                model_id=model.id,
                model_name=model.name,
                used_paid=use_paid,
                thinking_level=thinking,
                latency_ms=int((time.monotonic() - t_start) * 1000),
                warnings=tuple(warnings),
            )
        except Exception as exc:  # noqa: BLE001
            reraise_if_cancelled(exc, cancel_check)
            _record_slot_failure(
                model.id,
                exc,
                runner=runner,
                use_paid=use_paid,
                failed_models=failed_models,
                failed_lock=failed_lock,
            )
            warnings.append(f"{model.id}: {str(exc)[:120]}")
    raise BrainProviderError(f"{slot_name} fehlgeschlagen: {'; '.join(warnings)}")


def execute_tiered_text(
    repo: BrainRepository,
    secrets: BrainSecrets,
    runner: UnifiedLLMRunner,
    prompt: str,
    *,
    tier: BrainTier = BrainTier.FREE,
    system_instruction: str = "",
    allow_paid: bool = False,
    paid_allowed: bool | None = None,
    probe_mode: bool = False,
    task_profile: TaskProfileSpec | None = None,
    on_action: Callable[[str], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> BrainGenerationResult:
    check_cancelled(cancel_check)
    t0 = time.monotonic()
    eff_paid = bool((allow_paid if paid_allowed is None else paid_allowed) and tier == BrainTier.PAID)
    usage_state = repo.load_usage_quotas()
    thinking_override = ""
    if task_profile is not None:
        plan = resolve_task_plan(
            repo.list_models(), repo.list_tools(), repo.list_sequences(), task_profile, tier,
            paid_allowed=eff_paid, usage_state=usage_state, secrets=secrets, require_structured=False,
        )
        slot1_cands, slot1_paid = list(plan.slot1_models), plan.slot1_paid
        slot2_cands, slot2_paid = list(plan.slot2_models), plan.slot2_paid
        merge_cands = list(plan.merge_models)
        thinking_override = plan.thinking_level
    else:
        slot1_cands, slot1_paid, slot2_cands, slot2_paid, merge_cands = resolve_tier_slot_plans(
            repo, secrets, tier, paid_allowed=eff_paid, require_structured=False, usage_state=usage_state
        )
    if not slot1_cands and not slot2_cands:
        raise BrainProviderError(f"Alle Modelle für Tier '{tier.value}' fehlgeschlagen: Kein Modell mit API-Key.")

    check_cancelled(cancel_check)
    slot1_timeout_s = _resolve_timeout_seconds(tier, allow_paid=slot1_paid)
    slot2_timeout_s = _resolve_timeout_seconds(tier, allow_paid=slot2_paid)
    free_merge_timeout_s = _resolve_timeout_seconds(BrainTier.FREE, allow_paid=False)
    paid_merge_timeout_s = _resolve_timeout_seconds(tier, allow_paid=eff_paid)
    failed_models: set[str] = set()
    failed_lock = threading.Lock()
    slot_stop_event = threading.Event()
    s1_fn = lambda: _execute_text_slot_chain(  # noqa: E731
        repo,
        runner,
        slot1_cands,
        slot_name="Slot 1",
        use_paid=slot1_paid,
        prompt=prompt,
        tier=tier,
        system_instruction=system_instruction,
        timeout_seconds=slot1_timeout_s,
        probe_mode=probe_mode,
        thinking_override=thinking_override,
        on_action=on_action,
        cancel_check=cancel_check,
        failed_models=failed_models,
        failed_lock=failed_lock,
        stop_event=slot_stop_event,
        slot_budget_seconds=_resolve_slot_budget_seconds(slot1_paid),
    )
    s2_fn = (
        lambda: _execute_text_slot_chain(  # noqa: E731
            repo,
            runner,
            slot2_cands,
            slot_name="Slot 2",
            use_paid=slot2_paid,
            prompt=prompt,
            tier=tier,
            system_instruction=system_instruction,
            timeout_seconds=slot2_timeout_s,
            probe_mode=probe_mode,
            thinking_override=thinking_override,
            on_action=on_action,
            cancel_check=cancel_check,
            failed_models=failed_models,
            failed_lock=failed_lock,
            stop_event=slot_stop_event,
            slot_budget_seconds=_resolve_slot_budget_seconds(slot2_paid),
        )
    ) if slot2_cands else None

    out1, out2, prior_warnings = run_parallel_slots(
        s1_fn,
        s2_fn,
        cancel_check=cancel_check,
        secondary_wait_seconds=SECONDARY_SLOT_GRACE_SECONDS,
        stop_event=slot_stop_event,
    )
    merged = merge_text_outcomes(
        out1,
        out2,
        original_prompt=prompt,
        runner=runner,
        tier=tier,
        merge_candidates=merge_cands,
        system_instruction=system_instruction,
        timeout_seconds=paid_merge_timeout_s,
        free_timeout_seconds=free_merge_timeout_s,
        failed_model_ids=frozenset(failed_models),
        prior_warnings=prior_warnings,
        probe_mode=probe_mode,
        on_action=on_action,
        cancel_check=cancel_check,
    )
    snap = peek_usage_snapshot()
    return BrainGenerationResult(
        text=merged.text,
        tier=tier,
        model_used=merged.model_used,
        models_used=merged.models_used,
        merge_strategy=merged.merge_strategy,
        slot_results_count=merged.slot_results_count,
        citations=merged.citations,
        latency_ms=int((time.monotonic() - t0) * 1000),
        thinking_level=merged.thinking_level,
        budget_mode=compute_budget_mode(snap.events, snap.cost_usd),
        input_tokens=snap.input_tokens,
        output_tokens=snap.output_tokens,
        thought_tokens=snap.thought_tokens,
        estimated_cost_usd=snap.cost_usd,
        warnings=merged.warnings,
    )


def execute_tiered_structured_with_details(
    repo: BrainRepository,
    secrets: BrainSecrets,
    runner: UnifiedLLMRunner,
    prompt: str,
    schema_cls: type[ModelT],
    *,
    tier: BrainTier = BrainTier.FREE,
    system_instruction: str = "",
    allow_paid: bool = False,
    paid_allowed: bool | None = None,
    probe_mode: bool = False,
    task_profile: TaskProfileSpec | None = None,
    on_action: Callable[[str], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> BrainStructuredResult[ModelT]:
    check_cancelled(cancel_check)
    t0 = time.monotonic()
    eff_paid = bool((allow_paid if paid_allowed is None else paid_allowed) and tier == BrainTier.PAID)
    usage_state = repo.load_usage_quotas()
    thinking_override = ""
    if task_profile is not None:
        plan = resolve_task_plan(
            repo.list_models(), repo.list_tools(), repo.list_sequences(), task_profile, tier,
            paid_allowed=eff_paid, usage_state=usage_state, secrets=secrets, require_structured=True,
        )
        slot1_cands, slot1_paid = list(plan.slot1_models), plan.slot1_paid
        slot2_cands, slot2_paid = list(plan.slot2_models), plan.slot2_paid
        merge_cands = list(plan.merge_models)
        thinking_override = plan.thinking_level
    else:
        slot1_cands, slot1_paid, slot2_cands, slot2_paid, merge_cands = resolve_tier_slot_plans(
            repo, secrets, tier, paid_allowed=eff_paid, require_structured=True, usage_state=usage_state
        )
    if not slot1_cands and not slot2_cands:
        raise BrainProviderError("Structured Output fehlgeschlagen: Kein geeignetes Modell mit API-Key.")

    check_cancelled(cancel_check)
    slot1_timeout_s = _resolve_timeout_seconds(tier, allow_paid=slot1_paid)
    slot2_timeout_s = _resolve_timeout_seconds(tier, allow_paid=slot2_paid)
    free_merge_timeout_s = _resolve_timeout_seconds(BrainTier.FREE, allow_paid=False)
    paid_merge_timeout_s = _resolve_timeout_seconds(tier, allow_paid=eff_paid)
    failed_models: set[str] = set()
    failed_lock = threading.Lock()
    slot_stop_event = threading.Event()
    s1_fn = lambda: _execute_structured_slot_chain(  # noqa: E731
        repo,
        runner,
        slot1_cands,
        slot_name="Slot 1",
        use_paid=slot1_paid,
        prompt=prompt,
        schema_cls=schema_cls,
        tier=tier,
        system_instruction=system_instruction,
        timeout_seconds=slot1_timeout_s,
        probe_mode=probe_mode,
        thinking_override=thinking_override,
        on_action=on_action,
        cancel_check=cancel_check,
        failed_models=failed_models,
        failed_lock=failed_lock,
        stop_event=slot_stop_event,
        slot_budget_seconds=_resolve_slot_budget_seconds(slot1_paid),
    )
    s2_fn = (
        lambda: _execute_structured_slot_chain(  # noqa: E731
            repo,
            runner,
            slot2_cands,
            slot_name="Slot 2",
            use_paid=slot2_paid,
            prompt=prompt,
            schema_cls=schema_cls,
            tier=tier,
            system_instruction=system_instruction,
            timeout_seconds=slot2_timeout_s,
            probe_mode=probe_mode,
            thinking_override=thinking_override,
            on_action=on_action,
            cancel_check=cancel_check,
            failed_models=failed_models,
            failed_lock=failed_lock,
            stop_event=slot_stop_event,
            slot_budget_seconds=_resolve_slot_budget_seconds(slot2_paid),
        )
    ) if slot2_cands else None

    out1, out2, prior_warnings = run_parallel_slots(
        s1_fn,
        s2_fn,
        cancel_check=cancel_check,
        secondary_wait_seconds=SECONDARY_SLOT_GRACE_SECONDS,
        stop_event=slot_stop_event,
    )
    merged = merge_structured_outcomes(
        out1,
        out2,
        original_prompt=prompt,
        schema_cls=schema_cls,
        runner=runner,
        tier=tier,
        merge_candidates=merge_cands,
        system_instruction=system_instruction,
        timeout_seconds=paid_merge_timeout_s,
        free_timeout_seconds=free_merge_timeout_s,
        failed_model_ids=frozenset(failed_models),
        prior_warnings=prior_warnings,
        probe_mode=probe_mode,
        on_action=on_action,
        cancel_check=cancel_check,
    )
    snap = peek_usage_snapshot()
    return BrainStructuredResult(
        parsed=merged.parsed,
        model_used=merged.model_used,
        models_used=merged.models_used,
        merge_strategy=merged.merge_strategy,
        slot_results_count=merged.slot_results_count,
        tier=tier,
        budget_mode=compute_budget_mode(snap.events, snap.cost_usd),
        thinking_level=merged.thinking_level,
        input_tokens=snap.input_tokens,
        output_tokens=snap.output_tokens,
        thought_tokens=snap.thought_tokens,
        estimated_cost_usd=snap.cost_usd,
        latency_ms=int((time.monotonic() - t0) * 1000),
        warnings=merged.warnings,
    )


def execute_tiered_structured(
    repo: BrainRepository,
    secrets: BrainSecrets,
    runner: UnifiedLLMRunner,
    prompt: str,
    schema_cls: type[ModelT],
    *,
    tier: BrainTier = BrainTier.FREE,
    system_instruction: str = "",
    allow_paid: bool = False,
    paid_allowed: bool | None = None,
    task_profile: TaskProfileSpec | None = None,
    on_action: Callable[[str], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[ModelT, str]:
    res = execute_tiered_structured_with_details(
        repo,
        secrets,
        runner,
        prompt,
        schema_cls,
        tier=tier,
        system_instruction=system_instruction,
        allow_paid=allow_paid,
        paid_allowed=paid_allowed,
        task_profile=task_profile,
        on_action=on_action,
        cancel_check=cancel_check,
    )
    return res.parsed, res.model_used


def _build_google_maps_tool_spec(latitude: float | None, longitude: float | None) -> dict[str, Any]:
    spec: dict[str, Any] = {"type": "google_maps"}
    if latitude is not None and longitude is not None:
        spec["latitude"] = float(latitude)
        spec["longitude"] = float(longitude)
    return spec


def _compute_billable_tool_units(
    tool: ToolSpec,
    used_units: int,
    usage_state: dict[str, Any] | None,
) -> int:
    """Berechnet kostenpflichtige Einheiten oberhalb des verbleibenden Free-Kontingents."""
    if used_units <= 0 or tool.paid_cost_per_1k <= 0.0:
        return 0
    q_snap = evaluate_tool_quota(tool, usage_state)
    if not q_snap.is_free:
        return used_units
    if q_snap.limit <= 0 or q_snap.period == "unlimited":
        return 0
    return max(0, used_units - q_snap.remaining)


class _PaidGroundingBudget:
    """Thread-sicherer Guard für höchstens einen Paid-Grounding-Schritt pro `ask()`."""

    def __init__(self, max_steps: int = 1) -> None:
        self._lock = threading.Lock()
        self._remaining = max(0, int(max_steps))

    def try_consume(self) -> bool:
        with self._lock:
            if self._remaining <= 0:
                return False
            self._remaining -= 1
            return True


def _resolve_synthesis_grounding_tools(
    repo: BrainRepository,
    model: AIModelSpec,
    tier: BrainTier,
    *,
    allow_paid: bool,
    citations: list[BrainCitation],
    usage_state: dict[str, Any] | None = None,
    wants_maps: bool = False,
    latitude: float | None = None,
    longitude: float | None = None,
) -> list[dict[str, Any]]:
    """Ermittelt Search- oder Maps-Grounding für Paid-Synthese (Interactions API erlaubt max. eines je Call)."""
    if not allow_paid or tier != BrainTier.PAID:
        return []
    if model.provider != ModelProvider.GOOGLE_GEMINI or not model.supports_google_search or model.is_deep_agent:
        return []
    gs_tool = repo.get_tool("gemini_google_search")
    gm_tool = repo.get_tool("gemini_google_maps")
    gs_enabled = gs_tool is not None and gs_tool.enabled
    gm_enabled = gm_tool is not None and gm_tool.enabled
    gs_free_ok = gs_tool is not None and evaluate_tool_quota(gs_tool, usage_state).is_free_available
    has_gs_hits = any(c.source_tool == "gemini_google_search" for c in citations)
    has_gm_hits = any(c.source_tool == "gemini_google_maps" for c in citations)
    # Innerhalb des 5.000/Mo-Freikontingents nutzt Paid ask() immer volles Google-Search-Grounding
    # auf dem Paid-Frontier-Modell; jenseits des Freikontingents nur bei fehlendem Search-Treffer oder < 3 Hits.
    need_gs = gs_enabled and (gs_free_ok or (not has_gs_hits) or len(citations) < 3)
    need_gm = wants_maps and gm_enabled and (not has_gm_hits)
    if need_gs:
        return [{"type": "google_search"}]
    if need_gm:
        return [_build_google_maps_tool_spec(latitude, longitude)]
    return []


def _should_attach_synthesis_grounding(
    repo: BrainRepository,
    model: AIModelSpec,
    tier: BrainTier,
    *,
    allow_paid: bool,
    citations: list[BrainCitation],
    usage_state: dict[str, Any] | None = None,
    wants_maps: bool = False,
) -> bool:
    """Aktiviert natives Gemini Search-/Maps-Grounding im Paid-Modus kostenbewusst (Free-First)."""
    return bool(
        _resolve_synthesis_grounding_tools(
            repo,
            model,
            tier,
            allow_paid=allow_paid,
            citations=citations,
            usage_state=usage_state,
            wants_maps=wants_maps,
        )
    )


def _record_synthesis_grounding_usage(
    repo: BrainRepository,
    *,
    synth_tools: list[dict[str, Any]],
    citations: list[BrainCitation],
    use_paid: bool,
) -> tuple[str, ...]:
    """Erfasst Free-Quota und Paid-Kosten für Search-/Maps-Grounding aus einem Synthese-Call."""
    g_counts = pop_last_grounding_counts()
    pre_usage = repo.load_usage_quotas()
    attached_types = {str(t.get("type") or "").strip().lower() for t in synth_tools}
    tool_counts: dict[str, int] = {}
    used_tool_ids: list[str] = []
    for g_key, tool_id in _GROUNDING_TOOL_MAP:
        raw_cnt = int(g_counts.get(g_key, 0))
        if raw_cnt <= 0 and g_key in attached_types and any(c.source_tool == tool_id for c in citations):
            raw_cnt = 1
        if raw_cnt > 0:
            tool_counts[tool_id] = raw_cnt
            spec = repo.get_tool(tool_id)
            if use_paid and spec is not None and spec.paid_cost_per_1k > 0:
                billable = _compute_billable_tool_units(spec, raw_cnt, pre_usage)
                if billable > 0:
                    record_tool_usage_cost(
                        (spec.paid_cost_per_1k * billable) / 1000.0,
                        tool_id=tool_id,
                        provider="gemini",
                    )
        if g_key in attached_types or raw_cnt > 0:
            used_tool_ids.append(tool_id)
    if tool_counts:
        record_quota_usage(repo, tool_counts=tool_counts)
    return tuple(used_tool_ids)


def _run_paid_presearch_grounding_fallback(
    repo: BrainRepository,
    secrets: BrainSecrets,
    runner: UnifiedLLMRunner,
    clean_q: str,
    *,
    language: str,
    citations: list[BrainCitation],
    wants_maps: bool,
    latitude: float | None,
    longitude: float | None,
    usage_state: dict[str, Any] | None,
    grounding_budget: _PaidGroundingBudget,
    on_action: Callable[[str], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[list[BrainCitation], str]:
    """Führt höchstens 1 Paid-Grounding-Suche aus, wenn kein Gemini-Synthese-Slot verfügbar ist."""
    if not clean_q:
        return [], ""
    has_gs_hits = any(c.source_tool == "gemini_google_search" for c in citations)
    has_gm_hits = any(c.source_tool == "gemini_google_maps" for c in citations)
    gs_tool = repo.get_tool("gemini_google_search")
    gm_tool = repo.get_tool("gemini_google_maps")
    target_tool: ToolSpec | None = None
    if wants_maps and not has_gm_hits and gm_tool is not None and gm_tool.enabled:
        target_tool = gm_tool
    elif ((not has_gs_hits) or len(citations) < 3) and gs_tool is not None and gs_tool.enabled:
        target_tool = gs_tool
    if target_tool is None or not secrets.has_tool_key(target_tool, allow_paid=True):
        return [], ""
    g_model = select_grounding_model(
        repo.list_models(enabled_only=True),
        secrets,
        executor_type=target_tool.executor_type,
        allow_paid=True,
    )
    if g_model is None or not grounding_budget.try_consume():
        return [], ""
    if on_action:
        on_action(f"🔎 Paid-Grounding Fallback via {target_tool.name}...")
    tool, hits, call_ms, delta, exc, _ = _run_single_search_tool(
        target_tool,
        clean_q,
        language=language,
        secrets=secrets,
        runner=runner,
        grounding_model=g_model,
        latitude=latitude,
        longitude=longitude,
        allow_paid=True,
        isolate_usage=False,
        cancel_check=cancel_check,
    )
    if exc is not None:
        reraise_if_cancelled(exc, cancel_check)
        upd = _build_passive_tool_update(
            tool, ok=False, latency_ms=call_ms, exc=exc if isinstance(exc, Exception) else None
        )
        if upd is not None:
            _persist_passive_tool_health(repo, [upd])
        return [], ""
    if delta > 0:
        record_quota_usage(repo, tool_counts={tool.id: delta})
    if tool.paid_cost_per_1k > 0:
        billable = _compute_billable_tool_units(tool, max(1, delta), usage_state)
        if billable > 0:
            record_tool_usage_cost(
                (tool.paid_cost_per_1k * billable) / 1000.0,
                tool_id=tool.id,
                provider="gemini",
            )
    if hits:
        upd = _build_passive_tool_update(tool, ok=True, latency_ms=call_ms, result_count=len(hits))
        if upd is not None:
            _persist_passive_tool_health(repo, [upd])
    return hits, tool.id


def execute_tiered_ask(
    repo: BrainRepository,
    secrets: BrainSecrets,
    runner: UnifiedLLMRunner,
    query: str,
    *,
    tier: BrainTier = BrainTier.FREE,
    language: str = "de",
    system_instruction: str = "",
    allow_paid: bool = False,
    paid_allowed: bool | None = None,
    use_maps: bool | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    probe_mode: bool = False,
    task_profile: TaskProfileSpec | None = None,
    source_scope: SourceScope | str | None = None,
    on_action: Callable[[str], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> BrainGenerationResult:
    """Vollständige Brain-Anfrage: Suche & Scraping -> Free-Sequencing oder Paid Dual-Synthese + Merge."""
    check_cancelled(cancel_check)
    t0 = time.monotonic()
    eff_paid = bool((allow_paid if paid_allowed is None else paid_allowed) and tier == BrainTier.PAID)
    seq = repo.get_sequence(tier)
    clean_q = " ".join((query or "").split())[:240]
    usage_state = repo.load_usage_quotas()
    thinking_override = ""
    plan = (
        resolve_task_plan(
            repo.list_models(), repo.list_tools(), repo.list_sequences(), task_profile, tier,
            paid_allowed=eff_paid, source_scope=source_scope, usage_state=usage_state,
            secrets=secrets, require_structured=False,
        )
        if task_profile is not None
        else None
    )
    eff_search_policy: SearchPolicySpec | None = (
        plan.effective_search
        if plan is not None
        else (
            apply_source_scope(
                SearchPolicySpec(
                    enabled=True,
                    max_search_tools=seq.max_search_tools,
                    allow_trailing_tools=True,
                    maps_mode="auto",
                    paid_search=PaidSearchMode.FREE_FIRST if eff_paid else PaidSearchMode.OFF,
                    scrape_mode=ScrapeMode.ALWAYS if seq.enable_page_scraping else ScrapeMode.OFF,
                    max_pages_to_scrape=seq.max_pages_to_scrape,
                ),
                source_scope,
            )
            if source_scope is not None
            else None
        )
    )
    eff_use_maps = (
        use_maps
        if use_maps is not None
        else (
            True
            if (eff_search_policy is not None and eff_search_policy.maps_mode == "always")
            else (False if (eff_search_policy is not None and eff_search_policy.maps_mode == "off") else None)
        )
    )
    wants_maps = (eff_use_maps is True) or (
        eff_use_maps is None and (is_geo_or_maps_query(clean_q) or (latitude is not None and longitude is not None))
    )
    max_hits = 3 if probe_mode else (14 if eff_paid else 8)
    if eff_search_policy is not None and not eff_search_policy.enabled:
        search_res = BrainSearchResult(query=clean_q, tier=tier, latency_ms=0)
    else:
        search_allow_paid = bool(
            eff_paid
            and eff_search_policy is not None
            and eff_search_policy.paid_search in {PaidSearchMode.FREE_FIRST, PaidSearchMode.ON}
        )
        search_res = execute_tiered_search(
            repo,
            secrets,
            query,
            tier,
            language=language,
            max_results=max_hits,
            runner=runner,
            allow_paid=search_allow_paid,
            use_maps=eff_use_maps,
            latitude=latitude,
            longitude=longitude,
            search_policy=eff_search_policy,
            source_scope=source_scope,
            on_action=on_action,
            cancel_check=cancel_check,
        )

    combined_citations = list(search_res.citations)
    tools_executed = list(search_res.tools_executed)

    check_cancelled(cancel_check)
    usage_state = repo.load_usage_quotas()
    if plan is not None:
        slot1_cands, slot1_paid = list(plan.slot1_models), plan.slot1_paid
        slot2_cands, slot2_paid = list(plan.slot2_models), plan.slot2_paid
        merge_cands = list(plan.merge_models)
        thinking_override = plan.thinking_level
    else:
        slot1_cands, slot1_paid, slot2_cands, slot2_paid, merge_cands = resolve_tier_slot_plans(
            repo, secrets, tier, paid_allowed=eff_paid, require_structured=False, usage_state=usage_state
        )
    allow_paid_grounding = bool(
        eff_paid
        and not probe_mode
        and (
            eff_search_policy is None
            or (eff_search_policy.enabled and eff_search_policy.paid_search != PaidSearchMode.OFF)
        )
    )
    grounding_budget = _PaidGroundingBudget(max_steps=1 if allow_paid_grounding else 0)
    grounding_slot = 2 if (slot2_cands and slot2_paid) else (1 if (slot1_cands and slot1_paid) else 0)
    target_slot_cands = slot2_cands if grounding_slot == 2 else (slot1_cands if grounding_slot == 1 else [])
    has_paid_gemini_synth = bool(
        target_slot_cands
        and target_slot_cands[0].provider == ModelProvider.GOOGLE_GEMINI
        and target_slot_cands[0].supports_google_search
        and not target_slot_cands[0].is_deep_agent
    )
    if allow_paid_grounding and not has_paid_gemini_synth:
        extra_hits, extra_tool_id = _run_paid_presearch_grounding_fallback(
            repo,
            secrets,
            runner,
            clean_q,
            language=language,
            citations=combined_citations,
            wants_maps=wants_maps,
            latitude=latitude,
            longitude=longitude,
            usage_state=usage_state,
            grounding_budget=grounding_budget,
            on_action=on_action,
            cancel_check=cancel_check,
        )
        if extra_tool_id and extra_tool_id not in tools_executed:
            tools_executed.append(extra_tool_id)
        if extra_hits:
            seen_urls = {c.url for c in combined_citations}
            for hit in extra_hits:
                if hit.url not in seen_urls:
                    seen_urls.add(hit.url)
                    combined_citations.append(hit)
        usage_state = repo.load_usage_quotas()

    check_cancelled(cancel_check)
    pages: list[BrainFetchedPage] = []
    if eff_search_policy is not None:
        if eff_search_policy.enabled and _should_scrape_pages(eff_search_policy, combined_citations):
            target_pages = 1 if probe_mode else eff_search_policy.max_pages_to_scrape
            urls_to_fetch = _pick_scrapeable_urls(combined_citations, min(8, target_pages))
            pages = _fetch_pages_parallel(
                repo, secrets, urls_to_fetch, allow_paid=False, on_action=on_action, cancel_check=cancel_check
            )
    elif seq.enable_page_scraping and seq.max_pages_to_scrape > 0 and combined_citations:
        target_pages = 1 if probe_mode else (seq.max_pages_to_scrape + (1 if eff_paid else 0))
        urls_to_fetch = _pick_scrapeable_urls(combined_citations, min(8, target_pages))
        pages = _fetch_pages_parallel(
            repo, secrets, urls_to_fetch, allow_paid=False, on_action=on_action, cancel_check=cancel_check
        )

    check_cancelled(cancel_check)

    max_cite_lines = 3 if probe_mode else (16 if eff_paid else 10)
    page_char_budget = 600 if probe_mode else (3600 if eff_paid else 2000)
    sources_block = "\n".join(
        f"{i}. [{c.title}]({c.url}) ({c.source_tool}): {c.snippet}"
        for i, c in enumerate(combined_citations[:max_cite_lines], start=1)
    )
    pages_block = "\n\n".join(f"### Quelle: {p.title} ({p.url})\n{p.text_content[:page_char_budget]}" for p in pages)
    mode_tag = "HYBRID" if eff_paid else "FREE"
    full_prompt = (
        f"Anfrage ({tier.value.upper()} · {mode_tag}):\n{query}\n\n"
        f"Gefundene Quellen:\n{sources_block or 'Keine externen Suchtreffer.'}"
        + (f"\n\nExtrahierte Seiteninhalte:\n{pages_block}" if pages_block else "")
    )
    sys_msg = system_instruction or _build_default_system_instruction(tier, allow_paid=eff_paid)
    search_warnings = [f"{k}: {v}" for k, v in search_res.tool_errors.items()]

    def _tools_for_slot(slot_idx: int, use_paid_slot: bool) -> Callable[[AIModelSpec], list[dict[str, Any]] | None]:
        def _resolve(model: AIModelSpec) -> list[dict[str, Any]] | None:
            if probe_mode or not use_paid_slot or slot_idx != grounding_slot:
                return None
            tools_spec = _resolve_synthesis_grounding_tools(
                repo,
                model,
                tier,
                allow_paid=use_paid_slot,
                citations=combined_citations,
                usage_state=usage_state,
                wants_maps=wants_maps,
                latitude=latitude,
                longitude=longitude,
            )
            if not tools_spec or not grounding_budget.try_consume():
                return None
            return tools_spec

        return _resolve

    if not slot1_cands and not slot2_cands:
        snap = peek_usage_snapshot()
        return _build_heuristic_answer(
            query,
            tier,
            combined_citations,
            pages,
            search_warnings,
            int((time.monotonic() - t0) * 1000),
            tools_executed,
            input_tokens=snap.input_tokens,
            output_tokens=snap.output_tokens,
            thought_tokens=snap.thought_tokens,
            estimated_cost_usd=snap.cost_usd,
        )

    check_cancelled(cancel_check)
    slot1_timeout_s = _resolve_timeout_seconds(tier, allow_paid=slot1_paid)
    slot2_timeout_s = _resolve_timeout_seconds(tier, allow_paid=slot2_paid)
    free_merge_timeout_s = _resolve_timeout_seconds(BrainTier.FREE, allow_paid=False)
    paid_merge_timeout_s = _resolve_timeout_seconds(tier, allow_paid=eff_paid)
    failed_models: set[str] = set()
    failed_lock = threading.Lock()
    slot_stop_event = threading.Event()
    s1_fn = lambda: _execute_text_slot_chain(  # noqa: E731
        repo,
        runner,
        slot1_cands,
        slot_name="Slot 1",
        use_paid=slot1_paid,
        prompt=full_prompt,
        tier=tier,
        system_instruction=sys_msg,
        timeout_seconds=slot1_timeout_s,
        tools_fn=_tools_for_slot(1, slot1_paid),
        probe_mode=probe_mode,
        thinking_override=thinking_override,
        on_action=on_action,
        cancel_check=cancel_check,
        failed_models=failed_models,
        failed_lock=failed_lock,
        stop_event=slot_stop_event,
        slot_budget_seconds=_resolve_slot_budget_seconds(slot1_paid),
    )
    s2_fn = (
        lambda: _execute_text_slot_chain(  # noqa: E731
            repo,
            runner,
            slot2_cands,
            slot_name="Slot 2",
            use_paid=slot2_paid,
            prompt=full_prompt,
            tier=tier,
            system_instruction=sys_msg,
            timeout_seconds=slot2_timeout_s,
            tools_fn=_tools_for_slot(2, slot2_paid),
            probe_mode=probe_mode,
            thinking_override=thinking_override,
            on_action=on_action,
            cancel_check=cancel_check,
            failed_models=failed_models,
            failed_lock=failed_lock,
            stop_event=slot_stop_event,
            slot_budget_seconds=_resolve_slot_budget_seconds(slot2_paid),
        )
    ) if slot2_cands else None

    out1, out2, slot_warnings = run_parallel_slots(
        s1_fn,
        s2_fn,
        cancel_check=cancel_check,
        secondary_wait_seconds=SECONDARY_SLOT_GRACE_SECONDS,
        stop_event=slot_stop_event,
    )
    check_cancelled(cancel_check)
    all_warnings = [*search_warnings, *slot_warnings]
    if out1 is None and out2 is None:
        snap = peek_usage_snapshot()
        return _build_heuristic_answer(
            query,
            tier,
            combined_citations,
            pages,
            all_warnings,
            int((time.monotonic() - t0) * 1000),
            tools_executed,
            input_tokens=snap.input_tokens,
            output_tokens=snap.output_tokens,
            thought_tokens=snap.thought_tokens,
            estimated_cost_usd=snap.cost_usd,
        )

    merged = merge_text_outcomes(
        out1,
        out2,
        original_prompt=full_prompt,
        runner=runner,
        tier=tier,
        merge_candidates=merge_cands,
        system_instruction=sys_msg,
        timeout_seconds=paid_merge_timeout_s,
        free_timeout_seconds=free_merge_timeout_s,
        failed_model_ids=frozenset(failed_models),
        preserve_citations=True,
        prior_warnings=all_warnings,
        probe_mode=probe_mode,
        on_action=on_action,
        cancel_check=cancel_check,
    )
    for outcome in (out1, out2):
        if outcome is None:
            continue
        if outcome.grounding_tools_used:
            for g_tid in outcome.grounding_tools_used:
                if g_tid not in tools_executed:
                    tools_executed.append(g_tid)
        elif outcome.used_grounding and "gemini_google_search" not in tools_executed:
            tools_executed.append("gemini_google_search")
    all_cites = merge_citations(combined_citations, merged.citations)
    snap = peek_usage_snapshot()
    return BrainGenerationResult(
        text=merged.text,
        tier=tier,
        model_used=merged.model_used,
        models_used=merged.models_used,
        merge_strategy=merged.merge_strategy,
        slot_results_count=merged.slot_results_count,
        citations=all_cites,
        tools_executed=tools_executed,
        pages_fetched=len(pages),
        latency_ms=int((time.monotonic() - t0) * 1000),
        thinking_level=merged.thinking_level,
        budget_mode=compute_budget_mode(snap.events, snap.cost_usd),
        input_tokens=snap.input_tokens,
        output_tokens=snap.output_tokens,
        thought_tokens=snap.thought_tokens,
        estimated_cost_usd=snap.cost_usd,
        warnings=merged.warnings,
    )

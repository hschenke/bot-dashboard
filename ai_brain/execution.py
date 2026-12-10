"""Stufengesteuerte, parallelisierte Ausführungs-Pipeline für Websearch, Extraktion & AI-Synthese."""

from __future__ import annotations

import datetime
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, TypeVar

from pydantic import BaseModel, Field

from ai_brain.enums import BrainTier, ModelProvider, ProbeStatus, ToolCategory
from ai_brain.exceptions import BrainProviderError, BrainSSRFError
from ai_brain.llm_runner import (
    UnifiedLLMRunner,
    UsageSnapshot,
    check_cancelled,
    is_cancel_exception,
    is_quota_error,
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


class _FollowupPlan(BaseModel):
    """Kompakter Follow-up-Suchplan für Deep-Paid-Recherche."""

    queries: list[str] = Field(default_factory=list, max_length=2)


def _resolve_timeout_seconds(tier: BrainTier, *, allow_paid: bool) -> float:
    if tier == BrainTier.FAST:
        return 30.0 if allow_paid else 25.0
    if tier == BrainTier.STANDARD:
        return 75.0 if allow_paid else 45.0
    return 120.0 if allow_paid else 65.0


def _build_default_system_instruction(tier: BrainTier, *, allow_paid: bool) -> str:
    if tier == BrainTier.FAST:
        if allow_paid:
            return (
                "Beantworte die Anfrage präzise, direkt und faktenbasiert mit den wichtigsten Kennzahlen "
                "und verlinke relevante Quellen knapp als `[Titel](URL)`."
            )
        return "Beantworte die Anfrage kompakt, präzise, faktenbasiert und zitiere relevante Quellen als `[Titel](URL)`."
    if tier == BrainTier.STANDARD:
        if allow_paid:
            return (
                "Erstelle eine klar strukturierte, tiefgehende Analyse: "
                "1) Kurzes Fazit (Executive Summary), 2) Zentrale Fakten, Zahlen & Zeitbezug, "
                "3) Einordnung & konkrete Implikationen. Belege Aussagen inline als `[Titel](URL)`."
            )
        return "Beantworte die Anfrage strukturiert, präzise, faktenbasiert und zitiere relevante Quellen als `[Titel](URL)`."
    if allow_paid:
        return (
            "Du bist ein Senior Research Analyst. Erstelle einen herausragenden, fundierten Experten-Report:\n"
            "- **Executive Summary**: Prägnante Kernaussage in 2–4 Sätzen.\n"
            "- **Detailanalyse**: Synthetisiere alle Primär- und Follow-up-Quellen logisch, nenne konkrete Zahlen, Daten & Fakten.\n"
            "- **Abwägung & Risiken**: Zeige unterschiedliche Perspektiven, Widersprüche oder Wissenslücken klar auf.\n"
            "- **Fazit & Handlungsempfehlung**: Klare, belastbare Schlussfolgerung.\n"
            "Zitiere jede wesentliche Faktenaussage sauber inline als `[Titel](URL)`."
        )
    return (
        "Erstelle eine gründliche, gut strukturierte Multi-Source-Analyse mit Kernaussagen, "
        "wichtigen Details und klarem Fazit. Zitiere relevante Quellen inline als `[Titel](URL)`."
    )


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
    enabled = repo.list_models(enabled_only=True)
    allowed = {
        m.id: m
        for m in enabled
        if allow_paid or (m.is_free and evaluate_model_quota(m, usage_state).is_free_available)
    }
    seq = repo.get_sequence(tier)
    seq_ids = seq.paid_model_sequence if (allow_paid and seq.paid_model_sequence) else seq.model_sequence
    ordered = [allowed[mid] for mid in seq_ids if mid in allowed]
    seen = {m.id for m in ordered}
    trailing = sorted(
        (m for m in allowed.values() if m.id not in seen and (tier == BrainTier.DEEP or not m.is_deep_agent)),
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


def _prioritize_maps_tools(
    candidates: list[ToolSpec], *, wants_maps: bool, max_search_tools: int
) -> list[ToolSpec]:
    maps_tools = [t for t in candidates if t.executor_type.strip().lower() == "gemini_google_maps"]
    others = [t for t in candidates if t.executor_type.strip().lower() != "gemini_google_maps"]
    if not wants_maps or not maps_tools:
        return others
    insert_at = 0 if (max_search_tools <= 1 or not others) else 1
    return others[:insert_at] + maps_tools + others[insert_at:]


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
            hits = execute_search_tool(tool, clean_q, language=language, secrets=secrets, limit=tool.max_results)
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
    tier: BrainTier = BrainTier.STANDARD,
    *,
    language: str = "de",
    max_results: int = 8,
    runner: Any = None,
    allow_paid: bool = False,
    use_maps: bool | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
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
    wants_maps = (use_maps is True) or (
        use_maps is None and (is_geo_or_maps_query(clean_q) or (latitude is not None and longitude is not None))
    )
    ordered = _ordered_tools(repo, seq, is_search_capable, is_search=True, allow_paid=allow_paid, usage_state=usage_state)
    candidates = _prioritize_maps_tools(ordered, wants_maps=wants_maps, max_search_tools=seq.max_search_tools)
    enabled_models = repo.list_models(enabled_only=True)

    eligible: list[tuple[ToolSpec, AIModelSpec | None]] = []
    for tool in candidates:
        if tool.requires_api_key and not secrets.has_tool_key(tool, allow_paid=allow_paid):
            continue
        etype = tool.executor_type.strip().lower()
        g_model: AIModelSpec | None = None
        if etype in _AI_GROUNDING_SEARCH:
            g_model = select_grounding_model(enabled_models, secrets, executor_type=etype, allow_paid=allow_paid)
            if g_model is None:
                continue
        eligible.append((tool, g_model))

    citations: list[BrainCitation] = []
    seen_urls: set[str] = set()
    executed: list[str] = []
    errors: dict[str, str] = {}
    usage_deltas: dict[str, int] = {}
    health_updates: list[ToolSpec] = []
    tools_with_hits = 0
    cursor = 0

    while cursor < len(eligible) and tools_with_hits < seq.max_search_tools:
        check_cancelled(cancel_check)
        needed = seq.max_search_tools - tools_with_hits
        wave = eligible[cursor : cursor + needed]
        cursor += len(wave)
        if not wave:
            break
        if on_action:
            names = ", ".join(t.name for t, _ in wave[:3])
            on_action(f"🔎 Suche parallel via {names}...")

        if len(wave) == 1:
            t_one, gm_one = wave[0]
            wave_results = [
                _run_single_search_tool(
                    t_one, clean_q, language=language, secrets=secrets, runner=runner,
                    grounding_model=gm_one, latitude=latitude, longitude=longitude,
                    allow_paid=allow_paid, isolate_usage=False, cancel_check=cancel_check,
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
                        allow_paid=allow_paid, isolate_usage=True, cancel_check=cancel_check,
                    )
                    for tool, gm in wave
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

        for tool, hits, call_ms, delta, exc, worker_usage in wave_results:
            if (
                worker_usage.input_tokens
                or worker_usage.output_tokens
                or worker_usage.cost_usd > 0.0
                or worker_usage.events
            ):
                merge_usage_snapshot(worker_usage)
            executed.append(tool.id)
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
            if allow_paid and tool.paid_cost_per_1k > 0 and not evaluate_tool_quota(tool, usage_state).is_free_available:
                record_tool_usage_cost(
                    (tool.paid_cost_per_1k * max(1, delta)) / 1000.0,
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

    if usage_deltas:
        record_quota_usage(repo, tool_counts=usage_deltas)
    _persist_passive_tool_health(repo, health_updates)

    return BrainSearchResult(
        query=clean_q,
        tier=tier,
        citations=citations[: max(max_results, len(citations)) if tier == BrainTier.DEEP else max_results],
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
    seq = repo.get_sequence(BrainTier.DEEP)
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
    tier: BrainTier,
    for_paid: bool,
    paid_allowed: bool,
    secrets: BrainSecrets,
    usage_state: dict[str, Any] | None,
    require_structured: bool,
) -> list[AIModelSpec]:
    def _eligible(m: AIModelSpec) -> bool:
        if tier != BrainTier.DEEP and m.is_deep_agent:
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

    if tier == BrainTier.FAST:
        return [*free_cands, *paid_cands]
    if tier == BrainTier.STANDARD:
        combined: list[tuple[AIModelSpec, bool]] = []
        if free_cands:
            combined.append(free_cands[0])
        combined.extend(paid_cands)
        combined.extend(free_cands[1:])
        return combined
    return [*paid_cands, *free_cands] if paid_allowed else free_cands


def resolve_tier_slot_plans(
    repo: BrainRepository,
    secrets: BrainSecrets,
    tier: BrainTier,
    *,
    paid_allowed: bool,
    require_structured: bool = False,
    usage_state: dict[str, Any] | None = None,
) -> tuple[list[AIModelSpec], bool, list[AIModelSpec], bool, list[tuple[AIModelSpec, bool]]]:
    """Löst `(slot1_models, slot1_paid, slot2_models, slot2_paid, merge_candidates)` für den Modus auf."""
    enabled = repo.list_models(enabled_only=True)
    by_id = {m.id: m for m in enabled}
    seq = repo.get_sequence(tier)

    free_pool = _filter_slot_candidates(
        by_id,
        seq.model_sequence,
        tier=tier,
        for_paid=False,
        paid_allowed=paid_allowed,
        secrets=secrets,
        usage_state=usage_state,
        require_structured=require_structured,
    )
    merge_cands = _build_merge_candidates(
        by_id,
        seq,
        tier=tier,
        paid_allowed=paid_allowed,
        secrets=secrets,
        usage_state=usage_state,
        require_structured=require_structured,
    )

    if tier in {BrainTier.FAST, BrainTier.STANDARD}:
        slot1_ids = seq.slot1_model_sequence or seq.model_sequence
        slot1 = _filter_slot_candidates(
            by_id,
            slot1_ids,
            tier=tier,
            for_paid=False,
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
                tier=tier,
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

    if paid_allowed:
        s1_ids = seq.slot1_model_sequence or seq.paid_model_sequence
        s2_ids = seq.slot2_model_sequence or seq.paid_model_sequence
        slot1_paid_list = _filter_slot_candidates(
            by_id,
            s1_ids,
            tier=tier,
            for_paid=True,
            paid_allowed=True,
            secrets=secrets,
            usage_state=usage_state,
            require_structured=require_structured,
        )
        slot2_paid_raw = _filter_slot_candidates(
            by_id,
            s2_ids,
            tier=tier,
            for_paid=True,
            paid_allowed=True,
            secrets=secrets,
            usage_state=usage_state,
            require_structured=require_structured,
        )
        if slot1_paid_list:
            slot2_paid_list = _demote_duplicate_model(slot2_paid_raw, slot1_paid_list[0])
            if not slot2_paid_list or (
                len(slot2_paid_list) == 1
                and slot2_paid_list[0].id == slot1_paid_list[0].id
                and free_pool
            ):
                alt_free = _demote_duplicate_model(free_pool, slot1_paid_list[0])
                if alt_free and alt_free[0].id != slot1_paid_list[0].id:
                    return slot1_paid_list, True, alt_free, False, merge_cands
            if len(slot2_paid_list) == 1 and slot2_paid_list[0].id == slot1_paid_list[0].id:
                slot2_paid_list = []
            return slot1_paid_list, True, slot2_paid_list, True, merge_cands

    # Deep Free-Fallback: 2 verschiedene Top-Free-Modelle parallel mergen ($0 Ensemble)
    if len(free_pool) >= 2:
        slot2_free = _demote_duplicate_model(list(free_pool), free_pool[0])
        if slot2_free and slot2_free[0].id != free_pool[0].id:
            return free_pool, False, slot2_free, False, merge_cands
    return free_pool, False, [], False, merge_cands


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
    on_action: Callable[[str], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> SlotOutcome:
    warnings: list[str] = []
    cancel_kw: dict[str, Any] = {"cancel_check": cancel_check} if cancel_check is not None else {}
    for model in candidates:
        check_cancelled(cancel_check)
        if model.is_deep_agent and tier != BrainTier.DEEP:
            continue
        gen_cfg = (
            build_probe_generation_config(model)
            if probe_mode
            else build_inference_generation_config(model, tier, allow_paid=use_paid)
        )
        thinking = str((gen_cfg or {}).get("thinking_level") or "")
        synth_tools = tools_fn(model) if tools_fn is not None else None
        if on_action:
            t_lbl = f" · thinking={thinking}" if thinking else ""
            b_lbl = "Paid" if use_paid else "Free"
            on_action(f"🤖 {slot_name} ({b_lbl}) via {model.name}{t_lbl}...")
        t_start = time.monotonic()
        try:
            try:
                text, citations = runner.run_text(
                    model,
                    prompt,
                    system_instruction=system_instruction,
                    timeout_seconds=timeout_seconds,
                    tools=synth_tools,
                    allow_paid=use_paid,
                    strict_paid_key=use_paid,
                    generation_config=gen_cfg,
                    **cancel_kw,
                )
            except Exception as exc:
                reraise_if_cancelled(exc, cancel_check)
                if synth_tools and not is_quota_error(exc):
                    check_cancelled(cancel_check)
                    text, citations = runner.run_text(
                        model,
                        prompt,
                        system_instruction=system_instruction,
                        timeout_seconds=timeout_seconds,
                        tools=None,
                        allow_paid=use_paid,
                        strict_paid_key=use_paid,
                        generation_config=gen_cfg,
                        **cancel_kw,
                    )
                    synth_tools = None
                else:
                    raise
            if synth_tools:
                g_counts = pop_last_grounding_counts()
                g_used = int(g_counts.get("google_search", 0))
                if g_used > 0:
                    record_quota_usage(repo, tool_counts={"gemini_google_search": g_used})
                    gs_spec = repo.get_tool("gemini_google_search")
                    if (
                        use_paid
                        and gs_spec is not None
                        and gs_spec.paid_cost_per_1k > 0
                        and not evaluate_tool_quota(gs_spec, repo.load_usage_quotas()).is_free_available
                    ):
                        record_tool_usage_cost(
                            (gs_spec.paid_cost_per_1k * g_used) / 1000.0,
                            tool_id="gemini_google_search",
                            provider="gemini",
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
            )
        except Exception as exc:  # noqa: BLE001
            reraise_if_cancelled(exc, cancel_check)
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
    cancel_check: Callable[[], None] | None = None,
) -> SlotOutcome:
    warnings: list[str] = []
    cancel_kw: dict[str, Any] = {"cancel_check": cancel_check} if cancel_check is not None else {}
    for model in candidates:
        check_cancelled(cancel_check)
        if not model.supports_structured_output:
            continue
        gen_cfg = (
            build_probe_generation_config(model)
            if probe_mode
            else build_inference_generation_config(model, tier, allow_paid=use_paid, structured=True)
        )
        thinking = str((gen_cfg or {}).get("thinking_level") or "")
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
            warnings.append(f"{model.id}: {str(exc)[:120]}")
    raise BrainProviderError(f"{slot_name} fehlgeschlagen: {'; '.join(warnings)}")


def execute_tiered_text(
    repo: BrainRepository,
    secrets: BrainSecrets,
    runner: UnifiedLLMRunner,
    prompt: str,
    *,
    tier: BrainTier = BrainTier.FAST,
    system_instruction: str = "",
    allow_paid: bool = False,
    paid_allowed: bool | None = None,
    probe_mode: bool = False,
    on_action: Callable[[str], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> BrainGenerationResult:
    check_cancelled(cancel_check)
    t0 = time.monotonic()
    eff_paid = bool(allow_paid if paid_allowed is None else paid_allowed)
    usage_state = repo.load_usage_quotas()
    slot1_cands, slot1_paid, slot2_cands, slot2_paid, merge_cands = resolve_tier_slot_plans(
        repo, secrets, tier, paid_allowed=eff_paid, require_structured=False, usage_state=usage_state
    )
    if not slot1_cands and not slot2_cands:
        raise BrainProviderError(f"Alle Modelle für Tier '{tier.value}' fehlgeschlagen: Kein Modell mit API-Key.")

    check_cancelled(cancel_check)
    timeout_s = _resolve_timeout_seconds(tier, allow_paid=eff_paid)
    s1_fn = lambda: _execute_text_slot_chain(  # noqa: E731
        repo,
        runner,
        slot1_cands,
        slot_name="Slot 1",
        use_paid=slot1_paid,
        prompt=prompt,
        tier=tier,
        system_instruction=system_instruction,
        timeout_seconds=timeout_s,
        probe_mode=probe_mode,
        on_action=on_action,
        cancel_check=cancel_check,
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
            timeout_seconds=timeout_s,
            probe_mode=probe_mode,
            on_action=on_action,
            cancel_check=cancel_check,
        )
    ) if slot2_cands else None

    out1, out2, prior_warnings = run_parallel_slots(s1_fn, s2_fn, cancel_check=cancel_check)
    merged = merge_text_outcomes(
        out1,
        out2,
        original_prompt=prompt,
        runner=runner,
        tier=tier,
        merge_candidates=merge_cands,
        system_instruction=system_instruction,
        timeout_seconds=timeout_s,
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
    tier: BrainTier = BrainTier.FAST,
    system_instruction: str = "",
    allow_paid: bool = False,
    paid_allowed: bool | None = None,
    probe_mode: bool = False,
    cancel_check: Callable[[], None] | None = None,
) -> BrainStructuredResult[ModelT]:
    check_cancelled(cancel_check)
    t0 = time.monotonic()
    eff_paid = bool(allow_paid if paid_allowed is None else paid_allowed)
    usage_state = repo.load_usage_quotas()
    slot1_cands, slot1_paid, slot2_cands, slot2_paid, merge_cands = resolve_tier_slot_plans(
        repo, secrets, tier, paid_allowed=eff_paid, require_structured=True, usage_state=usage_state
    )
    if not slot1_cands and not slot2_cands:
        raise BrainProviderError("Structured Output fehlgeschlagen: Kein geeignetes Modell mit API-Key.")

    check_cancelled(cancel_check)
    timeout_s = _resolve_timeout_seconds(tier, allow_paid=eff_paid)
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
        timeout_seconds=timeout_s,
        probe_mode=probe_mode,
        cancel_check=cancel_check,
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
            timeout_seconds=timeout_s,
            probe_mode=probe_mode,
            cancel_check=cancel_check,
        )
    ) if slot2_cands else None

    out1, out2, prior_warnings = run_parallel_slots(s1_fn, s2_fn, cancel_check=cancel_check)
    merged = merge_structured_outcomes(
        out1,
        out2,
        original_prompt=prompt,
        schema_cls=schema_cls,
        runner=runner,
        tier=tier,
        merge_candidates=merge_cands,
        system_instruction=system_instruction,
        timeout_seconds=timeout_s,
        prior_warnings=prior_warnings,
        probe_mode=probe_mode,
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
    tier: BrainTier = BrainTier.FAST,
    system_instruction: str = "",
    allow_paid: bool = False,
    paid_allowed: bool | None = None,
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
        cancel_check=cancel_check,
    )
    return res.parsed, res.model_used


def _run_paid_followup_research(
    repo: BrainRepository,
    secrets: BrainSecrets,
    runner: UnifiedLLMRunner,
    query: str,
    initial_citations: list[BrainCitation],
    *,
    language: str,
    use_maps: bool | None,
    latitude: float | None,
    longitude: float | None,
    on_action: Callable[[str], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[list[BrainCitation], list[str]]:
    """Plant und führt im Deep-Modus gezielte Follow-up-Suchen für fehlende Fakten/Zahlen aus."""
    check_cancelled(cancel_check)
    usage_state = repo.load_usage_quotas()
    planner_candidates = [
        m
        for m in _ordered_models(repo, BrainTier.FAST, allow_paid=True, usage_state=usage_state)
        if m.supports_structured_output and secrets.has_paid_only_key(m)
    ]
    planner = planner_candidates[0] if planner_candidates else None
    if planner is None:
        return [], []

    brief = "\n".join(f"- {c.title}: {c.snippet[:140]}" for c in initial_citations[:6])
    plan_prompt = (
        f"Hauptfrage: {query}\n\nBisherige Treffer:\n{brief}\n\n"
        "Nenne maximal 2 kurze, präzise Folge-Suchanfragen für noch fehlende Zahlen, Daten, "
        "Gegenargumente oder Primärquellen. Falls alles bereits vollständig abgedeckt ist, gib eine leere Liste zurück."
    )
    cancel_kw: dict[str, Any] = {"cancel_check": cancel_check} if cancel_check is not None else {}
    try:
        plan = runner.run_structured(
            planner,
            plan_prompt,
            _FollowupPlan,
            system_instruction="Liefere 0–2 prägnante Web-Suchanfragen als JSON.",
            timeout_seconds=12.0,
            allow_paid=True,
            strict_paid_key=True,
            generation_config=build_inference_generation_config(planner, BrainTier.FAST, allow_paid=True, structured=True),
            **cancel_kw,
        )
    except Exception as exc:  # noqa: BLE001
        reraise_if_cancelled(exc, cancel_check)
        return [], []

    check_cancelled(cancel_check)
    follow_queries = [" ".join(q.split())[:140] for q in plan.queries if q.strip() and q.strip().lower() != query.strip().lower()][:2]
    if not follow_queries:
        return [], []

    if on_action:
        on_action(f"🔬 Deep Follow-up-Recherche ({len(follow_queries)} Detail-Queries)...")

    def _run_q(fq: str) -> tuple[BrainSearchResult, UsageSnapshot, BaseException | None]:
        reset_usage_accumulator()
        try:
            check_cancelled(cancel_check)
            res = execute_tiered_search(
                repo,
                secrets,
                fq,
                BrainTier.FAST,
                language=language,
                max_results=5,
                runner=runner,
                allow_paid=False,
                use_maps=use_maps,
                latitude=latitude,
                longitude=longitude,
                cancel_check=cancel_check,
            )
            return res, pop_usage_snapshot(), None
        except BaseException as exc:  # noqa: BLE001
            snap = pop_usage_snapshot()
            if is_cancel_exception(exc) or not isinstance(exc, Exception):
                return BrainSearchResult(query=fq, tier=BrainTier.FAST), snap, exc
            return BrainSearchResult(query=fq, tier=BrainTier.FAST), snap, None

    pool = ThreadPoolExecutor(max_workers=len(follow_queries))
    cancelled = False
    follow_results: list[tuple[BrainSearchResult, UsageSnapshot]] = []
    try:
        futs = [pool.submit(_run_q, fq) for fq in follow_queries]
        for fut in as_completed(futs):
            res, worker_usage, cancel_exc = fut.result()
            if cancel_exc is not None:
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
                raise cancel_exc
            follow_results.append((res, worker_usage))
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

    extra_cites: list[BrainCitation] = []
    extra_tools: list[str] = []
    seen_urls = {c.url for c in initial_citations}
    for res, worker_usage in follow_results:
        if (
            worker_usage.input_tokens
            or worker_usage.output_tokens
            or worker_usage.cost_usd > 0.0
            or worker_usage.events
        ):
            merge_usage_snapshot(worker_usage)
        for tid in res.tools_executed:
            if tid not in extra_tools:
                extra_tools.append(tid)
        for cite in res.citations:
            if cite.url not in seen_urls:
                seen_urls.add(cite.url)
                extra_cites.append(cite)
    return extra_cites, extra_tools


def _should_attach_synthesis_grounding(
    repo: BrainRepository,
    model: AIModelSpec,
    tier: BrainTier,
    *,
    allow_paid: bool,
    citations: list[BrainCitation],
    usage_state: dict[str, Any] | None = None,
) -> bool:
    """Aktiviert natives Gemini Google-Search-Grounding kostenbewusst (bei freiem Kontingent $0; darüber nur bei Bedarf)."""
    if not allow_paid or tier == BrainTier.FAST:
        return False
    if model.provider != ModelProvider.GOOGLE_GEMINI or not model.supports_google_search or model.is_deep_agent:
        return False
    gs_tool = repo.get_tool("gemini_google_search")
    if gs_tool is not None and not gs_tool.enabled:
        return False
    has_google_hits = any(c.source_tool == "gemini_google_search" for c in citations)
    if gs_tool is not None and not evaluate_tool_quota(gs_tool, usage_state).is_free_available:
        # Über 5.000/Monat kostet Google-Search-Grounding $35/1k -> nur bei Deep mit Quellenmangel auslösen!
        return tier == BrainTier.DEEP and len(citations) < 2
    return (not has_google_hits) or len(citations) < 3


def execute_tiered_ask(
    repo: BrainRepository,
    secrets: BrainSecrets,
    runner: UnifiedLLMRunner,
    query: str,
    *,
    tier: BrainTier = BrainTier.STANDARD,
    language: str = "de",
    system_instruction: str = "",
    allow_paid: bool = False,
    paid_allowed: bool | None = None,
    use_maps: bool | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    probe_mode: bool = False,
    on_action: Callable[[str], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> BrainGenerationResult:
    """Vollständige Brain-Anfrage: 1x Suche & Scraping -> parallele Dual-Synthese -> Smart-Merge."""
    check_cancelled(cancel_check)
    t0 = time.monotonic()
    eff_paid = bool(allow_paid if paid_allowed is None else paid_allowed)
    seq = repo.get_sequence(tier)
    max_hits = (
        3
        if probe_mode
        else ((16 if eff_paid else 12) if tier == BrainTier.DEEP else ((10 if eff_paid else 8) if tier == BrainTier.STANDARD else 5))
    )
    search_res = execute_tiered_search(
        repo,
        secrets,
        query,
        tier,
        language=language,
        max_results=max_hits,
        runner=runner,
        allow_paid=False,
        use_maps=use_maps,
        latitude=latitude,
        longitude=longitude,
        on_action=on_action,
        cancel_check=cancel_check,
    )

    combined_citations = list(search_res.citations)
    tools_executed = list(search_res.tools_executed)

    check_cancelled(cancel_check)
    if not probe_mode and eff_paid and tier == BrainTier.DEEP and seq.max_followup_rounds >= 1 and combined_citations:
        extra_cites, extra_tools = _run_paid_followup_research(
            repo,
            secrets,
            runner,
            query,
            combined_citations,
            language=language,
            use_maps=use_maps,
            latitude=latitude,
            longitude=longitude,
            on_action=on_action,
            cancel_check=cancel_check,
        )
        combined_citations.extend(extra_cites)
        for tid in extra_tools:
            if tid not in tools_executed:
                tools_executed.append(tid)

    check_cancelled(cancel_check)
    pages: list[BrainFetchedPage] = []
    if seq.enable_page_scraping and seq.max_pages_to_scrape > 0 and combined_citations:
        target_pages = (
            1
            if probe_mode
            else (seq.max_pages_to_scrape + (1 if eff_paid and tier in {BrainTier.STANDARD, BrainTier.DEEP} else 0))
        )
        urls_to_fetch = [c.url for c in combined_citations[: min(8, target_pages)]]
        pages = _fetch_pages_parallel(
            repo, secrets, urls_to_fetch, allow_paid=False, on_action=on_action, cancel_check=cancel_check
        )

    check_cancelled(cancel_check)

    max_cite_lines = 3 if probe_mode else (16 if (eff_paid and tier == BrainTier.DEEP) else 12)
    page_char_budget = 600 if probe_mode else (4500 if (eff_paid and tier == BrainTier.DEEP) else (3200 if eff_paid else 2200))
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
    timeout_s = _resolve_timeout_seconds(tier, allow_paid=eff_paid)

    usage_state = repo.load_usage_quotas()
    slot1_cands, slot1_paid, slot2_cands, slot2_paid, merge_cands = resolve_tier_slot_plans(
        repo, secrets, tier, paid_allowed=eff_paid, require_structured=False, usage_state=usage_state
    )
    search_warnings = [f"{k}: {v}" for k, v in search_res.tool_errors.items()]

    def _tools_for_slot(use_paid_slot: bool) -> Callable[[AIModelSpec], list[dict[str, Any]] | None]:
        def _resolve(model: AIModelSpec) -> list[dict[str, Any]] | None:
            if probe_mode:
                return None
            if _should_attach_synthesis_grounding(
                repo, model, tier, allow_paid=use_paid_slot, citations=combined_citations, usage_state=usage_state
            ):
                return [{"type": "google_search"}]
            return None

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
    s1_fn = lambda: _execute_text_slot_chain(  # noqa: E731
        repo,
        runner,
        slot1_cands,
        slot_name="Slot 1",
        use_paid=slot1_paid,
        prompt=full_prompt,
        tier=tier,
        system_instruction=sys_msg,
        timeout_seconds=timeout_s,
        tools_fn=_tools_for_slot(slot1_paid),
        probe_mode=probe_mode,
        on_action=on_action,
        cancel_check=cancel_check,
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
            timeout_seconds=timeout_s,
            tools_fn=_tools_for_slot(slot2_paid),
            probe_mode=probe_mode,
            on_action=on_action,
            cancel_check=cancel_check,
        )
    ) if slot2_cands else None

    out1, out2, slot_warnings = run_parallel_slots(s1_fn, s2_fn, cancel_check=cancel_check)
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
        timeout_seconds=timeout_s,
        preserve_citations=True,
        prior_warnings=all_warnings,
        probe_mode=probe_mode,
        on_action=on_action,
        cancel_check=cancel_check,
    )
    if ((out1 and out1.used_grounding) or (out2 and out2.used_grounding)) and "gemini_google_search" not in tools_executed:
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

"""Stufengesteuerte, parallelisierte Ausführungs-Pipeline für Websearch, Extraktion & AI-Synthese."""

from __future__ import annotations

import datetime
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

from pydantic import BaseModel, Field

from ai_brain.enums import BrainTier, ModelProvider, ProbeStatus
from ai_brain.exceptions import BrainProviderError, BrainSSRFError
from ai_brain.llm_runner import (
    UnifiedLLMRunner,
    is_quota_error,
    is_transient_llm_error,
    merge_accumulated_usage,
    peek_accumulated_thought_tokens,
    peek_accumulated_usage,
    pop_accumulated_usage,
    pop_last_grounding_counts,
    record_tool_usage_cost,
    reset_usage_accumulator,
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
from ai_brain.optimizer import compute_tool_quality
from ai_brain.quotas import (
    evaluate_model_quota,
    evaluate_tool_quota,
    is_geo_or_maps_query,
    record_quota_usage,
    select_grounding_model,
)
from ai_brain.storage import BrainRepository
from ai_brain.thinking import build_inference_generation_config, resolve_thinking_level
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
) -> tuple[ToolSpec, list[BrainCitation], int, int, Exception | None, tuple[int, int, float]]:
    if isolate_usage:
        reset_usage_accumulator()
    etype = tool.executor_type.strip().lower()
    if etype in _AI_GROUNDING_SEARCH:
        pop_last_grounding_counts()
    t_call = time.monotonic()
    try:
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
            )
        else:
            hits = execute_search_tool(tool, clean_q, language=language, secrets=secrets, limit=tool.max_results)
        call_ms = int((time.monotonic() - t_call) * 1000)
        delta = _resolve_tool_usage_delta(tool)
        usage_delta = pop_accumulated_usage() if isolate_usage else (0, 0, 0.0)
        return tool, hits, call_ms, delta, None, usage_delta
    except Exception as exc:  # noqa: BLE001
        if etype in _AI_GROUNDING_SEARCH:
            pop_last_grounding_counts()
        call_ms = int((time.monotonic() - t_call) * 1000)
        usage_delta = pop_accumulated_usage() if isolate_usage else (0, 0, 0.0)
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
) -> BrainSearchResult:
    """Durchsucht Tools parallelisiert in optimierter Sequenz (0%-Standard oder Paid Precision)."""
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
                    allow_paid=allow_paid, isolate_usage=False,
                )
            ]
        else:
            with ThreadPoolExecutor(max_workers=min(6, len(wave))) as pool:
                futs = [
                    pool.submit(
                        _run_single_search_tool,
                        tool, clean_q, language=language, secrets=secrets, runner=runner,
                        grounding_model=gm, latitude=latitude, longitude=longitude,
                        allow_paid=allow_paid, isolate_usage=True,
                    )
                    for tool, gm in wave
                ]
                wave_results = [f.result() for f in futs]

        for tool, hits, call_ms, delta, exc, worker_usage in wave_results:
            if worker_usage != (0, 0, 0.0):
                merge_accumulated_usage(*worker_usage)
            executed.append(tool.id)
            if exc is not None:
                upd = _build_passive_tool_update(tool, ok=False, latency_ms=call_ms, exc=exc)
                if upd is not None:
                    health_updates.append(upd)
                errors[tool.id] = str(exc)[:220]
                continue
            if delta > 0:
                usage_deltas[tool.id] = usage_deltas.get(tool.id, 0) + delta
            if allow_paid and tool.paid_cost_per_1k > 0 and not evaluate_tool_quota(tool, usage_state).is_free_available:
                record_tool_usage_cost((tool.paid_cost_per_1k * max(1, delta)) / 1000.0)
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
) -> BrainFetchedPage:
    """Extrahiert Seiteninhalt über die priorisierte Extractor-Sequenz (Standard: 0% Kosten)."""
    seq = repo.get_sequence(BrainTier.DEEP)
    usage_state = repo.load_usage_quotas()
    candidates = _ordered_tools(
        repo, seq, is_extractor_capable, is_search=False, allow_paid=allow_paid, usage_state=usage_state
    )
    last_exc: Exception | None = None
    health_updates: list[ToolSpec] = []
    for tool in candidates:
        if tool.requires_api_key and not secrets.has_tool_key(tool, allow_paid=allow_paid):
            continue
        t_call = time.monotonic()
        try:
            page = execute_extractor_tool(tool, url, secrets=secrets)
            call_ms = int((time.monotonic() - t_call) * 1000)
            if tool.free_quota_limit > 0:
                record_quota_usage(repo, tool_counts={tool.id: 1})
            if allow_paid and tool.paid_cost_per_1k > 0 and not evaluate_tool_quota(tool, usage_state).is_free_available:
                record_tool_usage_cost(tool.paid_cost_per_1k / 1000.0)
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
) -> list[BrainFetchedPage]:
    clean_urls = [u for u in urls if u.strip()]
    if not clean_urls:
        return []
    if on_action:
        on_action(f"📄 Extrahiere {len(clean_urls)} Quellen parallel...")
    if len(clean_urls) == 1:
        try:
            return [execute_tiered_fetch_page(repo, secrets, clean_urls[0], allow_paid=allow_paid)]
        except Exception:  # noqa: BLE001
            return []

    def _safe_fetch(target_url: str) -> tuple[BrainFetchedPage | None, tuple[int, int, float]]:
        reset_usage_accumulator()
        try:
            page = execute_tiered_fetch_page(repo, secrets, target_url, allow_paid=allow_paid)
            return page, pop_accumulated_usage()
        except Exception:  # noqa: BLE001
            return None, pop_accumulated_usage()

    with ThreadPoolExecutor(max_workers=min(5, len(clean_urls))) as pool:
        results = list(pool.map(_safe_fetch, clean_urls))
    pages: list[BrainFetchedPage] = []
    for page, worker_usage in results:
        if worker_usage != (0, 0, 0.0):
            merge_accumulated_usage(*worker_usage)
        if page is not None:
            pages.append(page)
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


def _run_text_free_first(
    runner: UnifiedLLMRunner,
    secrets: BrainSecrets,
    model: AIModelSpec,
    prompt: str,
    *,
    system_instruction: str,
    timeout_seconds: float,
    tools: list[dict[str, Any]] | None,
    allow_paid: bool,
    generation_config: dict[str, Any] | None,
    usage_state: dict[str, Any] | None,
    on_action: Callable[[str], None] | None = None,
) -> tuple[str, list[BrainCitation], bool]:
    """Probiert bei Free/Paid-Modellen immer zuerst Free ($0) und schwenkt nur bei 503/429 auf Paid."""
    if not _can_try_free_first(
        model,
        secrets,
        allow_paid=allow_paid,
        usage_state=usage_state,
        has_paid_only_tools=bool(tools),
    ):
        used_paid = bool(allow_paid or not model.is_free)
        text, citations = runner.run_text(
            model,
            prompt,
            system_instruction=system_instruction,
            timeout_seconds=timeout_seconds,
            tools=tools,
            allow_paid=used_paid,
            generation_config=generation_config,
        )
        return text, citations, used_paid
    has_paid_fallback = secrets.has_distinct_paid_key(model)
    try:
        text, citations = runner.run_text(
            model,
            prompt,
            system_instruction=system_instruction,
            timeout_seconds=timeout_seconds,
            tools=tools,
            allow_paid=False,
            generation_config=generation_config,
            max_attempts=1 if has_paid_fallback else 3,
        )
        return text, citations, False
    except Exception as exc:
        if not has_paid_fallback or not (is_quota_error(exc) or is_transient_llm_error(exc)):
            raise
        if on_action:
            on_action(f"💰 Free-Tier ausgelastet — wechsle auf Paid-Key für {model.name}...")
        text, citations = runner.run_text(
            model,
            prompt,
            system_instruction=system_instruction,
            timeout_seconds=timeout_seconds,
            tools=tools,
            allow_paid=True,
            generation_config=generation_config,
        )
        return text, citations, True


def _run_structured_free_first(
    runner: UnifiedLLMRunner,
    secrets: BrainSecrets,
    model: AIModelSpec,
    prompt: str,
    schema_cls: type[ModelT],
    *,
    system_instruction: str,
    timeout_seconds: float,
    allow_paid: bool,
    generation_config: dict[str, Any] | None,
    usage_state: dict[str, Any] | None,
) -> tuple[ModelT, bool]:
    """Probiert Structured Output bei Free/Paid-Modellen erst über Free ($0), bei 503/429 über Paid."""
    if not _can_try_free_first(model, secrets, allow_paid=allow_paid, usage_state=usage_state):
        used_paid = bool(allow_paid or not model.is_free)
        parsed = runner.run_structured(
            model,
            prompt,
            schema_cls,
            system_instruction=system_instruction,
            timeout_seconds=timeout_seconds,
            allow_paid=used_paid,
            generation_config=generation_config,
        )
        return parsed, used_paid
    has_paid_fallback = secrets.has_distinct_paid_key(model)
    try:
        parsed = runner.run_structured(
            model,
            prompt,
            schema_cls,
            system_instruction=system_instruction,
            timeout_seconds=timeout_seconds,
            allow_paid=False,
            generation_config=generation_config,
            max_attempts=1 if has_paid_fallback else 3,
        )
        return parsed, False
    except Exception as exc:
        if not has_paid_fallback or not (is_quota_error(exc) or is_transient_llm_error(exc)):
            raise
        parsed = runner.run_structured(
            model,
            prompt,
            schema_cls,
            system_instruction=system_instruction,
            timeout_seconds=timeout_seconds,
            allow_paid=True,
            generation_config=generation_config,
        )
        return parsed, True


def execute_tiered_text(
    repo: BrainRepository,
    secrets: BrainSecrets,
    runner: UnifiedLLMRunner,
    prompt: str,
    *,
    tier: BrainTier = BrainTier.FAST,
    system_instruction: str = "",
    allow_paid: bool = False,
    on_action: Callable[[str], None] | None = None,
) -> BrainGenerationResult:
    t0 = time.monotonic()
    usage_state = repo.load_usage_quotas()
    timeout_s = _resolve_timeout_seconds(tier, allow_paid=allow_paid)
    warnings: list[str] = []
    for model in _ordered_models(repo, tier, allow_paid=allow_paid, usage_state=usage_state):
        if model.is_deep_agent or not secrets.has_model_key(model, allow_paid=allow_paid):
            continue
        gen_cfg = build_inference_generation_config(model, tier, allow_paid=allow_paid)
        thinking = str((gen_cfg or {}).get("thinking_level") or "")
        if on_action:
            t_lbl = f" · thinking={thinking}" if thinking else ""
            on_action(f"🤖 AI-Synthese via {model.name}{t_lbl}...")
        try:
            text, citations, used_paid = _run_text_free_first(
                runner,
                secrets,
                model,
                prompt,
                system_instruction=system_instruction,
                timeout_seconds=timeout_s,
                tools=None,
                allow_paid=allow_paid,
                generation_config=gen_cfg,
                usage_state=usage_state,
                on_action=on_action,
            )
            if model.free_quota_limit > 0:
                record_quota_usage(repo, model_counts={model.id: 1})
            in_tok, out_tok, est_cost = peek_accumulated_usage()
            thought_tok = peek_accumulated_thought_tokens()
            return BrainGenerationResult(
                text=text,
                tier=tier,
                model_used=model.id,
                citations=citations,
                latency_ms=int((time.monotonic() - t0) * 1000),
                thinking_level=thinking,
                budget_mode="paid" if used_paid else "free",
                input_tokens=in_tok,
                output_tokens=out_tok,
                thought_tokens=thought_tok,
                estimated_cost_usd=est_cost if used_paid else 0.0,
                warnings=warnings,
            )
        except Exception as exc:
            kind = "Quota 429" if is_quota_error(exc) else "Fehler"
            warnings.append(f"{model.id}: {kind} ({str(exc)[:120]})")
    raise BrainProviderError(f"Alle Modelle für Tier '{tier.value}' fehlgeschlagen: {'; '.join(warnings)}")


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
) -> BrainStructuredResult[ModelT]:
    t0 = time.monotonic()
    usage_state = repo.load_usage_quotas()
    timeout_s = _resolve_timeout_seconds(tier, allow_paid=allow_paid)
    warnings: list[str] = []
    for model in _ordered_models(repo, tier, allow_paid=allow_paid, usage_state=usage_state):
        if not model.supports_structured_output or not secrets.has_model_key(model, allow_paid=allow_paid):
            continue
        gen_cfg = build_inference_generation_config(model, tier, allow_paid=allow_paid, structured=True)
        thinking = str((gen_cfg or {}).get("thinking_level") or "")
        try:
            parsed, used_paid = _run_structured_free_first(
                runner,
                secrets,
                model,
                prompt,
                schema_cls,
                system_instruction=system_instruction,
                timeout_seconds=timeout_s,
                allow_paid=allow_paid,
                generation_config=gen_cfg,
                usage_state=usage_state,
            )
            if model.free_quota_limit > 0:
                record_quota_usage(repo, model_counts={model.id: 1})
            in_tok, out_tok, est_cost = peek_accumulated_usage()
            thought_tok = peek_accumulated_thought_tokens()
            return BrainStructuredResult(
                parsed=parsed,
                model_used=model.id,
                tier=tier,
                budget_mode="paid" if used_paid else "free",
                thinking_level=thinking,
                input_tokens=in_tok,
                output_tokens=out_tok,
                thought_tokens=thought_tok,
                estimated_cost_usd=est_cost if used_paid else 0.0,
                latency_ms=int((time.monotonic() - t0) * 1000),
                warnings=warnings,
            )
        except Exception as exc:
            warnings.append(f"{model.id}: {str(exc)[:120]}")
    raise BrainProviderError(f"Structured Output fehlgeschlagen: {'; '.join(warnings)}")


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
) -> tuple[list[BrainCitation], list[str]]:
    """Plant und führt im Paid-Deep-Modus gezielte Follow-up-Suchen für fehlende Fakten/Zahlen aus."""
    usage_state = repo.load_usage_quotas()
    planner_candidates = _ordered_models(repo, BrainTier.FAST, allow_paid=True, usage_state=usage_state)
    planner = next(
        (m for m in planner_candidates if m.supports_structured_output and secrets.has_model_key(m, allow_paid=True)),
        None,
    )
    if planner is None:
        return [], []

    brief = "\n".join(f"- {c.title}: {c.snippet[:140]}" for c in initial_citations[:6])
    plan_prompt = (
        f"Hauptfrage: {query}\n\nBisherige Treffer:\n{brief}\n\n"
        "Nenne maximal 2 kurze, präzise Folge-Suchanfragen für noch fehlende Zahlen, Daten, "
        "Gegenargumente oder Primärquellen. Falls alles bereits vollständig abgedeckt ist, gib eine leere Liste zurück."
    )
    try:
        plan = runner.run_structured(
            planner,
            plan_prompt,
            _FollowupPlan,
            system_instruction="Liefere 0–2 prägnante Web-Suchanfragen als JSON.",
            timeout_seconds=12.0,
            allow_paid=True,
            generation_config=build_inference_generation_config(planner, BrainTier.FAST, allow_paid=True, structured=True),
        )
    except Exception:  # noqa: BLE001
        return [], []

    follow_queries = [" ".join(q.split())[:140] for q in plan.queries if q.strip() and q.strip().lower() != query.strip().lower()][:2]
    if not follow_queries:
        return [], []

    if on_action:
        on_action(f"🔬 Deep Follow-up-Recherche ({len(follow_queries)} Detail-Queries)...")

    def _run_q(fq: str) -> tuple[BrainSearchResult, tuple[int, int, float]]:
        reset_usage_accumulator()
        try:
            res = execute_tiered_search(
                repo,
                secrets,
                fq,
                BrainTier.FAST,
                language=language,
                max_results=5,
                runner=runner,
                allow_paid=True,
                use_maps=use_maps,
                latitude=latitude,
                longitude=longitude,
            )
            return res, pop_accumulated_usage()
        except Exception:  # noqa: BLE001
            return BrainSearchResult(query=fq, tier=BrainTier.FAST), pop_accumulated_usage()

    with ThreadPoolExecutor(max_workers=len(follow_queries)) as pool:
        follow_results = list(pool.map(_run_q, follow_queries))

    extra_cites: list[BrainCitation] = []
    extra_tools: list[str] = []
    seen_urls = {c.url for c in initial_citations}
    for res, worker_usage in follow_results:
        if worker_usage != (0, 0, 0.0):
            merge_accumulated_usage(*worker_usage)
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
    use_maps: bool | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    on_action: Callable[[str], None] | None = None,
) -> BrainGenerationResult:
    """Vollständige Brain-Anfrage: Parallele Suche -> Follow-up (Paid Deep) -> Paralleles Scraping -> Frontier-Synthese."""
    t0 = time.monotonic()
    seq = repo.get_sequence(tier)
    max_hits = (16 if allow_paid else 12) if tier == BrainTier.DEEP else ((10 if allow_paid else 8) if tier == BrainTier.STANDARD else 5)
    search_res = execute_tiered_search(
        repo,
        secrets,
        query,
        tier,
        language=language,
        max_results=max_hits,
        runner=runner,
        allow_paid=allow_paid,
        use_maps=use_maps,
        latitude=latitude,
        longitude=longitude,
        on_action=on_action,
    )

    combined_citations = list(search_res.citations)
    tools_executed = list(search_res.tools_executed)

    if allow_paid and tier == BrainTier.DEEP and seq.max_followup_rounds >= 1 and combined_citations:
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
        )
        combined_citations.extend(extra_cites)
        for tid in extra_tools:
            if tid not in tools_executed:
                tools_executed.append(tid)

    pages: list[BrainFetchedPage] = []
    if seq.enable_page_scraping and seq.max_pages_to_scrape > 0 and combined_citations:
        target_pages = seq.max_pages_to_scrape + (1 if allow_paid and tier in {BrainTier.STANDARD, BrainTier.DEEP} else 0)
        urls_to_fetch = [c.url for c in combined_citations[: min(8, target_pages)]]
        pages = _fetch_pages_parallel(repo, secrets, urls_to_fetch, allow_paid=allow_paid, on_action=on_action)

    max_cite_lines = 16 if (allow_paid and tier == BrainTier.DEEP) else 12
    page_char_budget = 4500 if (allow_paid and tier == BrainTier.DEEP) else (3200 if allow_paid else 2200)
    sources_block = "\n".join(
        f"{i}. [{c.title}]({c.url}) ({c.source_tool}): {c.snippet}"
        for i, c in enumerate(combined_citations[:max_cite_lines], start=1)
    )
    pages_block = "\n\n".join(f"### Quelle: {p.title} ({p.url})\n{p.text_content[:page_char_budget]}" for p in pages)
    mode_tag = "PAID FRONTIER" if allow_paid else "FREE"
    full_prompt = (
        f"Anfrage ({tier.value.upper()} · {mode_tag}):\n{query}\n\n"
        f"Gefundene Quellen:\n{sources_block or 'Keine externen Suchtreffer.'}"
        + (f"\n\nExtrahierte Seiteninhalte:\n{pages_block}" if pages_block else "")
    )
    sys_msg = system_instruction or _build_default_system_instruction(tier, allow_paid=allow_paid)
    timeout_s = _resolve_timeout_seconds(tier, allow_paid=allow_paid)

    usage_state = repo.load_usage_quotas()
    warnings: list[str] = [f"{k}: {v}" for k, v in search_res.tool_errors.items()]
    for model in _ordered_models(repo, tier, allow_paid=allow_paid, usage_state=usage_state):
        if not secrets.has_model_key(model, allow_paid=allow_paid):
            continue
        if model.is_deep_agent and tier != BrainTier.DEEP:
            continue
        gen_cfg = build_inference_generation_config(model, tier, allow_paid=allow_paid)
        thinking = resolve_thinking_level(model, tier, allow_paid=allow_paid) or ""
        attach_search = _should_attach_synthesis_grounding(
            repo, model, tier, allow_paid=allow_paid, citations=combined_citations, usage_state=usage_state
        )
        synth_tools = [{"type": "google_search"}] if attach_search else None
        if on_action:
            t_lbl = f" · thinking={thinking}" if thinking else ""
            g_lbl = " + Google Search" if attach_search else ""
            on_action(f"🤖 Synthese via {model.name}{t_lbl}{g_lbl}...")
        try:
            try:
                text, extra_cites, used_paid = _run_text_free_first(
                    runner,
                    secrets,
                    model,
                    full_prompt,
                    system_instruction=sys_msg,
                    timeout_seconds=timeout_s,
                    tools=synth_tools,
                    allow_paid=allow_paid,
                    generation_config=gen_cfg,
                    usage_state=usage_state,
                    on_action=on_action,
                )
            except Exception as exc:
                if synth_tools and not is_quota_error(exc):
                    text, extra_cites, used_paid = _run_text_free_first(
                        runner,
                        secrets,
                        model,
                        full_prompt,
                        system_instruction=sys_msg,
                        timeout_seconds=timeout_s,
                        tools=None,
                        allow_paid=allow_paid,
                        generation_config=gen_cfg,
                        usage_state=usage_state,
                        on_action=on_action,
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
                        allow_paid
                        and gs_spec is not None
                        and gs_spec.paid_cost_per_1k > 0
                        and not evaluate_tool_quota(gs_spec, usage_state).is_free_available
                    ):
                        record_tool_usage_cost((gs_spec.paid_cost_per_1k * g_used) / 1000.0)
                if "gemini_google_search" not in tools_executed:
                    tools_executed.append("gemini_google_search")

            if model.free_quota_limit > 0:
                record_quota_usage(repo, model_counts={model.id: 1})
            all_cites = list(combined_citations)
            seen = {c.url for c in all_cites}
            for ec in extra_cites:
                if ec.url not in seen:
                    all_cites.append(ec)
                    seen.add(ec.url)
            in_tok, out_tok, est_cost = peek_accumulated_usage()
            thought_tok = peek_accumulated_thought_tokens()
            eff_cost = est_cost if allow_paid else 0.0
            return BrainGenerationResult(
                text=text,
                tier=tier,
                model_used=model.id,
                citations=all_cites,
                tools_executed=tools_executed,
                pages_fetched=len(pages),
                latency_ms=int((time.monotonic() - t0) * 1000),
                thinking_level=thinking,
                budget_mode="paid" if (used_paid or eff_cost > 0.0) else "free",
                input_tokens=in_tok,
                output_tokens=out_tok,
                thought_tokens=thought_tok,
                estimated_cost_usd=eff_cost,
                warnings=warnings,
            )
        except Exception as exc:
            warnings.append(f"{model.id}: {str(exc)[:140]}")

    in_tok, out_tok, est_cost = peek_accumulated_usage()
    thought_tok = peek_accumulated_thought_tokens()
    return _build_heuristic_answer(
        query,
        tier,
        combined_citations,
        pages,
        warnings,
        int((time.monotonic() - t0) * 1000),
        tools_executed,
        input_tokens=in_tok,
        output_tokens=out_tok,
        thought_tokens=thought_tok,
        estimated_cost_usd=est_cost if allow_paid else 0.0,
    )

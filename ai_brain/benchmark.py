"""Benchmark- & Testlauf-Engine zur Messung aller Tools & Modelle im Brain."""

from __future__ import annotations

import datetime
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from ai_brain.enums import ProbeStatus, ToolCategory
from ai_brain.llm_runner import (
    UnifiedLLMRunner,
    UsageSnapshot,
    is_quota_error,
    is_transient_error_text,
    merge_usage_snapshot,
    pop_last_grounding_counts,
    pop_usage_snapshot,
    reset_usage_accumulator,
)
from ai_brain.models import (
    AIModelSpec,
    BenchmarkEntry,
    BenchmarkReport,
    BrainSecrets,
    ToolSpec,
)
from ai_brain.optimizer import (
    DEFAULT_TEST_QUERY,
    DEFAULT_TEST_URL,
    compute_model_quality,
    compute_tool_quality,
    optimize_tier_sequences,
)
from ai_brain.quotas import (
    evaluate_model_quota,
    evaluate_tool_quota,
    format_quota_label,
    is_quota_limited_tool,
    record_quota_usage,
    select_grounding_model,
)
from ai_brain.storage import BrainRepository
from ai_brain.tools.http_utils import consume_probe_trace, diagnose_empty_probe, start_probe_trace
from ai_brain.tools.registry import (
    execute_extractor_tool,
    execute_search_tool,
    is_extractor_capable,
)

_PROBE_RULE_QUERIES: dict[str, str] = {
    "duckduckgo_instant": "Python",
    "open_meteo": "Berlin",
    "wikidata_api": "Python",
    "gemini_google_maps": "Cafés am Alexanderplatz in Berlin",
}


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def _get_probe_query(tool: ToolSpec, default_query: str) -> str:
    cfg_query = str((tool.config or {}).get("probe_query") or "").strip()
    if cfg_query:
        return cfg_query
    return _PROBE_RULE_QUERIES.get(tool.executor_type.strip().lower(), default_query)


def _compute_grounding_usage(executor_type: str, counts: dict[str, int], *, is_quota_capped: bool) -> int:
    clean = executor_type.strip().lower()
    if clean == "gemini_google_search":
        return max(1, int(counts.get("google_search", 1))) if is_quota_capped else int(counts.get("google_search", 0))
    if clean == "gemini_google_maps":
        return max(1, int(counts.get("google_maps", 1))) if is_quota_capped else int(counts.get("google_maps", 0))
    return 0


class BrainBenchmarkRunner:
    """Testet alle aktivierten Tools & Modelle live und aktualisiert Fast/Standard/Deep."""

    def __init__(self, repo: BrainRepository, secrets: BrainSecrets, runner: UnifiedLLMRunner) -> None:
        self._repo = repo
        self._secrets = secrets
        self._runner = runner

    def probe_tool(
        self,
        tool: ToolSpec,
        test_query: str = DEFAULT_TEST_QUERY,
        test_url: str = DEFAULT_TEST_URL,
        grounding_model: AIModelSpec | None = None,
        *,
        usage_state: dict[str, Any] | None = None,
        include_paid: bool = False,
        include_quota_tools: bool = True,
    ) -> tuple[ToolSpec, BenchmarkEntry]:
        updated, entry, used_units = self._probe_tool_with_usage(
            tool,
            test_query=test_query,
            test_url=test_url,
            grounding_model=grounding_model,
            usage_state=usage_state,
            include_paid=include_paid,
            include_quota_tools=include_quota_tools,
        )
        if used_units > 0:
            record_quota_usage(self._repo, tool_counts={tool.id: used_units})
        return updated, entry

    def _probe_tool_with_usage(
        self,
        tool: ToolSpec,
        *,
        test_query: str = DEFAULT_TEST_QUERY,
        test_url: str = DEFAULT_TEST_URL,
        grounding_model: AIModelSpec | None = None,
        usage_state: dict[str, Any] | None = None,
        include_paid: bool = False,
        include_quota_tools: bool = False,
    ) -> tuple[ToolSpec, BenchmarkEntry, int]:
        now = _utc_now_iso()
        if tool.requires_api_key and not self._secrets.has_tool_key(tool, allow_paid=include_paid):
            u, e = self._record_tool_result(tool, ProbeStatus.AUTH_MISSING, 0, 0, 0, f"Key {tool.api_key_env} fehlt.", now)
            return u, e, 0

        if not include_quota_tools and is_quota_limited_tool(tool):
            q_snap = evaluate_tool_quota(tool, usage_state)
            q_label = format_quota_label(q_snap, paid_cost_per_1k=tool.paid_cost_per_1k)
            preserved = (
                tool.model_copy(update={"last_status": ProbeStatus.UNTESTED, "last_error": ""})
                if tool.last_status == ProbeStatus.AUTH_MISSING
                else tool
            )
            note = f"Kontingent-Schutz ({q_label}): Live-Test übersprungen (0 Verbrauch)."
            entry = BenchmarkEntry(
                item_type="tool",
                item_id=preserved.id,
                name=preserved.name,
                status=preserved.last_status,
                latency_ms=preserved.last_latency_ms,
                result_count=preserved.last_result_count,
                quality_score=preserved.quality_score,
                details=note,
            )
            return preserved, entry, 0

        if not include_paid:
            q_snap = evaluate_tool_quota(tool, usage_state)
            if not q_snap.is_free_available:
                note = "0%-Schutz: Free-Kontingent erschöpft oder Paid-Only (kein kostenpflichtiger Live-Test)."
                entry = BenchmarkEntry(
                    item_type="tool", item_id=tool.id, name=tool.name, status=tool.last_status,
                    latency_ms=tool.last_latency_ms, result_count=0, quality_score=tool.quality_score, details=note,
                )
                return tool, entry, 0

        t0 = time.monotonic()
        start_probe_trace()
        try:
            if tool.category == ToolCategory.AI_GROUNDING:
                consume_probe_trace()
                return self._probe_ai_grounding_tool(tool, test_query, test_url, grounding_model, t0, now, include_paid=include_paid)
            if is_extractor_capable(tool):
                page = execute_extractor_tool(tool, test_url, secrets=self._secrets)
                consume_probe_trace()
                lat = int((time.monotonic() - t0) * 1000)
                chars = len(page.text_content)
                used = 1 if tool.free_quota_limit > 0 else 0
                u, e = self._record_tool_result(tool, ProbeStatus.OK, lat, 1, chars, f"{chars} Zeichen extrahiert.", now)
                return u, e, used

            query_to_use = _get_probe_query(tool, test_query)
            hits = execute_search_tool(tool, query_to_use, language="de", secrets=self._secrets, limit=4)
            trace_events = consume_probe_trace()
            lat = int((time.monotonic() - t0) * 1000)
            if not hits:
                is_quota, diag = diagnose_empty_probe(trace_events, query_to_use)
                status = ProbeStatus.QUOTA_LIMITED if is_quota else ProbeStatus.BLOCKED
                u, e = self._record_tool_result(tool, status, lat, 0, 0, diag, now)
                return u, e, 0
            used = 1 if tool.free_quota_limit > 0 else 0
            u, e = self._record_tool_result(
                tool, ProbeStatus.OK, lat, len(hits), 0, f"{len(hits)} Treffer ({lat} ms, Query='{query_to_use}').", now
            )
            return u, e, used
        except Exception as exc:
            consume_probe_trace()
            lat = int((time.monotonic() - t0) * 1000)
            status = ProbeStatus.QUOTA_LIMITED if is_quota_error(exc) else ProbeStatus.ERROR
            u, e = self._record_tool_result(tool, status, lat, 0, 0, str(exc)[:300], now)
            return u, e, 0

    def _probe_ai_grounding_tool(
        self,
        tool: ToolSpec,
        test_query: str,
        test_url: str,
        grounding_model: AIModelSpec | None,
        t0: float,
        now: str,
        *,
        include_paid: bool = False,
    ) -> tuple[ToolSpec, BenchmarkEntry, int]:
        etype = tool.executor_type.strip().lower()
        if grounding_model is None:
            msg = (
                "Gemini 3+ Modell für kostenfreies Maps-Grounding erforderlich (Gemini 2.5 ab $25/1k)."
                if etype == "gemini_google_maps" and not include_paid
                else "Kein aktives Gemini-Modell."
            )
            u, e = self._record_tool_result(tool, ProbeStatus.ERROR, 0, 0, 0, msg, now)
            return u, e, 0
        query_to_use = _get_probe_query(tool, test_query)
        if etype == "gemini_url_context":
            t_type, prompt = "url_context", f"Fasse kurz zusammen: {test_url}"
        elif etype == "gemini_google_maps":
            t_type, prompt = "google_maps", f"Finde passende Orte und Details auf Google Maps zu: {query_to_use}"
        else:
            t_type, prompt = "google_search", f"Suche aktuell nach: {query_to_use}"

        from ai_brain.thinking import get_supported_thinking_levels

        g_levels = get_supported_thinking_levels(grounding_model.model_id)
        g_gc: dict[str, Any] | None = (
            {"thinking_level": "minimal" if "minimal" in g_levels else "low"} if g_levels else None
        )
        text, citations = self._runner.run_text(
            grounding_model,
            prompt,
            timeout_seconds=max(25.0, min(30.0, tool.timeout_seconds)),
            tools=[{"type": t_type}],
            allow_paid=include_paid,
            generation_config=g_gc,
            max_attempts=1,
        )
        g_counts = pop_last_grounding_counts()
        used = _compute_grounding_usage(etype, g_counts, is_quota_capped=tool.free_quota_limit > 0)
        lat = int((time.monotonic() - t0) * 1000)
        count = max(1 if text else 0, len(citations))
        u, e = self._record_tool_result(tool, ProbeStatus.OK, lat, count, len(text), f"{len(citations)} Zitate ({lat} ms).", now)
        return u, e, used

    @staticmethod
    def _record_tool_result(
        tool: ToolSpec,
        status: ProbeStatus,
        latency_ms: int,
        result_count: int,
        text_chars: int,
        details: str,
        now: str,
    ) -> tuple[ToolSpec, BenchmarkEntry]:
        quality = compute_tool_quality(status, latency_ms, result_count, text_chars=text_chars)
        prev_rel = tool.reliability_score or (100.0 if status == ProbeStatus.OK else 0.0)
        curr_rel = 100.0 if status == ProbeStatus.OK else (20.0 if status == ProbeStatus.QUOTA_LIMITED else 0.0)
        reliability = round(0.6 * curr_rel + 0.4 * prev_rel, 1) if tool.last_tested_at else curr_rel
        updated = tool.model_copy(
            update={
                "last_status": status,
                "last_latency_ms": latency_ms,
                "last_result_count": result_count,
                "reliability_score": reliability,
                "quality_score": quality,
                "last_tested_at": now,
                "last_error": "" if status == ProbeStatus.OK else details[:380],
            }
        )
        entry = BenchmarkEntry(
            item_type="tool",
            item_id=tool.id,
            name=tool.name,
            status=status,
            latency_ms=latency_ms,
            result_count=result_count,
            quality_score=quality,
            details=details,
        )
        return updated, entry

    def _run_model_probe_once(
        self,
        model: AIModelSpec,
        *,
        use_paid_key: bool,
        timeout_seconds: float,
    ) -> tuple[ProbeStatus, int, str]:
        from ai_brain.thinking import build_probe_generation_config

        if model.requires_api_key:
            resolved_key, missing_env = self._secrets.resolve_model_key_with_env(
                model, allow_paid=use_paid_key
            )
            if not resolved_key:
                return ProbeStatus.AUTH_MISSING, 0, f"Key {missing_env or model.api_key_env} fehlt."

        t0 = time.monotonic()
        strict_paid = bool(use_paid_key and self._secrets.has_paid_only_key(model))
        try:
            if model.is_deep_agent:
                client = self._runner._get_genai_client(  # noqa: SLF001
                    timeout_seconds=min(15.0, timeout_seconds),
                    model=model,
                    allow_paid=use_paid_key,
                    strict_paid_key=strict_paid,
                )
                listed = list(client.models.list())
                lat = int((time.monotonic() - t0) * 1000)
                return ProbeStatus.OK, lat, f"Deep-Research-Agent API erreichbar ({len(listed)} Modelle, {lat} ms)."

            probe_gc = build_probe_generation_config(model)
            text, _ = self._runner.run_text(
                model,
                "Antworte nur mit OK.",
                timeout_seconds=timeout_seconds,
                allow_paid=use_paid_key,
                strict_paid_key=strict_paid,
                generation_config=probe_gc,
                max_attempts=2,
            )
            lat = int((time.monotonic() - t0) * 1000)
            return ProbeStatus.OK, lat, f"Antwort '{text[:30]}' ({lat} ms)."
        except Exception as exc:
            lat = int((time.monotonic() - t0) * 1000)
            status = ProbeStatus.QUOTA_LIMITED if is_quota_error(exc) else ProbeStatus.ERROR
            return status, lat, str(exc)[:300]

    def probe_model(
        self,
        model: AIModelSpec,
        *,
        usage_state: dict[str, Any] | None = None,
        include_paid: bool = False,
        force_paid_key: bool = False,
        timeout_seconds: float = 30.0,
    ) -> tuple[AIModelSpec, BenchmarkEntry]:
        now = _utc_now_iso()
        m_snap = evaluate_model_quota(model, usage_state)
        if not include_paid and not force_paid_key and not m_snap.is_free_available:
            note = "0%-Schutz: Paid-Only / Free-Kontingent erschöpft (Test nur mit Paid-Opt-In)."
            entry = BenchmarkEntry(
                item_type="model", item_id=model.id, name=model.name, status=model.last_status,
                latency_ms=model.last_latency_ms, result_count=0, quality_score=model.quality_score, details=note,
            )
            return model, entry

        direct_paid = bool(force_paid_key or not model.is_free or not m_snap.is_free_available)
        if direct_paid:
            status, lat, details = self._run_model_probe_once(
                model, use_paid_key=True, timeout_seconds=timeout_seconds
            )
            return self._record_model_result(
                model, status, lat, details, now, paid_status=status, paid_latency_ms=lat
            )

        free_status, free_lat, free_details = self._run_model_probe_once(
            model, use_paid_key=False, timeout_seconds=timeout_seconds
        )
        if free_status == ProbeStatus.OK:
            return self._record_model_result(model, free_status, free_lat, free_details, now)

        should_try_paid_fallback = (
            include_paid
            and self._secrets.has_distinct_paid_key(model)
            and (
                free_status == ProbeStatus.QUOTA_LIMITED
                or (free_status == ProbeStatus.ERROR and is_transient_error_text(free_details))
            )
        )
        if not should_try_paid_fallback:
            return self._record_model_result(model, free_status, free_lat, free_details, now)

        paid_status, paid_lat, paid_details = self._run_model_probe_once(
            model, use_paid_key=True, timeout_seconds=timeout_seconds
        )
        if paid_status == ProbeStatus.OK:
            tag = "429 Quota" if free_status == ProbeStatus.QUOTA_LIMITED else "503 Busy"
            combined = f"Free {tag} ({free_details[:140]}) · Paid OK ({paid_lat} ms)"
            return self._record_model_result(
                model,
                free_status,
                free_lat,
                combined,
                now,
                paid_status=ProbeStatus.OK,
                paid_latency_ms=paid_lat,
                entry_status=ProbeStatus.OK,
                entry_latency_ms=paid_lat,
            )
        combined_err = f"Free: {free_details[:140]} | Paid: {paid_details[:140]}"
        return self._record_model_result(
            model,
            free_status,
            free_lat,
            combined_err,
            now,
            paid_status=paid_status,
            paid_latency_ms=paid_lat,
        )

    @staticmethod
    def _record_model_result(
        model: AIModelSpec,
        status: ProbeStatus,
        latency_ms: int,
        details: str,
        now: str,
        *,
        paid_status: ProbeStatus | None = None,
        paid_latency_ms: int | None = None,
        entry_status: ProbeStatus | None = None,
        entry_latency_ms: int | None = None,
    ) -> tuple[AIModelSpec, BenchmarkEntry]:
        from ai_brain.capability import resolve_effective_tier

        eff_status = entry_status if entry_status is not None else status
        eff_lat = entry_latency_ms if entry_latency_ms is not None else latency_ms
        quality = compute_model_quality(model, eff_status, eff_lat)
        effective_tier = resolve_effective_tier(model) if model.source == "auto_discovered" else model.tier_hint
        upd: dict[str, Any] = {
            "tier_hint": effective_tier,
            "last_status": status,
            "last_latency_ms": latency_ms,
            "quality_score": quality,
            "last_tested_at": now,
            "last_error": "" if status == ProbeStatus.OK else details[:380],
        }
        if paid_status is not None:
            upd["paid_status"] = paid_status
        if paid_latency_ms is not None:
            upd["paid_latency_ms"] = paid_latency_ms
        updated = model.model_copy(update=upd)
        entry = BenchmarkEntry(
            item_type="model",
            item_id=model.id,
            name=model.name,
            status=eff_status,
            latency_ms=eff_lat,
            result_count=1 if eff_status == ProbeStatus.OK else 0,
            quality_score=quality,
            details=details,
        )
        return updated, entry

    def _probe_model_isolated(
        self,
        model: AIModelSpec,
        *,
        usage_state: dict[str, Any] | None = None,
        include_paid: bool = False,
    ) -> tuple[AIModelSpec, BenchmarkEntry, UsageSnapshot]:
        reset_usage_accumulator()
        try:
            um, entry = self.probe_model(model, usage_state=usage_state, include_paid=include_paid)
            return um, entry, pop_usage_snapshot()
        except Exception:
            pop_usage_snapshot()
            raise

    def _probe_tool_isolated(
        self,
        tool: ToolSpec,
        *,
        test_query: str = DEFAULT_TEST_QUERY,
        test_url: str = DEFAULT_TEST_URL,
        grounding_model: AIModelSpec | None = None,
        usage_state: dict[str, Any] | None = None,
        include_paid: bool = False,
        include_quota_tools: bool = False,
    ) -> tuple[ToolSpec, BenchmarkEntry, int, UsageSnapshot]:
        reset_usage_accumulator()
        try:
            ut, entry, used = self._probe_tool_with_usage(
                tool,
                test_query=test_query,
                test_url=test_url,
                grounding_model=grounding_model,
                usage_state=usage_state,
                include_paid=include_paid,
                include_quota_tools=include_quota_tools,
            )
            return ut, entry, used, pop_usage_snapshot()
        except Exception:
            pop_usage_snapshot()
            raise

    def run_benchmark(
        self,
        *,
        test_query: str = DEFAULT_TEST_QUERY,
        test_url: str = DEFAULT_TEST_URL,
        force_overwrite_sequences: bool = False,
        include_paid: bool = False,
        include_quota_tools: bool = False,
        on_progress: Callable[[float, str], None] | None = None,
    ) -> BenchmarkReport:
        """Testet aktive Modelle & Unlimited-Tools parallelisiert (Paid-Only & Kontingent-Tools per Opt-In)."""
        started = _utc_now_iso()
        models = self._repo.list_models(enabled_only=True)
        tools = self._repo.list_tools(enabled_only=True)
        usage_state = self._repo.load_usage_quotas()
        total_steps = max(1, len(models) + len(tools) + 1)
        done = 0

        entries: list[BenchmarkEntry] = []
        updated_models: list[AIModelSpec] = []
        orig_models_by_id = {m.id: m for m in models}
        parallel_models = [m for m in models if m.provider.value == "openai_compatible" or (include_paid and not m.is_free)]
        paced_models = [m for m in models if m.id not in {pm.id for pm in parallel_models}]

        if parallel_models:
            if on_progress:
                on_progress(0.04, f"Teste {len(parallel_models)} Paid-/Compat-Modelle parallel...")
            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = [
                    pool.submit(
                        self._probe_model_isolated,
                        m,
                        usage_state=usage_state,
                        include_paid=include_paid,
                    )
                    for m in parallel_models
                ]
                for fut in as_completed(futs):
                    um, entry, worker_snap = fut.result()
                    if worker_snap.events or worker_snap.cost_usd > 0.0:
                        merge_usage_snapshot(worker_snap)
                    if um != orig_models_by_id.get(um.id):
                        self._repo.upsert_model(um)
                    updated_models.append(um)
                    entries.append(entry)
                    done += 1
                    if on_progress:
                        on_progress(min(0.55, max(0.05, done / total_steps)), f"Modell geprüft ({done}/{len(models)}): `{um.id}` → {um.last_status.value}")

        for model in paced_models:
            if on_progress:
                on_progress(min(0.65, max(0.05, done / total_steps)), f"Teste AI-Modell ({done + 1}/{len(models)}): `{model.id}`...")
            um, entry = self.probe_model(model, usage_state=usage_state, include_paid=include_paid)
            if um != model:
                self._repo.upsert_model(um)
            updated_models.append(um)
            entries.append(entry)
            done += 1

        g_models = {
            t.id: select_grounding_model(
                updated_models,
                self._secrets,
                executor_type=t.executor_type,
                allow_paid=False,
            )
            for t in tools
            if t.category == ToolCategory.AI_GROUNDING
        }

        updated_tools: list[ToolSpec] = []
        usage_deltas: dict[str, int] = {}
        if on_progress and tools:
            on_progress(min(0.95, done / total_steps), f"Teste {len(tools)} Websearch- & Extraktions-Tools parallel...")
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [
                pool.submit(
                    self._probe_tool_isolated,
                    tool,
                    test_query=test_query,
                    test_url=test_url,
                    grounding_model=g_models.get(tool.id),
                    usage_state=usage_state,
                    include_paid=False,
                    include_quota_tools=include_quota_tools,
                )
                for tool in tools
            ]
            for fut in as_completed(futs):
                ut, entry, used_units, worker_snap = fut.result()
                if worker_snap.events or worker_snap.cost_usd > 0.0:
                    merge_usage_snapshot(worker_snap)
                if ut != next((orig for orig in tools if orig.id == ut.id), None):
                    self._repo.upsert_tool(ut)
                if used_units > 0:
                    usage_deltas[ut.id] = usage_deltas.get(ut.id, 0) + used_units
                updated_tools.append(ut)
                entries.append(entry)
                done += 1
                if on_progress:
                    on_progress(min(0.94, done / total_steps), f"Tool geprüft ({done}/{len(models) + len(tools)}): `{ut.id}` → {ut.last_status.value}")

        if usage_deltas:
            usage_state = record_quota_usage(self._repo, tool_counts=usage_deltas)

        if on_progress:
            on_progress(0.96, "Optimiere Free- & Paid-Sequenzen für Fast, Standard & Deep...")
        all_models = self._repo.list_models()
        all_tools = self._repo.list_tools()
        sequences = optimize_tier_sequences(
            all_models,
            all_tools,
            self._repo.list_sequences(),
            force_overwrite=force_overwrite_sequences,
            usage_state=usage_state,
        )
        saved_seqs = {tier.value: self._repo.upsert_sequence(seq) for tier, seq in sequences.items()}

        report = BenchmarkReport(
            run_id=str(uuid.uuid4())[:12],
            started_at=started,
            finished_at=_utc_now_iso(),
            test_query=test_query,
            test_url=test_url,
            entries=entries,
            sequences=saved_seqs,
            healthy_tools_count=sum(1 for t in updated_tools if t.last_status == ProbeStatus.OK),
            healthy_models_count=sum(
                1 for m in updated_models if m.last_status == ProbeStatus.OK or m.paid_status == ProbeStatus.OK
            ),
        )
        self._repo.save_benchmark_run(report)
        if on_progress:
            on_progress(1.0, f"Testlauf `{report.run_id}` fertig.")
        return report

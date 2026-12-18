"""Parallele Dual-Slot-Ausführung & Smart-Merge-Engine für Text, Ask, Structured & Medien."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

from ai_brain.enums import BrainTier
from ai_brain.exceptions import BrainProviderError
from ai_brain.llm_runner import (
    UnifiedLLMRunner,
    UsageEvent,
    UsageSnapshot,
    check_cancelled,
    is_cancel_exception,
    is_timeout_error,
    merge_usage_snapshot,
    pop_usage_snapshot,
    reraise_if_cancelled,
    reset_usage_accumulator,
)
from ai_brain.models import AIModelSpec, BrainCitation
from ai_brain.thinking import build_inference_generation_config, build_probe_generation_config

logger = logging.getLogger(__name__)
ModelT = TypeVar("ModelT", bound=BaseModel)

DEFAULT_SECONDARY_SLOT_WAIT_SECONDS: float = 45.0
DEFAULT_FREE_MERGE_TIMEOUT_SECONDS: float = 45.0
_SLOT_WAIT_POLL_SECONDS: float = 0.25

_REFUSAL_MARKERS: tuple[str, ...] = (
    "ich kann diese anfrage nicht",
    "ich kann ihnen dabei nicht helfen",
    "als ki-modell kann ich nicht",
    "i cannot fulfill",
    "i'm unable to",
    "i am unable to",
    "as an ai language model, i cannot",
    "sorry, i can't",
    "es tut mir leid, aber ich kann nicht",
)


@dataclass(frozen=True)
class SlotOutcome:
    """Zwischengespeichertes Einzelergebnis eines Modell-Slots vor dem Merge."""

    slot_name: str
    value: Any
    model_id: str
    model_name: str
    used_paid: bool
    citations: tuple[BrainCitation, ...] = ()
    thinking_level: str = ""
    latency_ms: int = 0
    warnings: tuple[str, ...] = ()
    used_grounding: bool = False
    grounding_tools_used: tuple[str, ...] = ()


@dataclass(frozen=True)
class MergedTextResult:
    """Konsolidiertes Ergebnis eines Text-/Ask-Merges inkl. Herkunfts-Metadaten."""

    text: str
    model_used: str
    models_used: list[str]
    merge_strategy: str
    slot_results_count: int
    citations: list[BrainCitation] = field(default_factory=list)
    thinking_level: str = ""
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class MergedStructuredResult(Generic[ModelT]):
    """Konsolidiertes Ergebnis eines strukturierten JSON-Merges."""

    parsed: ModelT
    model_used: str
    models_used: list[str]
    merge_strategy: str
    slot_results_count: int
    thinking_level: str = ""
    warnings: list[str] = field(default_factory=list)


def is_usable_text_answer(text: str) -> bool:
    """Prüft, ob eine Modellantwort substanziell brauchbar ist (kein Leertext / reine Ablehnung)."""
    clean = (text or "").strip()
    if not clean:
        return False
    low = clean.lower()
    if len(clean) < 4 and low not in {"ok", "ja", "no"}:
        return False
    return not (len(clean) < 280 and any(marker in low for marker in _REFUSAL_MARKERS))


def texts_effectively_equivalent(first: str, second: str) -> bool:
    """Erkennt inhaltlich identische Kurzantworten, um überflüssige Merge-Calls zu sparen."""
    return " ".join((first or "").split()).lower() == " ".join((second or "").split()).lower()


def compute_budget_mode(events: Sequence[UsageEvent], total_cost_usd: float) -> str:
    """Klassifiziert eine Anfrage anhand tatsächlicher Events als `free`, `hybrid` oder `paid`."""
    has_paid = any(e.is_paid for e in events) or total_cost_usd > 0.0
    has_free = any(not e.is_paid for e in events)
    if has_paid and has_free:
        return "hybrid"
    if has_paid:
        return "paid"
    return "free"


def format_combined_model_used(models_used: Sequence[str]) -> str:
    """Formatiert beteiligte Modelle kompakt (`model_a` oder `model_a + model_b`)."""
    unique: list[str] = []
    for mid in models_used:
        clean = str(mid or "").strip()
        if clean and clean not in unique:
            unique.append(clean)
    if not unique:
        return ""
    if len(unique) == 1:
        return unique[0]
    return " + ".join(unique[:2])


def merge_citations(*groups: Sequence[BrainCitation]) -> list[BrainCitation]:
    """Führt Zitate aus mehreren Quellen/Slots dedupliziert zusammen."""
    merged: list[BrainCitation] = []
    seen: set[str] = set()
    for group in groups:
        for cite in group:
            if cite.url not in seen:
                seen.add(cite.url)
                merged.append(cite)
    return merged


def _run_worker(
    fn: Callable[[], SlotOutcome],
    cancel_check: Callable[[], None] | None = None,
) -> tuple[SlotOutcome | None, str | None, UsageSnapshot, BaseException | None]:
    reset_usage_accumulator()
    try:
        check_cancelled(cancel_check)
        outcome = fn()
        return outcome, None, pop_usage_snapshot(), None
    except BaseException as exc:  # noqa: BLE001
        snap = pop_usage_snapshot()
        if is_cancel_exception(exc) or not isinstance(exc, Exception):
            return None, None, snap, exc
        if cancel_check is not None:
            try:
                check_cancelled(cancel_check)
            except BaseException as cancel_exc:
                return None, None, snap, cancel_exc
        return None, str(exc), snap, None


def _abort_pool(
    pool: ThreadPoolExecutor,
    futures: Sequence[Future[Any]],
    stop_event: threading.Event | None = None,
) -> None:
    if stop_event is not None:
        stop_event.set()
    for fut in futures:
        fut.cancel()
    pool.shutdown(wait=False, cancel_futures=True)


def run_parallel_slots(
    slot1_fn: Callable[[], SlotOutcome],
    slot2_fn: Callable[[], SlotOutcome] | None,
    *,
    cancel_check: Callable[[], None] | None = None,
    secondary_wait_seconds: float | None = DEFAULT_SECONDARY_SLOT_WAIT_SECONDS,
    stop_event: threading.Event | None = None,
) -> tuple[SlotOutcome | None, SlotOutcome | None, list[str]]:
    """Führt Slot 1 und optional Slot 2 parallel aus (inkl. Straggler-Cap nach Abschluss des ersten Slots)."""
    check_cancelled(cancel_check)
    warnings: list[str] = []
    if slot2_fn is None:
        try:
            outcome1 = slot1_fn()
            warnings.extend(outcome1.warnings)
            return outcome1, None, warnings
        except Exception as exc:  # noqa: BLE001
            reraise_if_cancelled(exc, cancel_check)
            warnings.append(str(exc)[:180])
            return None, None, warnings

    pool = ThreadPoolExecutor(max_workers=2)
    cancelled = False
    abandoned_straggler = False
    try:
        fut1 = pool.submit(_run_worker, slot1_fn, cancel_check)
        fut2 = pool.submit(_run_worker, slot2_fn, cancel_check)
        fut_to_slot: dict[
            Future[tuple[SlotOutcome | None, str | None, UsageSnapshot, BaseException | None]],
            int,
        ] = {fut1: 1, fut2: 2}
        pending: set[Future[tuple[SlotOutcome | None, str | None, UsageSnapshot, BaseException | None]]] = set(
            fut_to_slot
        )
        results: dict[int, tuple[SlotOutcome | None, str | None]] = {}
        grace_deadline: float | None = None

        while pending:
            poll_timeout = _SLOT_WAIT_POLL_SECONDS
            if grace_deadline is not None:
                poll_timeout = max(0.01, min(poll_timeout, grace_deadline - time.monotonic()))
            done, pending = wait(pending, timeout=poll_timeout, return_when=FIRST_COMPLETED)
            try:
                check_cancelled(cancel_check)
            except BaseException:
                cancelled = True
                _abort_pool(pool, tuple(fut_to_slot), stop_event)
                raise

            for fut in done:
                slot_idx = fut_to_slot[fut]
                res, err, snap, cancel_exc = fut.result()
                merge_usage_snapshot(snap)
                if cancel_exc is not None:
                    cancelled = True
                    _abort_pool(pool, tuple(pending), stop_event)
                    raise cancel_exc
                results[slot_idx] = (res, err)
                if (
                    res is not None
                    and pending
                    and grace_deadline is None
                    and secondary_wait_seconds is not None
                    and secondary_wait_seconds > 0
                ):
                    grace_deadline = time.monotonic() + float(secondary_wait_seconds)
                try:
                    check_cancelled(cancel_check)
                except BaseException:
                    cancelled = True
                    _abort_pool(pool, tuple(pending), stop_event)
                    raise

            if pending and grace_deadline is not None and time.monotonic() >= grace_deadline:
                abandoned_straggler = True
                _abort_pool(pool, tuple(pending), stop_event)
                for p_fut in sorted(pending, key=lambda f: fut_to_slot[f]):
                    p_idx = fut_to_slot[p_fut]
                    warnings.append(
                        f"Slot {p_idx}: Zeitlimit nach Abschluss des anderen Slots überschritten – fahre mit vorhandenem Ergebnis fort."
                    )
                break
    finally:
        if not cancelled and not abandoned_straggler:
            pool.shutdown(wait=True)

    res1, err1 = results.get(1, (None, None))
    res2, err2 = results.get(2, (None, None))

    if res1 is not None:
        warnings.extend(res1.warnings)
    elif err1:
        warnings.append(f"Slot 1: {err1[:150]}")
    if res2 is not None:
        warnings.extend(res2.warnings)
    elif err2:
        warnings.append(f"Slot 2: {err2[:150]}")
    return res1, res2, warnings


def _build_text_merge_prompt(
    original_prompt: str,
    first: SlotOutcome,
    second: SlotOutcome,
    *,
    preserve_citations: bool,
) -> str:
    cite_hint = (
        "- Erhalte alle relevanten Inline-Quellenlinks im Format `[Titel](URL)` und verliere keine Fakten oder Zahlen.\n"
        if preserve_citations
        else ""
    )
    return (
        f"Ursprüngliche Anfrage:\n{original_prompt[:3000]}\n\n"
        f"--- Antwort A ({first.model_id}) ---\n{str(first.value)[:12000]}\n\n"
        f"--- Antwort B ({second.model_id}) ---\n{str(second.value)[:12000]}\n\n"
        "Aufgabe:\n"
        "- Vereine das Beste aus Antwort A und Antwort B zu einer einzigen, präzisen und vollständigen Antwort.\n"
        "- Falls eine der beiden Antworten deutlich schwächer, lückenhaft oder fehlerhaft ist, übernimm primär die stärkere Antwort.\n"
        f"{cite_hint}"
        "- Erwähne weder 'Antwort A/B' noch den Merge-Vorgang in der Ausgabe."
    )


def _unique_ids(*items: str) -> list[str]:
    out: list[str] = []
    for item in items:
        clean = str(item or "").strip()
        if clean and clean not in out:
            out.append(clean)
    return out


def _order_merge_candidates(
    merge_candidates: Sequence[tuple[AIModelSpec, bool]],
    runner: Any,
    failed_model_ids: frozenset[str],
) -> list[tuple[AIModelSpec, bool]]:
    """Filtert in Slots fehlgeschlagene Modelle und schiebt abgekühlte Modelle ans Ende."""
    cands = list(merge_candidates)
    if failed_model_ids:
        non_failed = [(m, paid) for m, paid in cands if m.id not in failed_model_ids]
        if non_failed:
            cands = non_failed
    cooldown_fn = getattr(runner, "is_model_in_cooldown", None)
    if not callable(cooldown_fn):
        return cands
    healthy: list[tuple[AIModelSpec, bool]] = []
    cooled: list[tuple[AIModelSpec, bool]] = []
    for item in cands:
        if cooldown_fn(item[0].id, paid=item[1]) is True:
            cooled.append(item)
        else:
            healthy.append(item)
    return healthy + cooled


def _record_timeout_cooldown(runner: Any, model_id: str, *, paid: bool, exc: Exception) -> None:
    if not is_timeout_error(exc):
        return
    mark_fn = getattr(runner, "mark_model_timeout", None)
    if callable(mark_fn):
        mark_fn(model_id, paid=paid)


def merge_text_outcomes(
    slot1: SlotOutcome | None,
    slot2: SlotOutcome | None,
    *,
    original_prompt: str,
    runner: UnifiedLLMRunner,
    tier: BrainTier,
    merge_candidates: Sequence[tuple[AIModelSpec, bool]],
    system_instruction: str = "",
    timeout_seconds: float = 40.0,
    free_timeout_seconds: float | None = None,
    failed_model_ids: frozenset[str] = frozenset(),
    preserve_citations: bool = False,
    prior_warnings: Sequence[str] = (),
    probe_mode: bool = False,
    on_action: Callable[[str], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> MergedTextResult:
    """Führt zwischengespeicherte Slot-Ergebnisse per Smart-Merge oder verlustfreiem Fallback zusammen."""
    warnings = list(prior_warnings)
    if slot1 is None and slot2 is None:
        raise BrainProviderError(f"Alle Modelle fehlgeschlagen: {'; '.join(warnings)}")

    if slot1 is None or slot2 is None:
        only = slot1 if slot1 is not None else slot2
        if only is None:
            raise BrainProviderError(f"Alle Modelle fehlgeschlagen: {'; '.join(warnings)}")
        return MergedTextResult(
            text=str(only.value),
            model_used=only.model_id,
            models_used=[only.model_id],
            merge_strategy="single",
            slot_results_count=1,
            citations=list(only.citations),
            thinking_level=only.thinking_level,
            warnings=warnings,
        )

    all_cites = merge_citations(slot1.citations, slot2.citations)
    models_pair = _unique_ids(slot1.model_id, slot2.model_id)
    combined_label = format_combined_model_used(models_pair)

    s1_ok = is_usable_text_answer(str(slot1.value))
    s2_ok = is_usable_text_answer(str(slot2.value))
    if s1_ok and not s2_ok:
        warnings.append(f"Qualitäts-Guard: Slot 2 ({slot2.model_id}) verworfen.")
        return MergedTextResult(
            text=str(slot1.value),
            model_used=slot1.model_id,
            models_used=models_pair,
            merge_strategy="dual_guard_slot1",
            slot_results_count=2,
            citations=all_cites,
            thinking_level=slot1.thinking_level,
            warnings=warnings,
        )
    if s2_ok and not s1_ok:
        warnings.append(f"Qualitäts-Guard: Slot 1 ({slot1.model_id}) verworfen.")
        return MergedTextResult(
            text=str(slot2.value),
            model_used=slot2.model_id,
            models_used=models_pair,
            merge_strategy="dual_guard_slot2",
            slot_results_count=2,
            citations=all_cites,
            thinking_level=slot2.thinking_level,
            warnings=warnings,
        )

    if texts_effectively_equivalent(str(slot1.value), str(slot2.value)):
        return MergedTextResult(
            text=str(slot2.value),
            model_used=combined_label,
            models_used=models_pair,
            merge_strategy="dual_identical",
            slot_results_count=2,
            citations=all_cites,
            thinking_level=slot2.thinking_level or slot1.thinking_level,
            warnings=warnings,
        )

    check_cancelled(cancel_check)
    merge_prompt = _build_text_merge_prompt(
        original_prompt, slot1, slot2, preserve_citations=preserve_citations
    )
    merge_sys = system_instruction or (
        "Du bist ein präziser Redakteur. Synthetisiere aus zwei Entwürfen die beste, faktisch sauberste Antwort."
    )
    cancel_kw: dict[str, Any] = {"cancel_check": cancel_check} if cancel_check is not None else {}
    ordered_merge = _order_merge_candidates(merge_candidates, runner, failed_model_ids)
    for model, use_paid in ordered_merge:
        check_cancelled(cancel_check)
        cand_timeout = (
            timeout_seconds
            if use_paid
            else (
                free_timeout_seconds
                if free_timeout_seconds is not None
                else min(timeout_seconds, DEFAULT_FREE_MERGE_TIMEOUT_SECONDS)
            )
        )
        gen_cfg = (
            build_probe_generation_config(model)
            if probe_mode
            else build_inference_generation_config(model, tier, allow_paid=use_paid, merge=True)
        )
        thinking = str((gen_cfg or {}).get("thinking_level") or "")
        if on_action:
            on_action(f"🔀 Merge via {model.name}...")
        try:
            merged_text, _ = runner.run_text(
                model,
                merge_prompt,
                system_instruction=merge_sys,
                timeout_seconds=cand_timeout,
                allow_paid=use_paid,
                strict_paid_key=use_paid,
                generation_config=gen_cfg,
                max_attempts=1,
                **cancel_kw,
            )
            return MergedTextResult(
                text=merged_text,
                model_used=combined_label,
                models_used=_unique_ids(slot1.model_id, slot2.model_id, model.id),
                merge_strategy="dual_merged",
                slot_results_count=2,
                citations=all_cites,
                thinking_level=thinking or slot2.thinking_level,
                warnings=warnings,
            )
        except Exception as exc:  # noqa: BLE001
            reraise_if_cancelled(exc, cancel_check)
            _record_timeout_cooldown(runner, model.id, paid=use_paid, exc=exc)
            warnings.append(f"Merge ({model.id}): {str(exc)[:110]}")

    return MergedTextResult(
        text=str(slot2.value),
        model_used=slot2.model_id,
        models_used=models_pair,
        merge_strategy="dual_fallback_slot2",
        slot_results_count=2,
        citations=all_cites,
        thinking_level=slot2.thinking_level,
        warnings=warnings,
    )


def merge_structured_outcomes(
    slot1: SlotOutcome | None,
    slot2: SlotOutcome | None,
    *,
    original_prompt: str,
    schema_cls: type[ModelT],
    runner: UnifiedLLMRunner,
    tier: BrainTier,
    merge_candidates: Sequence[tuple[AIModelSpec, bool]],
    system_instruction: str = "",
    timeout_seconds: float = 40.0,
    free_timeout_seconds: float | None = None,
    failed_model_ids: frozenset[str] = frozenset(),
    prior_warnings: Sequence[str] = (),
    probe_mode: bool = False,
    on_action: Callable[[str], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> MergedStructuredResult[ModelT]:
    """Führt zwei strukturierte Pydantic-Ergebnisse über das Schema zusammen (mit verlustfreiem Fallback)."""
    warnings = list(prior_warnings)
    if slot1 is None and slot2 is None:
        raise BrainProviderError(f"Structured Output fehlgeschlagen: {'; '.join(warnings)}")

    if slot1 is None or slot2 is None:
        only = slot1 if slot1 is not None else slot2
        if only is None:
            raise BrainProviderError(f"Structured Output fehlgeschlagen: {'; '.join(warnings)}")
        return MergedStructuredResult(
            parsed=only.value,
            model_used=only.model_id,
            models_used=[only.model_id],
            merge_strategy="single",
            slot_results_count=1,
            thinking_level=only.thinking_level,
            warnings=warnings,
        )

    models_pair = _unique_ids(slot1.model_id, slot2.model_id)
    combined_label = format_combined_model_used(models_pair)
    if slot1.value.model_dump() == slot2.value.model_dump():
        return MergedStructuredResult(
            parsed=slot2.value,
            model_used=combined_label,
            models_used=models_pair,
            merge_strategy="dual_identical",
            slot_results_count=2,
            thinking_level=slot2.thinking_level or slot1.thinking_level,
            warnings=warnings,
        )

    check_cancelled(cancel_check)
    merge_prompt = (
        f"Ursprüngliche Aufgabe:\n{original_prompt[:2500]}\n\n"
        f"JSON-Entwurf A ({slot1.model_id}):\n{slot1.value.model_dump_json()}\n\n"
        f"JSON-Entwurf B ({slot2.model_id}):\n{slot2.value.model_dump_json()}\n\n"
        "Vereine die präzisesten, vollständigsten Felder aus beiden JSON-Entwürfen gemäß Schema."
    )
    merge_sys = system_instruction or "Vereine beide JSON-Analysen exakt gemäß Schema."
    cancel_kw: dict[str, Any] = {"cancel_check": cancel_check} if cancel_check is not None else {}
    ordered_merge = _order_merge_candidates(merge_candidates, runner, failed_model_ids)
    for model, use_paid in ordered_merge:
        check_cancelled(cancel_check)
        if not model.supports_structured_output:
            continue
        cand_timeout = (
            timeout_seconds
            if use_paid
            else (
                free_timeout_seconds
                if free_timeout_seconds is not None
                else min(timeout_seconds, DEFAULT_FREE_MERGE_TIMEOUT_SECONDS)
            )
        )
        gen_cfg = (
            build_probe_generation_config(model)
            if probe_mode
            else build_inference_generation_config(
                model, tier, allow_paid=use_paid, structured=True, merge=True
            )
        )
        thinking = str((gen_cfg or {}).get("thinking_level") or "")
        if on_action:
            on_action(f"🔀 Merge via {model.name}...")
        try:
            merged_obj = runner.run_structured(
                model,
                merge_prompt,
                schema_cls,
                system_instruction=merge_sys,
                timeout_seconds=cand_timeout,
                allow_paid=use_paid,
                strict_paid_key=use_paid,
                generation_config=gen_cfg,
                max_attempts=1,
                **cancel_kw,
            )
            return MergedStructuredResult(
                parsed=merged_obj,
                model_used=combined_label,
                models_used=_unique_ids(slot1.model_id, slot2.model_id, model.id),
                merge_strategy="dual_merged",
                slot_results_count=2,
                thinking_level=thinking or slot2.thinking_level,
                warnings=warnings,
            )
        except Exception as exc:  # noqa: BLE001
            reraise_if_cancelled(exc, cancel_check)
            _record_timeout_cooldown(runner, model.id, paid=use_paid, exc=exc)
            warnings.append(f"Merge ({model.id}): {str(exc)[:110]}")

    return MergedStructuredResult(
        parsed=slot2.value,
        model_used=slot2.model_id,
        models_used=models_pair,
        merge_strategy="dual_fallback_slot2",
        slot_results_count=2,
        thinking_level=slot2.thinking_level,
        warnings=warnings,
    )

"""Automatischer Funktions-Basis-Check aller Brain-Varianten (Free & integrierter Free+Paid-Hybrid)."""

from __future__ import annotations

import datetime
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from ai_brain.decisions import DEFAULT_DECISION_MODEL, is_decision_api_available
from ai_brain.enums import BrainTier
from ai_brain.models import (
    AIModelSpec,
    BasicCheckItem,
    BasicCheckReport,
    BrainSecrets,
    default_app_policy,
)
from ai_brain.optimizer import DEFAULT_TEST_QUERY, DEFAULT_TEST_URL

if TYPE_CHECKING:
    from ai_brain.brain import AIWebsearchBrain

ProgressCallback = Callable[[float, str], None]

_BASIC_TEXT_PROMPT = "Antworte nur mit OK."
_BASIC_STRUCT_PROMPT = "Gib exakt JSON mit status='ok' und ok=true zurück."


class _BasicProbeSchema(BaseModel):
    """Minimales Pydantic-Schema zur Verifikation von `generate_structured`."""

    status: str = Field(min_length=1, max_length=40)
    ok: bool = True


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def _has_free_llm_key(models: list[AIModelSpec], secrets: BrainSecrets) -> bool:
    return any(
        m.enabled and m.is_free and not m.is_deep_agent and secrets.has_model_key(m, allow_paid=False)
        for m in models
    )


def _has_paid_llm_key(models: list[AIModelSpec], secrets: BrainSecrets) -> bool:
    _ = models
    return secrets.has_any_paid_key()


def _check_variant_integrity(brain: AIWebsearchBrain, *, include_paid: bool) -> BasicCheckItem:
    t0 = time.monotonic()
    models_by_id = {m.id: m for m in brain.list_models()}
    tools_by_id = {t.id: t for t in brain.list_tools()}
    seqs = brain.list_sequences()
    issues: list[str] = []

    for tier in (BrainTier.FREE, BrainTier.PAID):
        seq = seqs.get(tier)
        if seq is None:
            issues.append(f"Sequenz {tier.value} fehlt")
            continue
        for mid in seq.model_sequence:
            spec = models_by_id.get(mid)
            if spec is None or not spec.enabled:
                issues.append(f"Free-{tier.value}: Modell '{mid}' fehlt/deaktiviert")
            elif not spec.is_free:
                issues.append(f"Free-{tier.value}: Paid-Only '{mid}' in Free-Sequenz")
            elif spec.is_deep_agent:
                issues.append(f"Free-{tier.value}: Deep-Agent '{mid}' unzulässig")
        if tier == BrainTier.FREE and (
            seq.slot1_uses_paid or seq.slot2_uses_paid or seq.slot2_model_sequence or seq.paid_model_sequence
        ):
            issues.append("Free-Sequenz darf keine Paid-Slots enthalten")
        for slot_lbl, slot_ids in (
            ("Slot 1", seq.slot1_model_sequence),
            ("Slot 2", seq.slot2_model_sequence),
            ("Merge", seq.merge_model_sequence),
        ):
            for mid in slot_ids:
                spec = models_by_id.get(mid)
                if spec is None or not spec.enabled:
                    issues.append(f"{slot_lbl}-{tier.value}: Modell '{mid}' fehlt/deaktiviert")
                elif spec.is_deep_agent:
                    issues.append(f"{slot_lbl}-{tier.value}: Deep-Agent '{mid}' unzulässig")
                elif tier == BrainTier.FREE and not spec.is_free:
                    issues.append(f"{slot_lbl}-free: Paid-Only '{mid}' unzulässig")
        for tid in (*seq.search_tool_sequence, *seq.extractor_tool_sequence):
            tool = tools_by_id.get(tid)
            if tool is None or not tool.enabled:
                issues.append(f"Tools-{tier.value}: Tool '{tid}' fehlt/deaktiviert")

    for app_slug in ("news-bot", "alert-bot", "research-bot", "youtube-upload-bot"):
        default_app_policy(app_slug)
    brain._resolve_call_policy("auto", None, for_search=False)  # noqa: SLF001
    brain._resolve_call_policy("auto", None, for_search=True)  # noqa: SLF001

    lat = int((time.monotonic() - t0) * 1000)
    scope_txt = "Free & Paid" if include_paid else "Free"
    return BasicCheckItem(
        check_id="variant_integrity",
        label=f"Sequenzen & App-Policies ({scope_txt})",
        scope="core",
        passed=not issues,
        latency_ms=lat,
        details="Alle 2 Modi (Free & Paid) & Ketten konsistent." if not issues else "; ".join(issues[:3]),
    )


def _check_search(brain: AIWebsearchBrain, *, test_query: str) -> BasicCheckItem:
    t0 = time.monotonic()
    try:
        res = brain.search(test_query, tier=BrainTier.FREE, max_results=3, use_maps=False)
        lat = res.latency_ms or int((time.monotonic() - t0) * 1000)
        ok = bool(res.tools_executed) and len(res.citations) > 0
        detail = f"{len(res.citations)} Treffer ({', '.join(res.tools_executed[:2])})" if ok else "Keine Suchtreffer erhalten."
        return BasicCheckItem(
            check_id="search",
            label="Search (Free)",
            scope="free",
            tier="free",
            passed=ok,
            latency_ms=lat,
            tools_used=list(res.tools_executed[:4]),
            estimated_cost_usd=0.0,
            details=detail,
        )
    except Exception as exc:  # noqa: BLE001
        return BasicCheckItem(
            check_id="search",
            label="Search (Free)",
            scope="free",
            tier="free",
            passed=False,
            latency_ms=int((time.monotonic() - t0) * 1000),
            details=str(exc)[:180],
        )


def _check_fetch_page(brain: AIWebsearchBrain, *, test_url: str) -> BasicCheckItem:
    t0 = time.monotonic()
    try:
        page = brain.fetch_page(test_url)
        lat = page.latency_ms or int((time.monotonic() - t0) * 1000)
        chars = len(page.text_content.strip())
        ok = chars >= 40 and bool(page.extractor_used)
        detail = f"{chars} Zeichen via {page.extractor_used}" if ok else "Zu wenig Text extrahiert."
        return BasicCheckItem(
            check_id="fetch_page",
            label="Fetch Page",
            scope="free",
            passed=ok,
            latency_ms=lat,
            tools_used=[page.extractor_used] if page.extractor_used else [],
            estimated_cost_usd=0.0,
            details=detail,
        )
    except Exception as exc:  # noqa: BLE001
        return BasicCheckItem(
            check_id="fetch_page",
            label="Fetch Page",
            scope="free",
            passed=False,
            latency_ms=int((time.monotonic() - t0) * 1000),
            details=str(exc)[:180],
        )


def _check_generate_text(
    brain: AIWebsearchBrain,
    *,
    tier: BrainTier,
    has_any_key: bool,
) -> BasicCheckItem:
    is_paid_tier = tier == BrainTier.PAID
    scope = "paid" if is_paid_tier else "free"
    lbl = f"Generate Text ({tier.value.capitalize()})"
    cid = f"{scope}_generate_text"
    if not has_any_key:
        return BasicCheckItem(
            check_id=cid,
            label=lbl,
            scope=scope,
            tier=tier.value,
            passed=True,
            skipped=True,
            details="Übersprungen (kein passender LLM-Key im Vault).",
        )
    t0 = time.monotonic()
    try:
        res = brain.generate_text(_BASIC_TEXT_PROMPT, tier=tier, free_only=not is_paid_tier, probe_mode=True)
        lat = res.latency_ms or int((time.monotonic() - t0) * 1000)
        cost = res.estimated_cost_usd if is_paid_tier else 0.0
        ok = bool(res.text.strip()) and bool(res.model_used) and (is_paid_tier or res.estimated_cost_usd == 0.0)
        return BasicCheckItem(
            check_id=cid,
            label=lbl,
            scope=scope,
            tier=tier.value,
            passed=ok,
            latency_ms=lat,
            model_used=res.model_used,
            estimated_cost_usd=cost,
            details=f"OK via {res.model_used} ({res.merge_strategy})" if ok else "Leere Antwort oder Budget-Verletzung.",
        )
    except Exception as exc:  # noqa: BLE001
        return BasicCheckItem(
            check_id=cid,
            label=lbl,
            scope=scope,
            tier=tier.value,
            passed=False,
            latency_ms=int((time.monotonic() - t0) * 1000),
            details=str(exc)[:180],
        )


def _check_generate_structured(
    brain: AIWebsearchBrain,
    *,
    tier: BrainTier,
    has_any_key: bool,
) -> BasicCheckItem:
    is_paid_tier = tier == BrainTier.PAID
    scope = "paid" if is_paid_tier else "free"
    lbl = f"Structured JSON ({tier.value.capitalize()})"
    if not has_any_key:
        return BasicCheckItem(
            check_id=f"{scope}_generate_structured",
            label=lbl,
            scope=scope,
            tier=tier.value,
            passed=True,
            skipped=True,
            details="Übersprungen (kein passender LLM-Key im Vault).",
        )
    t0 = time.monotonic()
    try:
        res = brain.generate_structured_with_details(
            _BASIC_STRUCT_PROMPT,
            _BasicProbeSchema,
            tier=tier,
            free_only=not is_paid_tier,
            probe_mode=True,
        )
        lat = res.latency_ms or int((time.monotonic() - t0) * 1000)
        ok = (
            isinstance(res.parsed, _BasicProbeSchema)
            and bool(res.parsed.status.strip())
            and bool(res.model_used)
            and (is_paid_tier or res.estimated_cost_usd == 0.0)
        )
        est_cost = res.estimated_cost_usd if is_paid_tier else 0.0
        return BasicCheckItem(
            check_id=f"{scope}_generate_structured",
            label=lbl,
            scope=scope,
            tier=tier.value,
            passed=ok,
            latency_ms=lat,
            model_used=res.model_used,
            estimated_cost_usd=est_cost,
            details=f"Schema OK via {res.model_used} ({res.merge_strategy})" if ok else "Schema-Validierung fehlgeschlagen.",
        )
    except Exception as exc:  # noqa: BLE001
        return BasicCheckItem(
            check_id=f"{scope}_generate_structured",
            label=lbl,
            scope=scope,
            tier=tier.value,
            passed=False,
            latency_ms=int((time.monotonic() - t0) * 1000),
            details=str(exc)[:180],
        )


def _check_ask(
    brain: AIWebsearchBrain,
    *,
    tier: BrainTier,
    has_any_key: bool,
    test_query: str,
) -> BasicCheckItem:
    is_paid_tier = tier == BrainTier.PAID
    scope = "paid" if is_paid_tier else "free"
    lbl = f"Ask E2E ({tier.value.capitalize()})"
    t0 = time.monotonic()
    try:
        res = brain.ask(
            f"Nenne in max. 10 Wörtern das Hauptthema zu: {test_query}",
            tier=tier,
            free_only=not is_paid_tier,
            use_maps=False,
            probe_mode=True,
        )
        lat = res.latency_ms or int((time.monotonic() - t0) * 1000)
        cost = res.estimated_cost_usd if is_paid_tier else 0.0
        ok = (
            bool(res.text.strip())
            and (not has_any_key or not res.used_heuristic_fallback)
            and (is_paid_tier or res.estimated_cost_usd == 0.0)
        )
        detail = (
            f"OK via {res.model_used} ({len(res.citations)} Quellen)"
            if ok
            else (f"Heuristik-Fallback trotz Key ({'; '.join(res.warnings[:1])})" if res.used_heuristic_fallback else "Leere Synthese.")
        )
        return BasicCheckItem(
            check_id=f"{scope}_ask",
            label=lbl,
            scope=scope,
            tier=tier.value,
            passed=ok,
            latency_ms=lat,
            model_used=res.model_used,
            tools_used=list(res.tools_executed[:4]),
            estimated_cost_usd=cost,
            details=detail,
        )
    except Exception as exc:  # noqa: BLE001
        return BasicCheckItem(
            check_id=f"{scope}_ask",
            label=lbl,
            scope=scope,
            tier=tier.value,
            passed=False,
            latency_ms=int((time.monotonic() - t0) * 1000),
            details=str(exc)[:180],
        )


def _check_decision_api(brain: AIWebsearchBrain, *, allow_paid: bool) -> BasicCheckItem:
    tier = BrainTier.PAID if allow_paid else BrainTier.FREE
    scope = "paid" if allow_paid else "free"
    if not is_decision_api_available(secrets=brain._secrets, allow_paid=allow_paid):  # noqa: SLF001
        return BasicCheckItem(
            check_id="decision_api",
            label="Decision Pre-Filter",
            scope=scope,
            tier=tier.value,
            passed=True,
            skipped=True,
            model_used=DEFAULT_DECISION_MODEL,
            details="Skipped (no Gemini key or active cooldown).",
        )
    t0 = time.monotonic()
    try:
        res = brain.decide_yes_no(
            "Status: OK",
            "Is the status OK?",
            true_description="Status is OK",
            false_description="Status is not OK",
            tier=tier,
            timeout_seconds=10.0,
        )
        return BasicCheckItem(
            check_id="decision_api",
            label="Decision Pre-Filter",
            scope=scope,
            tier=tier.value,
            passed=True,
            latency_ms=res.latency_ms or int((time.monotonic() - t0) * 1000),
            model_used=res.model or DEFAULT_DECISION_MODEL,
            estimated_cost_usd=(res.estimated_cost_usd if allow_paid else 0.0),
            details=f"Online (p={res.probability:.2f}, conf={res.confidence:.2f})",
        )
    except Exception as exc:  # noqa: BLE001
        return BasicCheckItem(
            check_id="decision_api",
            label="Decision Pre-Filter",
            scope=scope,
            tier=tier.value,
            passed=False,
            latency_ms=int((time.monotonic() - t0) * 1000),
            model_used=DEFAULT_DECISION_MODEL,
            details=str(exc)[:180],
        )


def run_basic_function_check(
    brain: AIWebsearchBrain,
    *,
    include_paid: bool = False,
    test_query: str = DEFAULT_TEST_QUERY,
    test_url: str = DEFAULT_TEST_URL,
    on_progress: ProgressCallback | None = None,
) -> BasicCheckReport:
    """Prüft alle Kernfunktionen (`search`, `fetch_page`, `generate_text`, `generate_structured`, `ask`) für Free & optional Paid."""
    models = brain.list_models()
    free_key_ok = _has_free_llm_key(models, brain._secrets)  # noqa: SLF001
    paid_key_ok = _has_paid_llm_key(models, brain._secrets)  # noqa: SLF001
    eff_paid = bool(include_paid and paid_key_ok)
    paid_any_key = free_key_ok or paid_key_ok

    plan: list[tuple[str, Callable[[], BasicCheckItem]]] = [
        ("Prüfe Sequenz- & App-Varianten-Integrität...", lambda: _check_variant_integrity(brain, include_paid=eff_paid)),
        ("Basic Check: Search (Free)...", lambda: _check_search(brain, test_query=test_query)),
        ("Basic Check: Fetch Page...", lambda: _check_fetch_page(brain, test_url=test_url)),
        ("Basic Check: Generate Text (Free)...", lambda: _check_generate_text(brain, tier=BrainTier.FREE, has_any_key=free_key_ok)),
        ("Basic Check: Structured JSON (Free)...", lambda: _check_generate_structured(brain, tier=BrainTier.FREE, has_any_key=free_key_ok)),
        ("Basic Check: Ask E2E (Free)...", lambda: _check_ask(brain, tier=BrainTier.FREE, has_any_key=free_key_ok, test_query=test_query)),
    ]
    if eff_paid and paid_key_ok:
        plan.extend(
            [
                ("Basic Check: Generate Text (Paid)...", lambda: _check_generate_text(brain, tier=BrainTier.PAID, has_any_key=paid_any_key)),
                ("Basic Check: Structured JSON (Paid)...", lambda: _check_generate_structured(brain, tier=BrainTier.PAID, has_any_key=paid_any_key)),
                ("Basic Check: Ask E2E (Paid)...", lambda: _check_ask(brain, tier=BrainTier.PAID, has_any_key=paid_any_key, test_query=test_query)),
            ]
        )

    items: list[BasicCheckItem] = []
    total = len(plan) + 1
    for idx, (msg, fn) in enumerate(plan, start=1):
        if on_progress:
            on_progress(max(0.05, (idx - 0.5) / total), msg)
        items.append(fn())

    if on_progress:
        on_progress(max(0.05, (total - 0.5) / total), "Basic Check: Decision Pre-Filter (gemini-decision-2)...")
    decision_item = _check_decision_api(brain, allow_paid=eff_paid)

    passed_cnt = sum(1 for it in items if it.passed and not it.skipped)
    failed_cnt = sum(1 for it in items if not it.passed)
    skipped_cnt = sum(1 for it in items if it.skipped)
    core_cost = sum(max(0.0, it.estimated_cost_usd) for it in items)
    if eff_paid and decision_item.passed and not decision_item.skipped:
        core_cost += max(0.0, decision_item.estimated_cost_usd)
    total_cost = round(core_cost, 6)
    report = BasicCheckReport(
        checked_at=_utc_now_iso(),
        include_paid=eff_paid,
        items=items,
        passed_count=passed_cnt,
        failed_count=failed_cnt,
        skipped_count=skipped_cnt,
        total_cost_usd=total_cost,
        decision_check=decision_item,
    )
    brain.repository.save_basic_check_report(report)
    if on_progress:
        on_progress(1.0, f"Basic Check fertig: {passed_cnt} OK, {failed_cnt} Fehler.")
    return report

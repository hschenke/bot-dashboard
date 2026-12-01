"""Automatischer Funktions-Basis-Check aller Brain-Varianten (Free $0 & Paid Best-P/L)."""

from __future__ import annotations

import datetime
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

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
    return any(m.enabled and m.is_free and not m.is_deep_agent and secrets.has_model_key(m, allow_paid=False) for m in models)


def _has_paid_llm_key(models: list[AIModelSpec], secrets: BrainSecrets) -> bool:
    if any(m.enabled and not m.is_free and not m.is_deep_agent and secrets.has_model_key(m, allow_paid=True) for m in models):
        return True
    return any(secrets.has_key(env) for env in ("GEMINI_PAID_API_KEY", "OPENROUTER_PAID_API_KEY", "GROQ_PAID_API_KEY"))


def _check_variant_integrity(brain: AIWebsearchBrain, *, include_paid: bool) -> BasicCheckItem:
    t0 = time.monotonic()
    models_by_id = {m.id: m for m in brain.list_models()}
    tools_by_id = {t.id: t for t in brain.list_tools()}
    seqs = brain.list_sequences()
    issues: list[str] = []

    for tier in (BrainTier.FAST, BrainTier.STANDARD, BrainTier.DEEP):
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
            elif spec.is_deep_agent and tier != BrainTier.DEEP:
                issues.append(f"Free-{tier.value}: Deep-Agent '{mid}' fehlplatziert")
        for tid in (*seq.search_tool_sequence, *seq.extractor_tool_sequence):
            tool = tools_by_id.get(tid)
            if tool is None or not tool.enabled:
                issues.append(f"Free-{tier.value}: Tool '{tid}' fehlt/deaktiviert")
        if include_paid:
            for mid in seq.paid_model_sequence:
                spec = models_by_id.get(mid)
                if spec is None or not spec.enabled:
                    issues.append(f"Paid-{tier.value}: Modell '{mid}' fehlt/deaktiviert")
                elif spec.is_deep_agent and tier != BrainTier.DEEP:
                    issues.append(f"Paid-{tier.value}: Deep-Agent '{mid}' fehlplatziert")
            for tid in (*seq.paid_search_tool_sequence, *seq.paid_extractor_tool_sequence):
                tool = tools_by_id.get(tid)
                if tool is None or not tool.enabled:
                    issues.append(f"Paid-{tier.value}: Tool '{tid}' fehlt/deaktiviert")

    for app_slug in ("news-bot", "alert-bot", "research-bot"):
        pol = default_app_policy(app_slug)
        if pol.allow_paid:
            issues.append(f"Default-Policy '{app_slug}' nicht kostenfrei")
    brain._resolve_call_policy("auto", None, for_search=False)  # noqa: SLF001
    brain._resolve_call_policy("auto", None, for_search=True)  # noqa: SLF001

    lat = int((time.monotonic() - t0) * 1000)
    scope_txt = "Free + Paid" if include_paid else "Free"
    return BasicCheckItem(
        check_id="variant_integrity",
        label=f"Sequenzen & App-Policies ({scope_txt})",
        scope="core",
        passed=not issues,
        latency_ms=lat,
        details="Alle 3 Tiers & App-Varianten konsistent." if not issues else "; ".join(issues[:3]),
    )


def _latest_paid_action_cost(brain: AIWebsearchBrain, action: str, *, allow_paid: bool) -> float:
    if not allow_paid:
        return 0.0
    logs = brain.list_access_logs(limit=1)
    return logs[0].estimated_cost_usd if (logs and logs[0].action == action) else 0.0


def _check_search(brain: AIWebsearchBrain, *, allow_paid: bool, test_query: str) -> BasicCheckItem:
    tag, scope = ("Paid", "paid") if allow_paid else ("Free", "free")
    t0 = time.monotonic()
    try:
        res = brain.search(test_query, tier=BrainTier.FAST, max_results=3, allow_paid=allow_paid, use_maps=False)
        lat = res.latency_ms or int((time.monotonic() - t0) * 1000)
        ok = bool(res.tools_executed) and len(res.citations) > 0
        detail = f"{len(res.citations)} Treffer ({', '.join(res.tools_executed[:2])})" if ok else "Keine Suchtreffer erhalten."
        return BasicCheckItem(
            check_id=f"{scope}_search", label=f"Search ({tag} · Fast)", scope=scope, tier="fast",
            passed=ok, latency_ms=lat, tools_used=list(res.tools_executed[:4]),
            estimated_cost_usd=_latest_paid_action_cost(brain, "search", allow_paid=allow_paid),
            details=detail,
        )
    except Exception as exc:  # noqa: BLE001
        return BasicCheckItem(
            check_id=f"{scope}_search", label=f"Search ({tag} · Fast)", scope=scope, tier="fast",
            passed=False, latency_ms=int((time.monotonic() - t0) * 1000), details=str(exc)[:180],
        )


def _check_fetch_page(brain: AIWebsearchBrain, *, allow_paid: bool, test_url: str) -> BasicCheckItem:
    tag, scope = ("Paid", "paid") if allow_paid else ("Free", "free")
    t0 = time.monotonic()
    try:
        page = brain.fetch_page(test_url, allow_paid=allow_paid)
        lat = page.latency_ms or int((time.monotonic() - t0) * 1000)
        chars = len(page.text_content.strip())
        ok = chars >= 40 and bool(page.extractor_used)
        detail = f"{chars} Zeichen via {page.extractor_used}" if ok else "Zu wenig Text extrahiert."
        return BasicCheckItem(
            check_id=f"{scope}_fetch_page", label=f"Fetch Page ({tag})", scope=scope,
            passed=ok, latency_ms=lat, tools_used=[page.extractor_used] if page.extractor_used else [],
            estimated_cost_usd=_latest_paid_action_cost(brain, "fetch_page", allow_paid=allow_paid),
            details=detail,
        )
    except Exception as exc:  # noqa: BLE001
        return BasicCheckItem(
            check_id=f"{scope}_fetch_page", label=f"Fetch Page ({tag})", scope=scope,
            passed=False, latency_ms=int((time.monotonic() - t0) * 1000), details=str(exc)[:180],
        )


def _check_generate_text(brain: AIWebsearchBrain, *, allow_paid: bool, has_key: bool) -> BasicCheckItem:
    tag, scope = ("Paid", "paid") if allow_paid else ("Free", "free")
    if not has_key:
        return BasicCheckItem(
            check_id=f"{scope}_generate_text", label=f"Generate Text ({tag} · Fast)", scope=scope, tier="fast",
            passed=True, skipped=True, details=f"Übersprungen (kein {tag}-LLM-Key im Vault).",
        )
    t0 = time.monotonic()
    try:
        res = brain.generate_text(_BASIC_TEXT_PROMPT, tier=BrainTier.FAST, allow_paid=allow_paid)
        lat = res.latency_ms or int((time.monotonic() - t0) * 1000)
        cost = res.estimated_cost_usd if allow_paid else 0.0
        ok = bool(res.text.strip()) and bool(res.model_used) and (allow_paid or res.estimated_cost_usd == 0.0)
        return BasicCheckItem(
            check_id=f"{scope}_generate_text", label=f"Generate Text ({tag} · Fast)", scope=scope, tier="fast",
            passed=ok, latency_ms=lat, model_used=res.model_used, estimated_cost_usd=cost,
            details=f"OK via {res.model_used}" if ok else "Leere Antwort oder Budget-Verletzung.",
        )
    except Exception as exc:  # noqa: BLE001
        return BasicCheckItem(
            check_id=f"{scope}_generate_text", label=f"Generate Text ({tag} · Fast)", scope=scope, tier="fast",
            passed=False, latency_ms=int((time.monotonic() - t0) * 1000), details=str(exc)[:180],
        )


def _check_generate_structured(brain: AIWebsearchBrain, *, allow_paid: bool, has_key: bool) -> BasicCheckItem:
    tag, scope = ("Paid", "paid") if allow_paid else ("Free", "free")
    tier = BrainTier.DEEP if allow_paid else BrainTier.FAST
    lbl = f"Structured JSON ({tag} · {tier.value.capitalize()})"
    if not has_key:
        return BasicCheckItem(
            check_id=f"{scope}_generate_structured", label=lbl, scope=scope, tier=tier.value,
            passed=True, skipped=True, details=f"Übersprungen (kein {tag}-LLM-Key im Vault).",
        )
    t0 = time.monotonic()
    try:
        parsed, model_used = brain.generate_structured(_BASIC_STRUCT_PROMPT, _BasicProbeSchema, tier=tier, allow_paid=allow_paid)
        lat = int((time.monotonic() - t0) * 1000)
        ok = isinstance(parsed, _BasicProbeSchema) and bool(parsed.status.strip()) and bool(model_used)
        logs = brain.list_access_logs(limit=1)
        est_cost = logs[0].estimated_cost_usd if (allow_paid and logs and logs[0].action == "generate_structured") else 0.0
        return BasicCheckItem(
            check_id=f"{scope}_generate_structured", label=lbl, scope=scope, tier=tier.value,
            passed=ok, latency_ms=lat, model_used=model_used, estimated_cost_usd=est_cost,
            details=f"Schema OK via {model_used}" if ok else "Schema-Validierung fehlgeschlagen.",
        )
    except Exception as exc:  # noqa: BLE001
        return BasicCheckItem(
            check_id=f"{scope}_generate_structured", label=lbl, scope=scope, tier=tier.value,
            passed=False, latency_ms=int((time.monotonic() - t0) * 1000), details=str(exc)[:180],
        )


def _check_ask(brain: AIWebsearchBrain, *, allow_paid: bool, has_key: bool, test_query: str) -> BasicCheckItem:
    tag, scope = ("Paid", "paid") if allow_paid else ("Free", "free")
    lbl = f"Ask E2E ({tag} · Standard)"
    if allow_paid and not has_key:
        return BasicCheckItem(
            check_id="paid_ask", label=lbl, scope="paid", tier="standard",
            passed=True, skipped=True, details="Übersprungen (kein Paid-LLM-Key im Vault).",
        )
    t0 = time.monotonic()
    try:
        res = brain.ask(f"Fasse in 1 Satz zusammen: {test_query}", tier=BrainTier.STANDARD, allow_paid=allow_paid, use_maps=False)
        lat = res.latency_ms or int((time.monotonic() - t0) * 1000)
        cost = res.estimated_cost_usd if allow_paid else 0.0
        ok = bool(res.text.strip()) and (not has_key or not res.used_heuristic_fallback) and (allow_paid or res.estimated_cost_usd == 0.0)
        detail = (
            f"OK via {res.model_used} ({len(res.citations)} Quellen)"
            if ok
            else (f"Heuristik-Fallback trotz Key ({'; '.join(res.warnings[:1])})" if res.used_heuristic_fallback else "Leere Synthese.")
        )
        return BasicCheckItem(
            check_id=f"{scope}_ask", label=lbl, scope=scope, tier="standard",
            passed=ok, latency_ms=lat, model_used=res.model_used,
            tools_used=list(res.tools_executed[:4]), estimated_cost_usd=cost, details=detail,
        )
    except Exception as exc:  # noqa: BLE001
        return BasicCheckItem(
            check_id=f"{scope}_ask", label=lbl, scope=scope, tier="standard",
            passed=False, latency_ms=int((time.monotonic() - t0) * 1000), details=str(exc)[:180],
        )


def run_basic_function_check(
    brain: AIWebsearchBrain,
    *,
    include_paid: bool = False,
    test_query: str = DEFAULT_TEST_QUERY,
    test_url: str = DEFAULT_TEST_URL,
    on_progress: ProgressCallback | None = None,
) -> BasicCheckReport:
    """Prüft alle Kernfunktionen (`search`, `fetch_page`, `generate_text`, `generate_structured`, `ask`) automatisch."""
    models = brain.list_models()
    free_key_ok = _has_free_llm_key(models, brain._secrets)  # noqa: SLF001
    paid_key_ok = _has_paid_llm_key(models, brain._secrets)  # noqa: SLF001

    plan: list[tuple[str, Callable[[], BasicCheckItem]]] = [
        ("Prüfe Sequenz- & App-Varianten-Integrität...", lambda: _check_variant_integrity(brain, include_paid=include_paid)),
        ("Basic Check: Search (Free · Fast)...", lambda: _check_search(brain, allow_paid=False, test_query=test_query)),
        ("Basic Check: Fetch Page (Free)...", lambda: _check_fetch_page(brain, allow_paid=False, test_url=test_url)),
        ("Basic Check: Generate Text (Free · Fast)...", lambda: _check_generate_text(brain, allow_paid=False, has_key=free_key_ok)),
        ("Basic Check: Structured JSON (Free · Fast)...", lambda: _check_generate_structured(brain, allow_paid=False, has_key=free_key_ok)),
        ("Basic Check: Ask E2E (Free · Standard)...", lambda: _check_ask(brain, allow_paid=False, has_key=free_key_ok, test_query=test_query)),
    ]
    if include_paid:
        plan.extend(
            [
                ("Basic Check: Search (Paid Best-P/L · Fast)...", lambda: _check_search(brain, allow_paid=True, test_query=test_query)),
                ("Basic Check: Fetch Page (Paid Best-P/L)...", lambda: _check_fetch_page(brain, allow_paid=True, test_url=test_url)),
                ("Basic Check: Generate Text (Paid Best-P/L · Fast)...", lambda: _check_generate_text(brain, allow_paid=True, has_key=paid_key_ok)),
                ("Basic Check: Structured JSON (Paid Best-P/L · Deep)...", lambda: _check_generate_structured(brain, allow_paid=True, has_key=paid_key_ok)),
                ("Basic Check: Ask E2E (Paid Best-P/L · Standard)...", lambda: _check_ask(brain, allow_paid=True, has_key=paid_key_ok, test_query=test_query)),
            ]
        )

    items: list[BasicCheckItem] = []
    total = len(plan)
    for idx, (msg, fn) in enumerate(plan, start=1):
        if on_progress:
            on_progress(max(0.05, (idx - 0.5) / total), msg)
        items.append(fn())

    passed_cnt = sum(1 for it in items if it.passed and not it.skipped)
    failed_cnt = sum(1 for it in items if not it.passed)
    skipped_cnt = sum(1 for it in items if it.skipped)
    total_cost = round(sum(max(0.0, it.estimated_cost_usd) for it in items), 6)
    report = BasicCheckReport(
        checked_at=_utc_now_iso(),
        include_paid=include_paid,
        items=items,
        passed_count=passed_cnt,
        failed_count=failed_cnt,
        skipped_count=skipped_cnt,
        total_cost_usd=total_cost,
    )
    brain.repository.save_basic_check_report(report)
    if on_progress:
        on_progress(1.0, f"Basic Check fertig: {passed_cnt} OK, {failed_cnt} Fehler.")
    return report

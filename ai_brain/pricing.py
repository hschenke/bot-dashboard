"""Modell-Kosten-Schätzung (USD je 1M Tokens) & Paid-Power-Signale für das Sequencing."""

from __future__ import annotations

import math
import re

from ai_brain.capability import (
    compute_capability_adjustment,
    estimate_model_capability,
    is_deliberate_reasoning_model,
    is_fast_class_model,
    is_frontier_fast_model,
    is_small_capacity_model,
)
from ai_brain.enums import BrainTier, ModelProvider
from ai_brain.models import AIModelSpec

# Verifizierte Token-Preise (Input, Output in USD je 1M Tokens, Stand Dez 2026).
# Spezifischere Keys stehen vor allgemeineren Präfixen.
_KNOWN_TOKEN_RATES_PER_1M: tuple[tuple[str, tuple[float, float]], ...] = (
    ("gemini-2.0-flash-lite", (0.075, 0.30)),
    ("gemini-2.0-flash", (0.10, 0.40)),
    ("gemini-2.5-flash-lite", (0.10, 0.40)),
    ("gemini-2.5-flash", (0.30, 2.50)),
    ("gemini-2.5-pro", (1.25, 10.00)),
    ("gemini-3.1-flash-lite", (0.25, 1.50)),
    ("gemini-3.5-flash-lite", (0.30, 2.50)),
    ("gemini-3.0-flash", (0.50, 3.00)),
    ("gemini-3-flash", (0.50, 3.00)),
    ("gemini-3.6-flash", (0.75, 3.75)),
    ("gemini-3.7-flash", (0.75, 3.75)),
    ("gemini-3.8-flash", (0.75, 3.75)),
    ("gemini-3.9-flash", (0.75, 3.75)),
    ("gemini-3.1-pro", (2.00, 12.00)),
    ("gemini-3-pro", (2.00, 12.00)),
    ("gemini-4-hydrogen", (1.50, 7.50)),
    ("gemini-4-neon", (3.00, 15.00)),
    ("gemini-4-argon", (4.00, 20.00)),
    ("gemini-4-carbon", (4.00, 20.00)),
    ("deep-research", (2.00, 12.00)),
    ("claude-opus", (5.00, 25.00)),
    ("claude-sonnet", (3.00, 15.00)),
    ("claude-haiku", (0.80, 4.00)),
    ("gpt-5", (2.50, 15.00)),
    ("o3-mini", (1.10, 4.40)),
    ("o4-mini", (1.10, 4.40)),
    ("llama-3.1-8b-instant", (0.05, 0.08)),
    ("gpt-oss-20b", (0.075, 0.30)),
    ("gpt-oss-120b", (0.15, 0.60)),
    ("llama-3.3-70b", (0.59, 0.79)),
    ("llama-4-scout", (0.11, 0.34)),
    ("llama-4-maverick", (0.20, 0.60)),
    ("qwen-qwq-32b", (0.29, 0.59)),
    ("qwen3-32b", (0.29, 0.59)),
    ("deepseek-r1-distill", (0.75, 0.99)),
    ("deepseek-r1", (0.55, 2.19)),
    ("deepseek-v3", (0.27, 1.10)),
)

_MINI_WORD_RE = re.compile(r"(?:^|[-_/: ])mini(?:$|[-_/: ])")
_PAID_ONLY_PRO_RE = re.compile(r"(?:^|[-_/: ])pro(?:$|[-_/: ])")
_PAID_ONLY_MARKERS = ("deep-research", "argon", "carbon", "neon", "ultra")

# Realistische Referenzgröße pro typischer Bot-Abfrage (3.000 Input + 1.000 Output Tokens = 4k Tokens).
TYPICAL_QUERY_INPUT_TOKENS = 3000
TYPICAL_QUERY_OUTPUT_TOKENS = 1000
DEEP_CHEAP_PAID_MIN_CAPABILITY = 82.0
DEFAULT_MAX_COST_PER_QUERY_USD = 0.025

__all__ = [
    "DEEP_CHEAP_PAID_MIN_CAPABILITY",
    "DEFAULT_MAX_COST_PER_QUERY_USD",
    "TYPICAL_QUERY_INPUT_TOKENS",
    "TYPICAL_QUERY_OUTPUT_TOKENS",
    "compute_capability_adjustment",
    "compute_cost_score",
    "compute_deep_best_paid_score",
    "compute_deep_cheap_paid_score",
    "compute_fast_paid_score",
    "compute_latency_adjustment",
    "compute_model_power_score",
    "compute_paid_power_score",
    "compute_paid_value_score",
    "compute_value_score",
    "estimate_blended_cost_per_1m",
    "estimate_cost_per_query_cents",
    "estimate_cost_per_query_usd",
    "estimate_dual_query_cost_usd",
    "estimate_model_capability",
    "exceeds_query_cost_limit",
    "format_cost_per_query",
    "format_model_budget_label",
    "infer_model_is_free",
    "is_small_capacity_model",
    "resolve_model_token_costs",
]


def resolve_model_token_costs(model: AIModelSpec) -> tuple[float, float]:
    """Ermittelt (Input-USD/1M, Output-USD/1M) aus explizitem Wert, Preistabelle oder Tier-Heuristik."""
    if model.input_cost_per_1m is not None or model.output_cost_per_1m is not None:
        return float(model.input_cost_per_1m or 0.0), float(model.output_cost_per_1m or 0.0)

    slug = f"{model.id} {model.model_id}".lower()
    if ":free" in slug or (model.id.lower().startswith("or/") and model.id.lower().endswith("-free")):
        return 0.0, 0.0
    if "gemma-" in slug:
        return 0.0, 0.0

    for key, rates in _KNOWN_TOKEN_RATES_PER_1M:
        if key in slug:
            return rates

    if "flash-lite" in slug:
        return 0.25, 1.25
    if "flash" in slug:
        return 0.75, 3.75
    if "neon" in slug:
        return 3.00, 15.00
    if any(tok in slug for tok in ("-pro", "argon", "carbon", "ultra")):
        return 4.00, 20.00
    if "hydrogen" in slug:
        return 1.50, 7.50
    if model.provider == ModelProvider.OPENAI_COMPATIBLE:
        if is_small_capacity_model(model) or _MINI_WORD_RE.search(slug):
            return 0.06, 0.12
        if "70b" in slug:
            return 0.59, 0.79

    if model.tier_hint == BrainTier.FAST:
        return 0.25, 1.25
    if model.tier_hint == BrainTier.DEEP:
        return 3.00, 15.00
    return 0.75, 3.75


def infer_model_is_free(
    model_id: str,
    name: str = "",
    *,
    provider: ModelProvider = ModelProvider.GOOGLE_GEMINI,
    input_cost_per_1m: float | None = None,
    output_cost_per_1m: float | None = None,
) -> bool:
    """Ermittelt, ob ein Modell im Free-Tier / gratis nutzbar ist (vs. strikt Paid-Only)."""
    slug = f"{model_id} {name}".lower()
    if ":free" in slug or "gemma-" in slug or (model_id.lower().startswith("or/") and model_id.lower().endswith("-free")):
        return True
    if any(tok in slug for tok in _PAID_ONLY_MARKERS) or _PAID_ONLY_PRO_RE.search(slug):
        return False
    return not (
        provider == ModelProvider.OPENAI_COMPATIBLE
        and (float(input_cost_per_1m or 0.0) > 0.0 or float(output_cost_per_1m or 0.0) > 0.0)
    )


def estimate_blended_cost_per_1m(model: AIModelSpec) -> float:
    """Berechnet geschätzte Mischkosten je 1M Tokens (75 % Input + 25 % Output in USD)."""
    in_cost, out_cost = resolve_model_token_costs(model)
    return round(0.75 * in_cost + 0.25 * out_cost, 2)


def estimate_cost_per_query_usd(
    model: AIModelSpec,
    *,
    input_tokens: int = TYPICAL_QUERY_INPUT_TOKENS,
    output_tokens: int = TYPICAL_QUERY_OUTPUT_TOKENS,
) -> float:
    """Schätzt realistische Kosten in USD pro typischer Bot-Abfrage (Standard: 3k Input + 1k Output)."""
    in_cost, out_cost = resolve_model_token_costs(model)
    usd = (max(0, input_tokens) * in_cost + max(0, output_tokens) * out_cost) / 1_000_000.0
    return round(usd, 6)


def exceeds_query_cost_limit(
    model: AIModelSpec,
    max_cost_per_query_usd: float | None,
) -> bool:
    """Prüft, ob die geschätzten Paid-Kosten je Abfrage das Kostenlimit überschreiten."""
    if max_cost_per_query_usd is None or max_cost_per_query_usd <= 0.0:
        return False
    return estimate_cost_per_query_usd(model) > float(max_cost_per_query_usd)


def estimate_cost_per_query_cents(
    model: AIModelSpec,
    *,
    input_tokens: int = TYPICAL_QUERY_INPUT_TOKENS,
    output_tokens: int = TYPICAL_QUERY_OUTPUT_TOKENS,
) -> float:
    """Schätzt realistische Kosten in US-Cent pro typischer Bot-Abfrage."""
    return round(
        estimate_cost_per_query_usd(
            model, input_tokens=input_tokens, output_tokens=output_tokens
        )
        * 100.0,
        2,
    )


def format_cost_per_query(model: AIModelSpec) -> str:
    """Formatiert die geschätzten Kosten je Abfrage kompakt in USD (z. B. `~$0.012` oder `$0`)."""
    usd = estimate_cost_per_query_usd(model)
    if usd <= 0.0:
        return "$0"
    if usd < 0.001:
        return "<$0.001"
    return f"~${usd:.3f}"


def compute_latency_adjustment(
    latency_ms: int,
    *,
    reference_ms: int = 2000,
    weight: float = 1.8,
    max_bonus: float = 1.5,
    max_penalty: float = 3.5,
) -> float:
    """Berechnet einen sanften Latenz-Auf-/Abschlag (0.0 bei ungemessener Latenz)."""
    if latency_ms <= 0:
        return 0.0
    raw = -weight * math.log2(max(250, latency_ms) / float(max(250, reference_ms)))
    return round(max(-max_penalty, min(max_bonus, raw)), 2)


def effective_model_latency_ms(model: AIModelSpec) -> int:
    """Liefert die aussagekräftige Antwortzeit (bevorzugt erfolgreich gemessene Free- oder Paid-Latenz)."""
    from ai_brain.enums import ProbeStatus

    if model.last_status == ProbeStatus.OK and model.last_latency_ms > 0:
        return model.last_latency_ms
    if model.paid_status == ProbeStatus.OK and model.paid_latency_ms > 0:
        return model.paid_latency_ms
    return model.last_latency_ms or model.paid_latency_ms


def compute_model_power_score(model: AIModelSpec) -> float:
    """Effektive Modellstärke 0–100 (reine Capability inkl. indirekter Latenz-Gewichtung)."""
    base = estimate_model_capability(model)
    lat_adj = compute_latency_adjustment(
        effective_model_latency_ms(model), reference_ms=2000, weight=1.6, max_bonus=1.5, max_penalty=3.5
    )
    return round(max(15.0, min(99.5, base + lat_adj)), 1)


def compute_cost_score(model: AIModelSpec) -> float:
    """Normiert Modellkosten auf 0..100 Punkte (günstiger = höher)."""
    blended = estimate_blended_cost_per_1m(model)
    return round(100.0 / (1.0 + 0.50 * max(0.0, blended)), 1)


def compute_value_score(model: AIModelSpec, *, price_sensitivity: float = 0.45) -> float:
    """Bewertet das Preis-Leistungs-Verhältnis (0..100, höher = mehr Modellstärke je USD)."""
    cap = estimate_model_capability(model)
    useful_cap = max(1.0, cap - 38.0)
    blended = max(0.0, estimate_blended_cost_per_1m(model))
    raw = useful_cap / (1.0 + max(0.0, price_sensitivity) * (blended**0.75))
    return round(min(100.0, raw * 1.6), 1)


def compute_paid_value_score(model: AIModelSpec, tier: BrainTier) -> float:
    """Optimiert das Preis-Leistungs-Verhältnis je Paid-Tier (inkl. gemessener Latenz).

    - Fast:     günstige, schnelle Workhorses statt teurer Flagships (Latenz stärker gewichtet).
    - Standard: bestes P/L im oberen Segment mit ausgewogener Latenz-Gewichtung.
    - Deep:     Frontier-Power mit Preis-Disziplin und moderater Latenz-Toleranz.
    """
    cap = estimate_model_capability(model)
    cost = max(0.0, estimate_blended_cost_per_1m(model))
    slug = f"{model.id} {model.model_id}".lower()
    deliberate = is_deliberate_reasoning_model(model)
    fast_frontier = is_frontier_fast_model(model)
    paid_lat = model.paid_latency_ms or effective_model_latency_ms(model)

    if tier == BrainTier.FAST:
        cost_pen = 8.4 * math.log2(1.0 + cost / 1.1)
        delib_pen = 14.0 if deliberate else 0.0
        workhorse_fit = 3.2 if (cap >= 84.0 and cost <= 2.0) else 0.0
        lat_adj = compute_latency_adjustment(
            paid_lat, reference_ms=1500, weight=2.4, max_bonus=2.0, max_penalty=5.0
        )
        return round(max(10.0, min(99.5, cap + workhorse_fit + lat_adj - cost_pen - delib_pen)), 1)

    if tier == BrainTier.STANDARD:
        quality_util = cap + max(0.0, cap - 84.0) * 0.50
        cost_pen = 8.2 * math.log2(1.0 + cost / 1.5)
        delib_pen = 2.0 if deliberate else 0.0
        fast_bonus = 1.5 if fast_frontier else 0.0
        lat_adj = compute_latency_adjustment(
            paid_lat, reference_ms=2000, weight=1.8, max_bonus=1.5, max_penalty=4.0
        )
        return round(max(10.0, min(99.5, (quality_util + fast_bonus + lat_adj - cost_pen - delib_pen) * 0.96)), 1)

    quality_util = cap + max(0.0, cap - 85.0) * 0.90
    cost_pen = 6.2 * math.log2(1.0 + cost / 2.0)
    xhigh_bonus = 1.6 if ("neon" in slug or "hydrogen" in slug) else 0.0
    lat_adj = compute_latency_adjustment(
        paid_lat, reference_ms=3500, weight=1.0, max_bonus=1.0, max_penalty=2.5
    )
    return round(max(10.0, min(99.5, (quality_util + xhigh_bonus + lat_adj - cost_pen) * 0.92)), 1)


def compute_paid_power_score(model: AIModelSpec, tier: BrainTier) -> float:
    """Abwärtskompatibler Alias für `compute_paid_value_score` (Preis-Leistungs-optimierte Paid-Bewertung)."""
    return compute_paid_value_score(model, tier)


def compute_fast_paid_score(model: AIModelSpec) -> float:
    """Bewertet Paid-Modelle für Fast Slot 2 (maximal schnell & günstig, ohne träge Flagships/Minis)."""
    cap = estimate_model_capability(model)
    cost = max(0.0, estimate_blended_cost_per_1m(model))
    paid_lat = model.paid_latency_ms or effective_model_latency_ms(model)
    lat_adj = compute_latency_adjustment(paid_lat, reference_ms=1000, weight=4.0, max_bonus=4.0, max_penalty=8.0)
    cost_pen = 10.0 * math.log2(1.0 + cost / 0.6)
    delib_pen = 20.0 if is_deliberate_reasoning_model(model) else 0.0
    small_pen = 12.0 if is_small_capacity_model(model) else 0.0
    fast_bonus = 5.0 if is_fast_class_model(model) else 0.0
    cap_util = min(cap, 88.0) * 0.65
    return round(max(10.0, min(99.5, cap_util + fast_bonus + lat_adj - cost_pen - delib_pen - small_pen)), 1)


def compute_deep_cheap_paid_score(model: AIModelSpec) -> float:
    """Bewertet Paid-Modelle für Deep Slot 1 (günstigstes starkes Analyse-Modell ab Capability >= 82)."""
    cap = estimate_model_capability(model)
    cost = max(0.0, estimate_blended_cost_per_1m(model))
    paid_lat = model.paid_latency_ms or effective_model_latency_ms(model)
    lat_adj = compute_latency_adjustment(paid_lat, reference_ms=2500, weight=1.2, max_bonus=1.2, max_penalty=3.0)
    strong_bonus = 35.0 if cap >= DEEP_CHEAP_PAID_MIN_CAPABILITY else 0.0
    fast_pen = 12.0 if is_fast_class_model(model) else 0.0
    delib_pen = 4.0 if is_deliberate_reasoning_model(model) else 0.0
    cost_pen = 9.0 * math.log2(1.0 + cost / 0.8)
    cap_util = min(cap, 93.0) * 0.45
    return round(max(10.0, min(99.5, strong_bonus + cap_util + lat_adj - cost_pen - fast_pen - delib_pen)), 1)


def compute_deep_best_paid_score(model: AIModelSpec) -> float:
    """Bewertet Paid-Modelle für Deep Slot 2 (maximale Frontier-Qualität vor mildem Latenz-Tiebreaker)."""
    cap = estimate_model_capability(model)
    paid_lat = model.paid_latency_ms or effective_model_latency_ms(model)
    lat_adj = compute_latency_adjustment(paid_lat, reference_ms=3500, weight=0.8, max_bonus=0.8, max_penalty=2.0)
    small_pen = 15.0 if is_small_capacity_model(model) else 0.0
    return round(max(10.0, min(99.5, cap + lat_adj - small_pen)), 1)


def estimate_dual_query_cost_usd(
    slot1: AIModelSpec | None,
    slot2: AIModelSpec | None,
    merger: AIModelSpec | None,
    *,
    slot1_paid: bool,
    slot2_paid: bool,
    merger_paid: bool,
) -> float:
    """Schätzt realistische USD-Gesamtkosten pro Dual-Slot+Merge-Abfrage."""
    total = 0.0
    if slot1 is not None and slot1_paid:
        total += estimate_cost_per_query_usd(slot1)
    if slot2 is not None and slot2_paid:
        total += estimate_cost_per_query_usd(slot2)
    if merger is not None and merger_paid:
        total += 0.5 * estimate_cost_per_query_usd(merger)
    return round(total, 6)


def format_model_budget_label(model: AIModelSpec) -> str:
    """Kurze Budget-Einstufung für die AI-Modelle-Tabelle (`Paid-Only`, `Free / Paid`, `Free Only`)."""
    if not model.is_free:
        return "💰 Paid-Only"
    slug = f"{model.id} {model.model_id}".lower()
    is_strictly_free = ":free" in slug or (
        model.id.lower().startswith("or/") and model.id.lower().endswith("-free")
    )
    if is_strictly_free or not model.paid_api_key_env.strip():
        return "🌱 Free Only"
    return "🌱 Free / 💰 Paid"

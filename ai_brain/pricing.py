"""Modell-Kosten-Schätzung (USD je 1M Tokens) & Paid-Power-Signale für das Sequencing."""

from __future__ import annotations

import re

from ai_brain.capability import (
    compute_capability_adjustment,
    estimate_model_capability,
    is_deliberate_reasoning_model,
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

__all__ = [
    "compute_capability_adjustment",
    "compute_cost_score",
    "compute_paid_power_score",
    "compute_value_score",
    "estimate_blended_cost_per_1m",
    "estimate_model_capability",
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


def compute_paid_power_score(model: AIModelSpec, tier: BrainTier) -> float:
    """Bewertet Paid-Modelle strikt nach Qualität & Tier-Eignung (Paid liefert klar mehr Power als Free)."""
    cap = estimate_model_capability(model)
    blended = max(0.0, estimate_blended_cost_per_1m(model))
    deliberate = is_deliberate_reasoning_model(model)
    fast_frontier = is_frontier_fast_model(model)

    if tier == BrainTier.DEEP:
        # Maximale Reasoning-Stärke zuerst (Carbon > Neon > Argon > Hydrogen > 3.8 Flash)
        paid_frontier_boost = 2.0 if (not model.is_free and cap >= 92.0) else 0.0
        return round(min(100.0, cap + paid_frontier_boost), 1)

    if tier == BrainTier.STANDARD:
        # Schnelle Frontier-Intelligenz zuerst (Neon > Carbon > Argon > Hydrogen > 3.8 Flash)
        speed_fit = 2.2 if (fast_frontier and not model.is_free) else (0.6 if fast_frontier else 0.0)
        deliberate_trim = -0.4 if deliberate else 0.0
        cost_nudge = -min(1.2, blended * 0.08)
        return round(min(100.0, cap + speed_fit + deliberate_trim + cost_nudge), 1)

    # Paid FAST: Schnelle Top-Workhorses (Hydrogen / 3.8-Flash / 3.6-Flash / 3.5-Lite) vor langsamen Deep-Modellen
    if deliberate:
        return round(max(20.0, cap - 16.0), 1)
    if not model.is_free and blended > 4.0:
        return round(max(20.0, cap - 10.0), 1)
    sweet_spot = 3.0 if ("hydrogen" in model.id.lower() or "3.8-flash" in model.id.lower()) else 0.0
    cost_nudge = -min(3.0, blended * 0.45)
    return round(min(100.0, cap + sweet_spot + cost_nudge), 1)


def format_model_budget_label(model: AIModelSpec) -> str:
    """Kurze Budget-Einstufung für die AI-Modelle-Tabelle."""
    if not model.is_free:
        return "💳 Paid-Only"
    if estimate_blended_cost_per_1m(model) == 0.0:
        return "🆓 $0 Forever"
    return "🆓 Free Tier"

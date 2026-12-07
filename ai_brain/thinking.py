"""Modell-spezifische Gemini Thinking-Level- & Probe-Konfiguration (Interactions API)."""

from __future__ import annotations

from typing import Any

from ai_brain.enums import BrainTier, MediaKind, ModelProvider
from ai_brain.models import AIModelSpec

# Verifizierte unterstützte thinking_level-Werte pro Gemini-Modellfamilie (Stand Nov/Dez 2026).
# Quelle: Google AI Studio /docs/thinking & /docs/choosing-a-model.
_LEVELS_XHIGH: tuple[str, ...] = ("low", "medium", "high", "xhigh")
_LEVELS_NO_MINIMAL: tuple[str, ...] = ("low", "medium", "high")
_LEVELS_WITH_MINIMAL: tuple[str, ...] = ("minimal", "low", "medium", "high")
_LEVELS_PRO3: tuple[str, ...] = ("low", "high")

_PROBE_THINKING_HEADROOM_TOKENS = 1024
_PROBE_MINIMAL_TOKENS = 64


def get_supported_thinking_levels(model_id: str) -> tuple[str, ...]:
    """Liefert unterstützte `thinking_level`-Stufen für ein Gemini-Modell (leer bei Gemma/Non-Gemini)."""
    low = (model_id or "").strip().lower()
    if not low or "gemma-" in low or "deep-research" in low:
        return ()
    if not low.startswith("gemini-"):
        return ()
    if "gemini-4-neon" in low or "gemini-4-hydrogen" in low:
        return _LEVELS_XHIGH
    if "gemini-4-" in low:
        return _LEVELS_NO_MINIMAL
    if "gemini-3.8" in low or "gemini-3.7" in low or "gemini-3.1-pro" in low:
        return _LEVELS_NO_MINIMAL
    if "gemini-3-pro" in low:
        return _LEVELS_PRO3
    if any(tok in low for tok in ("gemini-3.6", "gemini-3.5", "gemini-3.1-flash", "gemini-3-flash")):
        return _LEVELS_WITH_MINIMAL
    if "gemini-2.5" in low:
        return _LEVELS_NO_MINIMAL
    return _LEVELS_NO_MINIMAL


def resolve_thinking_level(
    model: AIModelSpec,
    tier: BrainTier,
    *,
    allow_paid: bool = False,
    structured: bool = False,
    video: bool = False,
    media_kind: MediaKind | None = None,
    merge: bool = False,
) -> str | None:
    """Bestimmt das optimale `thinking_level` je Modell, Tier, Merge-Pass und Medien-Modus."""
    if model.provider != ModelProvider.GOOGLE_GEMINI or model.is_deep_agent:
        return None
    supported = get_supported_thinking_levels(model.model_id)
    if not supported:
        return None
    low_id = model.model_id.lower()
    is_carbon_or_argon = "carbon" in low_id or "argon" in low_id
    is_media = bool(video or media_kind is not None)

    if merge or (is_media and structured):
        if tier == BrainTier.FAST:
            desired = "minimal"
        elif tier == BrainTier.STANDARD:
            desired = "low"
        else:
            desired = "medium"
    elif tier == BrainTier.FAST:
        desired = "low" if allow_paid else "minimal"
    elif tier == BrainTier.STANDARD:
        if structured:
            desired = "medium"
        elif allow_paid:
            desired = "medium" if is_carbon_or_argon else "high"
        else:
            desired = "medium"
    else:
        if structured:
            desired = "high" if allow_paid else "medium"
        elif allow_paid:
            desired = "xhigh" if "xhigh" in supported else "high"
        else:
            desired = "high"

    if desired in supported:
        return desired
    # Sauberes Mapping auf nächstgelegene unterstützte Stufe
    fallback_order: dict[str, tuple[str, ...]] = {
        "minimal": ("low", "medium", "high"),
        "low": ("minimal", "medium", "high"),
        "medium": ("high", "low"),
        "high": ("medium", "low"),
        "xhigh": ("high", "medium", "low"),
    }
    for cand in fallback_order.get(desired, ()):
        if cand in supported:
            return cand
    return supported[0]


def build_probe_generation_config(model: AIModelSpec) -> dict[str, Any] | None:
    """Erstellt eine modellkompatible, minimal-kostende Probe-Config (verhindert Thinking-Truncation!)."""
    if model.provider != ModelProvider.GOOGLE_GEMINI or model.is_deep_agent:
        return None
    supported = get_supported_thinking_levels(model.model_id)
    if not supported:
        return {"max_output_tokens": _PROBE_MINIMAL_TOKENS}
    if "minimal" in supported:
        return {"max_output_tokens": _PROBE_MINIMAL_TOKENS, "thinking_level": "minimal"}
    return {"max_output_tokens": _PROBE_THINKING_HEADROOM_TOKENS, "thinking_level": "low"}


def build_inference_generation_config(
    model: AIModelSpec,
    tier: BrainTier,
    *,
    allow_paid: bool = False,
    structured: bool = False,
    video: bool = False,
    media_kind: MediaKind | None = None,
    merge: bool = False,
) -> dict[str, Any] | None:
    """Erstellt die optimale `generation_config` für produktive Text-/Ask-/Merge-/Media-Calls."""
    level = resolve_thinking_level(
        model,
        tier,
        allow_paid=allow_paid,
        structured=structured,
        video=video,
        media_kind=media_kind,
        merge=merge,
    )
    return {"thinking_level": level} if level else None


def next_fallback_generation_config(gc: dict[str, Any]) -> dict[str, Any] | None:
    """Liefert die nächste robuste Fallback-Config, falls ein API-Endpunkt ein `thinking_level` ablehnt."""
    level = str(gc.get("thinking_level") or "").strip().lower()
    if not level:
        return None
    updated = dict(gc)
    if level == "minimal":
        updated["thinking_level"] = "low"
        if "max_output_tokens" in updated and int(updated["max_output_tokens"]) < _PROBE_THINKING_HEADROOM_TOKENS:
            updated["max_output_tokens"] = _PROBE_THINKING_HEADROOM_TOKENS
        return updated
    if level == "xhigh":
        updated["thinking_level"] = "high"
        return updated
    updated.pop("thinking_level", None)
    if "max_output_tokens" in updated and int(updated["max_output_tokens"]) < _PROBE_THINKING_HEADROOM_TOKENS:
        updated.pop("max_output_tokens", None)
    return updated

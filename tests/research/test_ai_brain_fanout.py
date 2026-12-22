"""Unit tests for ai_brain.fanout diverse model selection and native grounding tools."""

from __future__ import annotations

from ai_brain.enums import BrainTier, ModelProvider, ProbeStatus
from ai_brain.fanout import build_native_grounding_tools, select_diverse_models
from ai_brain.models import AIModelSpec, BrainSecrets, TierSequenceConfig


def _model(
    mid: str,
    *,
    provider: ModelProvider = ModelProvider.GOOGLE_GEMINI,
    is_free: bool = True,
    api_key_env: str = "GEMINI_API_KEY",
    paid_api_key_env: str = "",
    base_url: str = "",
    supports_google_search: bool = True,
    supports_structured_output: bool = True,
    last_status: ProbeStatus = ProbeStatus.OK,
    enabled: bool = True,
) -> AIModelSpec:
    return AIModelSpec(
        id=mid,
        name=mid,
        provider=provider,
        model_id=mid,
        tier_hint=BrainTier.FREE if is_free else BrainTier.PAID,
        is_free=is_free,
        api_key_env=api_key_env,
        paid_api_key_env=paid_api_key_env,
        base_url=base_url,
        supports_google_search=supports_google_search,
        supports_structured_output=supports_structured_output,
        last_status=last_status,
        enabled=enabled,
    )


def test_select_diverse_models_prefers_distinct_providers() -> None:
    models = [
        _model("gemini-4-hydrogen"),
        _model("gemini-3.8-flash"),
        _model(
            "or/qwen-3-plus",
            provider=ModelProvider.OPENAI_COMPATIBLE,
            api_key_env="OPENROUTER_API_KEY",
            base_url="https://openrouter.ai/api/v1",
            supports_google_search=False,
        ),
        _model(
            "groq/llama-3.3-70b",
            provider=ModelProvider.OPENAI_COMPATIBLE,
            api_key_env="GROQ_API_KEY",
            base_url="https://api.groq.com/openai/v1",
            supports_google_search=False,
        ),
    ]
    seq = TierSequenceConfig(
        tier=BrainTier.FREE,
        model_sequence=["gemini-4-hydrogen", "gemini-3.8-flash", "or/qwen-3-plus", "groq/llama-3.3-70b"],
    )
    secrets = BrainSecrets(
        gemini_api_key="g-key",
        openrouter_api_key="or-key",
        groq_api_key="gr-key",
    )
    selected, mergers, warnings = select_diverse_models(
        models, seq, secrets, tier=BrainTier.FREE, count=3
    )
    selected_ids = [m.id for m, _ in selected]
    assert selected_ids == ["gemini-4-hydrogen", "or/qwen-3-plus", "groq/llama-3.3-70b"]
    assert mergers[0][0].id == "gemini-4-hydrogen"
    assert warnings == []


def test_select_diverse_models_gemini_family_diversity_and_pins() -> None:
    models = [
        _model("gemini-4-hydrogen"),
        _model("gemini-3.8-flash"),
        _model("gemini-3.6-flash"),
        _model("gemma-4-31b-it", supports_google_search=False),
        _model("gemini-3.5-flash-lite"),
    ]
    seq = TierSequenceConfig(
        tier=BrainTier.FREE,
        model_sequence=[
            "gemini-4-hydrogen",
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemma-4-31b-it",
            "gemini-3.5-flash-lite",
        ],
    )
    secrets = BrainSecrets(gemini_api_key="g-key")
    selected, mergers, warnings = select_diverse_models(
        models,
        seq,
        secrets,
        tier=BrainTier.FREE,
        count=3,
        pinned_model_ids=["gemma-4-31b-it", "missing-model"],
        pinned_merger_id="gemini-3.8-flash",
    )
    ids = [m.id for m, _ in selected]
    assert ids[0] == "gemma-4-31b-it"
    assert "gemini-4-hydrogen" in ids
    assert len(ids) == 3
    assert mergers[0][0].id == "gemini-3.8-flash"
    assert any("missing-model" in w for w in warnings)


def test_build_native_grounding_tools_respects_provider_and_maps() -> None:
    gemini = _model("gemini-4-hydrogen", supports_google_search=True)
    gemma = _model("gemma-4-31b-it", supports_google_search=False)
    oai = _model(
        "groq/llama",
        provider=ModelProvider.OPENAI_COMPATIBLE,
        api_key_env="GROQ_API_KEY",
        supports_google_search=True,
    )
    assert build_native_grounding_tools(gemini, prefer_maps=False) == [{"type": "google_search"}]
    assert build_native_grounding_tools(gemini, prefer_maps=True) == [
        {"type": "google_search"},
        {"type": "google_maps"},
    ]
    assert build_native_grounding_tools(gemma, prefer_maps=True) is None
    assert build_native_grounding_tools(oai, prefer_maps=True) is None

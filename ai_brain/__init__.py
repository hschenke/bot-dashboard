"""AI-Brain – Zentrales Framework für kostenfreie Modelle, Web-Tools & Tier-Sequenzen."""

from ai_brain.access import ALLOWED_CLIENT_APPS, FLEET_CLIENT_ID, FleetAccessStatus
from ai_brain.brain import AIWebsearchBrain, PipelineSummary
from ai_brain.connection import (
    CONNECTION_KEY_ENV,
    BrainConnectionConfig,
    decode_connection_key,
    encode_connection_key,
    is_brain_configured,
)
from ai_brain.discovery import DiscoverySummary, is_preview_or_experimental_model
from ai_brain.enums import BrainTier, ModelProvider, ProbeStatus, ToolCategory
from ai_brain.exceptions import (
    BrainAuthError,
    BrainError,
    BrainProviderError,
    BrainSSRFError,
    BrainStorageError,
    BrainValidationError,
)
from ai_brain.models import (
    AIModelSpec,
    AppBrainPolicy,
    BasicCheckItem,
    BasicCheckReport,
    BenchmarkEntry,
    BenchmarkReport,
    BrainAccessLogEntry,
    BrainCitation,
    BrainConfigSnapshot,
    BrainFetchedPage,
    BrainGenerationResult,
    BrainSearchResult,
    BrainSecrets,
    SecretStatusEntry,
    TierSequenceConfig,
    ToolSpec,
    default_app_policy,
    derive_tier_key_envs,
)
from ai_brain.pricing import (
    compute_cost_score,
    compute_paid_power_score,
    compute_paid_value_score,
    compute_value_score,
    estimate_blended_cost_per_1m,
    estimate_model_capability,
    format_model_budget_label,
    infer_model_is_free,
)
from ai_brain.quotas import (
    QuotaSnapshot,
    evaluate_model_quota,
    evaluate_tool_quota,
    format_quota_label,
    is_geo_or_maps_query,
    is_quota_limited_tool,
)
from ai_brain.storage import (
    ACCESS_LOG_RETENTION_DAYS,
    BrainDashboardState,
    BrainRepository,
    create_brain_repository,
)
from ai_brain.thinking import (
    build_inference_generation_config,
    build_probe_generation_config,
    get_supported_thinking_levels,
    resolve_thinking_level,
)
from ai_brain.unblock import UnblockSummary

__version__ = "0.26.0"

connect = AIWebsearchBrain.connect
is_configured = is_brain_configured

__all__ = [
    "ACCESS_LOG_RETENTION_DAYS",
    "AIModelSpec",
    "ALLOWED_CLIENT_APPS",
    "AppBrainPolicy",
    "BasicCheckItem",
    "BasicCheckReport",
    "BenchmarkEntry",
    "BenchmarkReport",
    "BrainAccessLogEntry",
    "BrainAuthError",
    "BrainCitation",
    "BrainConfigSnapshot",
    "BrainConnectionConfig",
    "BrainDashboardState",
    "BrainError",
    "BrainFetchedPage",
    "BrainGenerationResult",
    "BrainProviderError",
    "BrainRepository",
    "BrainSSRFError",
    "BrainSearchResult",
    "BrainSecrets",
    "BrainStorageError",
    "BrainTier",
    "BrainValidationError",
    "CONNECTION_KEY_ENV",
    "DiscoverySummary",
    "FLEET_CLIENT_ID",
    "FleetAccessStatus",
    "AIWebsearchBrain",
    "ModelProvider",
    "PipelineSummary",
    "ProbeStatus",
    "QuotaSnapshot",
    "SecretStatusEntry",
    "TierSequenceConfig",
    "ToolCategory",
    "ToolSpec",
    "UnblockSummary",
    "__version__",
    "build_inference_generation_config",
    "build_probe_generation_config",
    "compute_cost_score",
    "compute_paid_power_score",
    "compute_paid_value_score",
    "compute_value_score",
    "connect",
    "create_brain_repository",
    "decode_connection_key",
    "default_app_policy",
    "derive_tier_key_envs",
    "encode_connection_key",
    "estimate_blended_cost_per_1m",
    "estimate_model_capability",
    "evaluate_model_quota",
    "evaluate_tool_quota",
    "format_model_budget_label",
    "format_quota_label",
    "get_supported_thinking_levels",
    "infer_model_is_free",
    "is_brain_configured",
    "is_configured",
    "is_geo_or_maps_query",
    "is_preview_or_experimental_model",
    "is_quota_limited_tool",
    "resolve_thinking_level",
]

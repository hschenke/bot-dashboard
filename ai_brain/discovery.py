"""Automatische Modell- & Tool-Erkennung (Gemini API, OpenRouter/Groq/DeepSeek, Builtins & Manifest)."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from google import genai

from ai_brain.benchmark import BrainBenchmarkRunner
from ai_brain.capability import estimate_model_capability, infer_model_tier
from ai_brain.catalog import build_default_models, build_default_tools
from ai_brain.enums import BrainTier, ModelProvider, ProbeStatus, ToolCategory
from ai_brain.exceptions import BrainValidationError
from ai_brain.llm_runner import UnifiedLLMRunner
from ai_brain.models import AIModelSpec, BrainSecrets, ToolSpec
from ai_brain.optimizer import optimize_tier_sequences
from ai_brain.pricing import exceeds_query_cost_limit, infer_model_is_free
from ai_brain.quotas import is_quota_limited_tool, select_grounding_model
from ai_brain.security import validate_identifier
from ai_brain.storage import BrainRepository
from ai_brain.tools.http_utils import API_HEADERS, safe_http_request

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]

_GEMINI_SKIP_PARTS = (
    "embedding",
    "imagen",
    "veo",
    "aqa",
    "tts",
    "audio",
    "robotics",
    "gemini-1.",
    "gemini-2.0",
    "gemini-pro",
    "-live",
    "image",
    "computer-use",
    "customtools",
    "thinking-exp",
    "cyber-permissive",
    "transcribe",
    "translate",
    "gemini-omni",
    "gemini-decision",
    "deep-research",
)
_GEMINI_DEPRECATED_EXACT = frozenset(
    {
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-3.5-flash",
        "gemini-3.7-flash",
    }
)
_GEMINI_TEXT_SERIES_RE = re.compile(
    r"^(?:gemini-(?:2\.5|3(?:\.[0-9]+)?|4(?:\.[0-9]+)?|5(?:\.[0-9]+)?|[3-9]-)|gemma-(?:3|4)|learnlm)",
    re.IGNORECASE,
)
_PREVIEW_MARKERS = (
    "preview",
    "-exp",
    "_exp",
    "(exp)",
    "experimental",
    "-alpha",
    "-beta",
    "(beta)",
    "[rerouted]",
    "rerouted",
    "deprecated",
)
_VERSION_RE = re.compile(r"(?:gemini|gemma)-(\d+)(?:\.(\d+))?")
_DATED_CLONE_RE = re.compile(r"-(?:00[1-9]|202\d|\d{2}-\d{2,4})$")
_DISALLOWED_ID_CHARS_RE = re.compile(r"[^a-z0-9_./-]+")


def _build_safe_discovered_id(prefix: str, raw_model_id: str, label: str) -> str | None:
    """Normalisiert erkannte Modell-IDs auf die Whitelist und überspringt fehlerhafte Einträge."""
    cleaned = _DISALLOWED_ID_CHARS_RE.sub("-", (raw_model_id or "").strip().lower().replace(":", "-"))
    segments: list[str] = []
    for part in cleaned.split("/"):
        seg = part.strip("-.")
        while ".." in seg:
            seg = seg.replace("..", ".")
        seg = seg.strip("-.")
        if seg:
            segments.append(seg)
    normalized = "/".join(segments)
    if not normalized:
        logger.debug("Überspringe ungültige %s '%s': leer nach Bereinigung.", label, raw_model_id)
        return None
    candidate = f"{prefix}{normalized}"[:94].rstrip("-.")
    try:
        return validate_identifier(candidate, label)
    except BrainValidationError as exc:
        logger.debug("Überspringe ungültige %s '%s': %s", label, raw_model_id, exc)
        return None


def is_preview_or_experimental_model(model_id: str, display_name: str = "") -> bool:
    """Erkennt sämtliche Preview-, Experimental-, Alpha-, Beta- und veralteten Modelle strikt."""
    clean_id = (model_id or "").strip().lower()
    name_low = (display_name or "").strip().lower()
    low = f"{clean_id} {name_low}"
    return any(tok in low for tok in _PREVIEW_MARKERS) or clean_id.endswith("-exp")


def _rank_gemini_candidate(spec: AIModelSpec) -> tuple[int, int, int, int, int, str]:
    low = spec.model_id.lower()
    m = _VERSION_RE.search(low)
    major = int(m.group(1)) if m else 0
    minor = int(m.group(2)) if (m and m.group(2)) else (
        9 if "carbon" in low else (8 if "neon" in low else (7 if "argon" in low else (5 if "hydrogen" in low else 0)))
    )
    is_ga = 0 if is_preview_or_experimental_model(spec.model_id, spec.name) else 1
    is_alias = 0 if _DATED_CLONE_RE.search(low) else 1
    is_gemini_family = 1 if low.startswith("gemini-") else 0
    return (is_ga, is_gemini_family, major, minor, is_alias, spec.id)


@dataclass(frozen=True)
class DiscoverySummary:
    """Ergebnis eines automatischen Katalog-Syncs."""

    added_models: list[str] = field(default_factory=list)
    added_tools: list[str] = field(default_factory=list)
    recovered_models: list[str] = field(default_factory=list)
    rechecked_models: int = 0
    checked_sources: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    skipped_excluded: list[str] = field(default_factory=list)
    skipped_unhealthy: list[str] = field(default_factory=list)
    skipped_previews: list[str] = field(default_factory=list)
    skipped_too_expensive: list[str] = field(default_factory=list)
    existing_previews_count: int = 0


def _guess_gemini_tier(model_id: str) -> tuple[BrainTier, bool]:
    is_deep = "deep-research" in model_id.lower()
    return infer_model_tier(model_id, is_deep_agent=is_deep), is_deep


def _sync_new_builtins(
    repo: BrainRepository,
    secrets: BrainSecrets,
    excluded_models: set[str],
    excluded_tools: set[str],
    *,
    retry_model_ids: set[str] | None = None,
    max_cost_per_query_usd: float | None = None,
    skipped_too_expensive: list[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    raw_meta = repo.get_meta("known_builtin_ids", "{}")
    try:
        known = json.loads(raw_meta)
    except json.JSONDecodeError:
        known = {}
    known_models = set(known.get("models", []))
    known_tools = set(known.get("tools", []))
    existing_models = {m.id for m in repo.list_models()}
    existing_tools = {t.id for t in repo.list_tools()}
    retry_set = retry_model_ids or set()

    added_m: list[str] = []
    skipped: list[str] = []
    for m in build_default_models():
        if exceeds_query_cost_limit(m, max_cost_per_query_usd):
            if skipped_too_expensive is not None:
                skipped_too_expensive.append(m.id)
            continue
        if m.id in excluded_models:
            if m.id not in retry_set:
                skipped.append(m.id)
        elif m.id not in known_models and m.id not in existing_models:
            repo.upsert_model(m)
            added_m.append(m.id)
        known_models.add(m.id)

    added_t: list[str] = []
    for t in build_default_tools():
        if t.id in excluded_tools:
            skipped.append(t.id)
        elif t.id not in known_tools and t.id not in existing_tools:
            to_save = t
            if t.requires_api_key and t.api_key_env and not secrets.has_tool_key(t, allow_paid=False):
                to_save = t.model_copy(
                    update={"last_status": ProbeStatus.AUTH_MISSING, "last_error": f"Key {t.api_key_env} fehlt."}
                )
            repo.upsert_tool(to_save)
            added_t.append(t.id)
        known_tools.add(t.id)

    repo.set_meta(
        "known_builtin_ids",
        json.dumps({"models": sorted(known_models), "tools": sorted(known_tools)}),
    )
    return added_m, added_t, skipped


def _discover_gemini_models(client: genai.Client) -> tuple[list[AIModelSpec], list[str]]:
    discovered: list[AIModelSpec] = []
    skipped_previews: list[str] = []
    for raw in client.models.list():
        raw_name = str(getattr(raw, "name", "") or "").strip()
        model_id = raw_name.removeprefix("models/").strip()
        low = model_id.lower()
        if not low or low in _GEMINI_DEPRECATED_EXACT or any(skip in low for skip in _GEMINI_SKIP_PARTS):
            continue
        if not _GEMINI_TEXT_SERIES_RE.match(low):
            continue
        actions = [str(a) for a in (getattr(raw, "supported_actions", None) or [])]
        if actions and not any(act in actions for act in ("generateContent", "streamGenerateContent")) and "deep-research" not in low:
            continue
        display = str(getattr(raw, "display_name", "") or model_id).strip()[:120]
        if is_preview_or_experimental_model(model_id, display):
            skipped_previews.append(model_id)
            continue
        tier, is_deep = _guess_gemini_tier(model_id)
        prov = ModelProvider.GEMINI_DEEP_AGENT if is_deep else ModelProvider.GOOGLE_GEMINI
        is_free_flag = infer_model_is_free(model_id, display, provider=prov)
        is_gemma = low.startswith("gemma-")
        safe_id = _build_safe_discovered_id("", model_id, "Modell-ID")
        if not safe_id:
            continue
        discovered.append(
            AIModelSpec(
                id=safe_id,
                name=display,
                provider=prov,
                model_id=model_id,
                tier_hint=tier,
                is_free=is_free_flag,
                free_quota_period="unlimited" if is_free_flag else "none",
                paid_api_key_env="GEMINI_PAID_API_KEY",
                supports_structured_output=not is_deep,
                supports_google_search=(not is_deep and not is_gemma),
                supports_url_context=(not is_deep and not is_gemma),
                is_deep_agent=is_deep,
                max_rpm=4 if is_deep else (60 if not is_free_flag else 15),
                input_cost_per_1m=0.0 if is_gemma else None,
                output_cost_per_1m=0.0 if is_gemma else None,
                source="auto_discovered",
                origin_apps=["gemini-api-discovery"],
                notes="Automatisch über Gemini API (`models.list`) erkannt.",
            )
        )
    discovered.sort(key=_rank_gemini_candidate, reverse=True)
    return discovered[:32], skipped_previews


_DATA_ARRAY_START_RE = re.compile(r'"data"\s*:\s*\[')


def _parse_data_entries_resilient(body: bytes) -> list[dict[str, Any]]:
    """Liest `{"data": [...]}` und rettet alle vollständigen Einträge, falls `max_bytes` das JSON am Ende abschneidet."""
    text = body.decode("utf-8", errors="replace")
    try:
        payload = json.loads(text)
        raw_items = payload.get("data", []) if isinstance(payload, dict) else []
        return [item for item in raw_items if isinstance(item, dict)]
    except json.JSONDecodeError:
        pass
    match = _DATA_ARRAY_START_RE.search(text)
    if not match:
        return []
    decoder = json.JSONDecoder()
    idx = match.end()
    total_len = len(text)
    items: list[dict[str, Any]] = []
    while idx < total_len:
        while idx < total_len and text[idx] in " \t\r\n,":
            idx += 1
        if idx >= total_len or text[idx] == "]":
            break
        try:
            obj, next_idx = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            break
        if isinstance(obj, dict):
            items.append(obj)
        idx = next_idx
    return items


def _discover_groq_models(api_key: str) -> list[AIModelSpec]:
    status, _, _, body = safe_http_request(
        "GET",
        "https://api.groq.com/openai/v1/models",
        headers={**API_HEADERS, "Authorization": f"Bearer {api_key}"},
        timeout_seconds=8.0,
        max_bytes=1_000_000,
    )
    if status != 200 or not body:
        return []
    items = _parse_data_entries_resilient(body)
    specs: list[AIModelSpec] = []
    for entry in items:
        mid = str(entry.get("id") or "").strip()
        if not mid or any(bad in mid.lower() for bad in ("whisper", "guard", "tts")):
            continue
        tier = infer_model_tier(mid)
        safe_id = _build_safe_discovered_id("groq/", mid, "Groq-Modell-ID")
        if not safe_id:
            continue
        specs.append(
            AIModelSpec(
                id=safe_id,
                name=f"Groq: {mid}"[:120],
                provider=ModelProvider.OPENAI_COMPATIBLE,
                model_id=mid,
                tier_hint=tier,
                api_key_env="GROQ_API_KEY",
                paid_api_key_env="GROQ_PAID_API_KEY",
                base_url="https://api.groq.com/openai/v1",
                supports_google_search=False,
                supports_url_context=False,
                max_rpm=25,
                source="auto_discovered",
                origin_apps=["groq-discovery"],
                notes="Kostenfreier Groq-OpenAI-Compat-Endpunkt.",
            )
        )
    specs.sort(key=lambda m: (estimate_model_capability(m), m.id), reverse=True)
    return specs[:24]


def _parse_openrouter_per_1m(raw_val: object) -> float:
    try:
        return round(max(0.0, float(raw_val or 0.0) * 1_000_000.0), 4)
    except (TypeError, ValueError):
        return 0.0


def _discover_openrouter_free_models(api_key: str) -> list[AIModelSpec]:
    status, _, _, body = safe_http_request(
        "GET",
        "https://openrouter.ai/api/v1/models",
        headers={**API_HEADERS, "Authorization": f"Bearer {api_key}"},
        timeout_seconds=12.0,
        max_bytes=5_000_000,
    )
    if status != 200 or not body:
        return []
    specs: list[AIModelSpec] = []
    for entry in _parse_data_entries_resilient(body):
        mid = str(entry.get("id") or "").strip()
        pricing = entry.get("pricing") or {}
        is_zero = str(pricing.get("prompt", "")) == "0" and str(pricing.get("completion", "")) == "0"
        if not (mid.endswith(":free") or is_zero):
            continue
        safe_id = _build_safe_discovered_id("or/", mid, "OpenRouter-ID")
        if not safe_id:
            continue
        specs.append(
            AIModelSpec(
                id=safe_id,
                name=f"OpenRouter Free: {str(entry.get('name') or mid)[:95]}",
                provider=ModelProvider.OPENAI_COMPATIBLE,
                model_id=mid,
                tier_hint=infer_model_tier(mid),
                api_key_env="OPENROUTER_API_KEY",
                paid_api_key_env="OPENROUTER_PAID_API_KEY",
                base_url="https://openrouter.ai/api/v1",
                supports_google_search=False,
                supports_url_context=False,
                max_rpm=15,
                source="auto_discovered",
                origin_apps=["openrouter-discovery"],
                notes="Automatisch erkanntes `:free`-Modell über OpenRouter.",
                input_cost_per_1m=_parse_openrouter_per_1m(pricing.get("prompt")),
                output_cost_per_1m=_parse_openrouter_per_1m(pricing.get("completion")),
            )
        )
    specs.sort(key=lambda m: (estimate_model_capability(m), m.id), reverse=True)
    return specs[:24]


def _discover_openrouter_paid_models(api_key: str) -> list[AIModelSpec]:
    """Erkennt kuratierte Top-Frontier-Paid-Modelle über OpenRouter (nur bei Paid-Opt-In)."""
    status, _, _, body = safe_http_request(
        "GET",
        "https://openrouter.ai/api/v1/models",
        headers={**API_HEADERS, "Authorization": f"Bearer {api_key}"},
        timeout_seconds=12.0,
        max_bytes=5_000_000,
    )
    if status != 200 or not body:
        return []
    frontier_prefixes = ("anthropic/claude-", "openai/gpt-5", "openai/o3", "deepseek/deepseek-r1")
    specs: list[AIModelSpec] = []
    for entry in _parse_data_entries_resilient(body):
        mid = str(entry.get("id") or "").strip()
        low = mid.lower()
        if not low or low.endswith(":free") or not low.startswith(frontier_prefixes):
            continue
        display = str(entry.get("name") or mid).strip()
        if is_preview_or_experimental_model(mid, display):
            continue
        pricing = entry.get("pricing") or {}
        in_cost = _parse_openrouter_per_1m(pricing.get("prompt"))
        out_cost = _parse_openrouter_per_1m(pricing.get("completion"))
        if in_cost <= 0.0 and out_cost <= 0.0:
            continue
        safe_id = _build_safe_discovered_id("or/", mid, "OpenRouter-Paid-ID")
        if not safe_id:
            continue
        spec = AIModelSpec(
            id=safe_id,
            name=f"OpenRouter: {display[:100]}",
            provider=ModelProvider.OPENAI_COMPATIBLE,
            model_id=mid,
            tier_hint=infer_model_tier(mid),
            is_free=False,
            free_quota_period="none",
            api_key_env="OPENROUTER_API_KEY",
            paid_api_key_env="OPENROUTER_PAID_API_KEY",
            base_url="https://openrouter.ai/api/v1",
            supports_google_search=False,
            supports_url_context=False,
            max_rpm=45,
            source="auto_discovered",
            origin_apps=["openrouter-paid-discovery"],
            notes="Paid Frontier-Modell über OpenRouter (`allow_paid=True`).",
            input_cost_per_1m=in_cost,
            output_cost_per_1m=out_cost,
        )
        if estimate_model_capability(spec) >= 88.0:
            specs.append(spec)
    specs.sort(key=lambda m: (estimate_model_capability(m), -(m.input_cost_per_1m or 0.0)), reverse=True)
    return specs[:6]


_DEEPSEEK_SKIP_PARTS = ("embedding", "tts", "whisper", "audio", "image")


def _build_deepseek_model_spec(mid: str) -> AIModelSpec | None:
    """Builds a Paid-Only AIModelSpec for a direct DeepSeek API model."""
    clean_mid = (mid or "").strip()
    low = clean_mid.lower()
    if not clean_mid or any(skip in low for skip in _DEEPSEEK_SKIP_PARTS):
        return None
    if is_preview_or_experimental_model(clean_mid):
        return None
    safe_id = _build_safe_discovered_id("deepseek/", clean_mid, "DeepSeek-Modell-ID")
    if not safe_id:
        return None
    return AIModelSpec(
        id=safe_id,
        name=f"DeepSeek: {clean_mid}"[:120],
        provider=ModelProvider.OPENAI_COMPATIBLE,
        model_id=clean_mid,
        tier_hint=BrainTier.PAID,
        is_free=False,
        free_quota_period="none",
        requires_api_key=True,
        api_key_env="DEEPSEEK_PAID_API_KEY",
        paid_api_key_env="DEEPSEEK_PAID_API_KEY",
        base_url="https://api.deepseek.com/v1",
        supports_structured_output=True,
        supports_google_search=False,
        supports_url_context=False,
        max_rpm=60,
        source="auto_discovered",
        origin_apps=["deepseek-paid-discovery"],
        notes="Paid-Modell über DeepSeek API (`allow_paid=True`).",
    )


def _discover_deepseek_models(api_key: str) -> list[AIModelSpec]:
    """Discovers available Paid-Only models from the official DeepSeek API."""
    status, _, _, body = safe_http_request(
        "GET",
        "https://api.deepseek.com/v1/models",
        headers={**API_HEADERS, "Authorization": f"Bearer {api_key}"},
        timeout_seconds=10.0,
        max_bytes=1_000_000,
    )
    if status != 200 or not body:
        return []
    specs: list[AIModelSpec] = []
    for entry in _parse_data_entries_resilient(body):
        spec = _build_deepseek_model_spec(str(entry.get("id") or ""))
        if spec is not None:
            specs.append(spec)
    specs.sort(key=lambda m: (estimate_model_capability(m), m.id), reverse=True)
    return specs[:12]


def _sync_remote_manifest(
    repo: BrainRepository,
    manifest_url: str,
    excluded_tools: set[str],
    skipped_excluded: list[str],
) -> tuple[list[AIModelSpec], list[str]]:
    status, _, _, body = safe_http_request("GET", manifest_url, headers=API_HEADERS, timeout_seconds=6.0, max_bytes=300_000)
    if status != 200 or not body:
        return [], []
    data: dict[str, Any] = json.loads(body.decode("utf-8", errors="replace"))
    existing_t = {t.id for t in repo.list_tools()}
    candidate_models = [
        AIModelSpec.model_validate(raw_m).model_copy(update={"source": "auto_discovered"})
        for raw_m in data.get("models", [])
    ]
    added_t: list[str] = []
    for raw_t in data.get("tools", []):
        spec_t = ToolSpec.model_validate(raw_t).model_copy(update={"source": "auto_discovered"})
        if spec_t.id in excluded_tools:
            skipped_excluded.append(spec_t.id)
        elif spec_t.id not in existing_t:
            repo.upsert_tool(spec_t)
            existing_t.add(spec_t.id)
            added_t.append(spec_t.id)
    return candidate_models, added_t


def _probe_candidate_models(
    candidates: list[AIModelSpec],
    bench: BrainBenchmarkRunner,
    *,
    usage_state: dict[str, Any] | None = None,
    include_paid: bool = False,
    on_progress: ProgressCallback | None = None,
) -> list[tuple[AIModelSpec, ProbeStatus]]:
    if not candidates:
        return []
    parallel_items = [
        m for m in candidates if m.provider == ModelProvider.OPENAI_COMPATIBLE or (include_paid and not m.is_free)
    ]
    parallel_ids = {m.id for m in parallel_items}
    paced_items = [m for m in candidates if m.id not in parallel_ids]
    results: list[tuple[AIModelSpec, ProbeStatus]] = []
    total = len(candidates)
    done = 0

    def _probe_one(m: AIModelSpec) -> tuple[AIModelSpec, Any]:
        # Discover schützt vor unnötigen Paid-Probes; Paid-Only-Modelle werden im anschließenden Benchmark geprüft.
        if not m.is_free:
            return m, None
        return bench.probe_model(m, usage_state=usage_state, include_paid=False)

    if parallel_items:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for probed, entry in pool.map(_probe_one, parallel_items):
                done += 1
                if entry is None:
                    results.append((probed, ProbeStatus.UNTESTED))
                    continue
                if on_progress:
                    on_progress(0.55 + 0.40 * (done / total), f"Prüfe neues Modell ({done}/{total}): `{probed.id}`...")
                results.append((probed, entry.status))
    for spec in paced_items:
        done += 1
        if not spec.is_free:
            results.append((spec, ProbeStatus.UNTESTED))
            continue
        if on_progress:
            on_progress(0.55 + 0.40 * (done / total), f"Prüfe neues Gemini-Modell ({done}/{total}): `{spec.id}`...")
        probed, entry = _probe_one(spec)
        if entry is None:
            results.append((probed, ProbeStatus.UNTESTED))
        else:
            results.append((probed, entry.status))
    return results


def _recheck_unhealthy_existing(
    repo: BrainRepository,
    secrets: BrainSecrets,
    bench: BrainBenchmarkRunner,
    *,
    usage_state: dict[str, Any] | None = None,
    include_paid: bool = False,
    include_quota_tools: bool = False,
    on_progress: ProgressCallback | None = None,
) -> tuple[list[str], int, bool]:
    targets = [
        m
        for m in repo.list_models(enabled_only=True)
        if m.last_status in {ProbeStatus.QUOTA_LIMITED, ProbeStatus.ERROR}
        and (m.is_free and secrets.has_model_key(m, allow_paid=False))
        and not is_preview_or_experimental_model(m.model_id, m.name)
    ]
    recovered: list[str] = []
    quota_recovered = False
    for idx, model in enumerate(targets, start=1):
        if on_progress:
            on_progress(
                0.08 + 0.12 * (idx / len(targets)),
                f"Prüfe bisher limitiertes Modell ({idx}/{len(targets)}): `{model.id}`...",
            )
        was_quota = model.last_status == ProbeStatus.QUOTA_LIMITED
        use_paid = bool(include_paid and not model.is_free)
        probed, entry = bench.probe_model(model, usage_state=usage_state, include_paid=use_paid)
        repo.upsert_model(probed)
        if entry.status == ProbeStatus.OK:
            recovered.append(probed.id)
            if was_quota:
                quota_recovered = True

    ai_tools = [
        t
        for t in repo.list_tools(enabled_only=True)
        if t.category == ToolCategory.AI_GROUNDING
        and t.last_status in {ProbeStatus.QUOTA_LIMITED, ProbeStatus.ERROR}
        and secrets.has_tool_key(t, allow_paid=False)
        and (include_quota_tools or not is_quota_limited_tool(t))
    ]
    if ai_tools:
        healthy_models = repo.list_models(enabled_only=True)
        for tool in ai_tools:
            grounding_model = select_grounding_model(
                healthy_models,
                secrets,
                executor_type=tool.executor_type,
                allow_paid=False,
            )
            if grounding_model is None:
                continue
            was_quota = tool.last_status == ProbeStatus.QUOTA_LIMITED
            probed_t, entry_t = bench.probe_tool(
                tool,
                grounding_model=grounding_model,
                usage_state=usage_state,
                include_paid=False,
                include_quota_tools=include_quota_tools,
            )
            repo.upsert_tool(probed_t)
            if was_quota and entry_t.status == ProbeStatus.OK:
                quota_recovered = True
    return recovered, len(targets), quota_recovered


def _resolve_retry_model_ids(
    excluded_models: set[str],
    excluded_reasons: dict[str, str],
    *,
    quota_recovered: bool,
    include_paid: bool = False,
) -> set[str]:
    retry: set[str] = set()
    if quota_recovered:
        retry.update(
            mid
            for mid in excluded_models
            if excluded_reasons.get(mid, "legacy") in {"quota_limited", "legacy"}
        )
    if include_paid:
        # Bei Paid-Opt-In vormals fehlgeschlagene Paid-Only-Modelle (nicht manuell gelöschte oder dauerhaft abgeschaltete/"retired") erneut zulassen
        retry.update(
            mid
            for mid in excluded_models
            if excluded_reasons.get(mid, "") in {"quota_limited", "error", "legacy", "too_expensive"}
            and not infer_model_is_free(mid)
        )
    return retry


def _persist_discovered_candidates(
    repo: BrainRepository,
    candidates: list[AIModelSpec],
    bench: BrainBenchmarkRunner,
    *,
    verify_discovered: bool,
    usage_state: dict[str, Any] | None = None,
    include_paid: bool = False,
    on_progress: ProgressCallback | None = None,
) -> tuple[list[str], list[str]]:
    if not candidates:
        return [], []
    added: list[str] = []
    unhealthy: list[str] = []
    unhealthy_reasons: dict[str, str] = {}
    if not verify_discovered:
        for spec in candidates:
            repo.upsert_model(spec)
            repo.remove_excluded_id(model_id=spec.id)
            added.append(spec.id)
        return added, unhealthy

    for probed, status in _probe_candidate_models(
        candidates, bench, usage_state=usage_state, include_paid=include_paid, on_progress=on_progress
    ):
        if status in {ProbeStatus.ERROR, ProbeStatus.QUOTA_LIMITED}:
            unhealthy.append(probed.id)
            unhealthy_reasons[probed.id] = (
                "quota_limited" if status == ProbeStatus.QUOTA_LIMITED else "error"
            )
            continue
        repo.upsert_model(probed)
        repo.remove_excluded_id(model_id=probed.id)
        added.append(probed.id)
    if unhealthy:
        repo.add_excluded_ids(model_ids=unhealthy, model_reasons=unhealthy_reasons)
    return added, unhealthy


def auto_sync_catalog(
    repo: BrainRepository,
    secrets: BrainSecrets,
    *,
    genai_client: genai.Client | None = None,
    manifest_url: str = "",
    runner: UnifiedLLMRunner | None = None,
    verify_discovered: bool = True,
    include_paid: bool = False,
    include_quota_tools: bool = False,
    max_cost_per_query_usd: float | None = None,
    on_progress: ProgressCallback | None = None,
) -> DiscoverySummary:
    """Erkennt neue/reaktivierte stabile Free- & Paid-Modelle sowie Tools (ohne Previews)."""
    from ai_brain.tools.searxng import build_searxng_tool, discover_verified_searxng_pool

    probe_runner = runner or UnifiedLLMRunner(secrets, genai_client=genai_client)
    bench = BrainBenchmarkRunner(repo, secrets, probe_runner)
    usage_state = repo.load_usage_quotas()

    recovered_models: list[str] = []
    rechecked_models = 0
    quota_recovered = False
    if verify_discovered:
        recovered_models, rechecked_models, quota_recovered = _recheck_unhealthy_existing(
            repo,
            secrets,
            bench,
            usage_state=usage_state,
            include_paid=include_paid,
            include_quota_tools=include_quota_tools,
            on_progress=on_progress,
        )

    if on_progress:
        on_progress(0.22, "Gleiche Standardkatalog-Erweiterungen (Builtins) ab...")
    excluded_models, excluded_tools = repo.list_excluded_ids()
    excluded_m_reasons, _ = repo.list_excluded_reasons()
    retry_ids = _resolve_retry_model_ids(
        excluded_models,
        excluded_m_reasons,
        quota_recovered=quota_recovered,
        include_paid=include_paid,
    )
    skipped_too_expensive: list[str] = []
    added_models, added_tools, skipped_excluded = _sync_new_builtins(
        repo,
        secrets,
        excluded_models,
        excluded_tools,
        retry_model_ids=retry_ids,
        max_cost_per_query_usd=max_cost_per_query_usd,
        skipped_too_expensive=skipped_too_expensive,
    )
    sources = ["builtins"]
    warnings: list[str] = []
    skipped_previews: list[str] = []

    if "searxng_public" not in excluded_tools:
        sources.append("searx.space")
        existing_searx = repo.get_tool("searxng_public")
        if existing_searx is None or (existing_searx.last_status != ProbeStatus.OK and existing_searx.source != "custom"):
            if on_progress:
                on_progress(0.28, "Prüfe öffentliche SearXNG-Instanzen (searx.space + Fallback-Pool)...")
            try:
                verified_pool = discover_verified_searxng_pool(max_verify=10, max_keep=4, http_request_fn=safe_http_request)
                if verified_pool:
                    searx_spec = build_searxng_tool(verified_pool).model_copy(
                        update={"last_status": ProbeStatus.OK, "quality_score": 82.0, "reliability_score": 100.0}
                    )
                    repo.upsert_tool(searx_spec)
                    if existing_searx is None:
                        added_tools.append("searxng_public")
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"searx.space Discovery: {exc}")

    existing_ids = {m.id for m in repo.list_models()}
    candidates: list[AIModelSpec] = []
    seen_candidates: set[str] = set()

    def _collect(items: list[AIModelSpec], limit: int = 12) -> None:
        collected_here = 0
        for spec in items:
            if spec.id in existing_ids or spec.id in seen_candidates:
                continue
            seen_candidates.add(spec.id)
            if is_preview_or_experimental_model(spec.model_id, spec.name):
                skipped_previews.append(spec.id)
                continue
            if exceeds_query_cost_limit(spec, max_cost_per_query_usd):
                skipped_too_expensive.append(spec.id)
                continue
            if spec.id in excluded_models and spec.id not in retry_ids:
                skipped_excluded.append(spec.id)
                continue
            candidates.append(spec)
            collected_here += 1
            if limit > 0 and collected_here >= limit:
                break

    gem_key = secrets.resolve_any_gemini_key()
    if genai_client is not None or gem_key:
        sources.append("gemini-models")
        if on_progress:
            on_progress(0.36, "Frage aktuelle Gemini-Modelle über `models.list()` ab...")
        try:
            client = genai_client or genai.Client(api_key=gem_key)
            gem_found, gem_previews = _discover_gemini_models(client)
            for pid in gem_previews:
                if pid not in existing_ids and pid not in skipped_previews:
                    skipped_previews.append(pid)
            _collect(gem_found, limit=24)
        except Exception as exc:
            warnings.append(f"Gemini Auto-Discovery: {exc}")

    if retry_ids:
        retry_builtins = [
            m
            for m in build_default_models()
            if m.id in retry_ids
            and m.id not in existing_ids
            and (
                not verify_discovered
                or genai_client is not None
                or secrets.has_model_key(m, allow_paid=not m.is_free)
            )
        ]
        _collect(retry_builtins, limit=0)

    groq_key = secrets.resolve_key("GROQ_API_KEY") or secrets.resolve_key("GROQ_PAID_API_KEY")
    if groq_key:
        sources.append("groq-models")
        if on_progress:
            on_progress(0.44, "Frage kostenfreie Groq-Modelle ab...")
        try:
            _collect(_discover_groq_models(groq_key), limit=8)
        except Exception as exc:
            warnings.append(f"Groq Auto-Discovery: {exc}")

    or_key = secrets.resolve_key("OPENROUTER_API_KEY") or secrets.resolve_key("OPENROUTER_PAID_API_KEY")
    if or_key:
        sources.append("openrouter-free")
        if on_progress:
            on_progress(0.49, "Frage OpenRouter `:free`-Modelle ab...")
        try:
            _collect(_discover_openrouter_free_models(or_key), limit=8)
        except Exception as exc:
            warnings.append(f"OpenRouter Auto-Discovery: {exc}")

    or_paid_key = secrets.resolve_key("OPENROUTER_PAID_API_KEY")
    if include_paid and or_paid_key:
        sources.append("openrouter-paid")
        if on_progress:
            on_progress(0.52, "Frage OpenRouter Paid-Frontier-Modelle ab...")
        try:
            _collect(_discover_openrouter_paid_models(or_paid_key), limit=6)
        except Exception as exc:
            warnings.append(f"OpenRouter Paid-Discovery: {exc}")

    ds_paid_key = secrets.resolve_key("DEEPSEEK_PAID_API_KEY")
    if include_paid and ds_paid_key:
        sources.append("deepseek-paid")
        if on_progress:
            on_progress(0.54, "Frage DeepSeek Paid-Modelle ab...")
        try:
            _collect(_discover_deepseek_models(ds_paid_key), limit=8)
        except Exception as exc:
            warnings.append(f"DeepSeek Paid-Discovery: {exc}")

    if manifest_url.strip():
        sources.append("remote-manifest")
        try:
            rm_candidates, rt = _sync_remote_manifest(
                repo, manifest_url.strip(), excluded_tools, skipped_excluded
            )
            _collect(rm_candidates, limit=0)
            added_tools.extend(rt)
        except Exception as exc:
            warnings.append(f"Manifest-Sync: {exc}")

    cand_added, skipped_unhealthy = _persist_discovered_candidates(
        repo,
        candidates,
        bench,
        verify_discovered=verify_discovered,
        usage_state=usage_state,
        include_paid=include_paid,
        on_progress=on_progress,
    )
    added_models.extend(cand_added)

    if added_models or recovered_models:
        seqs = optimize_tier_sequences(
            repo.list_models(),
            repo.list_tools(),
            repo.list_sequences(),
            force_overwrite=False,
            usage_state=repo.load_usage_quotas(),
        )
        for seq in seqs.values():
            repo.upsert_sequence(seq)

    existing_previews_count = sum(
        1 for m in repo.list_models() if is_preview_or_experimental_model(m.model_id, m.name)
    )
    if on_progress:
        on_progress(1.0, f"Discovery fertig: +{len(added_models)} Modelle, +{len(added_tools)} Tools.")

    return DiscoverySummary(
        added_models=added_models,
        added_tools=added_tools,
        recovered_models=recovered_models,
        rechecked_models=rechecked_models,
        checked_sources=sources,
        warnings=warnings,
        skipped_excluded=skipped_excluded,
        skipped_unhealthy=skipped_unhealthy,
        skipped_previews=skipped_previews,
        skipped_too_expensive=skipped_too_expensive,
        existing_previews_count=existing_previews_count,
    )

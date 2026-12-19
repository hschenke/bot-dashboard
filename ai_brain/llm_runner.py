"""Einheitlicher AI-Ausführungs-Runner für Gemini Interactions API, Deep Agent & OpenAI-Compat."""

from __future__ import annotations

import contextlib
import datetime
import json
import logging
import os
import re
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from google import genai
from pydantic import BaseModel

from ai_brain.enums import ModelProvider
from ai_brain.exceptions import BrainProviderError
from ai_brain.models import AIModelSpec, BrainCitation, BrainSecrets
from ai_brain.pricing import resolve_deepseek_cache_hit_cost_per_1m, resolve_model_token_costs
from ai_brain.rate_limiter import LlmRateLimiter, get_global_rate_limiter
from ai_brain.security import sanitize_display_url
from ai_brain.thinking import next_fallback_generation_config
from ai_brain.tools.http_utils import API_HEADERS, safe_http_request

ModelT = TypeVar("ModelT", bound=BaseModel)
logger = logging.getLogger(__name__)
_GROUNDING_LOCAL = threading.local()
_USAGE_LOCAL = threading.local()
_CANCEL_LOCK = threading.Lock()
_CANCEL_EXCEPTIONS: weakref.WeakSet[BaseException] = weakref.WeakSet()
_DEEP_AGENT_POLL_STEP_SECONDS = 0.5
_DEEP_AGENT_POLL_STEPS = 6
MODEL_TIMEOUT_COOLDOWN_SECONDS: float = 300.0
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def check_cancelled(cancel_check: Callable[[], None] | None) -> None:
    """Prüft `cancel_check()` und markiert geworfene Abbruch-Exceptions für sofortiges Durchreichen."""
    if cancel_check is None:
        return
    try:
        cancel_check()
    except BaseException as exc:
        with _CANCEL_LOCK:
            _CANCEL_EXCEPTIONS.add(exc)
        raise


def is_cancel_exception(exc: BaseException) -> bool:
    """Prüft, ob `exc` direkt aus einem `cancel_check()`-Aufruf stammt."""
    with _CANCEL_LOCK:
        return exc in _CANCEL_EXCEPTIONS


def reraise_if_cancelled(
    exc: BaseException,
    cancel_check: Callable[[], None] | None = None,
) -> None:
    """Reicht Abbruch-Exceptions in `except`-Blöcken unverändert weiter (ohne Fallback/Retry)."""
    if is_cancel_exception(exc) or not isinstance(exc, Exception):
        raise exc
    if cancel_check is not None:
        check_cancelled(cancel_check)
_LONG_CONTEXT_THRESHOLD_TOKENS = 200_000
_TIMEOUT_ERROR_MARKERS = (
    "timeout",
    "timed out",
    "readtimeout",
    "deadline_exceeded",
    "deadline exceeded",
)
_QUOTA_MARKERS = ("429", "quota", "resource_exhausted", "too_many_requests", "ratelimit")
_PERMANENT_ERROR_MARKERS = (
    "400",
    "401",
    "403",
    "404",
    "invalid_argument",
    "permission_denied",
    "not_found",
    "api_key",
    "unauthenticated",
    "billing",
)
_TRANSIENT_ERROR_MARKERS = (
    "500",
    "502",
    "503",
    "504",
    "unavailable",
    "overloaded",
    "high demand",
    "internal",
    "timeout",
    "timed out",
    "connection",
    "temporarily",
    "eof",
    "reset by peer",
    "leere antwort",
    "leere json-antwort",
)
_OPENAI_BASE_PRESETS = {
    "GROQ_API_KEY": "https://api.groq.com/openai/v1",
    "OPENROUTER_API_KEY": "https://openrouter.ai/api/v1",
    "DEEPSEEK_PAID_API_KEY": "https://api.deepseek.com/v1",
    "DEEPSEEK_API_KEY": "https://api.deepseek.com/v1",
}


def is_quota_error(exc: Exception) -> bool:
    """Erkennt 429- oder Free-Tier-Kontingentfehler."""
    msg = str(exc).lower()
    return any(tok in msg for tok in _QUOTA_MARKERS)


def is_transient_error_text(message: str) -> bool:
    """Erkennt vorübergehende 5xx-/503-/High-Demand-Spikes anhand einer Fehlermeldung."""
    msg = (message or "").lower()
    if not msg or any(tok in msg for tok in _QUOTA_MARKERS):
        return False
    if any(tok in msg for tok in _PERMANENT_ERROR_MARKERS):
        return False
    return any(tok in msg for tok in _TRANSIENT_ERROR_MARKERS)


def is_timeout_error(exc: BaseException) -> bool:
    """Erkennt Timeout-Fehler (inkl. ReadTimeout / DeadlineExceeded)."""
    if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in _TIMEOUT_ERROR_MARKERS)


def is_transient_llm_error(exc: Exception) -> bool:
    """Erkennt vorübergehende 5xx-/503-/Netzwerk-Spikes (ohne 429/400/404 zu wiederholen)."""
    return is_transient_error_text(str(exc))


def _describe_failed_interaction(interaction: Any) -> str:
    status = getattr(interaction, "status", None)
    errors = getattr(interaction, "errors", None)
    if isinstance(status, str) and status.lower() in {"failed", "cancelled", "incomplete"}:
        err_txt = str(errors)[:160] if isinstance(errors, (list, tuple, str)) and errors else ""
        return f"Interaction-Status '{status}'" + (f": {err_txt}" if err_txt else "")
    return ""


def strip_json_fences(raw_text: str) -> str:
    return _JSON_FENCE_RE.sub("", (raw_text or "").strip()).strip()


def extract_json_object(raw_text: str) -> str:
    """Extrahiert valides JSON aus Fences oder leichtem Fließtext für robustes Structured Output."""
    cleaned = strip_json_fences(raw_text)
    if not cleaned:
        return ""
    if cleaned.startswith(("{", "[")):
        try:
            json.loads(cleaned)
            return cleaned
        except json.JSONDecodeError:
            pass
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch in "{[":
            try:
                _, end = decoder.raw_decode(cleaned, idx)
                return cleaned[idx:end]
            except json.JSONDecodeError:
                continue
    return cleaned


def extract_interaction_text(interaction: Any) -> str:
    """Liest `output_text` oder verkettet Text-Blöcke aus Gemini `model_output`-Steps."""
    direct = str(getattr(interaction, "output_text", "") or "").strip()
    if direct:
        return direct
    parts: list[str] = []
    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) != "model_output":
            continue
        for block in getattr(step, "content", None) or []:
            if getattr(block, "type", None) == "text":
                txt = str(getattr(block, "text", "") or "").strip()
                if txt:
                    parts.append(txt)
    return "\n\n".join(parts).strip()


def pop_last_grounding_counts() -> dict[str, int]:
    """Liest und leert die im aktuellen Thread zuletzt gemeldeten Grounding-Query-Zähler."""
    counts = getattr(_GROUNDING_LOCAL, "counts", None)
    _GROUNDING_LOCAL.counts = {}
    return dict(counts) if isinstance(counts, dict) else {}


def _safe_int_attr(obj: Any, *names: str) -> int:
    for name in names:
        val = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    return 0


def extract_interaction_thought_tokens(interaction: Any) -> int:
    """Liest Thinking-/Reasoning-Tokens aus `interaction.usage`."""
    usage = getattr(interaction, "usage", None)
    if usage is None:
        return 0
    return _safe_int_attr(
        usage, "total_thought_tokens", "thought_tokens", "reasoning_tokens", "thoughts_token_count"
    )


def extract_interaction_token_usage(
    interaction: Any,
    *,
    fallback_prompt: str = "",
    fallback_output: str = "",
) -> tuple[int, int]:
    """Liest `(input_tokens, output_tokens)` inkl. Tool-Use- & Thinking-Tokens aus `interaction.usage`."""
    usage = getattr(interaction, "usage", None)
    base_in_tok = (
        _safe_int_attr(usage, "total_input_tokens", "input_tokens", "prompt_tokens", "prompt_token_count")
        if usage is not None
        else 0
    )
    tool_use_tok = (
        _safe_int_attr(usage, "total_tool_use_tokens", "tool_use_prompt_token_count")
        if usage is not None
        else 0
    )
    in_tok = base_in_tok + tool_use_tok
    out_tok = (
        _safe_int_attr(usage, "total_output_tokens", "output_tokens", "completion_tokens", "candidates_token_count")
        if usage is not None
        else 0
    )
    thought_tok = extract_interaction_thought_tokens(interaction)
    eff_out = out_tok + thought_tok
    total_tok = _safe_int_attr(usage, "total_tokens", "total_token_count") if usage is not None else 0
    if total_tok > (in_tok + eff_out):
        in_tok += total_tok - (in_tok + eff_out)
    if in_tok <= 0 and fallback_prompt:
        in_tok = max(1, len(fallback_prompt) // 4)
    if eff_out <= 0 and fallback_output:
        eff_out = max(1, len(fallback_output) // 4)
    return in_tok, eff_out


def reset_usage_accumulator() -> None:
    """Setzt den Thread-lokalen Token- & Kosten-Akkumulator für eine neue Brain-Anfrage zurück."""
    _USAGE_LOCAL.in_tokens = 0
    _USAGE_LOCAL.out_tokens = 0
    _USAGE_LOCAL.thought_tokens = 0
    _USAGE_LOCAL.cost_usd = 0.0
    _USAGE_LOCAL.events = []


@dataclass(frozen=True)
class UsageEvent:
    """Einzelner abgerechneter oder kostenfreier Modell-Aufruf für die Verbrauchs-Telemetrie."""

    provider: str
    model_id: str
    is_paid: bool
    input_tokens: int
    output_tokens: int
    thought_tokens: int
    cost_usd: float


@dataclass(frozen=True)
class UsageSnapshot:
    """Thread-lokaler Gesamtsnapshot inkl. Einzel-Events für parallele Worker-Merges."""

    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    cost_usd: float = 0.0
    events: tuple[UsageEvent, ...] = ()


def infer_usage_provider(model: AIModelSpec) -> str:
    """Leitet einen kompakten Provider-Namen für Verbrauchs-Rollups ab."""
    if model.provider in {ModelProvider.GOOGLE_GEMINI, ModelProvider.GEMINI_DEEP_AGENT}:
        return "gemini"
    slug = f"{model.id} {model.base_url} {model.api_key_env} {model.paid_api_key_env}".lower()
    if "openrouter" in slug or model.id.lower().startswith("or/"):
        return "openrouter"
    if "groq" in slug:
        return "groq"
    if "deepseek" in slug:
        return "deepseek"
    return "openai_compat"


def _compute_paid_call_cost_usd(
    model: AIModelSpec,
    *,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    at_utc: datetime.datetime | None = None,
) -> float:
    """Computes USD cost for a paid call, accounting for DeepSeek off-peak and cache hits."""
    effective_utc = at_utc or datetime.datetime.now(datetime.UTC)
    in_rate, out_rate = resolve_model_token_costs(model, at_utc=effective_utc)
    if (
        model.provider in {ModelProvider.GOOGLE_GEMINI, ModelProvider.GEMINI_DEEP_AGENT}
        and "gemini-4-" not in model.model_id.lower()
        and input_tokens > _LONG_CONTEXT_THRESHOLD_TOKENS
    ):
        in_rate *= 2.0
        out_rate *= 1.5
    cached_t = min(input_tokens, max(0, cached_input_tokens))
    cache_hit_rate = resolve_deepseek_cache_hit_cost_per_1m(model, at_utc=effective_utc)
    if cache_hit_rate is not None and cached_t > 0:
        miss_t = max(0, input_tokens - cached_t)
        return max(
            0.0,
            (cached_t * cache_hit_rate + miss_t * in_rate + output_tokens * out_rate) / 1_000_000.0,
        )
    return max(0.0, (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0)


def record_llm_usage(
    model: AIModelSpec,
    *,
    input_tokens: int,
    output_tokens: int,
    allow_paid: bool,
    thought_tokens: int = 0,
    cached_input_tokens: int = 0,
    at_utc: datetime.datetime | None = None,
) -> None:
    """Akkumuliert Token-Verbrauch, USD-Kosten und Einzel-Event für den aktuellen Thread."""
    in_t = max(0, int(input_tokens))
    out_t = max(0, int(output_tokens))
    thought_t = max(0, int(thought_tokens))
    _USAGE_LOCAL.in_tokens = int(getattr(_USAGE_LOCAL, "in_tokens", 0)) + in_t
    _USAGE_LOCAL.out_tokens = int(getattr(_USAGE_LOCAL, "out_tokens", 0)) + out_t
    _USAGE_LOCAL.thought_tokens = int(getattr(_USAGE_LOCAL, "thought_tokens", 0)) + thought_t
    call_cost = (
        _compute_paid_call_cost_usd(
            model,
            input_tokens=in_t,
            output_tokens=out_t,
            cached_input_tokens=cached_input_tokens,
            at_utc=at_utc,
        )
        if allow_paid
        else 0.0
    )
    if allow_paid:
        _USAGE_LOCAL.cost_usd = float(getattr(_USAGE_LOCAL, "cost_usd", 0.0)) + call_cost
    events = getattr(_USAGE_LOCAL, "events", None)
    if not isinstance(events, list):
        events = []
        _USAGE_LOCAL.events = events
    events.append(
        UsageEvent(
            provider=infer_usage_provider(model),
            model_id=model.id,
            is_paid=bool(allow_paid),
            input_tokens=in_t,
            output_tokens=out_t,
            thought_tokens=thought_t,
            cost_usd=round(call_cost, 6) if allow_paid else 0.0,
        )
    )


def _record_paid_timeout_fallback(
    model: AIModelSpec,
    *,
    allow_paid: bool,
    prompt_text: str,
) -> None:
    """Erfasst konservative Input-Tokens, wenn ein Paid-Call nach Versand per Timeout abbricht."""
    if not allow_paid:
        return
    est_in = max(1, len(prompt_text) // 4)
    record_llm_usage(model, input_tokens=est_in, output_tokens=0, allow_paid=True)
    logger.warning(
        "Paid call to %s timed out; recorded fallback input_tokens=%d",
        model.model_id,
        est_in,
    )


def _record_interaction_usage_if_present(
    interaction: Any,
    model: AIModelSpec,
    *,
    allow_paid: bool,
    fallback_prompt: str = "",
    fallback_output: str = "",
) -> None:
    """Erfasst abgerechnete Tokens einer `interaction` auch bei leeren oder fehlgeschlagenen Antworten."""
    in_tok, out_tok = extract_interaction_token_usage(
        interaction,
        fallback_prompt=fallback_prompt,
        fallback_output=fallback_output,
    )
    thought_tok = extract_interaction_thought_tokens(interaction)
    if in_tok > 0 or out_tok > 0 or thought_tok > 0:
        record_llm_usage(
            model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            allow_paid=allow_paid,
            thought_tokens=thought_tok,
        )


def record_tool_usage_cost(
    cost_usd: float,
    *,
    tool_id: str = "paid_tool",
    provider: str = "gemini",
) -> None:
    """Addiert geschätzte Paid-Tool-Kosten (inkl. UsageEvent-Rollup) zum Thread-Akkumulator."""
    if cost_usd <= 0.0:
        return
    clean_cost = round(float(cost_usd), 6)
    _USAGE_LOCAL.cost_usd = float(getattr(_USAGE_LOCAL, "cost_usd", 0.0)) + clean_cost
    events = getattr(_USAGE_LOCAL, "events", None)
    if not isinstance(events, list):
        events = []
        _USAGE_LOCAL.events = events
    events.append(
        UsageEvent(
            provider=(provider or "gemini")[:32],
            model_id=(tool_id or "paid_tool")[:64],
            is_paid=True,
            input_tokens=0,
            output_tokens=0,
            thought_tokens=0,
            cost_usd=clean_cost,
        )
    )


def merge_accumulated_usage(in_tokens: int, out_tokens: int, cost_usd: float) -> None:
    """Führt Token- & Kosten-Deltas aus parallelen Worker-Threads verlustfrei im Aufrufer-Thread zusammen."""
    if in_tokens > 0:
        _USAGE_LOCAL.in_tokens = int(getattr(_USAGE_LOCAL, "in_tokens", 0)) + int(in_tokens)
    if out_tokens > 0:
        _USAGE_LOCAL.out_tokens = int(getattr(_USAGE_LOCAL, "out_tokens", 0)) + int(out_tokens)
    if cost_usd > 0.0:
        _USAGE_LOCAL.cost_usd = float(getattr(_USAGE_LOCAL, "cost_usd", 0.0)) + float(cost_usd)


def peek_usage_snapshot() -> UsageSnapshot:
    """Liest den vollständigen Thread-Snapshot inkl. Einzel-Events ohne Zurücksetzen."""
    raw_events = getattr(_USAGE_LOCAL, "events", None)
    events = tuple(raw_events) if isinstance(raw_events, list) else ()
    return UsageSnapshot(
        input_tokens=int(getattr(_USAGE_LOCAL, "in_tokens", 0)),
        output_tokens=int(getattr(_USAGE_LOCAL, "out_tokens", 0)),
        thought_tokens=int(getattr(_USAGE_LOCAL, "thought_tokens", 0)),
        cost_usd=round(float(getattr(_USAGE_LOCAL, "cost_usd", 0.0)), 6),
        events=events,
    )


def pop_usage_snapshot() -> UsageSnapshot:
    """Liest und leert den vollständigen Thread-Snapshot inkl. Einzel-Events."""
    snap = peek_usage_snapshot()
    reset_usage_accumulator()
    return snap


def merge_usage_snapshot(snap: UsageSnapshot) -> None:
    """Übernimmt einen Worker-Snapshot (Tokens, Kosten & Events) verlustfrei in den Aufrufer-Thread."""
    merge_accumulated_usage(snap.input_tokens, snap.output_tokens, snap.cost_usd)
    if snap.thought_tokens > 0:
        _USAGE_LOCAL.thought_tokens = int(getattr(_USAGE_LOCAL, "thought_tokens", 0)) + int(snap.thought_tokens)
    if snap.events:
        events = getattr(_USAGE_LOCAL, "events", None)
        if not isinstance(events, list):
            events = []
            _USAGE_LOCAL.events = events
        events.extend(snap.events)


def peek_accumulated_usage() -> tuple[int, int, float]:
    """Liest `(input_tokens, output_tokens, estimated_cost_usd)` ohne Zurücksetzen."""
    return (
        int(getattr(_USAGE_LOCAL, "in_tokens", 0)),
        int(getattr(_USAGE_LOCAL, "out_tokens", 0)),
        round(float(getattr(_USAGE_LOCAL, "cost_usd", 0.0)), 6),
    )


def peek_accumulated_thought_tokens() -> int:
    """Liest akkumulierte Thinking-Tokens ohne Zurücksetzen."""
    return int(getattr(_USAGE_LOCAL, "thought_tokens", 0))


def pop_accumulated_usage() -> tuple[int, int, float]:
    """Liest und leert den Thread-lokalen `(input_tokens, output_tokens, estimated_cost_usd)`-Akkumulator."""
    snap = peek_accumulated_usage()
    reset_usage_accumulator()
    return snap


def extract_grounding_tool_counts(interaction: Any) -> dict[str, int]:
    """Liest abgerechnete Search-/Maps-Grounding-Anfragen aus `interaction.usage.grounding_tool_count`."""
    usage = getattr(interaction, "usage", None)
    raw_counts = getattr(usage, "grounding_tool_count", None) if usage is not None else None
    if not isinstance(raw_counts, (list, tuple)):
        return {}
    totals: dict[str, int] = {}
    for entry in raw_counts:
        g_type = getattr(entry, "type", None)
        g_cnt = getattr(entry, "count", None)
        if isinstance(g_type, str) and isinstance(g_cnt, int) and not isinstance(g_cnt, bool) and g_cnt > 0:
            clean = g_type.strip().lower()
            totals[clean] = totals.get(clean, 0) + g_cnt
    return totals


def _build_place_citation(obj: Any) -> BrainCitation | None:
    raw_url = str(getattr(obj, "url", "") or "").strip()
    raw_pid = str(getattr(obj, "place_id", "") or "").strip()
    if not raw_url and raw_pid:
        clean_pid = raw_pid.removeprefix("places/").strip()
        if clean_pid:
            raw_url = f"https://www.google.com/maps/place/?q=place_id:{clean_pid}"
    safe = sanitize_display_url(raw_url)
    if safe == "#":
        return None
    title = str(getattr(obj, "name", "") or getattr(obj, "title", "") or "").strip()[:180]
    snippets_raw = getattr(obj, "review_snippets", None)
    snippets: list[str] = []
    if isinstance(snippets_raw, (list, tuple)):
        for rs in snippets_raw[:3]:
            r_title = str(getattr(rs, "title", "") or "").strip()
            if r_title:
                snippets.append(r_title)
    return BrainCitation(
        url=safe,
        title=title or "Google Maps Place",
        snippet=" · ".join(snippets)[:320],
        source_tool="gemini_google_maps",
    )


def extract_citations_from_interaction(interaction: Any) -> list[BrainCitation]:
    """Extrahiert Web- (`url_citation`) und Maps-Zitate (`place_citation`, `google_maps_result`)."""
    citations: list[BrainCitation] = []
    seen: set[str] = set()
    steps = getattr(interaction, "steps", None)
    if not isinstance(steps, (list, tuple)):
        return citations

    def _add(cite: BrainCitation | None) -> None:
        if cite is not None and cite.url not in seen:
            seen.add(cite.url)
            citations.append(cite)

    for step in steps:
        stype = getattr(step, "type", None)
        if stype == "google_maps_result":
            results = getattr(step, "result", None)
            if isinstance(results, (list, tuple)):
                for res in results:
                    places = getattr(res, "places", None)
                    if isinstance(places, (list, tuple)):
                        for pl in places:
                            _add(_build_place_citation(pl))
            continue
        if stype != "model_output":
            continue
        content = getattr(step, "content", None)
        if not isinstance(content, (list, tuple)):
            continue
        for block in content:
            if getattr(block, "type", None) != "text":
                continue
            anns = getattr(block, "annotations", None)
            if not isinstance(anns, (list, tuple)):
                continue
            for ann in anns:
                atype = getattr(ann, "type", None)
                if atype == "url_citation":
                    safe = sanitize_display_url(str(getattr(ann, "url", "") or ""))
                    if safe != "#":
                        _add(BrainCitation(url=safe, title=str(getattr(ann, "title", "") or "").strip()[:180], source_tool="gemini_google_search"))
                elif atype == "place_citation":
                    _add(_build_place_citation(ann))
    return citations


class UnifiedLLMRunner:
    """Führt Text-, Struktur- und Agenten-Anfragen über beliebige Brain-Modelle aus."""

    def __init__(
        self,
        secrets: BrainSecrets,
        *,
        genai_client: genai.Client | None = None,
        rate_limiter: LlmRateLimiter | None = None,
        paid_rate_limiter: LlmRateLimiter | None = None,
    ) -> None:
        self._secrets = secrets
        self._genai_client = genai_client
        self._genai_clients: dict[tuple[str, int], genai.Client] = {}
        self._rate_limiter = rate_limiter or get_global_rate_limiter(paid=False)
        self._paid_rate_limiter = paid_rate_limiter or rate_limiter or get_global_rate_limiter(paid=True)
        self._cooldown_lock = threading.Lock()
        self._model_cooldowns: dict[tuple[str, bool], float] = {}

    def mark_model_timeout(
        self,
        model_id: str,
        *,
        paid: bool = False,
        cooldown_seconds: float = MODEL_TIMEOUT_COOLDOWN_SECONDS,
    ) -> None:
        """Marks a model/lane pair as temporarily slow after a timeout so fallbacks run first."""
        clean_id = (model_id or "").strip()
        if not clean_id or cooldown_seconds <= 0:
            return
        until = time.monotonic() + float(cooldown_seconds)
        with self._cooldown_lock:
            self._model_cooldowns[(clean_id, bool(paid))] = until

    def is_model_in_cooldown(self, model_id: str, *, paid: bool = False) -> bool:
        """Returns whether a model/lane pair is currently in a post-timeout cooldown."""
        key = ((model_id or "").strip(), bool(paid))
        now = time.monotonic()
        with self._cooldown_lock:
            expired = [k for k, exp in self._model_cooldowns.items() if exp <= now]
            for k in expired:
                self._model_cooldowns.pop(k, None)
            return key in self._model_cooldowns

    def order_candidates_with_cooldown(
        self,
        candidates: Sequence[AIModelSpec],
        *,
        paid: bool = False,
    ) -> list[AIModelSpec]:
        """Moves cooled-down models to the tail while keeping healthy fallback order intact."""
        if len(candidates) <= 1:
            return list(candidates)
        healthy = [m for m in candidates if not self.is_model_in_cooldown(m.id, paid=paid)]
        cooled = [m for m in candidates if self.is_model_in_cooldown(m.id, paid=paid)]
        return healthy + cooled

    def _limiter_for(self, *, paid: bool) -> LlmRateLimiter:
        return self._paid_rate_limiter if paid else self._rate_limiter

    def _get_genai_client(
        self,
        timeout_seconds: float = 60.0,
        *,
        model: AIModelSpec | None = None,
        allow_paid: bool = False,
        strict_paid_key: bool = False,
    ) -> genai.Client:
        if self._genai_client is not None:
            return self._genai_client
        if model is not None:
            if allow_paid and strict_paid_key:
                key, missing_env = self._secrets.resolve_paid_only_key_with_env(model)
            else:
                key, missing_env = self._secrets.resolve_model_key_with_env(model, allow_paid=allow_paid)
        else:
            key, missing_env = self._secrets.resolve_gemini_key(allow_paid=allow_paid)
        if not key:
            raise BrainProviderError(f"Kein gültiger {missing_env or 'GEMINI_API_KEY'} konfiguriert.")
        hop_timeout_ms = max(60_000, int(timeout_seconds * 1000))
        cache_key = (key, hop_timeout_ms)
        cached = self._genai_clients.get(cache_key)
        if cached is not None:
            return cached
        http_opts = {"timeout": hop_timeout_ms, "retry_options": {"attempts": 1}}
        try:
            client = genai.Client(api_key=key, http_options=http_opts)
        except TypeError:
            client = genai.Client(api_key=key)
        self._genai_clients[cache_key] = client
        return client

    def _run_with_transient_retry(
        self,
        fn: Callable[[], Any],
        *,
        paid: bool = False,
        cancel_check: Callable[[], None] | None = None,
        max_attempts: int = 3,
    ) -> Any:
        limiter = self._limiter_for(paid=paid)
        in_pytest = "PYTEST_CURRENT_TEST" in os.environ
        guarded_cancel = (lambda: check_cancelled(cancel_check)) if cancel_check is not None else None
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            check_cancelled(cancel_check)
            if attempt > 0:
                delay = 0.0 if in_pytest else min(2.0, (0.4 if paid else 0.8) * attempt)
                if delay > 0:
                    time.sleep(delay)
                    check_cancelled(cancel_check)
                limiter.acquire(guarded_cancel)
            try:
                return fn()
            except Exception as exc:
                reraise_if_cancelled(exc, cancel_check)
                last_exc = exc
                if is_timeout_error(exc):
                    logger.warning(
                        "%s LLM call timed out; skipping retry for fast failover: %s",
                        "Paid" if paid else "Free",
                        str(exc)[:160],
                    )
                    raise
                if is_quota_error(exc):
                    limiter.notify_rate_limit(2.0 if paid else 5.0)
                    raise
                if not is_transient_llm_error(exc) or attempt + 1 >= max_attempts:
                    raise
        if last_exc is not None:
            raise last_exc
        raise BrainProviderError("Unbekannter LLM-Fehler.")

    @staticmethod
    def _create_interaction_with_fallbacks(client: Any, kwargs: dict[str, Any]) -> Any:
        cur_kwargs = dict(kwargs)
        for _ in range(3):
            try:
                return client.interactions.create(**cur_kwargs)
            except Exception as exc:
                gc = cur_kwargs.get("generation_config")
                msg_low = str(exc).lower()
                if not (
                    isinstance(gc, dict)
                    and "thinking_level" in gc
                    and any(tok in msg_low for tok in ("thinking", "400", "invalid_argument", "unsupported"))
                ):
                    raise
                next_gc = next_fallback_generation_config(gc)
                if next_gc is None:
                    raise
                cur_kwargs = {k: v for k, v in cur_kwargs.items() if k != "generation_config"}
                if next_gc:
                    cur_kwargs["generation_config"] = next_gc
        return client.interactions.create(**cur_kwargs)

    def _create_interaction_tracked(
        self,
        client: Any,
        kwargs: dict[str, Any],
        model: AIModelSpec,
        *,
        effective_paid: bool,
        prompt_text: str,
    ) -> Any:
        try:
            return self._create_interaction_with_fallbacks(client, kwargs)
        except Exception as exc:
            if effective_paid and is_timeout_error(exc):
                _record_paid_timeout_fallback(
                    model, allow_paid=True, prompt_text=prompt_text
                )
            raise

    def run_text(
        self,
        model: AIModelSpec,
        prompt: str,
        *,
        system_instruction: str = "",
        timeout_seconds: float = 40.0,
        tools: list[dict[str, Any]] | None = None,
        allow_paid: bool = False,
        strict_paid_key: bool = False,
        generation_config: dict[str, Any] | None = None,
        max_attempts: int = 3,
        on_poll_tick: Callable[[], None] | None = None,
        cancel_check: Callable[[], None] | None = None,
    ) -> tuple[str, list[BrainCitation]]:
        """Führt eine Text- oder Agenten-Anfrage gegen genau ein Modell aus (tier-getrennte Keys & Limiter)."""
        _GROUNDING_LOCAL.counts = {}
        check_cancelled(cancel_check)
        effective_paid = bool(allow_paid or not model.is_free)
        guarded_cancel = (lambda: check_cancelled(cancel_check)) if cancel_check is not None else None
        if model.provider == ModelProvider.OPENAI_COMPATIBLE:
            check_cancelled(cancel_check)

            def _invoke_oai() -> tuple[str, list[BrainCitation]]:
                check_cancelled(cancel_check)
                return (
                    self._call_openai_compat(
                        model,
                        prompt,
                        system_instruction,
                        timeout_seconds=timeout_seconds,
                        allow_paid=effective_paid,
                        strict_paid_key=strict_paid_key,
                    ),
                    [],
                )

            return self._run_with_transient_retry(
                _invoke_oai,
                paid=effective_paid,
                cancel_check=cancel_check,
                max_attempts=max(1, int(max_attempts)),
            )
        self._limiter_for(paid=effective_paid).acquire(guarded_cancel)
        if model.provider == ModelProvider.GEMINI_DEEP_AGENT or model.is_deep_agent:
            return self._call_gemini_deep_agent(
                model,
                prompt,
                timeout_seconds=max(timeout_seconds, 120.0),
                allow_paid=effective_paid,
                strict_paid_key=strict_paid_key,
                on_poll_tick=on_poll_tick,
                cancel_check=cancel_check,
            )
        client = self._get_genai_client(
            timeout_seconds=timeout_seconds,
            model=model,
            allow_paid=effective_paid,
            strict_paid_key=strict_paid_key,
        )
        kwargs: dict[str, Any] = {"model": model.model_id, "input": prompt, "timeout": timeout_seconds}
        if system_instruction:
            kwargs["system_instruction"] = system_instruction
        if tools:
            kwargs["tools"] = tools
        if generation_config:
            kwargs["generation_config"] = dict(generation_config)

        def _invoke() -> tuple[str, list[BrainCitation]]:
            prompt_txt = f"{system_instruction}\n{prompt}"
            interaction = self._create_interaction_tracked(
                client, kwargs, model, effective_paid=effective_paid, prompt_text=prompt_txt
            )
            fail_reason = _describe_failed_interaction(interaction)
            if fail_reason:
                _record_interaction_usage_if_present(interaction, model, allow_paid=effective_paid)
                raise BrainProviderError(f"Modell '{model.model_id}': {fail_reason}")
            text = extract_interaction_text(interaction)
            if not text and isinstance(kwargs.get("generation_config"), dict) and "max_output_tokens" in kwargs["generation_config"]:
                _record_interaction_usage_if_present(interaction, model, allow_paid=effective_paid)
                check_cancelled(cancel_check)
                # Falls Thinking-Tokens das Probe-Budget erschöpft haben: einmalig ohne max_output_tokens wiederholen
                uncapped_gc = {k: v for k, v in kwargs["generation_config"].items() if k != "max_output_tokens"}
                retry_kwargs = {k: v for k, v in kwargs.items() if k != "generation_config"}
                if uncapped_gc:
                    retry_kwargs["generation_config"] = uncapped_gc
                interaction = self._create_interaction_tracked(
                    client, retry_kwargs, model, effective_paid=effective_paid, prompt_text=prompt_txt
                )
                fail_reason = _describe_failed_interaction(interaction)
                if fail_reason:
                    _record_interaction_usage_if_present(interaction, model, allow_paid=effective_paid)
                    raise BrainProviderError(f"Modell '{model.model_id}': {fail_reason}")
                text = extract_interaction_text(interaction)
            if not text:
                _record_interaction_usage_if_present(interaction, model, allow_paid=effective_paid)
                raise BrainProviderError(f"Leere Antwort von Modell '{model.model_id}'.")
            _record_interaction_usage_if_present(
                interaction,
                model,
                allow_paid=effective_paid,
                fallback_prompt=f"{system_instruction}\n{prompt}",
                fallback_output=text,
            )
            _GROUNDING_LOCAL.counts = extract_grounding_tool_counts(interaction)
            return text, extract_citations_from_interaction(interaction)

        return self._run_with_transient_retry(
            _invoke,
            paid=effective_paid,
            cancel_check=cancel_check,
            max_attempts=max(1, int(max_attempts)),
        )

    def run_structured(
        self,
        model: AIModelSpec,
        prompt: str,
        schema_cls: type[ModelT],
        *,
        system_instruction: str = "",
        timeout_seconds: float = 40.0,
        allow_paid: bool = False,
        strict_paid_key: bool = False,
        generation_config: dict[str, Any] | None = None,
        max_attempts: int = 3,
        cancel_check: Callable[[], None] | None = None,
    ) -> ModelT:
        """Erzwingt gültiges Pydantic-JSON vom gewählten Modell (tier-getrennte Keys & Thinking)."""
        check_cancelled(cancel_check)
        effective_paid = bool(allow_paid or not model.is_free)
        eff_attempts = max(1, int(max_attempts))
        guarded_cancel = (lambda: check_cancelled(cancel_check)) if cancel_check is not None else None
        if model.provider == ModelProvider.OPENAI_COMPATIBLE:
            schema_hint = json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)
            sys_txt = f"{system_instruction}\nGib ausschließlich valides JSON gemäß Schema zurück:\n{schema_hint}".strip()

            def _invoke_oai_struct() -> ModelT:
                check_cancelled(cancel_check)
                try:
                    raw = self._call_openai_compat(
                        model,
                        prompt,
                        sys_txt,
                        timeout_seconds=timeout_seconds,
                        json_mode=True,
                        allow_paid=effective_paid,
                        strict_paid_key=strict_paid_key,
                    )
                except BrainProviderError as exc:
                    if "http 400" not in str(exc).lower():
                        raise
                    check_cancelled(cancel_check)
                    raw = self._call_openai_compat(
                        model,
                        prompt,
                        sys_txt,
                        timeout_seconds=timeout_seconds,
                        json_mode=False,
                        allow_paid=effective_paid,
                        strict_paid_key=strict_paid_key,
                    )
                return schema_cls.model_validate_json(extract_json_object(raw))

            return self._run_with_transient_retry(
                _invoke_oai_struct,
                paid=effective_paid,
                cancel_check=cancel_check,
                max_attempts=eff_attempts,
            )
        self._limiter_for(paid=effective_paid).acquire(guarded_cancel)

        client = self._get_genai_client(
            timeout_seconds=timeout_seconds,
            model=model,
            allow_paid=effective_paid,
            strict_paid_key=strict_paid_key,
        )
        kwargs: dict[str, Any] = {
            "model": model.model_id,
            "input": prompt,
            "system_instruction": system_instruction or "Liefere präzises JSON entsprechend dem Schema.",
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": schema_cls.model_json_schema(),
            },
            "timeout": timeout_seconds,
        }
        if generation_config:
            kwargs["generation_config"] = dict(generation_config)

        def _invoke() -> ModelT:
            interaction = self._create_interaction_tracked(
                client,
                kwargs,
                model,
                effective_paid=effective_paid,
                prompt_text=f"{system_instruction}\n{prompt}",
            )
            fail_reason = _describe_failed_interaction(interaction)
            if fail_reason:
                _record_interaction_usage_if_present(interaction, model, allow_paid=effective_paid)
                raise BrainProviderError(f"Modell '{model.model_id}': {fail_reason}")
            raw_json = extract_json_object(extract_interaction_text(interaction))
            if not raw_json:
                _record_interaction_usage_if_present(interaction, model, allow_paid=effective_paid)
                raise BrainProviderError(f"Leere JSON-Antwort von '{model.model_id}'.")
            _record_interaction_usage_if_present(
                interaction,
                model,
                allow_paid=effective_paid,
                fallback_prompt=f"{system_instruction}\n{prompt}",
                fallback_output=raw_json,
            )
            return schema_cls.model_validate_json(raw_json)

        return self._run_with_transient_retry(
            _invoke,
            paid=effective_paid,
            cancel_check=cancel_check,
            max_attempts=eff_attempts,
        )

    def get_genai_client(
        self,
        timeout_seconds: float = 60.0,
        *,
        model: AIModelSpec | None = None,
        allow_paid: bool = False,
        strict_paid_key: bool = False,
    ) -> genai.Client:
        """Liefert einen tier-getrennten `google.genai.Client` (mit Caching pro API-Key)."""
        return self._get_genai_client(
            timeout_seconds=timeout_seconds,
            model=model,
            allow_paid=allow_paid,
            strict_paid_key=strict_paid_key,
        )

    def run_gemini_input(
        self,
        model: AIModelSpec,
        interaction_input: Any,
        *,
        system_instruction: str = "",
        response_format: dict[str, Any] | None = None,
        timeout_seconds: float = 120.0,
        allow_paid: bool = False,
        strict_paid_key: bool = False,
        generation_config: dict[str, Any] | None = None,
        max_attempts: int = 3,
        fallback_prompt_text: str = "",
        cancel_check: Callable[[], None] | None = None,
    ) -> str:
        """Führt eine multimodale Gemini-Interactions-Anfrage aus und erfasst Token/Kosten."""
        check_cancelled(cancel_check)
        effective_paid = bool(allow_paid or not model.is_free)
        eff_attempts = max(1, int(max_attempts))
        guarded_cancel = (lambda: check_cancelled(cancel_check)) if cancel_check is not None else None
        self._limiter_for(paid=effective_paid).acquire(guarded_cancel)
        client = self._get_genai_client(
            timeout_seconds=timeout_seconds,
            model=model,
            allow_paid=effective_paid,
            strict_paid_key=strict_paid_key,
        )
        kwargs: dict[str, Any] = {
            "model": model.model_id,
            "input": interaction_input,
            "timeout": timeout_seconds,
        }
        if system_instruction:
            kwargs["system_instruction"] = system_instruction
        if response_format:
            kwargs["response_format"] = response_format
        if generation_config:
            kwargs["generation_config"] = dict(generation_config)

        def _invoke() -> str:
            interaction = self._create_interaction_tracked(
                client,
                kwargs,
                model,
                effective_paid=effective_paid,
                prompt_text=f"{system_instruction}\n{fallback_prompt_text}",
            )
            fail_reason = _describe_failed_interaction(interaction)
            if fail_reason:
                _record_interaction_usage_if_present(interaction, model, allow_paid=effective_paid)
                raise BrainProviderError(f"Modell '{model.model_id}': {fail_reason}")
            text = extract_interaction_text(interaction)
            if not text:
                _record_interaction_usage_if_present(interaction, model, allow_paid=effective_paid)
                raise BrainProviderError(f"Leere Antwort von Modell '{model.model_id}'.")
            _record_interaction_usage_if_present(
                interaction,
                model,
                allow_paid=effective_paid,
                fallback_prompt=f"{system_instruction}\n{fallback_prompt_text}",
                fallback_output=text,
            )
            return text

        return self._run_with_transient_retry(
            _invoke,
            paid=effective_paid,
            cancel_check=cancel_check,
            max_attempts=eff_attempts,
        )

    def _call_gemini_deep_agent(
        self,
        model: AIModelSpec,
        prompt: str,
        *,
        timeout_seconds: float = 600.0,
        allow_paid: bool = True,
        strict_paid_key: bool = False,
        on_poll_tick: Callable[[], None] | None = None,
        cancel_check: Callable[[], None] | None = None,
    ) -> tuple[str, list[BrainCitation]]:
        check_cancelled(cancel_check)
        client = self._get_genai_client(
            timeout_seconds=40.0,
            model=model,
            allow_paid=allow_paid,
            strict_paid_key=strict_paid_key,
        )
        started = client.interactions.create(agent=model.model_id, input=prompt, background=True, timeout=30.0)
        run_id = str(getattr(started, "id", "") or "")
        deadline = time.monotonic() + timeout_seconds
        try:
            while time.monotonic() < deadline:
                if on_poll_tick:
                    on_poll_tick()
                check_cancelled(cancel_check)
                current = client.interactions.get(run_id, timeout=20.0)
                status = str(getattr(current, "status", "") or "").lower()
                if status == "completed":
                    text = extract_interaction_text(current)
                    if not text:
                        _record_interaction_usage_if_present(current, model, allow_paid=allow_paid)
                        raise BrainProviderError(f"Deep Agent '{model.model_id}' lieferte keinen Text.")
                    _record_interaction_usage_if_present(
                        current,
                        model,
                        allow_paid=allow_paid,
                        fallback_prompt=prompt,
                        fallback_output=text,
                    )
                    return text, extract_citations_from_interaction(current)
                if status in {"failed", "cancelled", "incomplete"}:
                    _record_interaction_usage_if_present(current, model, allow_paid=allow_paid)
                    raise BrainProviderError(f"Deep Agent '{model.model_id}' Status: {status}")
                for _ in range(_DEEP_AGENT_POLL_STEPS):
                    check_cancelled(cancel_check)
                    time.sleep(_DEEP_AGENT_POLL_STEP_SECONDS)
        except BaseException as exc:
            if run_id and (is_cancel_exception(exc) or not isinstance(exc, Exception)):
                cancel_fn = getattr(getattr(client, "interactions", None), "cancel", None)
                if callable(cancel_fn):
                    with contextlib.suppress(Exception):
                        cancel_fn(run_id)
            raise
        raise BrainProviderError(f"Deep Agent '{model.model_id}' Zeitlimit überschritten.")

    def _call_openai_compat(
        self,
        model: AIModelSpec,
        prompt: str,
        system_instruction: str,
        *,
        timeout_seconds: float = 35.0,
        json_mode: bool = False,
        allow_paid: bool = False,
        strict_paid_key: bool = False,
    ) -> str:
        base = (
            model.base_url
            or _OPENAI_BASE_PRESETS.get(model.api_key_env.upper(), "")
            or _OPENAI_BASE_PRESETS.get(model.paid_api_key_env.upper(), "")
        ).rstrip("/")
        if not base:
            raise BrainProviderError(f"Keine base_url für OpenAI-Compat-Modell '{model.id}' definiert.")
        headers = {**API_HEADERS, "Content-Type": "application/json"}
        if model.requires_api_key:
            if allow_paid and strict_paid_key:
                key, missing_env = self._secrets.resolve_paid_only_key_with_env(model)
            else:
                key, missing_env = self._secrets.resolve_model_key_with_env(model, allow_paid=allow_paid)
            if not key:
                raise BrainProviderError(f"API-Key '{missing_env or model.api_key_env}' fehlt.")
            headers["Authorization"] = f"Bearer {key}"
        messages: list[dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        body: dict[str, Any] = {"model": model.model_id, "messages": messages, "temperature": 0.2}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        status, _, _, raw = safe_http_request(
            "POST", f"{base}/chat/completions", json_body=body, headers=headers, timeout_seconds=timeout_seconds, max_bytes=1_000_000
        )
        if status == 429:
            raise BrainProviderError("HTTP 429 Rate-Limit bei OpenAI-Compat-Endpunkt.")
        if status != 200:
            raise BrainProviderError(f"OpenAI-Compat HTTP {status} für '{model.model_id}'.")
        try:
            payload = json.loads(raw.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            raise BrainProviderError(f"Ungültiges JSON von '{model.model_id}'.") from exc
        choices = payload.get("choices") if isinstance(payload, dict) else None
        content = str(choices[0].get("message", {}).get("content") or "").strip() if isinstance(choices, list) and choices else ""
        if not content:
            raise BrainProviderError(f"Leere Antwort von '{model.model_id}'.")
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        in_tok = _safe_int_attr(usage, "prompt_tokens", "input_tokens") or max(1, len(f"{system_instruction}\n{prompt}") // 4)
        out_tok = _safe_int_attr(usage, "completion_tokens", "output_tokens") or max(1, len(content) // 4)
        details = usage.get("completion_tokens_details")
        thought_tok = _safe_int_attr(details, "reasoning_tokens") if isinstance(details, dict) else 0
        prompt_details = usage.get("prompt_tokens_details")
        cached_in_tok = _safe_int_attr(usage, "prompt_cache_hit_tokens") or (
            _safe_int_attr(prompt_details, "cached_tokens") if isinstance(prompt_details, dict) else 0
        )
        record_llm_usage(
            model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            allow_paid=allow_paid,
            thought_tokens=thought_tok,
            cached_input_tokens=cached_in_tok,
        )
        return content

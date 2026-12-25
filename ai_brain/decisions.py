"""Reusable Gemini Decisions API (`gemini-decision-2`) wrapper with zero output tokens."""

from __future__ import annotations

import importlib.util
import logging
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from google import genai

from ai_brain.exceptions import BrainProviderError, BrainValidationError
from ai_brain.models import BrainSecrets

logger = logging.getLogger(__name__)
DEFAULT_DECISION_MODEL: str = "gemini-decision-2"
DECISION_API_VERSION: str = "v1beta"
DEFAULT_DECISION_TIMEOUT_SECONDS: float = 30.0
DECISION_INPUT_COST_PER_1M_USD: float = 0.10
_PERMANENT_COOLDOWN_SECONDS: float = 3600.0
_QUOTA_COOLDOWN_SECONDS: float = 300.0
_PERMANENT_MARKERS = ("401", "403", "404", "unauthenticated", "permission_denied", "not_found", "not found", "does not exist", "model unavailable")
_QUOTA_MARKERS = ("429", "quota", "resource_exhausted", "ratelimit", "too_many_requests")
_COOLDOWN_LOCK = threading.Lock()
_UNAVAILABLE_UNTIL: dict[str, float] = {}


@dataclass(frozen=True)
class YesNoDecision:
    """Calibrated binary (`noul`) decision result."""

    question_id: str
    probability: float
    confidence: float
    answer: bool
    model: str = DEFAULT_DECISION_MODEL
    input_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: int = 0


@dataclass(frozen=True)
class ChoiceDecision:
    """Calibrated single-select (`choice`) decision result."""

    question_id: str
    winner: str
    probabilities: dict[str, float]
    confidence: float
    model: str = DEFAULT_DECISION_MODEL
    input_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: int = 0


@dataclass(frozen=True)
class ScoreDecision:
    """Calibrated ordinal rubric (`score`) decision result."""

    question_id: str
    expected_score: float
    probabilities: dict[str, float]
    confidence: float
    legend: tuple[str, ...] = ()
    model: str = DEFAULT_DECISION_MODEL
    input_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: int = 0


DecisionResult = YesNoDecision | ChoiceDecision | ScoreDecision


@dataclass(frozen=True)
class DecisionBatchResult:
    """Combined single-pass result across multiple typed decision questions."""

    decisions: dict[str, DecisionResult]
    model: str = DEFAULT_DECISION_MODEL
    input_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: int = 0


def reset_decision_availability() -> None:
    """Clears cached cooldown state for the Gemini Decisions API."""
    with _COOLDOWN_LOCK:
        _UNAVAILABLE_UNTIL.clear()


def _record_decision_failure(allow_paid: bool, exc: Exception) -> None:
    msg = str(exc).lower()
    duration = _PERMANENT_COOLDOWN_SECONDS if any(m in msg for m in _PERMANENT_MARKERS) else (
        _QUOTA_COOLDOWN_SECONDS if any(m in msg for m in _QUOTA_MARKERS) else 0.0
    )
    if duration > 0.0:
        scope = "paid" if allow_paid else "free"
        with _COOLDOWN_LOCK:
            _UNAVAILABLE_UNTIL[scope] = time.monotonic() + duration
        logger.warning("Decisions API paused for %.0fs (scope=%s): %s", duration, scope, exc)


def _sdk_has_decisions() -> bool:
    try:
        return importlib.util.find_spec("google.genai.decisions") is not None
    except (ImportError, ValueError):
        return False


def _resolve_key(api_key: str, secrets: BrainSecrets | None, allow_paid: bool) -> str:
    return (api_key or "").strip() or (secrets or BrainSecrets.from_env()).resolve_gemini_key(allow_paid=allow_paid)[0]


def is_decision_api_available(*, client: Any = None, api_key: str = "", secrets: BrainSecrets | None = None, allow_paid: bool = False) -> bool:
    """Returns True when `decisions.create` is usable without an active failure cooldown."""
    if client is not None:
        return callable(getattr(getattr(client, "decisions", None), "create", None))
    with _COOLDOWN_LOCK:
        if time.monotonic() < _UNAVAILABLE_UNTIL.get("paid" if allow_paid else "free", 0.0):
            return False
    return _sdk_has_decisions() and bool(_resolve_key(api_key, secrets, allow_paid))


def create_decision_client(api_key: str, *, timeout_seconds: float = DEFAULT_DECISION_TIMEOUT_SECONDS) -> genai.Client:
    """Creates a `google-genai` client targeting `v1beta` with explicit timeout."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise BrainProviderError("No Gemini API key configured for Decisions API.")
    http_opts = {"api_version": DECISION_API_VERSION, "timeout": max(1, int(timeout_seconds * 1000))}
    try:
        return genai.Client(api_key=clean_key, http_options=http_opts)
    except TypeError:
        return genai.Client(api_key=clean_key, http_options={"api_version": DECISION_API_VERSION})


def _extract_input_tokens(response: Any) -> int:
    usage = getattr(response, "usage", None) or getattr(response, "usage_metadata", None)
    if usage is None:
        return 0
    return max(0, int(getattr(usage, "total_input_tokens", None) or getattr(usage, "initial_input_tokens", None) or getattr(usage, "prompt_token_count", None) or getattr(usage, "total_tokens", None) or 0))


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


def _parse_legend(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, Mapping):
        return tuple(str(v) for _, v in sorted(raw.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else str(kv[0])))
    return tuple(str(v) for v in raw) if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) else ()


def _parse_answer(qid: str, qtype: str, raw: Any, meta: tuple[str, int, float, int]) -> DecisionResult:
    model, in_tokens, cost_usd, latency_ms = meta
    resolved = str(_get_field(raw, "type", qtype) or qtype).strip().lower()
    if resolved == "noul":
        prob = float(_get_field(raw, "noul", _get_field(raw, "probability", 0.0)))
        raw_conf = _get_field(raw, "confidence", None)
        return YesNoDecision(qid, prob, float(raw_conf) if raw_conf is not None else max(prob, 1.0 - prob), prob >= 0.5, model, in_tokens, cost_usd, latency_ms)
    if resolved == "choice":
        winner = str(_get_field(raw, "choice", _get_field(raw, "winner", "")))
        probs = {str(k): float(v) for k, v in dict(_get_field(raw, "probabilities", {}) or {}).items()}
        return ChoiceDecision(qid, winner, probs, float(_get_field(raw, "confidence", probs.get(winner, 0.0))), model, in_tokens, cost_usd, latency_ms)
    if resolved == "score":
        raw_probs = _get_field(raw, "probabilities", {}) or {}
        probs = {str(k): float(v) for k, v in raw_probs.items()} if isinstance(raw_probs, Mapping) else {str(i): float(v) for i, v in enumerate(raw_probs)}
        return ScoreDecision(qid, float(_get_field(raw, "score", _get_field(raw, "expected_score", 0.0))), probs, float(_get_field(raw, "confidence", max(probs.values(), default=0.0))), _parse_legend(_get_field(raw, "legend", ())), model, in_tokens, cost_usd, latency_ms)
    raise BrainProviderError(f"Unsupported decision answer type '{resolved}' for '{qid}'.")


def evaluate_decisions(
    input_data: Any, questions: Mapping[str, Mapping[str, Any]], *, client: Any = None, api_key: str = "",
    secrets: BrainSecrets | None = None, allow_paid: bool = False, model: str = DEFAULT_DECISION_MODEL, timeout_seconds: float = DEFAULT_DECISION_TIMEOUT_SECONDS,
) -> DecisionBatchResult:
    """Evaluates one or more typed questions against a shared input in a single forward pass."""
    if input_data is None or (isinstance(input_data, str) and not input_data.strip()):
        raise BrainValidationError("Decisions API requires non-empty input data.")
    if not questions:
        raise BrainValidationError("Decisions API requires at least one question.")
    active = client if client is not None else create_decision_client(_resolve_key(api_key, secrets, allow_paid), timeout_seconds=timeout_seconds)
    api = getattr(active, "decisions", None)
    if api is None or not callable(getattr(api, "create", None)):
        raise BrainProviderError("Installed google-genai client does not expose decisions.create (requires >=3.2.0).")
    started = time.monotonic()
    try:
        response = api.create(model=model, input=input_data, questions=dict(questions))
    except Exception as exc:
        _record_decision_failure(allow_paid, exc)
        logger.warning("Decisions API call failed (model=%s): %s", model, exc)
        raise BrainProviderError(f"Decisions API call failed: {exc}") from exc
    latency_ms, in_tokens = int((time.monotonic() - started) * 1000), _extract_input_tokens(response)
    cost_usd, answers = (in_tokens / 1_000_000.0) * DECISION_INPUT_COST_PER_1M_USD, _get_field(response, "answers", None) or {}
    parsed = {qid: _parse_answer(qid, str(qspec.get("type", "")).strip().lower(), answers[qid], (model, in_tokens, cost_usd, latency_ms)) for qid, qspec in questions.items() if qid in answers}
    missing = [qid for qid in questions if qid not in parsed]
    if missing:
        raise BrainProviderError(f"Decisions API response omitted answer for '{missing[0]}'.")
    return DecisionBatchResult(parsed, model=model, input_tokens=in_tokens, estimated_cost_usd=cost_usd, latency_ms=latency_ms)


def decide_yes_no(input_data: Any, instructions: str, *, true_description: str = "", false_description: str = "", question_id: str = "decision", client: Any = None, api_key: str = "", secrets: BrainSecrets | None = None, allow_paid: bool = False, model: str = DEFAULT_DECISION_MODEL, timeout_seconds: float = DEFAULT_DECISION_TIMEOUT_SECONDS) -> YesNoDecision:
    """Evaluates a binary yes/no (`noul`) question with calibrated probability and confidence."""
    criteria = {k: v.strip() for k, v in (("true_description", true_description), ("false_description", false_description)) if v.strip()}
    qspec: dict[str, Any] = {"type": "noul", "instructions": instructions, **({"criteria": criteria} if criteria else {})}
    res = evaluate_decisions(input_data, {question_id: qspec}, client=client, api_key=api_key, secrets=secrets, allow_paid=allow_paid, model=model, timeout_seconds=timeout_seconds).decisions[question_id]
    if not isinstance(res, YesNoDecision):
        raise BrainProviderError(f"Expected YesNoDecision for '{question_id}'.")
    return res


def decide_choice(input_data: Any, instructions: str, options: Mapping[str, str] | Sequence[str], *, question_id: str = "decision", client: Any = None, api_key: str = "", secrets: BrainSecrets | None = None, allow_paid: bool = False, model: str = DEFAULT_DECISION_MODEL, timeout_seconds: float = DEFAULT_DECISION_TIMEOUT_SECONDS) -> ChoiceDecision:
    """Evaluates a single-select (`choice`) question across 2-255 mutually exclusive options."""
    criteria = {str(k): str(v) for k, v in options.items()} if isinstance(options, Mapping) else {str(o): "" for o in options}
    if len(criteria) < 2:
        raise BrainValidationError("decide_choice requires at least 2 options.")
    res = evaluate_decisions(input_data, {question_id: {"type": "choice", "instructions": instructions, "criteria": criteria}}, client=client, api_key=api_key, secrets=secrets, allow_paid=allow_paid, model=model, timeout_seconds=timeout_seconds).decisions[question_id]
    if not isinstance(res, ChoiceDecision):
        raise BrainProviderError(f"Expected ChoiceDecision for '{question_id}'.")
    return res


def decide_score(input_data: Any, instructions: str, levels: Sequence[str], *, question_id: str = "decision", client: Any = None, api_key: str = "", secrets: BrainSecrets | None = None, allow_paid: bool = False, model: str = DEFAULT_DECISION_MODEL, timeout_seconds: float = DEFAULT_DECISION_TIMEOUT_SECONDS) -> ScoreDecision:
    """Evaluates an ordinal rubric (`score`) question across 2-255 ordered levels."""
    clean_levels = [str(lvl).strip() for lvl in levels if str(lvl).strip()]
    if len(clean_levels) < 2:
        raise BrainValidationError("decide_score requires at least 2 non-empty rubric levels.")
    res = evaluate_decisions(input_data, {question_id: {"type": "score", "instructions": instructions, "criteria": clean_levels}}, client=client, api_key=api_key, secrets=secrets, allow_paid=allow_paid, model=model, timeout_seconds=timeout_seconds).decisions[question_id]
    if not isinstance(res, ScoreDecision):
        raise BrainProviderError(f"Expected ScoreDecision for '{question_id}'.")
    return res

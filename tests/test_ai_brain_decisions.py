"""Isolated unit tests for `ai_brain.decisions` (`gemini-decision-2`)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import ai_brain
import pytest
from ai_brain import (
    AIWebsearchBrain,
    BrainProviderError,
    BrainSecrets,
    BrainTier,
    BrainValidationError,
    ChoiceDecision,
    ScoreDecision,
    YesNoDecision,
    decide_choice,
    decide_score,
    decide_yes_no,
    evaluate_decisions,
    is_decision_api_available,
    reset_decision_availability,
)
from ai_brain.storage import create_brain_repository


@pytest.fixture(autouse=True)
def _reset_decision_cooldown() -> Any:
    reset_decision_availability()
    yield
    reset_decision_availability()


class FakeDecisionsAPI:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self._response = response
        self._error = error
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._response


class FakeGenaiClient:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.decisions = FakeDecisionsAPI(response=response, error=error)


def _usage(input_tokens: int) -> SimpleNamespace:
    return SimpleNamespace(total_input_tokens=input_tokens, total_output_tokens=0)


def test_decide_yes_no_parses_sdk_answer_and_cost() -> None:
    response = SimpleNamespace(
        answers={"decision": SimpleNamespace(type="noul", noul=0.92, confidence=0.92)},
        usage=_usage(2000),
    )
    client = FakeGenaiClient(response=response)
    result = decide_yes_no(
        "Item arrived cracked.",
        "Did the item arrive damaged?",
        true_description="Damaged item",
        false_description="Intact item",
        client=client,
    )
    assert isinstance(result, YesNoDecision)
    assert result.answer is True
    assert result.probability == pytest.approx(0.92)
    assert result.confidence == pytest.approx(0.92)
    assert result.input_tokens == 2000
    assert result.estimated_cost_usd == pytest.approx(0.0002)
    call = client.decisions.calls[0]
    assert call["model"] == "gemini-decision-2"
    assert call["questions"]["decision"]["criteria"] == {
        "true_description": "Damaged item",
        "false_description": "Intact item",
    }


def test_decide_yes_no_derives_confidence_when_omitted() -> None:
    response = SimpleNamespace(
        answers={"decision": {"type": "noul", "noul": 0.12}},
        usage=_usage(1000),
    )
    result = decide_yes_no("Unchanged footer.", "Is there a price change?", client=FakeGenaiClient(response))
    assert result.answer is False
    assert result.probability == pytest.approx(0.12)
    assert result.confidence == pytest.approx(0.88)


def test_decide_choice_and_score() -> None:
    choice_resp = SimpleNamespace(
        answers={
            "decision": SimpleNamespace(
                type="choice",
                choice="billing",
                probabilities={"billing": 0.85, "tech": 0.15},
                confidence=0.85,
            )
        },
        usage=_usage(1500),
    )
    choice_client = FakeGenaiClient(choice_resp)
    choice = decide_choice(
        "Charged twice.",
        "Route ticket",
        {"billing": "Invoices", "tech": "Bugs"},
        client=choice_client,
    )
    assert isinstance(choice, ChoiceDecision)
    assert choice.winner == "billing"
    assert choice.confidence == pytest.approx(0.85)
    assert choice.probabilities == {"billing": 0.85, "tech": 0.15}

    score_resp = SimpleNamespace(
        answers={
            "decision": SimpleNamespace(
                type="score",
                score=1.7,
                probabilities={"0": 0.1, "1": 0.1, "2": 0.8},
                legend={"0": "Low", "1": "Med", "2": "High"},
                confidence=0.8,
            )
        },
        usage=_usage(1000),
    )
    score_client = FakeGenaiClient(score_resp)
    score = decide_score("Urgent outage.", "Severity", ["Low", "Med", "High"], client=score_client)
    assert isinstance(score, ScoreDecision)
    assert score.expected_score == pytest.approx(1.7)
    assert score.legend == ("Low", "Med", "High")
    assert score_client.decisions.calls[0]["questions"]["decision"]["criteria"] == ["Low", "Med", "High"]


def test_evaluate_decisions_multi_question_single_pass() -> None:
    response = SimpleNamespace(
        answers={
            "relevant": SimpleNamespace(type="noul", noul=0.9, confidence=0.9),
            "bucket": SimpleNamespace(type="choice", choice="alert", probabilities={"alert": 0.9, "noise": 0.1}, confidence=0.9),
            "urgency": SimpleNamespace(type="score", score=2.0, probabilities={"0": 0.0, "1": 0.0, "2": 1.0}, legend={"0": "L", "1": "M", "2": "H"}, confidence=1.0),
        },
        usage=_usage(5000),
    )
    client = FakeGenaiClient(response)
    batch = evaluate_decisions(
        "Breaking update",
        {
            "relevant": {"type": "noul", "instructions": "Is relevant?"},
            "bucket": {"type": "choice", "instructions": "Classify", "criteria": {"alert": "A", "noise": "N"}},
            "urgency": {"type": "score", "instructions": "Urgency", "criteria": ["L", "M", "H"]},
        },
        client=client,
    )
    assert len(client.decisions.calls) == 1
    assert batch.input_tokens == 5000
    assert batch.estimated_cost_usd == pytest.approx(0.0005)
    assert isinstance(batch.decisions["relevant"], YesNoDecision)
    assert isinstance(batch.decisions["bucket"], ChoiceDecision)
    assert isinstance(batch.decisions["urgency"], ScoreDecision)


def test_validation_and_provider_errors() -> None:
    client = FakeGenaiClient(SimpleNamespace(answers={}))
    with pytest.raises(BrainValidationError):
        evaluate_decisions("   ", {"q": {"type": "noul", "instructions": "x"}}, client=client)
    with pytest.raises(BrainValidationError):
        evaluate_decisions("text", {}, client=client)
    with pytest.raises(BrainValidationError):
        decide_choice("text", "pick", ["only_one"], client=client)
    with pytest.raises(BrainValidationError):
        decide_score("text", "rate", ["only_one"], client=client)

    with pytest.raises(BrainProviderError, match="decisions.create"):
        decide_yes_no("text", "q", client=SimpleNamespace())
    with pytest.raises(BrainProviderError, match="boom"):
        decide_yes_no("text", "q", client=FakeGenaiClient(error=RuntimeError("boom")))
    with pytest.raises(BrainProviderError, match="No Gemini API key"):
        decide_yes_no("text", "q", secrets=BrainSecrets())


def test_ai_brain_exports_and_brain_convenience_methods(tmp_path: Any) -> None:
    for sym in (
        "DEFAULT_DECISION_MODEL",
        "DECISION_INPUT_COST_PER_1M_USD",
        "YesNoDecision",
        "ChoiceDecision",
        "ScoreDecision",
        "DecisionBatchResult",
        "decide_yes_no",
        "decide_choice",
        "decide_score",
        "evaluate_decisions",
    ):
        assert hasattr(ai_brain, sym)

    response = SimpleNamespace(
        answers={"decision": SimpleNamespace(type="noul", noul=0.05, confidence=0.95)},
        usage=_usage(1000),
    )
    repo = create_brain_repository(sqlite_path=tmp_path / "brain.db")
    try:
        brain = AIWebsearchBrain.for_dashboard(
            repo,
            secrets=BrainSecrets(gemini_free_api_key="test-key"),
            genai_client=FakeGenaiClient(response),
        )
        res = brain.decide_yes_no("Cookie banner updated", "Relevant?", tier=BrainTier.FREE)
        assert res.answer is False
        assert res.confidence == pytest.approx(0.95)
        assert brain.is_decision_api_available(tier=BrainTier.FREE) is True
    finally:
        repo.close()


def test_is_decision_api_available_and_cooldowns() -> None:
    assert is_decision_api_available(client=FakeGenaiClient(SimpleNamespace(answers={}))) is True
    assert is_decision_api_available(client=SimpleNamespace()) is False
    assert is_decision_api_available(secrets=BrainSecrets()) is False
    assert is_decision_api_available(api_key="test-key") is True
    assert is_decision_api_available(secrets=BrainSecrets(gemini_free_api_key="free-key"), allow_paid=False) is True
    assert is_decision_api_available(secrets=BrainSecrets(gemini_free_api_key="free-key"), allow_paid=True) is True
    assert is_decision_api_available(secrets=BrainSecrets(gemini_paid_api_key="paid-key"), allow_paid=False) is False
    assert is_decision_api_available(secrets=BrainSecrets(gemini_paid_api_key="paid-key"), allow_paid=True) is True

    # Permanent error triggers cooldown on free scope only
    with pytest.raises(BrainProviderError):
        decide_yes_no("text", "q", client=FakeGenaiClient(error=RuntimeError("404 model not found")), allow_paid=False)
    assert is_decision_api_available(api_key="test-key", allow_paid=False) is False
    assert is_decision_api_available(api_key="test-key", allow_paid=True) is True

    reset_decision_availability()
    assert is_decision_api_available(api_key="test-key", allow_paid=False) is True

    # Quota error triggers cooldown on paid scope
    with pytest.raises(BrainProviderError):
        decide_yes_no("text", "q", client=FakeGenaiClient(error=RuntimeError("429 RESOURCE_EXHAUSTED")), allow_paid=True)
    assert is_decision_api_available(api_key="test-key", allow_paid=True) is False
    assert is_decision_api_available(api_key="test-key", allow_paid=False) is True

    reset_decision_availability()
    assert hasattr(ai_brain, "is_decision_api_available")
    assert hasattr(ai_brain, "reset_decision_availability")

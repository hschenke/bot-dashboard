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


def test_basic_check_decision_probe_and_pipeline_feedback(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_brain import BasicCheckItem, BasicCheckReport, PipelineSummary
    from ai_brain.basic_check import _check_decision_api, run_basic_function_check
    from src.ui.views.ai_models_tab import format_decision_status_caption
    from src.ui.views.ai_task_overlay import format_pipeline_feedback

    repo = create_brain_repository(sqlite_path=tmp_path / "dc_check.db")
    try:
        no_key_brain = AIWebsearchBrain.for_dashboard(repo, secrets=BrainSecrets())
        skipped = _check_decision_api(no_key_brain, allow_paid=False)
        assert skipped.passed is True
        assert skipped.skipped is True
        assert skipped.model_used == "gemini-decision-2"

        ok_client = FakeGenaiClient(
            SimpleNamespace(
                answers={"decision": SimpleNamespace(type="noul", noul=0.97, confidence=0.97)},
                usage=_usage(100),
            )
        )
        ok_brain = AIWebsearchBrain.for_dashboard(
            repo,
            secrets=BrainSecrets(gemini_free_api_key="free-key"),
            genai_client=ok_client,
        )
        online = _check_decision_api(ok_brain, allow_paid=False)
        assert online.passed is True
        assert online.skipped is False
        assert online.estimated_cost_usd == 0.0
        assert "Online" in online.details

        err_client = FakeGenaiClient(error=RuntimeError("503 unavailable"))
        err_brain = AIWebsearchBrain.for_dashboard(
            repo,
            secrets=BrainSecrets(gemini_free_api_key="free-key"),
            genai_client=err_client,
        )
        offline = _check_decision_api(err_brain, allow_paid=False)
        assert offline.passed is False
        assert offline.skipped is False
        assert "503 unavailable" in offline.details

        # Full run_basic_function_check stores decision_check separately from core 6 items
        monkeypatch.setattr("ai_brain.basic_check._check_variant_integrity", lambda *_a, **_kw: BasicCheckItem(check_id="variant_integrity", label="V", passed=True))
        monkeypatch.setattr("ai_brain.basic_check._check_search", lambda *_a, **_kw: BasicCheckItem(check_id="search", label="S", passed=True))
        monkeypatch.setattr("ai_brain.basic_check._check_fetch_page", lambda *_a, **_kw: BasicCheckItem(check_id="fetch_page", label="F", passed=True))
        monkeypatch.setattr("ai_brain.basic_check._check_generate_text", lambda *_a, **_kw: BasicCheckItem(check_id="free_generate_text", label="T", passed=True))
        monkeypatch.setattr("ai_brain.basic_check._check_generate_structured", lambda *_a, **_kw: BasicCheckItem(check_id="free_generate_structured", label="J", passed=True))
        monkeypatch.setattr("ai_brain.basic_check._check_ask", lambda *_a, **_kw: BasicCheckItem(check_id="free_ask", label="A", passed=True))
        report = run_basic_function_check(ok_brain, include_paid=False)
        assert len(report.items) == 6
        assert report.passed_count == 6
        assert report.failed_count == 0
        assert report.decision_check is not None
        assert report.decision_check.passed is True
        assert repo.get_latest_basic_check() is not None
        assert repo.get_latest_basic_check().decision_check is not None  # type: ignore[union-attr]

        # Pipeline feedback and caption formatting
        for item, expected in (
            (online, "Online"),
            (skipped, "Skipped"),
            (offline, "Offline (fallback active)"),
        ):
            bc = BasicCheckReport(checked_at="2026-12-25T12:00:00+00:00", passed_count=6, decision_check=item)
            _, msg = format_pipeline_feedback(PipelineSummary(executed_steps=["basic_check"], basic_check=bc))
            assert "Decision Pre-Filter" in msg
            assert expected in msg

        assert "Online" in format_decision_status_caption(report)
        assert "Unavailable" in format_decision_status_caption(
            BasicCheckReport(checked_at="2026-12-25T12:00:00+00:00", decision_check=skipped)
        )
        assert "Offline" in format_decision_status_caption(
            BasicCheckReport(checked_at="2026-12-25T12:00:00+00:00", decision_check=offline)
        )
        assert "Ready" in format_decision_status_caption(None, is_available=True)
        assert "Unavailable" in format_decision_status_caption(None, is_available=False)
    finally:
        repo.close()


def test_alerts_decision_prefilter_counter_and_caption() -> None:
    from src.alerts.enums import CheckOutcome
    from src.alerts.models import CheckLogEntry
    from src.ui.views.alerts_formatters import (
        count_decision_prefilter_saves,
        format_decision_prefilter_caption,
    )

    logs = {
        "r1": [
            CheckLogEntry(
                id="l1",
                rule_id="r1",
                outcome=CheckOutcome.OK_NO_MATCH,
                message="Vorfilter (gemini-decision-2): Keine inhaltlich relevante Änderung erkannt.",
                created_at="2026-12-25T10:00:00+00:00",
            ),
            CheckLogEntry(
                id="l2",
                rule_id="r1",
                outcome=CheckOutcome.OK_NO_MATCH,
                message="Normaler Check",
                created_at="2026-12-25T11:00:00+00:00",
                details_json='{"llm_status": "Prefilter: irrelevant (p=0.05, conf=0.95)"}',
            ),
            CheckLogEntry(
                id="l3",
                rule_id="r1",
                outcome=CheckOutcome.OK_NO_MATCH,
                message="Unverändert",
                created_at="2026-12-25T12:00:00+00:00",
            ),
        ]
    }
    assert count_decision_prefilter_saves(logs) == 2
    assert "Online" in format_decision_prefilter_caption(enabled=True, available=True, saved_calls=2)
    assert "2 LLM calls saved" in format_decision_prefilter_caption(enabled=True, available=True, saved_calls=2)
    assert "Fallback" in format_decision_prefilter_caption(enabled=True, available=False, saved_calls=2)
    assert format_decision_prefilter_caption(enabled=False, available=True, saved_calls=2) == "⚡ Decision Pre-Filter: Disabled"


def test_streamlit_apptest_decision_status_captions() -> None:
    from streamlit.testing.v1 import AppTest

    def _app_models() -> None:
        from ai_brain import BasicCheckItem, BasicCheckReport
        from src.ui.views.ai_models_tab import render_models_tab

        bc = BasicCheckReport(
            checked_at="2026-12-25T12:00:00+00:00",
            decision_check=BasicCheckItem(
                check_id="decision_api",
                label="Decision Pre-Filter",
                passed=True,
                latency_ms=42,
                model_used="gemini-decision-2",
                details="Online",
            ),
        )
        render_models_tab(brain=None, is_admin=False, models=[], latest_basic_check=bc)  # type: ignore[arg-type]

    def _app_alerts() -> None:
        from src.domain.enums import AuthRole
        from src.ui.alerts_cache import AlertsUiSnapshot
        from src.ui.views.alerts_active_tab import render_active_alerts_tab

        snap = AlertsUiSnapshot(rules=(), events=(), logs_by_rule={}, cached_at_monotonic=0.0)
        render_active_alerts_tab(repository=None, dispatcher=None, role=AuthRole.READONLY, snapshot=snap)  # type: ignore[arg-type]

    at_models = AppTest.from_function(_app_models).run()
    assert not at_models.exception
    assert any(
        "gemini-decision-2" in m.proto.help and "Online · 42 ms" in m.proto.help
        for m in at_models.markdown
    )

    at_alerts = AppTest.from_function(_app_alerts).run()
    assert not at_alerts.exception
    assert any("Decision Pre-Filter" in m.proto.help for m in at_alerts.markdown)


def test_vault_aware_decision_status_and_alerts_override(monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_brain import SecretStatusEntry
    from src.ui.views.ai_models_tab import format_decision_status_caption
    from streamlit.testing.v1 import AppTest

    for env_key in ("GEMINI_API_KEY", "GEMINI_FREE_API_KEY", "GEMINI_PAID_API_KEY"):
        monkeypatch.delenv(env_key, raising=False)

    assert "Unavailable" in format_decision_status_caption(None, secret_statuses=[])
    assert "Ready" in format_decision_status_caption(
        None,
        secret_statuses=[SecretStatusEntry(env_name="GEMINI_FREE_API_KEY", is_configured=True)],
    )

    def _app_alerts_configured() -> None:
        from src.alerts.settings import AlertSettings
        from src.domain.enums import AuthRole
        from src.ui.alerts_cache import AlertsUiSnapshot
        from src.ui.views.alerts_active_tab import render_active_alerts_tab

        snap = AlertsUiSnapshot(rules=(), events=(), logs_by_rule={}, cached_at_monotonic=0.0)
        cfg = AlertSettings(gemini_api_key="AIzaSyFakeKeyForTest")
        render_active_alerts_tab(
            repository=None,  # type: ignore[arg-type]
            dispatcher=None,  # type: ignore[arg-type]
            role=AuthRole.READONLY,
            snapshot=snap,
            alert_settings=cfg,
        )

    def _app_alerts_override() -> None:
        from src.domain.enums import AuthRole
        from src.ui.alerts_cache import AlertsUiSnapshot
        from src.ui.views.alerts_active_tab import render_active_alerts_tab

        snap = AlertsUiSnapshot(rules=(), events=(), logs_by_rule={}, cached_at_monotonic=0.0)
        render_active_alerts_tab(
            repository=None,  # type: ignore[arg-type]
            dispatcher=None,  # type: ignore[arg-type]
            role=AuthRole.READONLY,
            snapshot=snap,
            decision_api_available=True,
        )

    at_cfg = AppTest.from_function(_app_alerts_configured).run()
    assert not at_cfg.exception
    assert any(
        "Online" in m.proto.help and "gemini-decision-2" in m.proto.help for m in at_cfg.markdown
    )

    at_ovr = AppTest.from_function(_app_alerts_override).run()
    assert not at_ovr.exception
    assert any(
        "Online" in m.proto.help and "gemini-decision-2" in m.proto.help for m in at_ovr.markdown
    )

"""Tests für kooperative Abbruch-Unterstützung (`cancel_check`) im Paket `ai_brain`."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from ai_brain import (
    AIModelSpec,
    AIWebsearchBrain,
    BrainCitation,
    BrainSearchResult,
    BrainSecrets,
    BrainTier,
    ModelProvider,
    ProbeStatus,
    create_brain_repository,
)
from ai_brain.llm_runner import (
    UnifiedLLMRunner,
    check_cancelled,
    record_llm_usage,
)
from ai_brain.merger import (
    SlotOutcome,
    merge_structured_outcomes,
    merge_text_outcomes,
    run_parallel_slots,
)
from pydantic import BaseModel


class _UserCancelledError(Exception):
    """Benutzerdefinierte Cancel-Exception analog zu `research-bot`."""


class _DummySchema(BaseModel):
    answer: str


def _make_brain(tmp_path: Path) -> AIWebsearchBrain:
    repo = create_brain_repository(sqlite_path=tmp_path / "cancel_test.db")
    return AIWebsearchBrain.for_dashboard(
        repo,
        BrainSecrets(
            gemini_api_key="test-free-key",
            gemini_paid_api_key="test-paid-key",
        ),
    )


def _make_model(
    model_id: str,
    *,
    is_free: bool = False,
    provider: ModelProvider = ModelProvider.GOOGLE_GEMINI,
) -> AIModelSpec:
    return AIModelSpec(
        id=model_id,
        name=model_id,
        provider=provider,
        model_id=model_id,
        is_free=is_free,
        status=ProbeStatus.OK,
        enabled=True,
    )


def test_ask_cancel_after_search_skips_paid_slots_merge_followup_and_preserves_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    brain = _make_brain(tmp_path)
    cancelled = threading.Event()
    called_stages: list[str] = []

    def _cancel_check() -> None:
        if cancelled.is_set():
            raise _UserCancelledError("Nutzer hat abgebrochen")

    def _fake_search(*args: Any, **kwargs: Any) -> BrainSearchResult:
        called_stages.append("search")
        record_llm_usage(
            _make_model("gemini-2.5-flash-lite", is_free=False),
            input_tokens=120,
            output_tokens=40,
            allow_paid=True,
        )
        # Simuliert Nutzer-Abbruch unmittelbar nach der ersten Such-Welle
        cancelled.set()
        return BrainSearchResult(
            query="Testfrage",
            tier=BrainTier.DEEP,
            citations=[
                BrainCitation(
                    title="Quelle 1",
                    url="https://example.com/article",
                    snippet="Snippet",
                    source_tool="duckduckgo",
                )
            ],
            tools_executed=["duckduckgo"],
        )

    def _forbid_stage(name: str) -> Any:
        def _inner(*args: Any, **kwargs: Any) -> Any:
            called_stages.append(name)
            raise AssertionError(f"Phase {name} darf nach Abbruch nicht mehr laufen")

        return _inner

    monkeypatch.setattr("ai_brain.execution.execute_tiered_search", _fake_search)
    monkeypatch.setattr("ai_brain.execution._run_paid_followup_research", _forbid_stage("followup"))
    monkeypatch.setattr("ai_brain.execution._fetch_pages_parallel", _forbid_stage("fetch_pages"))
    monkeypatch.setattr("ai_brain.execution.run_parallel_slots", _forbid_stage("slots"))
    monkeypatch.setattr("ai_brain.execution.merge_text_outcomes", _forbid_stage("merge"))
    monkeypatch.setattr("ai_brain.execution._build_heuristic_answer", _forbid_stage("heuristic"))

    with pytest.raises(_UserCancelledError, match="Nutzer hat abgebrochen"):
        brain.ask(
            "Testfrage",
            tier=BrainTier.DEEP,
            allow_paid=True,
            cancel_check=_cancel_check,
        )

    assert called_stages == ["search"]
    logs = brain.list_access_logs(limit=5)
    assert logs
    assert logs[0].action == "ask"
    assert logs[0].status == "Cancelled"
    assert logs[0].input_tokens == 120
    assert logs[0].output_tokens == 40
    assert logs[0].estimated_cost_usd > 0.0

    summary = brain.get_paid_usage_summary()
    assert summary.total_paid_calls >= 1
    assert summary.total_paid_input_tokens >= 120


def test_run_parallel_slots_propagates_cancel_and_cancels_open_futures() -> None:
    started_slot2 = threading.Event()
    release_slot2 = threading.Event()
    cancelled = threading.Event()

    def _cancel_check() -> None:
        if cancelled.is_set():
            raise _UserCancelledError("Abbruch in Slot 1")

    def _slot1() -> SlotOutcome:
        cancelled.set()
        check_cancelled(_cancel_check)
        raise AssertionError("unreachable")

    def _slot2() -> SlotOutcome:
        started_slot2.set()
        release_slot2.wait(timeout=3.0)
        return SlotOutcome(
            slot_name="slot2",
            model_id="gemini-2.5-flash",
            model_name="gemini-2.5-flash",
            used_paid=True,
            value="sollte ignoriert werden",
        )

    started = time.monotonic()
    with pytest.raises(_UserCancelledError, match="Abbruch in Slot 1"):
        run_parallel_slots(_slot1, _slot2, cancel_check=_cancel_check)
    elapsed = time.monotonic() - started
    release_slot2.set()

    # Darf nicht 3 Sekunden auf den langsamen zweiten Slot blockieren
    assert elapsed < 1.0


def test_merge_outcomes_aborts_before_llm_call_when_cancelled() -> None:
    runner = MagicMock()
    model = _make_model("gemini-2.5-flash")
    slot1_text = SlotOutcome(
        slot_name="slot1",
        model_id=model.id,
        model_name=model.name,
        used_paid=True,
        value="Ausführliche erste Antwort mit klaren Fakten und Einordnung für den Nutzer.",
    )
    slot2_text = SlotOutcome(
        slot_name="slot2",
        model_id=model.id,
        model_name=model.name,
        used_paid=True,
        value="Ausführliche zweite Antwort mit ergänzenden Details und sauberem Fazit.",
    )
    slot1_struct = SlotOutcome(
        slot_name="slot1",
        model_id=model.id,
        model_name=model.name,
        used_paid=True,
        value=_DummySchema(answer="A"),
    )
    slot2_struct = SlotOutcome(
        slot_name="slot2",
        model_id=model.id,
        model_name=model.name,
        used_paid=True,
        value=_DummySchema(answer="B"),
    )

    def _always_cancel() -> None:
        raise _UserCancelledError("Merge abgebrochen")

    with pytest.raises(_UserCancelledError, match="Merge abgebrochen"):
        merge_text_outcomes(
            slot1_text,
            slot2_text,
            original_prompt="Frage",
            runner=runner,
            tier=BrainTier.STANDARD,
            merge_candidates=[(model, True)],
            cancel_check=_always_cancel,
        )

    with pytest.raises(_UserCancelledError, match="Merge abgebrochen"):
        merge_structured_outcomes(
            slot1_struct,
            slot2_struct,
            original_prompt="Frage",
            schema_cls=_DummySchema,
            runner=runner,
            tier=BrainTier.STANDARD,
            merge_candidates=[(model, True)],
            cancel_check=_always_cancel,
        )

    runner.run_text.assert_not_called()
    runner.run_structured.assert_not_called()


def test_llm_runner_does_not_retry_on_cancel_exception() -> None:
    runner = UnifiedLLMRunner(BrainSecrets(gemini_api_key="test-key"))
    attempts = 0
    cancelled = threading.Event()

    def _cancel_check() -> None:
        if cancelled.is_set():
            raise _UserCancelledError("Kein Retry nach Abbruch")

    def _op() -> str:
        nonlocal attempts
        attempts += 1
        cancelled.set()
        raise RuntimeError("503 Service Unavailable")

    with pytest.raises(_UserCancelledError, match="Kein Retry nach Abbruch"):
        runner._run_with_transient_retry(
            _op,
            paid=False,
            cancel_check=_cancel_check,
        )

    assert attempts == 1


def test_gemini_deep_agent_calls_remote_cancel_best_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = UnifiedLLMRunner(BrainSecrets(gemini_paid_api_key="test-paid-key"))
    cancel_calls: list[str] = []
    poll_count = 0

    class _FakeInteractions:
        def create(self, **kwargs: Any) -> Any:
            return SimpleNamespace(id="interaction-42")

        def get(self, run_id: str, **kwargs: Any) -> Any:
            nonlocal poll_count
            poll_count += 1
            return SimpleNamespace(status="in_progress")

        def cancel(self, run_id: str) -> None:
            cancel_calls.append(run_id)

    fake_client = SimpleNamespace(interactions=_FakeInteractions())
    monkeypatch.setattr(runner, "_get_genai_client", lambda **kwargs: fake_client)
    monkeypatch.setattr("ai_brain.llm_runner.time.sleep", lambda _sec: None)

    checks = 0

    def _cancel_on_poll() -> None:
        nonlocal checks
        checks += 1
        if checks >= 2:
            raise _UserCancelledError("Deep Agent gestoppt")

    model = _make_model(
        "deep-research-pro-preview-12-2025",
        is_free=False,
        provider=ModelProvider.GEMINI_DEEP_AGENT,
    )
    with pytest.raises(_UserCancelledError, match="Deep Agent gestoppt"):
        runner._call_gemini_deep_agent(
            model,
            prompt="Recherchiere Thema X",
            allow_paid=True,
            cancel_check=_cancel_on_poll,
        )

    assert cancel_calls == ["interaction-42"]
    assert poll_count == 0


def test_all_public_brain_methods_accept_cancel_check_and_keep_backward_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    brain = _make_brain(tmp_path)

    def _cancel_now() -> None:
        raise _UserCancelledError("Sofort-Abbruch")

    with pytest.raises(_UserCancelledError):
        brain.search("query", cancel_check=_cancel_now)
    with pytest.raises(_UserCancelledError):
        brain.fetch_page("https://example.com", cancel_check=_cancel_now)
    with pytest.raises(_UserCancelledError):
        brain.generate_text("hello", cancel_check=_cancel_now)
    with pytest.raises(_UserCancelledError):
        brain.generate_structured("hello", _DummySchema, cancel_check=_cancel_now)
    with pytest.raises(_UserCancelledError):
        brain.generate_structured_with_details("hello", _DummySchema, cancel_check=_cancel_now)
    with pytest.raises(_UserCancelledError):
        brain.ask("hello", cancel_check=_cancel_now)

    # Rückwärtskompatibilität: Aufrufe ohne cancel_check funktionieren weiterhin wie gewohnt
    monkeypatch.setattr(
        brain._runner,
        "run_text",
        lambda *args, **kwargs: ("OK ohne cancel_check", []),
    )
    res = brain.generate_text("hello", tier=BrainTier.FAST, free_only=True)
    assert res.text == "OK ohne cancel_check"

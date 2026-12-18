"""Tests for streaming HTTP deadlines, free timeout fail-fast, cooldown ordering, and dual-slot straggler caps."""

from __future__ import annotations

import threading
import time
from typing import Any
from unittest.mock import MagicMock

import pytest
from ai_brain.enums import BrainTier, ModelProvider
from ai_brain.execution import execute_tiered_structured_with_details
from ai_brain.llm_runner import UnifiedLLMRunner
from ai_brain.merger import SlotOutcome, run_parallel_slots
from ai_brain.models import AIModelSpec, BrainSecrets, TierSequenceConfig
from ai_brain.security import read_bounded_response
from ai_brain.storage import BrainRepository, create_brain_repository
from pydantic import BaseModel


class _ReportSchema(BaseModel):
    title: str
    summary: str


def _make_oai_model(model_id: str, *, is_free: bool = True) -> AIModelSpec:
    return AIModelSpec(
        id=model_id,
        name=model_id,
        provider=ModelProvider.OPENAI_COMPATIBLE,
        model_id=model_id,
        base_url="https://api.example.org/v1",
        api_key_env="OPENROUTER_API_KEY",
        paid_api_key_env="OPENROUTER_PAID_API_KEY" if not is_free else "",
        is_free=is_free,
        supports_structured_output=True,
        enabled=True,
    )


def _make_gemini_paid_model(model_id: str) -> AIModelSpec:
    return AIModelSpec(
        id=model_id,
        name=model_id,
        provider=ModelProvider.GOOGLE_GEMINI,
        model_id=model_id,
        api_key_env="GEMINI_API_KEY",
        paid_api_key_env="GEMINI_PAID_API_KEY",
        is_free=False,
        supports_structured_output=True,
        enabled=True,
    )


def test_read_bounded_response_enforces_monotonic_deadline() -> None:
    response = MagicMock()

    def _slow_chunks(chunk_size: int = 16_384):  # noqa: ARG001
        yield b"first-"
        time.sleep(0.08)
        yield b"second"

    response.iter_content.side_effect = _slow_chunks
    deadline = time.monotonic() + 0.03
    with pytest.raises(TimeoutError, match="exceeded total timeout"):
        read_bounded_response(response, deadline_monotonic=deadline)


def test_free_llm_timeout_skips_retries_for_fast_failover(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def _timeout_http(*_args: Any, **_kwargs: Any) -> tuple[int, str, str, bytes]:
        nonlocal calls
        calls += 1
        raise TimeoutError("HTTP request exceeded timeout")

    monkeypatch.setattr("ai_brain.llm_runner.safe_http_request", _timeout_http)
    runner = UnifiedLLMRunner(BrainSecrets(openrouter_api_key="or-free-test-key"))
    model = _make_oai_model("or/slow-free-model", is_free=True)

    with pytest.raises(TimeoutError):
        runner.run_text(model, "Hello", timeout_seconds=5.0, allow_paid=False, max_attempts=3)

    assert calls == 1


def test_model_timeout_cooldown_demotes_slow_candidates() -> None:
    runner = UnifiedLLMRunner(BrainSecrets())
    m1 = _make_oai_model("or/slow-a")
    m2 = _make_oai_model("groq/fast-b")
    m3 = _make_oai_model("or/ok-c")

    runner.mark_model_timeout(m1.id, paid=False, cooldown_seconds=60.0)
    assert runner.is_model_in_cooldown(m1.id, paid=False) is True
    assert runner.is_model_in_cooldown(m1.id, paid=True) is False

    ordered = runner.order_candidates_with_cooldown([m1, m2, m3], paid=False)
    assert [m.id for m in ordered] == ["groq/fast-b", "or/ok-c", "or/slow-a"]


def test_run_parallel_slots_abandons_hung_secondary_slot() -> None:
    release_hung = threading.Event()

    def _slow_slot1() -> SlotOutcome:
        release_hung.wait(timeout=3.0)
        return SlotOutcome(
            slot_name="Slot 1",
            value="late",
            model_id="slow-free",
            model_name="slow-free",
            used_paid=False,
        )

    def _fast_slot2() -> SlotOutcome:
        return SlotOutcome(
            slot_name="Slot 2",
            value="fast-paid-ok",
            model_id="fast-paid",
            model_name="fast-paid",
            used_paid=True,
        )

    stop_event = threading.Event()
    started = time.monotonic()
    res1, res2, warnings = run_parallel_slots(
        _slow_slot1,
        _fast_slot2,
        secondary_wait_seconds=0.1,
        stop_event=stop_event,
    )
    elapsed = time.monotonic() - started
    release_hung.set()

    assert elapsed < 1.0
    assert res1 is None
    assert res2 is not None and res2.value == "fast-paid-ok"
    assert stop_event.is_set()
    assert any("Slot 1" in w and "Zeitlimit" in w for w in warnings)


def test_execute_tiered_structured_uses_free_timeout_skips_failed_merge_and_emits_actions() -> None:
    repo: BrainRepository = create_brain_repository(sqlite_path=":memory:", seed_defaults=False)
    slow_free = _make_oai_model("or/slow-free", is_free=True)
    backup_free = _make_oai_model("groq/backup-free", is_free=True)
    paid_gemini = _make_gemini_paid_model("gemini-4-neon")
    repo.upsert_models_batch([slow_free, backup_free, paid_gemini])
    repo.upsert_sequence(
        TierSequenceConfig(
            tier=BrainTier.PAID,
            model_sequence=[slow_free.id, backup_free.id],
            paid_model_sequence=[paid_gemini.id],
            slot1_model_sequence=[slow_free.id, backup_free.id],
            slot2_model_sequence=[paid_gemini.id],
            merge_model_sequence=[slow_free.id, backup_free.id],
            slot1_uses_paid=False,
            slot2_uses_paid=True,
        )
    )

    secrets = BrainSecrets(
        openrouter_api_key="or-free-key",
        gemini_paid_api_key="AIzaSyPaidKeyTest123",
    )
    recorded_calls: list[tuple[str, bool, float]] = []
    actions: list[str] = []

    class _FakeRunner:
        def __init__(self) -> None:
            self._cooled: set[tuple[str, bool]] = set()

        def mark_model_timeout(self, model_id: str, *, paid: bool = False) -> None:
            self._cooled.add((model_id, paid))

        def is_model_in_cooldown(self, model_id: str, *, paid: bool = False) -> bool:
            return (model_id, paid) in self._cooled

        def order_candidates_with_cooldown(
            self, candidates: list[AIModelSpec], *, paid: bool = False
        ) -> list[AIModelSpec]:
            return [m for m in candidates if (m.id, paid) not in self._cooled] + [
                m for m in candidates if (m.id, paid) in self._cooled
            ]

        def run_structured(
            self,
            model: AIModelSpec,
            prompt: str,  # noqa: ARG002
            schema_cls: type[_ReportSchema],
            **kwargs: Any,
        ) -> _ReportSchema:
            use_paid = bool(kwargs.get("allow_paid"))
            timeout_s = float(kwargs.get("timeout_seconds") or 0.0)
            recorded_calls.append((model.id, use_paid, timeout_s))
            if model.id == slow_free.id:
                raise TimeoutError("Read timed out")
            return schema_cls(title=f"Title from {model.id}", summary=f"Summary from {model.id}")

    try:
        res = execute_tiered_structured_with_details(
            repo,
            secrets,
            _FakeRunner(),  # type: ignore[arg-type]
            "Synthesize report",
            _ReportSchema,
            tier=BrainTier.PAID,
            paid_allowed=True,
            on_action=actions.append,
        )
    finally:
        repo.close()

    assert res.merge_strategy == "dual_merged"
    assert res.parsed.title == f"Title from {paid_gemini.id}"
    # Free Slot 1 uses Free timeout (45s), Paid Slot 2 & Paid Merge use 180s
    free_timeouts = [t for mid, paid, t in recorded_calls if not paid]
    paid_timeouts = [t for mid, paid, t in recorded_calls if paid]
    assert free_timeouts and all(t == 45.0 for t in free_timeouts)
    assert paid_timeouts and all(t == 180.0 for t in paid_timeouts)
    # Failed slow_free in Slot 1 must NOT be retried in Merge
    assert [mid for mid, _, _ in recorded_calls].count(slow_free.id) == 1
    assert any("Slot 1" in a for a in actions)
    assert any("Merge via" in a for a in actions)


def test_merge_structured_uses_free_timeout_for_free_merge_candidate() -> None:
    from ai_brain.merger import merge_structured_outcomes

    free_merge = _make_oai_model("groq/merge-free", is_free=True)
    recorded_timeouts: list[tuple[str, bool, float]] = []

    class _FakeMergeRunner:
        def run_structured(
            self,
            model: AIModelSpec,
            prompt: str,  # noqa: ARG002
            schema_cls: type[_ReportSchema],
            **kwargs: Any,
        ) -> _ReportSchema:
            recorded_timeouts.append(
                (model.id, bool(kwargs.get("allow_paid")), float(kwargs.get("timeout_seconds") or 0.0))
            )
            return schema_cls(title="Merged", summary="Merged summary")

    slot1 = SlotOutcome(
        slot_name="Slot 1",
        value=_ReportSchema(title="A", summary="Summary A"),
        model_id="free-1",
        model_name="free-1",
        used_paid=False,
    )
    slot2 = SlotOutcome(
        slot_name="Slot 2",
        value=_ReportSchema(title="B", summary="Summary B"),
        model_id="paid-2",
        model_name="paid-2",
        used_paid=True,
    )
    res = merge_structured_outcomes(
        slot1,
        slot2,
        original_prompt="Synthesize",
        schema_cls=_ReportSchema,
        runner=_FakeMergeRunner(),  # type: ignore[arg-type]
        tier=BrainTier.PAID,
        merge_candidates=[(free_merge, False)],
        timeout_seconds=180.0,
        free_timeout_seconds=45.0,
    )
    assert res.merge_strategy == "dual_merged"
    assert recorded_timeouts == [("groq/merge-free", False, 45.0)]

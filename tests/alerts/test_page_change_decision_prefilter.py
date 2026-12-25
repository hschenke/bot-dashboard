"""Unit tests for automatic `gemini-decision-2` pre-filtering in `PageChangeDetector` & `WebSearchDetector`."""

from __future__ import annotations

from typing import TypeVar

import pytest
from ai_brain import YesNoDecision
from pydantic import BaseModel
from src.alerts.detectors.http_client import SafeHttpFetcher, SafeHttpResponse
from src.alerts.detectors.page_change_detector import PageChangeDetector
from src.alerts.detectors.web_search_detector import WebSearchDetector
from src.alerts.enums import DetectorType
from src.alerts.models import AlertRule, DiscoveredItem
from src.alerts.schemas import AiChangeEvaluation, AiDiscoveredMatch, AiSearchEvaluation
from src.alerts.settings import _parse_bool, _parse_confidence

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class StubHttpFetcher(SafeHttpFetcher):
    def __init__(self, html: str) -> None:
        self._html = html

    def fetch(self, url: str) -> SafeHttpResponse:
        return SafeHttpResponse(
            final_url=url,
            status_code=200,
            content_type="text/html",
            text=self._html,
            elapsed_ms=10,
        )


class StubDecisionGateway:
    def __init__(
        self,
        decision: YesNoDecision | None = None,
        decision_error: Exception | None = None,
        structured: BaseModel | None = None,
        *,
        decision_available: bool = True,
    ) -> None:
        self._decision = decision
        self._decision_error = decision_error
        self._decision_available = decision_available
        self._structured = structured or AiChangeEvaluation(
            relevant_change=True,
            extracted_status="Verfügbar",
            summary="Produkt ist wieder auf Lager.",
        )
        self.decision_calls = 0
        self.structured_calls = 0

    def is_decision_available(self, *, tier: str = "free") -> bool:
        return self._decision_available

    def decide_yes_no(self, input_text: str, instructions: str, *, tier: str = "free") -> YesNoDecision:
        self.decision_calls += 1
        if self._decision_error is not None:
            raise self._decision_error
        assert self._decision is not None
        return self._decision

    def generate_structured(
        self, prompt: str, system_instruction: str, schema_cls: type[SchemaT], *, tier: str = "free"
    ) -> SchemaT:
        self.structured_calls += 1
        return self._structured  # type: ignore[return-value]

    def generate_grounded_structured(
        self, prompt: str, system_instruction: str, schema_cls: type[SchemaT], *, tier: str = "free"
    ) -> SchemaT:
        return self._structured  # type: ignore[return-value]


class LegacyGatewayNoDecision:
    def __init__(self) -> None:
        self.structured_calls = 0

    def generate_structured(self, prompt: str, system_instruction: str, schema_cls: type[SchemaT]) -> SchemaT:
        self.structured_calls += 1
        return AiChangeEvaluation(
            relevant_change=False,
            extracted_status="Irrelevant",
            summary="Nur Footer geändert.",
        )  # type: ignore[return-value]

    def generate_grounded_structured(self, prompt: str, system_instruction: str, schema_cls: type[SchemaT]) -> SchemaT:
        return self.generate_structured(prompt, system_instruction, schema_cls)


def _rule() -> AlertRule:
    return AlertRule(
        id="r1",
        title="Shop Stock",
        user_prompt="Melde wenn lieferbar",
        detector_type=DetectorType.PAGE_CHANGE,
        target_url="https://shop.example.com/item",
        condition_description="Produkt ist wieder auf Lager",
        last_content_hash="old_hash_00000000000000",
        created_at="2026-12-24T10:00:00+00:00",
        updated_at="2026-12-24T10:00:00+00:00",
    )


class StubSearchProvider:
    def __init__(self, items: list[DiscoveredItem]) -> None:
        self._items = items

    def search(self, query: str, *, tier: str = "free") -> list[DiscoveredItem]:
        return list(self._items)


def _search_rule() -> AlertRule:
    return AlertRule(
        id="ws1",
        title="Mietwohnungen Leipzig",
        user_prompt="3-Zimmer-Mietwohnung in Leipzig",
        detector_type=DetectorType.WEB_SEARCH,
        search_query="3 Zimmer Mietwohnung Leipzig",
        condition_description="Neue 3-Zimmer-Mietwohnung in Leipzig",
        created_at="2026-12-24T10:00:00+00:00",
        updated_at="2026-12-24T10:00:00+00:00",
    )


def _search_candidates() -> list[DiscoveredItem]:
    return [
        DiscoveredItem(
            fingerprint="fp1",
            title="Schreibtisch gebraucht",
            url="https://example.com/ad/1",
            summary="Holztisch abzugeben",
        )
    ]


def test_prefilter_enabled_by_default_when_available() -> None:
    gw = StubDecisionGateway(decision=YesNoDecision("d", 0.05, 0.95, False))
    det = PageChangeDetector(StubHttpFetcher("<html><body>Footer 11:15</body></html>"), gw)
    finding = det.evaluate(_rule())
    assert gw.decision_calls == 1
    assert gw.structured_calls == 0
    assert finding.condition_met is False


def test_prefilter_explicitly_disabled_skips_decision_call() -> None:
    gw = StubDecisionGateway(decision=YesNoDecision("d", 0.05, 0.95, False))
    det = PageChangeDetector(
        StubHttpFetcher("<html><body>Sofort lieferbar</body></html>"),
        gw,
        decision_prefilter_enabled=False,
    )
    finding = det.evaluate(_rule())
    assert gw.decision_calls == 0
    assert gw.structured_calls == 1
    assert finding.condition_met is True


def test_prefilter_unavailable_gateway_skips_decision_call() -> None:
    gw = StubDecisionGateway(decision=YesNoDecision("d", 0.05, 0.95, False), decision_available=False)
    det = PageChangeDetector(StubHttpFetcher("<html><body>Sofort lieferbar</body></html>"), gw)
    finding = det.evaluate(_rule())
    assert gw.decision_calls == 0
    assert gw.structured_calls == 1
    assert finding.condition_met is True


def test_prefilter_high_confidence_negative_short_circuits() -> None:
    gw = StubDecisionGateway(decision=YesNoDecision("d", 0.05, 0.95, False))
    det = PageChangeDetector(
        StubHttpFetcher("<html><body>Footer 11:15</body></html>"),
        gw,
        decision_prefilter_enabled=True,
        decision_prefilter_confidence=0.80,
    )
    finding = det.evaluate(_rule())
    assert gw.decision_calls == 1
    assert gw.structured_calls == 0
    assert finding.condition_met is False
    assert finding.measured_display == "Irrelevante Änderung"
    assert finding.diagnostics is not None
    assert "Prefilter: irrelevant" in finding.diagnostics.llm_status


def test_prefilter_uncertain_negative_falls_back_to_structured() -> None:
    gw = StubDecisionGateway(decision=YesNoDecision("d", 0.35, 0.65, False))
    det = PageChangeDetector(
        StubHttpFetcher("<html><body>Status unklar</body></html>"),
        gw,
        decision_prefilter_enabled=True,
        decision_prefilter_confidence=0.80,
    )
    finding = det.evaluate(_rule())
    assert gw.decision_calls == 1
    assert gw.structured_calls == 1
    assert finding.condition_met is True


def test_prefilter_positive_escalates_to_structured() -> None:
    gw = StubDecisionGateway(decision=YesNoDecision("d", 0.92, 0.92, True))
    det = PageChangeDetector(
        StubHttpFetcher("<html><body>Sofort lieferbar</body></html>"),
        gw,
        decision_prefilter_enabled=True,
        decision_prefilter_confidence=0.80,
    )
    finding = det.evaluate(_rule())
    assert gw.decision_calls == 1
    assert gw.structured_calls == 1
    assert finding.condition_met is True


def test_prefilter_error_fails_open_to_structured() -> None:
    gw = StubDecisionGateway(decision_error=RuntimeError("API timeout"))
    det = PageChangeDetector(
        StubHttpFetcher("<html><body>Sofort lieferbar</body></html>"),
        gw,
        decision_prefilter_enabled=True,
    )
    finding = det.evaluate(_rule())
    assert gw.decision_calls == 1
    assert gw.structured_calls == 1
    assert finding.condition_met is True


def test_prefilter_legacy_gateway_without_decide_fails_open() -> None:
    gw = LegacyGatewayNoDecision()
    det = PageChangeDetector(
        StubHttpFetcher("<html><body>Footer 11:16</body></html>"),
        gw,
        decision_prefilter_enabled=True,
    )
    finding = det.evaluate(_rule())
    assert gw.structured_calls == 1
    assert finding.condition_met is False


def test_web_search_prefilter_short_circuits_high_confidence_no_match() -> None:
    gw = StubDecisionGateway(decision=YesNoDecision("d", 0.04, 0.96, False))
    det = WebSearchDetector(StubHttpFetcher(""), gw, search_provider=StubSearchProvider(_search_candidates()))
    finding = det.evaluate(_search_rule())
    assert gw.decision_calls == 1
    assert gw.structured_calls == 0
    assert finding.condition_met is False
    assert finding.items == ()
    assert finding.diagnostics is not None
    assert "Prefilter: no match" in finding.diagnostics.llm_status


def test_web_search_prefilter_falls_back_on_uncertain_positive_error_or_unavailable() -> None:
    match_eval = AiSearchEvaluation(
        condition_met=True,
        summary="1 Wohnung gefunden.",
        matches=[AiDiscoveredMatch(title="3-Zi Wohnung", url="https://example.com/2", summary="75 qm")],
    )
    for gw in (
        StubDecisionGateway(decision=YesNoDecision("d", 0.35, 0.65, False), structured=match_eval),
        StubDecisionGateway(decision=YesNoDecision("d", 0.91, 0.91, True), structured=match_eval),
        StubDecisionGateway(decision_error=RuntimeError("timeout"), structured=match_eval),
        StubDecisionGateway(decision=YesNoDecision("d", 0.05, 0.95, False), decision_available=False, structured=match_eval),
    ):
        det = WebSearchDetector(StubHttpFetcher(""), gw, search_provider=StubSearchProvider(_search_candidates()))
        finding = det.evaluate(_search_rule())
        assert gw.structured_calls == 1
        assert finding.condition_met is True

    gw_off = StubDecisionGateway(decision=YesNoDecision("d", 0.05, 0.95, False), structured=match_eval)
    det_off = WebSearchDetector(
        StubHttpFetcher(""),
        gw_off,
        search_provider=StubSearchProvider(_search_candidates()),
        decision_prefilter_enabled=False,
    )
    assert det_off.evaluate(_search_rule()).condition_met is True
    assert gw_off.decision_calls == 0
    assert gw_off.structured_calls == 1


def test_settings_parsers_handle_bool_and_clamp_confidence() -> None:
    assert _parse_bool("true", False) is True
    assert _parse_bool("0", True) is False
    assert _parse_bool("invalid", False) is False
    assert _parse_confidence("0.85", 0.80) == pytest.approx(0.85)
    assert _parse_confidence("0.10", 0.80) == pytest.approx(0.50)
    assert _parse_confidence("1.50", 0.80) == pytest.approx(0.99)
    assert _parse_confidence("bad", 0.80) == pytest.approx(0.80)

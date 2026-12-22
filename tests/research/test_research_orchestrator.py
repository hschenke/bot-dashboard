"""Unit tests for the 3-model Research Orchestrator (search -> fan-out -> merge -> notify)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from ai_brain.enums import BrainTier, ModelProvider
from ai_brain.models import AIModelSpec, BrainCitation, BrainGenerationResult, BrainStructuredResult
from src.research.enums import JobStatus, ResearchDepth
from src.research.models import ResearchRequest
from src.research.orchestrator import ResearchOrchestrator
from src.research.settings import ResearchSettings
from src.research.storage.repository import SqlResearchRepository
from src.storage.sqlite_executor import SqliteExecutor


def _fake_model(mid: str, supports_search: bool = True) -> AIModelSpec:
    return AIModelSpec(
        id=mid,
        name=mid,
        provider=ModelProvider.GOOGLE_GEMINI,
        model_id=mid,
        tier_hint=BrainTier.FREE,
        supports_google_search=supports_search,
    )


class _FakeBrain:
    def __init__(self, *, fail_model: str = "") -> None:
        self.fail_model = fail_model
        self.search_calls = 0
        self.draft_calls: list[str] = []
        self.merge_calls: list[str] = []

    def search(self, query: str, **kwargs):  # noqa: ARG002
        self.search_calls += 1
        return SimpleNamespace(
            citations=[
                BrainCitation(url="https://example.com/a", title="Source A", snippet="Fact A"),
                BrainCitation(url="https://example.com/b", title="Source B", snippet="Fact B"),
            ],
            tools_executed=["yahoo_search"],
        )

    def fetch_page(self, url: str, **kwargs):  # noqa: ARG002
        return SimpleNamespace(title="Page Title", text_content=f"Extracted body from {url}")

    def select_diverse_models(self, **kwargs):  # noqa: ARG002
        selected = [
            (_fake_model("gemini-4-hydrogen"), False),
            (_fake_model("gemini-3.8-flash"), False),
            (_fake_model("gemma-4-31b-it", supports_search=False), False),
        ]
        return selected, selected[:2], []

    def run_model_text(self, model_id: str, prompt: str, **kwargs):  # noqa: ARG002
        self.draft_calls.append(model_id)
        if model_id == self.fail_model:
            raise RuntimeError("Simulated 503 overload")
        return BrainGenerationResult(
            text=f"- **Item {model_id}**: Great fact ([Extra](https://extra.example/{model_id}))",
            tier=BrainTier.FREE,
            model_used=model_id,
            models_used=[model_id],
            citations=[BrainCitation(url=f"https://extra.example/{model_id}", title=f"Extra {model_id}")],
            tools_executed=["google_search"] if model_id.startswith("gemini") else [],
            latency_ms=1200,
            input_tokens=100,
            output_tokens=60,
            thought_tokens=10,
            estimated_cost_usd=0.0,
        )

    def run_model_structured(self, model_id: str, prompt: str, schema_cls, **kwargs):  # noqa: ARG002
        self.merge_calls.append(model_id)
        parsed = schema_cls(
            report_title="Merged Super Report",
            executive_summary="Combined facts from surviving models.",
            key_takeaways=["Fact 1", "Fact 2"],
            body_markdown="## Summary\n\n- **Winner**: Verified data.",
        )
        return BrainStructuredResult(
            parsed=parsed,
            model_used=model_id,
            models_used=[model_id],
            tier=BrainTier.FREE,
            input_tokens=200,
            output_tokens=90,
            thought_tokens=15,
            estimated_cost_usd=0.0,
            latency_ms=800,
        )


def test_orchestrator_runs_shared_search_three_drafts_and_master_merge() -> None:
    repo = SqlResearchRepository(SqliteExecutor(":memory:"))
    repo.initialize_schema()
    job = repo.create_job(ResearchRequest(topic="Top 3 coffee shops Berlin", depth=ResearchDepth.FREE))
    brain = _FakeBrain()
    notifier = MagicMock()
    notifier.notify_report_ready.return_value = True
    settings = ResearchSettings(email_to="test@example.com")

    report = ResearchOrchestrator(settings, repo, brain, notifier=notifier).execute_job(job.id)
    assert report is not None
    assert brain.search_calls == 1
    assert set(brain.draft_calls) == {"gemini-4-hydrogen", "gemini-3.8-flash", "gemma-4-31b-it"}
    assert brain.merge_calls == ["gemini-4-hydrogen"]
    assert report.models_attempted == 3
    assert report.models_succeeded == 3
    assert report.merger_model_id == "gemini-4-hydrogen"
    assert len(report.model_drafts) == 3
    assert report.input_tokens == 500
    assert report.output_tokens == 270
    assert len(report.citations) >= 5
    saved_job = repo.get_job(job.id)
    assert saved_job is not None and saved_job.status == JobStatus.COMPLETED
    assert saved_job.email_sent is True
    notifier.notify_report_ready.assert_called_once()


def test_orchestrator_degrades_gracefully_when_one_model_fails() -> None:
    repo = SqlResearchRepository(SqliteExecutor(":memory:"))
    repo.initialize_schema()
    job = repo.create_job(ResearchRequest(topic="Python async benchmarks", depth=ResearchDepth.FREE))
    brain = _FakeBrain(fail_model="gemini-3.8-flash")

    report = ResearchOrchestrator(ResearchSettings(), repo, brain).execute_job(job.id)
    assert report is not None
    assert report.models_attempted == 3
    assert report.models_succeeded == 2
    failed = [d for d in report.model_drafts if d.status == "failed"]
    assert len(failed) == 1 and failed[0].model_id == "gemini-3.8-flash"
    assert "Partial fan-out: 2/3 models succeeded." in report.content_markdown

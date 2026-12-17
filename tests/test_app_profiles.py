"""Comprehensive tests for app/task profiles, resolver, version status, and execution."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from ai_brain import (
    BRAIN_VERSION,
    AIWebsearchBrain,
    AppProfileSpec,
    BrainAuthError,
    BrainCitation,
    BrainFetchedPage,
    BrainSecrets,
    BrainTier,
    ExecutionMode,
    ModelPreference,
    PaidSearchMode,
    SearchPolicySpec,
    SourceScope,
    TaskModality,
    TaskOverrideSpec,
    TaskProfileSpec,
    ToolCategory,
    ToolSelectionMode,
    build_task_preset,
    build_version_status,
    create_brain_repository,
    format_version_caption,
    is_version_newer,
    resolve_task_plan,
)
from pydantic import BaseModel


class _DummySchema(BaseModel):
    title: str
    score: int


def _research_profile() -> AppProfileSpec:
    return AppProfileSpec(
        app_id="research-bot",
        display_name="Research-Bot",
        icon="🔬",
        description="Deep multi-step web research",
        app_version="0.24.0",
        tasks=[
            build_task_preset("structured_fast", task_id="plan", label="Plan"),
            build_task_preset("web_search", task_id="search", label="Web Search"),
            build_task_preset(
                "grounded_ask",
                task_id="investigate",
                label="Investigate",
                paid_execution_mode=ExecutionMode.SINGLE,
            ),
            build_task_preset(
                "structured_quality",
                task_id="synthesize",
                label="Synthesize",
                paid_execution_mode=ExecutionMode.DUAL_MERGE,
            ),
        ],
    )


def test_profile_registration_idempotency_authz_and_override_preservation(tmp_path: Path) -> None:
    repo = create_brain_repository(sqlite_path=tmp_path / "profiles.db")
    admin = AIWebsearchBrain.for_dashboard(repo, BrainSecrets())
    fleet_key, _ = admin.issue_fleet_key()

    bot_research = AIWebsearchBrain.connect(
        connection_key=fleet_key,
        caller="Research-Bot",
        sqlite_path=tmp_path / "profiles.db",
    )
    saved = bot_research.register_app_profile(_research_profile())
    assert saved.app_id == "research-bot"
    assert saved.display_name == "Research-Bot"
    assert saved.installed_brain_version == BRAIN_VERSION
    assert len(saved.tasks) == 4

    # Non-admin cannot register a foreign app profile or set overrides
    with pytest.raises(BrainAuthError):
        bot_research.register_app_profile(
            AppProfileSpec(app_id="alert-bot", tasks=[build_task_preset("text_fast", task_id="eval")])
        )
    with pytest.raises(BrainAuthError):
        bot_research.set_task_override("research-bot", "plan", TaskOverrideSpec(thinking_level="low"))

    # Second registration within refresh window does not spam access logs
    before_logs = len(admin.list_access_logs(limit=50))
    bot_research.register_app_profile(_research_profile())
    after_logs = len(admin.list_access_logs(limit=50))
    assert after_logs == before_logs

    # Admin sets override on 'investigate', and re-registration preserves it while dropping removed tasks
    admin.set_task_override(
        "research-bot",
        "investigate",
        TaskOverrideSpec(paid_execution_mode=ExecutionMode.DUAL_MERGE, max_search_tools=2),
    )
    updated_incoming = AppProfileSpec(
        app_id="research-bot",
        display_name="Research-Bot",
        icon="🔬",
        app_version="0.25.0",
        tasks=[
            build_task_preset("structured_fast", task_id="plan", label="Plan"),
            build_task_preset("grounded_ask", task_id="investigate", label="Investigate"),
        ],
    )
    merged = bot_research.register_app_profile(updated_incoming)
    assert "investigate" in merged.overrides
    eff = merged.effective_task("investigate")
    assert eff is not None
    assert eff.paid_execution_mode == ExecutionMode.DUAL_MERGE
    assert eff.search.max_search_tools == 2

    bot_research.close()
    admin.close()


def test_resolve_task_plan_modality_fast_cheap_single_vs_dual() -> None:
    repo = create_brain_repository(sqlite_path=":memory:")
    models = repo.list_models()
    tools = repo.list_tools()
    seqs = repo.list_sequences()

    video_task = build_task_preset(
        "video_analysis",
        task_id="video_metadata",
        paid_execution_mode=ExecutionMode.SINGLE,
    )
    v_free = resolve_task_plan(models, tools, seqs, video_task, BrainTier.FREE, paid_allowed=False)
    assert all("gemma" not in m.id for m in v_free.slot1_models)
    assert v_free.estimated_cost_usd == 0.0

    v_paid = resolve_task_plan(models, tools, seqs, video_task, BrainTier.PAID, paid_allowed=True)
    assert v_paid.execution_mode == ExecutionMode.SINGLE
    assert v_paid.slot1_paid is True
    assert v_paid.slot2_models == ()
    assert v_paid.merge_models == ()
    assert v_paid.estimated_cost_usd > 0.0
    assert v_paid.estimated_alt_mode_cost_usd >= v_paid.estimated_cost_usd
    v_dual_task = build_task_preset(
        "video_analysis",
        task_id="video_metadata",
        paid_execution_mode=ExecutionMode.DUAL_MERGE,
    )
    v_dual = resolve_task_plan(models, tools, seqs, v_dual_task, BrainTier.PAID, paid_allowed=True)
    assert v_dual.estimated_cost_usd == v_paid.estimated_alt_mode_cost_usd

    fast_task = TaskProfileSpec(
        task_id="plan",
        modality=TaskModality.STRUCTURED,
        structured=True,
        model_preference=ModelPreference.FAST_CHEAP,
    )
    f_free = resolve_task_plan(models, tools, seqs, fast_task, BrainTier.FREE, paid_allowed=False)
    assert "lite" in f_free.slot1_models[0].id or "flash" in f_free.slot1_models[0].id or "26b" in f_free.slot1_models[0].id
    assert f_free.thinking_level == "low"

    synth_task = build_task_preset(
        "structured_quality",
        task_id="synthesize",
        paid_execution_mode=ExecutionMode.DUAL_MERGE,
    )
    s_paid = resolve_task_plan(models, tools, seqs, synth_task, BrainTier.PAID, paid_allowed=True)
    assert s_paid.execution_mode == ExecutionMode.DUAL_MERGE
    assert len(s_paid.slot1_models) >= 1 and s_paid.slot1_paid is False
    assert len(s_paid.slot2_models) >= 1 and s_paid.slot2_paid is True
    assert len(s_paid.merge_models) >= 1


def test_task_scoped_search_no_trailing_early_stop_rerank_and_paid_search(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = create_brain_repository(sqlite_path=":memory:")
    brain = AIWebsearchBrain.for_dashboard(
        repo,
        BrainSecrets(gemini_free_api_key="AIzaSyFree", gemini_paid_api_key="AIzaSyPaid", serper_api_key="serper-123"),
    )
    executed_tools: list[str] = []

    def _fake_search(tool, q, **kw):
        executed_tools.append(tool.id)
        if tool.id == "yahoo_search":
            return [
                BrainCitation(
                    url="https://example.org/low",
                    title="Unrelated entry",
                    snippet="short",
                    source_tool="yahoo_search",
                ),
                BrainCitation(
                    url="https://example.org/best",
                    title="Bahnstreik Deutschland aktuell",
                    snippet="Ausfuehrliche Details zum Bahnstreik und Streikplan morgen in Deutschland.",
                    source_tool="yahoo_search",
                ),
            ]
        return [
            BrainCitation(
                url=f"https://example.org/{tool.id}",
                title=f"{tool.id} Bahnstreik",
                snippet="Wichtige Meldung zum Bahnstreik morgen in Deutschland mit Fahrplan.",
                source_tool=tool.id,
            )
        ]

    monkeypatch.setattr("ai_brain.execution.execute_search_tool", _fake_search)

    # 1. Scope=LOCAL: only WEB_SEARCH / AI_GROUNDING + gemini_google_maps (never open_meteo or arxiv)
    local_task = build_task_preset("web_search", task_id="local_q", search={"max_search_tools": 3})
    local_res = brain.search("Vietnamesische Restaurants Berlin", task=local_task, source_scope=SourceScope.LOCAL)
    assert "open_meteo" not in local_res.tools_executed
    assert "arxiv_api" not in local_res.tools_executed
    assert "tagesschau_rss" not in local_res.tools_executed
    assert "gemini_google_maps" in local_res.tools_executed

    # 2. Scope=NEWS with early_stop_min_hits=2 + global citation reranking
    executed_tools.clear()
    news_task = TaskProfileSpec(
        task_id="news_fast",
        search=SearchPolicySpec(
            enabled=True,
            max_search_tools=2,
            selection_mode=ToolSelectionMode.PRIORITY,
            allow_trailing_tools=False,
            early_stop_min_hits=2,
            default_source_scope=SourceScope.NEWS,
        ),
    )
    news_res = brain.search("Bahnstreik Deutschland", task=news_task)
    assert "arxiv_api" not in news_res.tools_executed
    # Global rerank puts matching detailed citation first even if yahoo returned unrelated first
    assert news_res.citations[0].url != "https://example.org/low"

    # 3. Paid search FREE_FIRST uses serper_search in PAID tier (previously hardcoded allow_paid=False blocked paid search)
    paid_search_task = TaskProfileSpec(
        task_id="alert_search_escalated",
        search=SearchPolicySpec(
            enabled=True,
            allowed_categories=[ToolCategory.WEB_SEARCH, ToolCategory.NEWS_SEARCH],
            preferred_tools=["serper_search", "yahoo_search"],
            max_search_tools=2,
            allow_trailing_tools=False,
            paid_search=PaidSearchMode.FREE_FIRST,
        ),
    )
    esc_res = brain.search("Bahnstreik", tier=BrainTier.PAID, task=paid_search_task)
    assert "serper_search" in esc_res.tools_executed
    brain.close()


def test_ask_with_search_disabled_and_on_demand_scrape(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = create_brain_repository(sqlite_path=":memory:")
    mock_client = MagicMock()
    mock_interaction = MagicMock()
    mock_interaction.output_text = "Kurzes Briefing"
    mock_interaction.steps = []
    mock_client.interactions.create.return_value = mock_interaction

    brain = AIWebsearchBrain.for_dashboard(
        repo,
        BrainSecrets(gemini_free_api_key="AIzaSyFree", gemini_paid_api_key="AIzaSyPaid"),
        genai_client=mock_client,
    )
    search_calls: list[str] = []
    scrape_calls: list[str] = []
    monkeypatch.setattr(
        "ai_brain.execution.execute_search_tool",
        lambda tool, q, **_kw: search_calls.append(tool.id) or [
            BrainCitation(url="https://example.org/1", title="Hit", snippet="x" * 200, source_tool=tool.id),
            BrainCitation(url="https://example.org/2", title="Hit2", snippet="y" * 200, source_tool=tool.id),
            BrainCitation(url="https://example.org/3", title="Hit3", snippet="z" * 200, source_tool=tool.id),
        ],
    )
    monkeypatch.setattr(
        "ai_brain.execution.execute_extractor_tool",
        lambda tool, url, **_kw: scrape_calls.append(url) or BrainFetchedPage(
            url=url, title="P", text_content="content", extractor_used=tool.id, latency_ms=10
        ),
    )

    # Search disabled task: 0 search calls, 0 scrape calls, single paid call
    briefing_task = build_task_preset("text_quality", task_id="briefing", paid_execution_mode=ExecutionMode.SINGLE)
    res_no_search = brain.ask("Fasse meine Nachrichten zusammen", tier=BrainTier.PAID, task=briefing_task)
    assert res_no_search.tools_executed == []
    assert res_no_search.pages_fetched == 0
    assert search_calls == []
    assert scrape_calls == []
    assert res_no_search.merge_strategy == "single"

    # ON_DEMAND scrape skips scraping when >= 3 rich snippets (>= 140 chars avg)
    ask_task = build_task_preset("grounded_ask", task_id="investigate")
    res_rich = brain.ask("Python", tier=BrainTier.FREE, task=ask_task)
    assert len(search_calls) >= 1
    assert scrape_calls == []
    assert res_rich.pages_fetched == 0
    brain.close()


def test_video_task_paid_single_mode_runs_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = create_brain_repository(sqlite_path=tmp_path / "vid_single.db")
    calls: list[str] = []

    class _FakeClient:
        def __init__(self, api_key: str = "") -> None:
            self.api_key = api_key
            self.files = SimpleNamespace(
                upload=lambda file, config=None: SimpleNamespace(name="files/v1", uri="https://f/v1", state="ACTIVE", mime_type="video/mp4"),
                get=lambda name: SimpleNamespace(name=name, uri="https://f/v1", state="ACTIVE", mime_type="video/mp4"),
                delete=lambda name: None,
            )
            self.interactions = SimpleNamespace(create=self._create)

        def _create(self, **kw):
            calls.append(str(kw.get("model")))
            return SimpleNamespace(output_text='{"title":"Demo","score":99}', usage=None)

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _FakeClient)
    brain = AIWebsearchBrain.for_dashboard(
        repo, BrainSecrets(gemini_free_api_key="AIzaSyFree", gemini_paid_api_key="AIzaSyPaid")
    )
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 32)
    video_task = build_task_preset("video_analysis", task_id="video_metadata", paid_execution_mode=ExecutionMode.SINGLE)
    res = brain.analyze_video_structured_with_details(
        vid, "Analyze video", _DummySchema, tier=BrainTier.PAID, task=video_task
    )
    assert res.parsed.title == "Demo"
    assert res.merge_strategy == "single"
    assert res.slot_results_count == 1
    assert len(calls) == 1
    brain.close()


def test_version_status_no_downgrade_and_backwards_compat(tmp_path: Path) -> None:
    assert is_version_newer("0.45.0", "0.44.2") is True
    assert is_version_newer("0.44.2", "0.45.0") is False
    assert is_version_newer("v0.45.0", "0.45.0") is False

    up = build_version_status("0.45.0", "0.45.0")
    assert up.status == "Up to date" and up.is_up_to_date is True
    assert "Up to date" in format_version_caption(up)

    stale = build_version_status("0.44.2", "0.45.0")
    assert stale.status == "Update available" and stale.is_up_to_date is False
    assert "Update available" in format_version_caption(stale)

    unk = build_version_status("0.45.0", "")
    assert unk.status == "Unknown"

    repo = create_brain_repository(sqlite_path=tmp_path / "ver.db")
    assert repo.publish_latest_brain_version("0.46.0") == "0.46.0"
    assert repo.publish_latest_brain_version("0.44.0") == "0.46.0"

    admin = AIWebsearchBrain.for_dashboard(create_brain_repository(sqlite_path=tmp_path / "ver2.db"), BrainSecrets())
    state, _ = admin.load_ui_state()
    assert state.latest_brain_version == BRAIN_VERSION
    assert admin.get_version_status().status == "Up to date"
    # Unknown task name degrades gracefully to default execution (no crash)
    assert admin._resolve_task_profile("nonexistent_task") is None
    admin.close()

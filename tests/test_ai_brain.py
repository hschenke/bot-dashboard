"""Umfassende Tests für das AI & Websearch Brain Framework (`ai_brain`)."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from ai_brain import (
    AIModelSpec,
    AIWebsearchBrain,
    BrainSecrets,
    BrainSSRFError,
    BrainTier,
    BrainValidationError,
    ModelProvider,
    PaidBudgetPolicy,
    ProbeStatus,
    ToolCategory,
    ToolSpec,
    create_brain_repository,
    is_preview_or_experimental_model,
)
from ai_brain.security import (
    is_public_ip_address,
    resolve_safe_sqlite_path,
    validate_safe_external_url,
)
from ai_brain.tools.registry import execute_search_tool
from pydantic import BaseModel


class _SampleSchema(BaseModel):
    topic: str
    score: int


def test_ai_brain_security_ssrf_and_path_traversal(tmp_path: Path) -> None:
    assert not is_public_ip_address("127.0.0.1")
    assert not is_public_ip_address("169.254.169.254")
    assert not is_public_ip_address("10.1.2.3")
    assert is_public_ip_address("1.1.1.1")

    with pytest.raises(BrainSSRFError):
        validate_safe_external_url("http://127.0.0.1:8080/admin")
    with pytest.raises(BrainSSRFError):
        validate_safe_external_url("https://metadata.google.internal/computeMetadata/v1/")
    with pytest.raises(BrainSSRFError):
        validate_safe_external_url(
            "https://rebind.example.com",
            dns_resolver=lambda _host, _port: ["10.0.0.5"],
        )

    assert "secret" not in repr(BrainSecrets(gemini_api_key="AIzaSySecret123", groq_api_key="gsk_secret"))
    with pytest.raises(BrainValidationError):
        resolve_safe_sqlite_path(tmp_path, "../../etc/passwd")


def test_default_catalog_contains_research_and_alert_bot_models_and_tools(tmp_path: Path) -> None:
    db_file = tmp_path / "ai_brain.db"
    repo = create_brain_repository(sqlite_path=db_file)
    brain = AIWebsearchBrain.for_dashboard(repo, BrainSecrets())

    model_ids = {m.id for m in brain.list_models()}
    for expected in (
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash-lite",
        "gemma-4-31b-it",
        "gemma-4-26b-a4b-it",
    ):
        assert expected in model_ids
    assert "gemini-4-carbon" not in model_ids
    assert "gemini-4-argon" not in model_ids
    assert "deep-research-preview-04-2026" not in model_ids
    assert "gemini-2.0-flash" not in model_ids
    assert "gemini-2.5-flash" not in model_ids
    neon_spec = brain.get_model("gemini-4-neon")
    assert neon_spec is not None and neon_spec.is_free is False
    gemma_spec = brain.get_model("gemma-4-31b-it")
    assert gemma_spec is not None and gemma_spec.is_free is True and gemma_spec.supports_google_search is False

    tool_ids = {t.id for t in brain.list_tools()}
    for expected_tool in (
        "yahoo_search",
        "searxng_public",
        "duckduckgo_html",
        "duckduckgo_lite",
        "duckduckgo_instant",
        "google_news_rss",
        "wikipedia_api",
        "wikidata_api",
        "hackernews_algolia",
        "reddit_search",
        "arxiv_api",
        "direct_http_fetch",
        "jina_reader",
        "browserbase_fetch",
        "gemini_google_search",
        "gemini_google_maps",
        "gemini_url_context",
        "open_meteo",
    ):
        assert expected_tool in tool_ids
    assert "brave_search" not in tool_ids

    maps_tool = brain.get_tool("gemini_google_maps")
    assert maps_tool is not None and maps_tool.free_quota_limit == 5000 and maps_tool.free_quota_period == "monthly"

    # Persistente Tombstone-Löschung + Reset
    assert brain.remove_tool("wikidata_api") is True
    brain.close()

    reopened_repo = create_brain_repository(sqlite_path=db_file)
    reopened = AIWebsearchBrain.for_dashboard(reopened_repo, BrainSecrets())
    assert "wikidata_api" not in {t.id for t in reopened.list_tools()}
    reopened.reset_defaults()
    assert "wikidata_api" in {t.id for t in reopened.list_tools()}
    reopened.close()


def test_dynamic_crud_custom_tools_and_models(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = create_brain_repository(sqlite_path=":memory:")
    brain = AIWebsearchBrain.for_dashboard(repo, BrainSecrets())

    custom_tool = ToolSpec(
        id="custom_tech_api",
        name="Custom Tech Search API",
        category=ToolCategory.WEB_SEARCH,
        executor_type="custom_json_api",
        endpoint_url="https://api.example.com/search",
        config={"query_param": "q", "items_path": "data.items", "title_field": "name", "url_field": "link", "snippet_field": "summary"},
    )
    saved_tool = brain.add_or_update_tool(custom_tool)
    assert saved_tool.id == "custom_tech_api"

    with pytest.raises(BrainSSRFError):
        brain.add_or_update_tool(custom_tool.model_copy(update={"id": "bad_tool", "endpoint_url": "http://127.0.0.1/"}))

    monkeypatch.setattr(
        "ai_brain.tools.extractors.safe_http_request",
        lambda *_a, **_kw: (
            200,
            "https://api.example.com/search",
            "application/json",
            b'{"data": {"items": [{"name": "Test Hit", "link": "https://example.org/a", "summary": "Detail"}]}}',
        ),
    )
    hits = execute_search_tool(saved_tool, "AI Agents")
    assert len(hits) == 1
    assert hits[0].title == "Test Hit"
    assert hits[0].url == "https://example.org/a"

    rss_tool = ToolSpec(
        id="custom_rss_feed_1",
        name="Custom RSS Feed",
        category=ToolCategory.NEWS_SEARCH,
        executor_type="custom_rss_feed",
        endpoint_url="https://feeds.example.org/news.xml",
    )
    monkeypatch.setattr(
        "ai_brain.tools.extractors.safe_http_request",
        lambda *_a, **_kw: (
            200,
            "https://feeds.example.org/news.xml",
            "application/xml",
            b"<rss><channel><item><title>AI Update</title><link>https://news.example.org/1</link><description>Neu</description></item></channel></rss>",
        ),
    )
    rss_hits = execute_search_tool(rss_tool, "AI")
    assert len(rss_hits) == 1 and rss_hits[0].title == "AI Update"

    custom_model = AIModelSpec(
        id="groq-llama-3.3-70b",
        name="Groq Llama 3.3 70B",
        provider=ModelProvider.OPENAI_COMPATIBLE,
        model_id="llama-3.3-70b-versatile",
        tier_hint=BrainTier.FREE,
        api_key_env="GROQ_API_KEY",
        base_url="https://api.groq.com/openai/v1",
    )
    brain.add_or_update_model(custom_model)
    assert brain.get_model("groq-llama-3.3-70b") is not None
    brain.set_model_enabled("groq-llama-3.3-70b", False)
    assert brain.get_model("groq-llama-3.3-70b").enabled is False  # type: ignore[union-attr]
    brain.close()


def test_auto_sync_discovers_gemini_groq_and_openrouter_models(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = create_brain_repository(sqlite_path=":memory:")
    mock_client = MagicMock()
    mock_client.models.list.return_value = [
        SimpleNamespace(name="models/gemini-3.9-flash", display_name="Gemini 3.9 Flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-3.9-dead", display_name="Gemini Dead", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-3.1-flash-lite-preview", display_name="Gemini 3.1 Flash Lite Preview", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/text-embedding-004", display_name="Embed", supported_actions=["embedContent"]),
    ]
    probed_gemini_calls: list[str] = []

    def _fake_gemini_create(**kwargs: object) -> MagicMock:
        mid = str(kwargs.get("model") or "")
        probed_gemini_calls.append(mid)
        if mid == "gemini-3.9-dead":
            raise RuntimeError("404 NOT_FOUND model unavailable")
        resp = MagicMock()
        resp.output_text = "OK"
        resp.steps = []
        return resp

    mock_client.interactions.create.side_effect = _fake_gemini_create
    secrets = BrainSecrets(
        gemini_api_key="AIzaSyTestKey123",
        groq_api_key="gsk_test_123",
        openrouter_api_key="sk-or-test-123",
    )
    brain = AIWebsearchBrain.for_dashboard(repo, secrets, genai_client=mock_client)

    def _fake_http(_method: str, url: str, json_body: dict[str, object] | None = None, **_kw: object) -> tuple[int, str, str, bytes]:
        if url.endswith("/chat/completions"):
            req_model = str((json_body or {}).get("model") or "")
            if "dead" in req_model:
                return 429, url, "application/json", b'{"error": "rate_limit"}'
            return 200, url, "application/json", b'{"choices": [{"message": {"content": "OK"}}]}'
        if "groq.com" in url:
            return 200, url, "application/json", b'{"data": [{"id": "llama-3.1-8b-instant"}]}'
        if "openrouter.ai" in url:
            return (
                200,
                url,
                "application/json",
                b'{"data": [{"id": "qwen/qwen-2.5:free", "name": "Qwen Free", "pricing": {"prompt": "0", "completion": "0"}}, {"id": "broken/dead:free", "name": "Broken Dead", "pricing": {"prompt": "0", "completion": "0"}}]}',
            )
        return 404, url, "text/plain", b""

    monkeypatch.setattr("ai_brain.discovery.safe_http_request", _fake_http)
    monkeypatch.setattr("ai_brain.llm_runner.safe_http_request", _fake_http)

    summary = brain.auto_sync()
    assert "gemini-3.9-flash" in summary.added_models
    assert "groq/llama-3.1-8b-instant" in summary.added_models
    assert "or/qwen/qwen-2.5-free" in summary.added_models
    assert "gemini-3.9-dead" in summary.skipped_unhealthy
    assert "or/broken/dead-free" in summary.skipped_unhealthy
    assert "gemini-3.1-flash-lite-preview" in summary.skipped_previews
    assert brain.get_model("gemini-3.9-flash") is not None
    assert brain.get_model("gemini-3.9-flash").last_status == ProbeStatus.OK  # type: ignore[union-attr]
    assert brain.get_model("gemini-3.9-dead") is None
    assert brain.get_model("gemini-3.1-flash-lite-preview") is None
    assert brain.get_model("or/broken/dead-free") is None
    assert brain.get_model("text-embedding-004") is None

    # Manuell gelöschte + defekt verworfene Modelle kommen beim nächsten Auto-Sync NICHT zurück
    assert brain.remove_model("gemini-3.9-flash") is True
    probed_gemini_calls.clear()
    summary_again = brain.auto_sync()
    assert brain.get_model("gemini-3.9-flash") is None
    assert brain.get_model("gemini-3.9-dead") is None
    assert brain.get_model("or/broken/dead-free") is None
    assert "gemini-3.9-flash" in summary_again.skipped_excluded
    assert "gemini-3.9-dead" in summary_again.skipped_excluded
    assert "or/broken/dead-free" in summary_again.skipped_excluded
    assert probed_gemini_calls == []

    # Preview-/Experimental-Modelle (inkl. deep-research-preview) bleiben generell immer ausgeschlossen
    assert is_preview_or_experimental_model("deep-research-preview-04-2026") is True
    assert brain.get_model("gemini-3.1-flash-lite-preview") is None
    assert brain.get_model("deep-research-preview-04-2026") is None
    brain.close()


def test_benchmark_optimizes_fast_standard_deep_and_demotes_quota_429(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = create_brain_repository(sqlite_path=":memory:")
    mock_client = MagicMock()
    mock_client.models.list.return_value = [SimpleNamespace(name="models/gemini-3.5-flash-lite")]

    def _fake_create(**kwargs: object) -> MagicMock:
        tools_arg = kwargs.get("tools") or []
        if tools_arg:
            raise RuntimeError("429 TOO_MANY_REQUESTS quota billing required")
        resp = MagicMock()
        resp.output_text = "OK"
        resp.steps = []
        return resp

    mock_client.interactions.create.side_effect = _fake_create
    secrets = BrainSecrets(gemini_api_key="AIzaSyTestKey123")
    brain = AIWebsearchBrain.for_dashboard(repo, secrets, genai_client=mock_client)

    # Probe_tool sauber simulieren (ohne echte Netzaufrufe)
    def _fake_search(tool: ToolSpec, *_args: object, **_kwargs: object) -> list[object]:
        from ai_brain.models import BrainCitation

        if tool.id == "duckduckgo_html":
            return []  # Simuliert Cloud-Blockade -> Blocked
        return [BrainCitation(url=f"https://example.org/{tool.id}", title=f"Hit from {tool.id}", snippet="Details", source_tool=tool.id)]

    def _fake_extract(tool: ToolSpec, url: str, **_kwargs: object) -> object:
        from ai_brain.models import BrainFetchedPage

        return BrainFetchedPage(url=url, title="Python", text_content="Python ist eine Programmiersprache " * 20, extractor_used=tool.id, latency_ms=110)

    monkeypatch.setattr("ai_brain.benchmark.execute_search_tool", _fake_search)
    monkeypatch.setattr("ai_brain.benchmark.execute_extractor_tool", _fake_extract)

    # Standard-Benchmark schont Kontingent-Tools (0 Verbrauch), testet aber Unlimited-Tools
    report_safe = brain.run_benchmark()
    assert report_safe.healthy_models_count >= 5
    assert report_safe.healthy_tools_count >= 8
    assert brain.get_tool("gemini_google_search").last_status == ProbeStatus.UNTESTED  # type: ignore[union-attr]
    assert brain.get_tool("browserbase_fetch").last_status == ProbeStatus.AUTH_MISSING  # type: ignore[union-attr]

    # Mit include_quota_tools=True werden auch Kontingent-Tools live geprüft und bei Quota 429 abgewertet
    report = brain.run_benchmark(include_quota_tools=True)
    assert report.healthy_models_count >= 5
    assert report.healthy_tools_count >= 8

    # Quota-limited & Missing-Key Tools nicht in optimierten Sequenzen bevorzugt
    gg_tool = brain.get_tool("gemini_google_search")
    bb_tool = brain.get_tool("browserbase_fetch")
    ddg_tool = brain.get_tool("duckduckgo_html")
    assert gg_tool is not None and gg_tool.last_status == ProbeStatus.QUOTA_LIMITED
    assert bb_tool is not None and bb_tool.last_status == ProbeStatus.AUTH_MISSING
    assert ddg_tool is not None and ddg_tool.last_status == ProbeStatus.BLOCKED

    free_seq = brain.get_sequence(BrainTier.FREE)
    paid_seq = brain.get_sequence(BrainTier.PAID)

    assert free_seq.enable_page_scraping is True
    assert free_seq.max_search_tools == 4
    assert free_seq.slot1_uses_paid is False
    assert free_seq.slot2_uses_paid is False
    assert free_seq.slot2_model_sequence == []
    assert "duckduckgo_html" not in free_seq.search_tool_sequence

    assert paid_seq.enable_page_scraping is True
    assert paid_seq.max_search_tools == 4
    assert paid_seq.use_deep_agent is False
    assert paid_seq.paid_use_deep_agent is False
    assert len(paid_seq.search_tool_sequence) >= 4

    # Manual Override wird respektiert, bis force_overwrite_sequences=True
    locked = free_seq.model_copy(update={"search_tool_sequence": ["wikipedia_api"], "manual_override": True})
    brain.update_sequence(locked)
    brain.run_benchmark()
    assert brain.get_sequence(BrainTier.FREE).search_tool_sequence == ["wikipedia_api"]
    brain.run_benchmark(force_overwrite_sequences=True)
    assert len(brain.get_sequence(BrainTier.FREE).search_tool_sequence) > 1
    brain.close()


def test_brain_execution_search_ask_structured_and_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = create_brain_repository(sqlite_path=":memory:")
    mock_client = MagicMock()
    mock_interaction = MagicMock()
    mock_interaction.output_text = "Zusammenfassung aus Quellen [Wikipedia](https://de.wikipedia.org/wiki/Python)."
    mock_interaction.steps = []
    mock_client.interactions.create.return_value = mock_interaction

    brain = AIWebsearchBrain.for_dashboard(repo, BrainSecrets(gemini_api_key="AIzaSyTest123"), genai_client=mock_client)

    from ai_brain.models import BrainCitation, BrainFetchedPage

    monkeypatch.setattr(
        "ai_brain.execution.execute_search_tool",
        lambda tool, q, **_kw: [BrainCitation(url=f"https://example.org/{tool.id}", title=f"{tool.id} {q}", snippet="Info", source_tool=tool.id)],
    )
    monkeypatch.setattr(
        "ai_brain.execution.execute_extractor_tool",
        lambda tool, url, **_kw: BrainFetchedPage(url=url, title="Page", text_content="Volltext Inhalt " * 10, extractor_used=tool.id, latency_ms=50),
    )

    search_res = brain.search("Python 3.13", tier=BrainTier.FREE)
    assert len(search_res.tools_executed) == 4
    assert len(search_res.citations) >= 2

    ask_res = brain.ask("Was ist neu in Python?", tier=BrainTier.PAID)
    assert "Zusammenfassung" in ask_res.text
    assert ask_res.pages_fetched >= 1
    assert ask_res.used_heuristic_fallback is False

    # Structured Output
    mock_interaction.output_text = '{"topic": "KI", "score": 95}'
    parsed, used_model = brain.generate_structured("Bewerte KI", _SampleSchema, tier=BrainTier.FREE)
    assert parsed.topic == "KI" and parsed.score == 95
    assert used_model

    # Export & Import Roundtrip
    exported_json = brain.export_snapshot_json()
    exported_yaml = brain.export_snapshot_yaml()
    assert "yahoo_search" in exported_yaml
    brain.remove_tool("arxiv_api")
    brain.import_snapshot_json(exported_json)
    assert brain.get_tool("arxiv_api") is not None

    # Heuristik-Fallback ohne API Keys
    no_key_brain = AIWebsearchBrain.for_dashboard(create_brain_repository(sqlite_path=":memory:"), BrainSecrets())
    fb_res = no_key_brain.ask("Python", tier=BrainTier.FREE)
    assert fb_res.used_heuristic_fallback is True
    assert "Recherche-Ergebnis" in fb_res.text
    no_key_brain.close()
    brain.close()


def test_cleanup_unhealthy_items_and_write_only_secrets_vault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_brain.models import BenchmarkEntry, BenchmarkReport, BrainFetchedPage

    db_file = tmp_path / "vault_and_cleanup.db"
    repo = create_brain_repository(sqlite_path=db_file)
    brain = AIWebsearchBrain.for_dashboard(repo, BrainSecrets())

    # 1. Modelle & Tools auf permanent 404 / temporär 429 & 503 / HTTP 202 / Blocked / Missing Key setzen
    m_retired = brain.get_model("gemini-3.6-flash")
    m_hydro = brain.get_model("gemini-4-hydrogen")
    m_transient = brain.get_model("gemini-3.8-flash")
    t_q429 = brain.get_tool("gemini_google_search")
    t_202 = brain.get_tool("duckduckgo_lite")
    t_blocked = brain.get_tool("duckduckgo_html")
    t_missing = brain.get_tool("browserbase_fetch")
    assert (
        m_retired is not None
        and m_hydro is not None
        and m_transient is not None
        and t_q429 is not None
        and t_202 is not None
        and t_blocked is not None
        and t_missing is not None
    )

    brain.add_or_update_model(
        m_retired.model_copy(update={"last_status": ProbeStatus.ERROR, "last_error": "404 NOT_FOUND model retired"})
    )
    brain.add_or_update_model(
        m_hydro.model_copy(update={"last_status": ProbeStatus.QUOTA_LIMITED, "last_error": "429 RESOURCE_EXHAUSTED"})
    )
    brain.add_or_update_model(
        m_transient.model_copy(update={"last_status": ProbeStatus.ERROR, "last_error": "503 Service Unavailable"})
    )
    brain.add_or_update_tool(t_q429.model_copy(update={"last_status": ProbeStatus.QUOTA_LIMITED, "last_error": "429 QUOTA"}))
    brain.add_or_update_tool(
        t_202.model_copy(
            update={"last_status": ProbeStatus.BLOCKED, "last_error": "HTTP 202 (Anti-Bot-Challenge / Leerantwort auf lite.duckduckgo.com)"}
        )
    )
    brain.add_or_update_tool(t_blocked.model_copy(update={"last_status": ProbeStatus.BLOCKED, "last_error": "0 Treffer (kein 202)"}))
    brain.add_or_update_tool(t_missing.model_copy(update={"last_status": ProbeStatus.AUTH_MISSING}))

    repo.save_benchmark_run(
        BenchmarkReport(
            run_id="init_run",
            started_at="2026-11-14T10:00:00+00:00",
            finished_at="2026-11-14T10:00:05+00:00",
            test_query="Python AI",
            test_url="https://de.wikipedia.org/wiki/Python_(Programmiersprache)",
            entries=[
                BenchmarkEntry(
                    item_type="tool",
                    item_id="browserbase_fetch",
                    name=t_missing.name,
                    status=ProbeStatus.AUTH_MISSING,
                    latency_ms=0,
                    quality_score=0.0,
                    details="Key BROWSERBASE_API_KEY fehlt.",
                )
            ],
            healthy_tools_count=0,
            healthy_models_count=0,
        )
    )

    rem_models, rem_tools = brain.cleanup_unhealthy_items()
    # Nur dauerhaft abgeschaltetes 404-Modell & HTTP-202-Blocker werden entfernt; Hydrogen (429), 3.8 Flash (503) & Google Search (429) bleiben geschützt!
    assert rem_models == ["gemini-3.6-flash"]
    assert rem_tools == ["duckduckgo_lite"]
    assert brain.get_model("gemini-3.6-flash") is None
    assert brain.get_tool("duckduckgo_lite") is None
    assert brain.get_model("gemini-4-hydrogen") is not None
    assert brain.get_model("gemini-3.8-flash") is not None
    assert brain.get_tool("gemini_google_search") is not None
    # Sonstige Blocked-Tools (ohne HTTP 202) und Missing-Key-Einträge bleiben erhalten!
    kept_blocked = brain.get_tool("duckduckgo_html")
    assert kept_blocked is not None and kept_blocked.last_status == ProbeStatus.BLOCKED
    assert brain.get_tool("browserbase_fetch") is not None

    # Nach Cleanup darf auto_sync bereinigte dauerhaft defekte Items nicht wieder aufnehmen
    sync_after_clean = brain.auto_sync()
    assert brain.get_model("gemini-3.6-flash") is None
    assert brain.get_tool("duckduckgo_lite") is None
    assert "gemini-3.6-flash" in sync_after_clean.skipped_excluded
    assert "duckduckgo_lite" in sync_after_clean.skipped_excluded

    # 2. Write-Only Secret eintragen + sofortigen Direkt-Test ausführen
    raw_secret = "bb_live_super_secret_token_999"
    brain.set_secret("BROWSERBASE_API_KEY", raw_secret)

    statuses = {s.env_name: s for s in brain.list_secret_statuses()}
    bb_status = statuses["BROWSERBASE_API_KEY"]
    assert bb_status.is_configured is True
    assert "Brain Vault" in bb_status.source
    assert raw_secret not in bb_status.model_dump_json()

    raw_db_row = repo._executor.execute("SELECT encrypted_value FROM brain_secrets WHERE env_name = ?", ("BROWSERBASE_API_KEY",)).rows[0]  # noqa: SLF001
    assert str(raw_db_row["encrypted_value"]).startswith("enc_v2:")
    assert raw_secret not in str(raw_db_row["encrypted_value"])

    unlocked_tool = brain.get_tool("browserbase_fetch")
    assert unlocked_tool is not None and unlocked_tool.last_status == ProbeStatus.UNTESTED

    monkeypatch.setattr(
        "ai_brain.benchmark.execute_extractor_tool",
        lambda tool, url, secrets=None: BrainFetchedPage(
            url=url, title="Python", text_content="Python Inhalt " * 20, extractor_used=tool.id, latency_ms=95
        ),
    )
    probed_entries = brain.probe_items_for_secret("BROWSERBASE_API_KEY")
    assert len(probed_entries) == 1
    assert probed_entries[0].item_id == "browserbase_fetch"
    assert probed_entries[0].status == ProbeStatus.OK
    assert brain.get_tool("browserbase_fetch").last_status == ProbeStatus.OK  # type: ignore[union-attr]
    latest_bench = brain.get_latest_benchmark()
    assert latest_bench is not None and latest_bench.healthy_tools_count == 1

    # Komplettes Überschreiben mit neuem Key & Persistenz über Neustart
    brain.set_secret("BROWSERBASE_API_KEY", "bb_live_overwritten_token_111")
    brain.close()

    reopened = AIWebsearchBrain.for_dashboard(create_brain_repository(sqlite_path=db_file), BrainSecrets())
    assert reopened._secrets.resolve_key("BROWSERBASE_API_KEY") == "bb_live_overwritten_token_111"  # noqa: SLF001
    assert reopened.delete_secret("BROWSERBASE_API_KEY") is True
    assert not reopened._secrets.has_key("BROWSERBASE_API_KEY")  # noqa: SLF001
    reopened.close()


def test_http_probe_diagnostics_and_ddg_entity_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_brain.benchmark import BrainBenchmarkRunner
    from ai_brain.llm_runner import UnifiedLLMRunner
    from ai_brain.tools.search_web import search_duckduckgo_instant

    # 1. DuckDuckGo Instant Answer Einzelwort-Retry bei Multi-Word-Query
    ddg_queries: list[str] = []

    def _fake_ddg_http(_method: str, _url: str, params: dict[str, object] | None = None, **_kw: object) -> tuple[int, str, str, bytes]:
        q = str((params or {}).get("q") or "")
        ddg_queries.append(q)
        if q == "Python":
            return 200, "https://api.duckduckgo.com/", "application/json", b'{"Heading": "Python", "AbstractURL": "https://www.python.org/", "AbstractText": "Programmiersprache"}'
        return 200, "https://api.duckduckgo.com/", "application/json", b'{"AbstractURL": "", "AbstractText": "", "RelatedTopics": []}'

    monkeypatch.setattr("ai_brain.tools.search_web.safe_http_request", _fake_ddg_http)
    ddg_hits = search_duckduckgo_instant("Python AI Tools")
    assert ddg_queries == ["Python AI Tools", "Python"]
    assert len(ddg_hits) == 1 and ddg_hits[0].url == "https://www.python.org/"

    # 2. HTTP-Diagnose bei Blocked / Quota 429 im BenchmarkRunner
    repo = create_brain_repository(sqlite_path=":memory:")
    secrets = BrainSecrets()
    bench = BrainBenchmarkRunner(repo, secrets, UnifiedLLMRunner(secrets))
    ddg_html_tool = repo.get_tool("duckduckgo_html")
    assert ddg_html_tool is not None

    from ai_brain.tools.http_utils import record_http_probe

    def _fake_probe_search(tool: ToolSpec, q: str, **_kw: object) -> list[object]:
        if tool.id == "duckduckgo_html":
            record_http_probe("https://html.duckduckgo.com/html/", 202, 0)
            return []
        if tool.id == "yahoo_search":
            record_http_probe("https://de.search.yahoo.com/search", 429, 120)
            return []
        if tool.id == "duckduckgo_instant":
            assert q == "Python"
            record_http_probe("https://api.duckduckgo.com/", 200, 512)
            return []
        return []

    monkeypatch.setattr("ai_brain.benchmark.execute_search_tool", _fake_probe_search)
    ut_202, entry_202 = bench.probe_tool(ddg_html_tool, test_query="Beliebige Query")
    assert ut_202.last_status == ProbeStatus.BLOCKED
    assert "HTTP 202" in entry_202.details

    yahoo_tool = repo.get_tool("yahoo_search")
    assert yahoo_tool is not None
    ut_429, entry_429 = bench.probe_tool(yahoo_tool)
    assert ut_429.last_status == ProbeStatus.QUOTA_LIMITED
    assert "HTTP 429" in entry_429.details

    ddg_inst = repo.get_tool("duckduckgo_instant")
    assert ddg_inst is not None
    ut_200, entry_200 = bench.probe_tool(ddg_inst, test_query="Mehrwort Query")
    assert ut_200.last_status == ProbeStatus.BLOCKED
    assert "HTTP 200" in entry_200.details and "Python" in entry_200.details
    repo.close()


def test_keyless_reddit_fallbacks_and_no_reddit_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_brain.models import BrainCitation
    from ai_brain.tools.search_knowledge import search_reddit

    repo = create_brain_repository(sqlite_path=":memory:")
    brain = AIWebsearchBrain.for_dashboard(repo, BrainSecrets())
    secret_names = {s.env_name for s in brain.list_secret_statuses()}
    assert "REDDIT_CLIENT_ID" not in secret_names
    assert "REDDIT_CLIENT_SECRET" not in secret_names
    assert "BRAVE_SEARCH_API_KEY" not in secret_names
    assert {"TAVILY_API_KEY", "SERPER_API_KEY", "BROWSERBASE_API_KEY"} <= secret_names
    reddit_spec = brain.get_tool("reddit_search")
    assert reddit_spec is not None and reddit_spec.requires_api_key is False

    # Stufe 1: PullPush liefert Treffer ohne API-Key
    monkeypatch.setattr(
        "ai_brain.tools.search_knowledge.safe_http_request",
        lambda _m, url, **_kw: (
            200,
            url,
            "application/json",
            b'{"data": [{"title": "Local LLM Benchmarks", "full_link": "https://www.reddit.com/r/LocalLLaMA/comments/abc/test/", "subreddit": "LocalLLaMA", "score": 88, "selftext": "Vergleich"}]}',
        )
        if "pullpush.io" in url
        else (403, url, "text/plain", b""),
    )
    hits_pp = search_reddit("Local LLM", BrainSecrets())
    assert len(hits_pp) == 1 and "r/LocalLLaMA" in hits_pp[0].title

    # Stufe 2: PullPush blockiert -> Reddit Atom RSS funktioniert
    rss_xml = b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>Python Tip</title><link href="https://www.reddit.com/r/Python/comments/xyz/tip/"/></entry></feed>'
    monkeypatch.setattr(
        "ai_brain.tools.search_knowledge.safe_http_request",
        lambda _m, url, **_kw: (200, url, "application/atom+xml", rss_xml)
        if "reddit.com/search.rss" in url
        else (403, url, "text/plain", b""),
    )
    hits_rss = search_reddit("Python", BrainSecrets())
    assert len(hits_rss) == 1 and hits_rss[0].url.startswith("https://www.reddit.com/r/Python")

    # Stufe 3: PullPush + RSS/JSON blockiert -> Yahoo site:reddit.com Fallback
    monkeypatch.setattr(
        "ai_brain.tools.search_knowledge.safe_http_request",
        lambda *_a, **_kw: (403, "https://blocked", "text/plain", b""),
    )
    monkeypatch.setattr(
        "ai_brain.tools.search_knowledge.search_yahoo",
        lambda q, **_kw: [BrainCitation(url="https://www.reddit.com/r/de/comments/123/", title="Reddit Thread", snippet="Text", source_tool="yahoo_search")]
        if "site:reddit.com" in q
        else [],
    )
    hits_site = search_reddit("KI News", BrainSecrets())
    assert len(hits_site) == 1 and "Reddit:" in hits_site[0].title
    brain.close()


def test_tavily_serper_and_sync_new_builtins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    db_file = tmp_path / "sync_apis.db"
    repo = create_brain_repository(sqlite_path=db_file)
    # Simuliere bestehende ältere DB vor v0.8.0 (known_builtin_ids kannte neue APIs noch nicht)
    repo.set_meta("known_builtin_ids", json.dumps({"models": ["gemini-3.5-flash-lite"], "tools": ["yahoo_search"]}))
    for tid in ("tavily_search", "serper_search", "openalex_api", "stackexchange_api", "tagesschau_rss", "gemini_google_maps"):
        repo.delete_tool(tid)

    brain = AIWebsearchBrain.for_dashboard(repo, BrainSecrets())
    monkeypatch.setattr("ai_brain.discovery.safe_http_request", lambda *_a, **_kw: (404, "https://searx.space", "text/plain", b""))
    sync_sum = brain.auto_sync(verify_discovered=False)
    for new_tid in ("tavily_search", "serper_search", "openalex_api", "stackexchange_api", "tagesschau_rss", "gemini_google_maps"):
        assert new_tid in sync_sum.added_tools
        assert brain.get_tool(new_tid) is not None
    assert "brave_search" not in sync_sum.added_tools
    assert brain.get_tool("brave_search") is None
    assert brain.get_tool("tavily_search").last_status == ProbeStatus.AUTH_MISSING  # type: ignore[union-attr]
    assert brain.get_tool("serper_search").last_status == ProbeStatus.AUTH_MISSING  # type: ignore[union-attr]
    assert brain.get_tool("gemini_google_maps").last_status == ProbeStatus.AUTH_MISSING  # type: ignore[union-attr]

    # Executors mit API-Keys testen
    captured_headers: list[dict[str, str]] = []

    def _fake_api_http(_method: str, url: str, headers: dict[str, str] | None = None, **_kw: object) -> tuple[int, str, str, bytes]:
        captured_headers.append(headers or {})
        if "tavily.com" in url:
            return 200, url, "application/json", b'{"results": [{"url": "https://tavily.example.org/1", "title": "Tavily Hit", "content": "AI Search"}]}'
        if "serper.dev" in url:
            return 200, url, "application/json", b'{"organic": [{"link": "https://serper.example.org/1", "title": "Serper Hit", "snippet": "SERP"}]}'
        return 404, url, "text/plain", b""

    monkeypatch.setattr("ai_brain.tools.search_apis.safe_http_request", _fake_api_http)
    keyed = BrainSecrets(tavily_api_key="tvly_456", serper_api_key="srp_789")
    t_hits = execute_search_tool(brain.get_tool("tavily_search"), "Python", secrets=keyed)  # type: ignore[arg-type]
    s_hits = execute_search_tool(brain.get_tool("serper_search"), "Python", secrets=keyed)  # type: ignore[arg-type]
    assert t_hits[0].title == "Tavily Hit"
    assert s_hits[0].title == "Serper Hit" and captured_headers[1]["X-API-KEY"] == "srp_789"
    brain.close()


def test_searx_space_discovery_ssrf_and_pool_rotation(monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from ai_brain.tools.searxng import (
        build_searxng_tool,
        discover_verified_searxng_pool,
        parse_searx_space_instances,
    )

    payload = {
        "instances": {
            "http://insecure.example.org": {"network_type": "normal", "http": {"status_code": 200}, "timing": {"search": {"all": {"uptime": 99.9}}}},
            "https://onionservice.onion": {"network_type": "tor", "http": {"status_code": 200}, "timing": {"search": {"all": {"uptime": 99.9}}}},
            "https://127.0.0.1": {"network_type": "normal", "http": {"status_code": 200}, "timing": {"search": {"all": {"uptime": 99.9}}}},
            "https://down.example.com": {"network_type": "normal", "http": {"status_code": 503}, "timing": {"search": {"all": {"uptime": 99.9}}}},
            "https://nojson.example.com": {"network_type": "normal", "http": {"status_code": 200}, "timing": {"search": {"all": {"uptime": 99.0, "mean": 0.3}}}},
            "https://good-fast.example.com": {"network_type": "normal", "http": {"status_code": 200}, "timing": {"search": {"all": {"uptime": 99.5, "mean": 0.4}}}},
            "https://good-slow.example.com": {"network_type": "normal", "http": {"status_code": 200}, "timing": {"search": {"all": {"uptime": 95.0, "mean": 1.2}}}},
        }
    }
    parsed = parse_searx_space_instances(payload)
    assert "http://insecure.example.org/search" not in parsed
    assert "https://onionservice.onion/search" not in parsed
    assert "https://127.0.0.1/search" not in parsed
    assert "https://down.example.com/search" not in parsed
    assert parsed[0] == "https://good-fast.example.com/search"

    def _fake_searx_http(_m: str, url: str, **_kw: object) -> tuple[int, str, str, bytes]:
        if "searx.space" in url:
            return 200, url, "application/json", json.dumps(payload).encode("utf-8")
        if "nojson.example.com" in url:
            return 403, url, "text/html", b"Forbidden"
        if "good-fast.example.com" in url:
            return 200, url, "application/json", b'{"results": [{"url": "https://docs.python.org/3/", "title": "Python Docs", "content": "Official"}]}'
        if "good-slow.example.com" in url:
            return 200, url, "application/json", b'{"results": [{"url": "https://peps.python.org/", "title": "Python PEPs", "content": "PEPs"}]}'
        return 404, url, "text/plain", b""

    pool = discover_verified_searxng_pool(max_verify=6, max_keep=3, http_request_fn=_fake_searx_http)
    assert pool == ["https://good-fast.example.com/search", "https://good-slow.example.com/search"]

    searx_tool = build_searxng_tool(pool)
    called_eps: list[str] = []

    def _fake_rotated_http(_m: str, url: str, **_kw: object) -> tuple[int, str, str, bytes]:
        called_eps.append(url)
        if "good-fast" in url:
            return 429, url, "text/plain", b"Too Many Requests"
        return 200, url, "application/json", b'{"results": [{"url": "https://peps.python.org/", "title": "Python PEPs", "content": "Fallback ok"}]}'

    monkeypatch.setattr("ai_brain.tools.search_apis.safe_http_request", _fake_rotated_http)
    hits = execute_search_tool(searx_tool, "Python")
    assert called_eps == ["https://good-fast.example.com/search", "https://good-slow.example.com/search"]
    assert len(hits) == 1 and hits[0].title == "Python PEPs"


def test_resolve_blocked_tools_applies_rules_and_unblocks(monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_brain.models import BenchmarkEntry, BenchmarkReport, BrainCitation
    from ai_brain.tools.http_utils import record_http_probe

    repo = create_brain_repository(sqlite_path=":memory:")
    brain = AIWebsearchBrain.for_dashboard(repo, BrainSecrets())

    # Simuliere alte Blocked-Einträge ohne Rules + blockiertes DDG HTML + Yahoo Alternate
    ddg_inst = brain.get_tool("duckduckgo_instant")
    ddg_html = brain.get_tool("duckduckgo_html")
    reddit_t = brain.get_tool("reddit_search")
    yahoo_t = brain.get_tool("yahoo_search")
    assert ddg_inst and ddg_html and reddit_t and yahoo_t

    brain.add_or_update_tool(ddg_inst.model_copy(update={"config": {}, "last_status": ProbeStatus.BLOCKED, "last_error": "0 Treffer"}))
    brain.add_or_update_tool(ddg_html.model_copy(update={"last_status": ProbeStatus.BLOCKED, "last_error": "0 Treffer"}))
    brain.add_or_update_tool(reddit_t.model_copy(update={"requires_api_key": True, "api_key_env": "REDDIT_CLIENT_ID", "endpoint_url": "https://oauth.reddit.com/search", "last_status": ProbeStatus.BLOCKED}))
    brain.add_or_update_tool(yahoo_t.model_copy(update={"endpoint_url": "https://de.search.yahoo.com/search", "last_status": ProbeStatus.BLOCKED}))

    repo.save_benchmark_run(
        BenchmarkReport(
            run_id="before_unblock",
            started_at="2026-11-14T10:00:00+00:00",
            finished_at="2026-11-14T10:00:02+00:00",
            test_query="Python AI",
            test_url="https://de.wikipedia.org/wiki/Python",
            entries=[BenchmarkEntry(item_type="tool", item_id="duckduckgo_html", name=ddg_html.name, status=ProbeStatus.BLOCKED, latency_ms=50, details="alt")],
            healthy_tools_count=0,
            healthy_models_count=0,
        )
    )

    monkeypatch.setattr(
        "ai_brain.unblock.discover_verified_searxng_pool",
        lambda **_kw: ["https://searx.verified.example/search"],
    )

    def _fake_unblock_exec(tool: ToolSpec, query: str, **_kw: object) -> list[BrainCitation]:
        if tool.id == "duckduckgo_instant" and query == "Python":
            return [BrainCitation(url="https://www.python.org/", title="Python", snippet="Rule ok", source_tool=tool.id)]
        if tool.id == "reddit_search" and not tool.requires_api_key:
            return [BrainCitation(url="https://www.reddit.com/r/Python/1", title="Reddit OK", snippet="Keyless", source_tool=tool.id)]
        if tool.id == "yahoo_search" and "de.search.yahoo.com" not in tool.endpoint_url:
            return [BrainCitation(url="https://python.org/", title="Yahoo US OK", snippet="Alt", source_tool=tool.id)]
        if tool.id == "searxng_public":
            return [BrainCitation(url="https://searx.verified.example/", title="SearXNG OK", snippet="Pool", source_tool=tool.id)]
        if tool.id == "duckduckgo_html":
            record_http_probe("https://html.duckduckgo.com/html/", 202, 0)
            return []
        return []

    monkeypatch.setattr("ai_brain.benchmark.execute_search_tool", _fake_unblock_exec)
    summary = brain.resolve_blocked_tools()

    assert "duckduckgo_instant" in summary.unblocked_ids
    assert "reddit_search" in summary.unblocked_ids
    assert "yahoo_search" in summary.unblocked_ids
    assert "duckduckgo_html" in summary.still_blocked
    assert "HTTP 202" in summary.still_blocked["duckduckgo_html"]
    assert any("searxng_public" in a for a in summary.activated_alternatives)

    saved_inst = brain.get_tool("duckduckgo_instant")
    saved_reddit = brain.get_tool("reddit_search")
    saved_searx = brain.get_tool("searxng_public")
    assert saved_inst is not None and saved_inst.config.get("probe_query") == "Python"
    assert saved_reddit is not None and saved_reddit.requires_api_key is False
    assert saved_searx is not None and saved_searx.last_status == ProbeStatus.OK
    assert "searxng_public" in brain.get_sequence(BrainTier.FREE).search_tool_sequence
    brain.close()


def test_llm_runner_transient_503_retry_and_status_specific_cleanup() -> None:
    from ai_brain.exceptions import BrainProviderError
    from ai_brain.llm_runner import UnifiedLLMRunner

    mock_client = MagicMock()
    calls = {"count": 0}

    def _flaky_create(**_kwargs: object) -> MagicMock:
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("503 UNAVAILABLE temporary model capacity spike")
        resp = MagicMock()
        resp.status = "completed"
        resp.output_text = "Stabil"
        resp.steps = []
        return resp

    mock_client.interactions.create.side_effect = _flaky_create
    runner = UnifiedLLMRunner(BrainSecrets(gemini_api_key="AIzaSyTest123"), genai_client=mock_client)
    spec = AIModelSpec(
        id="gemini-3.5-flash-lite",
        name="Gemini 3.5 Flash-Lite",
        provider=ModelProvider.GOOGLE_GEMINI,
        model_id="gemini-3.5-flash-lite",
    )
    txt, _ = runner.run_text(spec, "Ping")
    assert txt == "Stabil"
    assert calls["count"] == 2

    mock_client.interactions.create.side_effect = RuntimeError("404 NOT_FOUND unavailable")
    with pytest.raises(RuntimeError):
        runner.run_text(spec, "Ping")
    assert mock_client.interactions.create.call_count == 3  # Kein Retry bei 404

    mock_client.interactions.create.side_effect = lambda **_kw: SimpleNamespace(status="failed", errors="internal error", output_text="", steps=[])
    with pytest.raises(BrainProviderError):
        runner.run_text(spec, "Ping")


def test_searxng_html_fallback_and_open_meteo_city_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_brain.tools.extractors import query_open_meteo
    from ai_brain.tools.searxng import build_searxng_tool, discover_verified_searxng_pool

    # 1. SearXNG nutzt HTML-Fallback, wenn searx.space blockiert und Instanzen 403 für JSON liefern
    def _html_only_http(_m: str, url: str, params: dict[str, object] | None = None, **_kw: object) -> tuple[int, str, str, bytes]:
        if "searx.space" in url:
            return 403, url, "text/plain", b"Forbidden"
        if (params or {}).get("format") == "json":
            return 403, url, "text/plain", b"JSON disabled"
        return (
            200,
            url,
            "text/html",
            b'<article class="result"><h3><a href="https://python.org/">Python.org</a></h3><p class="content">Offizielle Seite</p></article>',
        )

    pool = discover_verified_searxng_pool(max_verify=3, max_keep=2, http_request_fn=_html_only_http)
    assert len(pool) == 2

    monkeypatch.setattr("ai_brain.tools.search_apis.safe_http_request", _html_only_http)
    searx_tool = build_searxng_tool(pool)
    hits = execute_search_tool(searx_tool, "Python")
    assert len(hits) == 1 and hits[0].url == "https://python.org/"

    # 2. Open-Meteo fällt bei blockierter Geocoding-API auf eingebaute Stadtkoordinaten zurück
    def _meteo_http(_m: str, url: str, **_kw: object) -> tuple[int, str, str, bytes]:
        if "geocoding-api.open-meteo.com" in url:
            return 429, url, "text/plain", b"Rate limit"
        return 200, url, "application/json", b'{"current": {"temperature_2m": 16.4, "wind_speed_10m": 12.0, "precipitation": 0.0}}'

    monkeypatch.setattr("ai_brain.tools.extractors.safe_http_request", _meteo_http)
    weather_hits = query_open_meteo("Berlin")
    assert len(weather_hits) == 1 and "16.4" in weather_hits[0].snippet


def test_discover_recovers_quota_429_and_paid_models_without_readding_previews(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "billing_upgrade.db"
    repo = create_brain_repository(sqlite_path=db_file)
    mock_client = MagicMock()
    mock_client.models.list.return_value = [
        SimpleNamespace(name="models/gemini-3.5-flash-lite", display_name="Gemini 3.5 Flash-Lite", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-4-hydrogen", display_name="Gemini 4 Hydrogen", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-4-argon", display_name="Gemini 4 Argon", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-4-carbon", display_name="Gemini 4 Carbon", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-4.5-pro", display_name="Gemini 4.5 Pro", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-2.5-pro", display_name="Gemini 2.5 Pro", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-3.6-flash", display_name="Gemini 3.6 Flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-3.1-flash-lite", display_name="Gemini 3.1 Flash-Lite", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-4-dead", display_name="Gemini 4 Dead", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-2.5-flash-preview", display_name="Gemini 2.5 Flash Preview", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/deep-research-max-preview-04-2026", display_name="Deep Research Max Preview (Apr-21-2026)", supported_actions=[]),
        SimpleNamespace(name="models/deep-research-pro-preview-12-2025", display_name="Deep Research Pro Preview (Dec-12-2025) [Rerouted]", supported_actions=[]),
        SimpleNamespace(name="models/deep-research-preview-04-2026", display_name="Gemini Deep Research Agent", supported_actions=[]),
    ]

    called_probe_models: list[str] = []

    def _fake_create(**kwargs: object) -> MagicMock:
        mid = str(kwargs.get("model") or "")
        called_probe_models.append(mid)
        if mid == "gemini-4-dead":
            raise RuntimeError("404 NOT_FOUND model unavailable")
        resp = MagicMock()
        resp.status = "completed"
        resp.output_text = "OK"
        resp.steps = []
        return resp

    mock_client.interactions.create.side_effect = _fake_create
    monkeypatch.setattr(
        "ai_brain.discovery.safe_http_request",
        lambda *_a, **_kw: (404, "https://searx.space", "text/plain", b""),
    )

    brain = AIWebsearchBrain.for_dashboard(repo, BrainSecrets(gemini_api_key="AIzaSyPaidKey999"), genai_client=mock_client)
    brain.set_paid_budget_policy(PaidBudgetPolicy(max_cost_per_query_usd=0.05))

    # Ausgangszustand analog Nutzer-Screenshot: bestehende Quota-429-Modelle, Deep-Research-Previews & Excluded-IDs
    for mid in ("gemini-3.5-flash-lite", "gemini-4-hydrogen"):
        m_spec = brain.get_model(mid)
        assert m_spec is not None
        brain.add_or_update_model(
            m_spec.model_copy(update={"last_status": ProbeStatus.QUOTA_LIMITED, "last_error": "429 RESOURCE_EXHAUSTED"})
        )
    gg_tool = brain.get_tool("gemini_google_search")
    assert gg_tool is not None
    brain.add_or_update_tool(
        gg_tool.model_copy(update={"last_status": ProbeStatus.QUOTA_LIMITED, "last_error": "429 QUOTA"})
    )
    brain.add_or_update_model(
        AIModelSpec(
            id="deep-research-max-preview-04-2026",
            name="Deep Research Max Preview (Apr-21-2026)",
            provider=ModelProvider.GEMINI_DEEP_AGENT,
            model_id="deep-research-max-preview-04-2026",
            tier_hint=BrainTier.PAID,
            is_deep_agent=True,
        )
    )
    brain.add_or_update_model(
        AIModelSpec(
            id="deep-research-pro-preview-12-2025",
            name="Deep Research Pro Preview (Dec-12-2025) [Rerouted]",
            provider=ModelProvider.GEMINI_DEEP_AGENT,
            model_id="deep-research-pro-preview-12-2025",
            tier_hint=BrainTier.PAID,
            is_deep_agent=True,
        )
    )
    repo.delete_model("gemini-3.6-flash")
    repo.delete_model("gemini-3.1-flash-lite")
    repo.delete_model("gemini-4-argon")
    repo.delete_model("gemini-4-carbon")
    repo.add_excluded_ids(model_ids=["gemini-3.6-flash", "gemini-4-argon", "gemini-2.5-flash-preview"])
    repo.add_excluded_ids(model_ids=["gemini-3.1-flash-lite"], reason="manual")
    repo.add_excluded_ids(model_ids=["gemini-4-dead"], reason="error")
    repo.add_excluded_ids(model_ids=["gemini-2.5-pro-preview"], reason="preview")

    # 1. Discover erkennt Quota-Recovery, holt Paid-Modelle OHNE kostenpflichtige Probes & schont Kontingent-Tools
    summary = brain.auto_sync()
    assert summary.rechecked_models == 2
    assert set(summary.recovered_models) == {"gemini-3.5-flash-lite", "gemini-4-hydrogen"}
    assert brain.get_model("gemini-3.5-flash-lite").last_status == ProbeStatus.OK  # type: ignore[union-attr]
    assert brain.get_model("gemini-4-hydrogen").last_status == ProbeStatus.OK  # type: ignore[union-attr]
    # Standardmäßig schont Discover Kontingent-Tools (gemini_google_search bleibt QUOTA_LIMITED)
    assert brain.get_tool("gemini_google_search").last_status == ProbeStatus.QUOTA_LIMITED  # type: ignore[union-attr]
    # Paid-Only-Modelle wurden beim Discover NICHT kostenpflichtig angepingt (0%-Schutz!)
    assert not ({"gemini-4-argon", "gemini-4-carbon", "gemini-4.5-pro"} & set(called_probe_models))

    assert {"gemini-4-argon", "gemini-4-carbon", "gemini-4.5-pro", "gemini-3.6-flash"} <= set(summary.added_models)
    assert brain.get_model("gemini-2.5-pro") is None  # Deprecated/Rerouted wird sauber gefiltert
    assert brain.get_model("gemini-4-argon").tier_hint == BrainTier.PAID  # type: ignore[union-attr]
    assert brain.get_model("gemini-4-argon").is_free is False  # type: ignore[union-attr]
    assert brain.get_model("gemini-4.5-pro").is_free is False  # type: ignore[union-attr]
    assert brain.get_model("deep-research-preview-04-2026") is None
    paid_after_sync = brain.get_sequence(BrainTier.PAID)
    assert "gemini-4-argon" not in paid_after_sync.model_sequence
    assert "gemini-4-argon" in paid_after_sync.paid_model_sequence
    assert "gemini-3.6-flash" not in repo.list_excluded_ids()[0]
    assert "gemini-4-argon" not in repo.list_excluded_ids()[0]

    # Mit include_quota_tools=True erholt sich auch das Kontingent-Grounding-Tool
    brain.auto_sync(include_quota_tools=True)
    assert brain.get_tool("gemini_google_search").last_status == ProbeStatus.OK  # type: ignore[union-attr]

    # Manual/Error/Preview-Ausschlüsse bleiben unangetastet, vorhandene Previews werden gezählt
    assert brain.get_model("gemini-3.1-flash-lite") is None
    assert brain.get_model("gemini-4-dead") is None
    assert brain.get_model("gemini-2.5-flash-preview") is None
    assert "gemini-3.1-flash-lite" in summary.skipped_excluded
    assert "gemini-4-dead" in summary.skipped_excluded
    assert "gemini-2.5-flash-preview" in summary.skipped_previews
    assert summary.existing_previews_count == 2
    assert "gemini-3.5-flash-lite" in brain.get_sequence(BrainTier.FREE).model_sequence
    brain.close()


def test_secret_rotation_resets_quota_429_and_reports_vault_override(tmp_path: Path) -> None:
    db_file = tmp_path / "secret_rotation.db"
    brain = AIWebsearchBrain.for_dashboard(
        create_brain_repository(sqlite_path=db_file),
        BrainSecrets(gemini_api_key="AIzaSyEnvFreeKey"),
    )

    flash = brain.get_model("gemini-3.5-flash-lite")
    hydro = brain.get_model("gemini-4-hydrogen")
    gg_tool = brain.get_tool("gemini_google_search")
    bb_tool = brain.get_tool("browserbase_fetch")
    assert flash and hydro and gg_tool and bb_tool

    brain.add_or_update_model(flash.model_copy(update={"last_status": ProbeStatus.QUOTA_LIMITED, "last_error": "429 Free"}))
    brain.add_or_update_model(hydro.model_copy(update={"last_status": ProbeStatus.ERROR, "last_error": "500 Err"}))
    brain.add_or_update_tool(gg_tool.model_copy(update={"last_status": ProbeStatus.QUOTA_LIMITED, "last_error": "429 Tool"}))
    brain.add_or_update_tool(bb_tool.model_copy(update={"last_status": ProbeStatus.AUTH_MISSING, "last_error": "Missing"}))

    init_statuses = {s.env_name: s for s in brain.list_secret_statuses()}
    assert init_statuses["GEMINI_API_KEY"].source == "ENV / Streamlit Secrets"

    # Vault-Überschreibung setzt Quota 429 & Error auf UNTESTED zurück und weist auf Überschreibung hin
    brain.set_secret("GEMINI_API_KEY", "AIzaSyPaidVaultKey")
    vault_statuses = {s.env_name: s for s in brain.list_secret_statuses()}
    assert vault_statuses["GEMINI_API_KEY"].source == "Brain Vault (verschlüsselt, überschreibt ENV/Secrets)"
    assert brain.get_model("gemini-3.5-flash-lite").last_status == ProbeStatus.UNTESTED  # type: ignore[union-attr]
    assert brain.get_model("gemini-4-hydrogen").last_status == ProbeStatus.UNTESTED  # type: ignore[union-attr]
    assert brain.get_tool("gemini_google_search").last_status == ProbeStatus.UNTESTED  # type: ignore[union-attr]
    assert brain.get_tool("browserbase_fetch").last_status == ProbeStatus.AUTH_MISSING  # type: ignore[union-attr]

    # Löschen des Vault-Keys mit ENV-Fallback setzt Status erneut zurück; ohne Fallback -> AUTH_MISSING
    brain.add_or_update_model(flash.model_copy(update={"last_status": ProbeStatus.QUOTA_LIMITED, "last_error": "429 Old"}))
    assert brain.delete_secret("GEMINI_API_KEY") is True
    after_del = {s.env_name: s for s in brain.list_secret_statuses()}
    assert after_del["GEMINI_API_KEY"].source == "ENV / Streamlit Secrets"
    assert brain.get_model("gemini-3.5-flash-lite").last_status == ProbeStatus.UNTESTED  # type: ignore[union-attr]

    brain.set_secret("BROWSERBASE_API_KEY", "bb_temp_vault_key")
    brain.add_or_update_tool(bb_tool.model_copy(update={"last_status": ProbeStatus.OK, "last_error": ""}))
    assert brain.delete_secret("BROWSERBASE_API_KEY") is True
    assert brain.get_tool("browserbase_fetch").last_status == ProbeStatus.AUTH_MISSING  # type: ignore[union-attr]
    brain.close()


def test_yahoo_session_cookies_dual_dom_fallback_and_ssrf_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    import requests
    from ai_brain.tools import yahoo_client
    from ai_brain.tools.http_utils import consume_probe_trace, safe_http_request, start_probe_trace
    from ai_brain.tools.search_web import search_yahoo

    with yahoo_client._YBV_LOCK:  # noqa: SLF001
        yahoo_client._YBV_CACHE.clear()  # noqa: SLF001

    de_html = (
        b'<div class="algo"><h3 class="title">'
        b'<a aria-label="Clean DE Title" href="https://r.search.yahoo.com/RU=https%3a%2f%2fpython.org%2f/RK=2">'
        b"<span>https://python.org \xe2\x80\xba docs</span>Clean DE Title</a></h3>"
        b'<div class="compText"><p>DE Snippet</p></div></div>'
    )
    us_html = (
        b'<div class="algo"><a href="https://example.org/us-hit">'
        b"<div>https://example.org</div>"
        b'<h3 class="title"><span>US Layout Title</span></h3></a>'
        b'<p class="fc-falcon">US Snippet</p></div>'
    )

    seen_cookie_jars: list[dict[str, str]] = []

    class _FakeResp:
        def __init__(self, status: int, headers: dict[str, str], body: bytes = b"") -> None:
            self.status_code = status
            self.headers = headers
            self._body = body

        def iter_content(self, chunk_size: int = 8192) -> list[bytes]:
            return [self._body] if self._body else []

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_a: object) -> bool:
            return False

    def _fake_session_request(self: requests.Session, method: str, url: str, **_kw: object) -> _FakeResp:
        seen_cookie_jars.append(dict(self.cookies.get_dict()))
        if "de.search.yahoo.com/search" in url and self.cookies.get("YBV") != "v0.2-verified":
            self.cookies.set("YBV", "v0.1-challenge", domain="de.search.yahoo.com", path="/")
            return _FakeResp(307, {"Location": "/_bv/v.gif?orig=%2Fsearch%3Fp%3DPython&_bvc=1"})
        if "de.search.yahoo.com/_bv/v.gif" in url:
            assert self.cookies.get("YBV") == "v0.1-challenge"
            self.cookies.set("YBV", "v0.2-verified", domain="de.search.yahoo.com", path="/")
            return _FakeResp(307, {"Location": "/search?p=Python"})
        if "de.search.yahoo.com/search" in url and self.cookies.get("YBV") == "v0.2-verified":
            return _FakeResp(200, {"Content-Type": "text/html"}, de_html)
        return _FakeResp(404, {})

    monkeypatch.setattr("ai_brain.tools.http_utils.validate_safe_external_url", lambda u, dns_resolver=None: u)
    monkeypatch.setattr(requests.Session, "request", _fake_session_request)

    collected: dict[str, str] = {}
    st, final_url, _, body = safe_http_request(
        "GET",
        "https://de.search.yahoo.com/search",
        params={"p": "Python"},
        cookies={"sB": "v=1"},
        collected_cookies=collected,
    )
    assert st == 200
    assert final_url == "https://de.search.yahoo.com/search?p=Python"
    assert collected["YBV"] == "v0.2-verified"
    assert seen_cookie_jars[0].get("sB") == "v=1"
    assert seen_cookie_jars[1].get("YBV") == "v0.1-challenge"
    assert seen_cookie_jars[2].get("YBV") == "v0.2-verified"
    de_hits = yahoo_client.parse_yahoo_html(body)
    assert len(de_hits) == 1 and de_hits[0].title == "Clean DE Title" and de_hits[0].url == "https://python.org/"

    # US layout (`a:has(h3)`) + fallback rotation when DE edge returns HTTP 500
    called_eps: list[str] = []

    def _fake_yahoo_fallback(_m: str, ep: str, **_kw: object) -> tuple[int, str, str, bytes]:
        called_eps.append(ep)
        if "de.search.yahoo.com" in ep:
            return 500, ep, "text/html", b""
        return 200, ep, "text/html", us_html

    monkeypatch.setattr("ai_brain.tools.search_web.safe_http_request", _fake_yahoo_fallback)
    hits_fb = search_yahoo("Python AI")
    assert called_eps == ["https://de.search.yahoo.com/search", "https://search.yahoo.com/search"]
    assert len(hits_fb) == 1 and hits_fb[0].title == "US Layout Title" and hits_fb[0].url == "https://example.org/us-hit"

    # Rate limit 429 stops immediately without probing fallbacks
    called_429: list[str] = []

    def _fake_yahoo_429(_m: str, ep: str, **_kw: object) -> tuple[int, str, str, bytes]:
        called_429.append(ep)
        return 429, ep, "text/plain", b"Too Many Requests"

    monkeypatch.setattr("ai_brain.tools.search_web.safe_http_request", _fake_yahoo_429)
    start_probe_trace()
    assert search_yahoo("Python AI") == []
    consume_probe_trace()
    assert called_429 == ["https://de.search.yahoo.com/search"]

    # SSRF error is never swallowed by Yahoo fallback loop
    monkeypatch.setattr(
        "ai_brain.tools.search_web.safe_http_request",
        lambda *_a, **_kw: (_ for _ in ()).throw(BrainSSRFError("SSRF blocked redirect")),
    )
    with pytest.raises(BrainSSRFError):
        search_yahoo("Python AI")


def test_cost_aware_model_pricing_and_tier_sequencing() -> None:
    from ai_brain import compute_cost_score, estimate_blended_cost_per_1m
    from ai_brain.optimizer import compute_model_quality, optimize_tier_sequences

    free_gemma = AIModelSpec(
        id="gemma-3-27b-it",
        name="Gemma 3 27B",
        model_id="gemma-3-27b-it",
        tier_hint=BrainTier.FREE,
        last_status=ProbeStatus.OK,
        last_latency_ms=480,
    )
    tiny_8b = AIModelSpec(
        id="groq/llama-3.1-8b-instant",
        name="Groq Llama 3.1 8B",
        provider=ModelProvider.OPENAI_COMPATIBLE,
        model_id="llama-3.1-8b-instant",
        tier_hint=BrainTier.FREE,
        api_key_env="GROQ_API_KEY",
        base_url="https://api.groq.com/openai/v1",
        last_status=ProbeStatus.OK,
        last_latency_ms=350,
    )
    flash_25_lite = AIModelSpec(
        id="gemini-2.5-flash-lite",
        name="Gemini 2.5 Flash-Lite",
        model_id="gemini-2.5-flash-lite",
        tier_hint=BrainTier.FREE,
        last_status=ProbeStatus.OK,
        last_latency_ms=420,
    )
    llama_70b = AIModelSpec(
        id="groq/llama-3.3-70b-versatile",
        name="Groq Llama 3.3 70B",
        provider=ModelProvider.OPENAI_COMPATIBLE,
        model_id="llama-3.3-70b-versatile",
        tier_hint=BrainTier.FREE,
        api_key_env="GROQ_API_KEY",
        base_url="https://api.groq.com/openai/v1",
        last_status=ProbeStatus.OK,
        last_latency_ms=450,
    )
    flash_25 = AIModelSpec(
        id="gemini-2.5-flash",
        name="Gemini 2.5 Flash",
        model_id="gemini-2.5-flash",
        tier_hint=BrainTier.FREE,
        last_status=ProbeStatus.OK,
        last_latency_ms=480,
    )
    flash_38 = AIModelSpec(
        id="gemini-3.8-flash",
        name="Gemini 3.8 Flash",
        model_id="gemini-3.8-flash",
        tier_hint=BrainTier.FREE,
        last_status=ProbeStatus.OK,
        last_latency_ms=480,
    )
    hydrogen_4 = AIModelSpec(
        id="gemini-4-hydrogen",
        name="Gemini 4 Hydrogen",
        model_id="gemini-4-hydrogen",
        tier_hint=BrainTier.FREE,
        last_status=ProbeStatus.OK,
        last_latency_ms=480,
    )
    argon_4 = AIModelSpec(
        id="gemini-4-argon",
        name="Gemini 4 Argon",
        model_id="gemini-4-argon",
        tier_hint=BrainTier.PAID,
        is_free=False,
        free_quota_period="none",
        last_status=ProbeStatus.OK,
        last_latency_ms=480,
    )
    broken_free = AIModelSpec(
        id="or/broken/model-free",
        name="Broken Free",
        provider=ModelProvider.OPENAI_COMPATIBLE,
        model_id="broken/model:free",
        tier_hint=BrainTier.FREE,
        last_status=ProbeStatus.QUOTA_LIMITED,
        last_latency_ms=150,
    )

    assert estimate_blended_cost_per_1m(free_gemma) == 0.0
    assert compute_cost_score(free_gemma) == 100.0
    assert estimate_blended_cost_per_1m(flash_25_lite) == 0.18
    assert estimate_blended_cost_per_1m(flash_25) == 0.85
    assert estimate_blended_cost_per_1m(hydrogen_4) == 3.0
    assert estimate_blended_cost_per_1m(argon_4) == 8.0

    raw_fleet = [argon_4, hydrogen_4, flash_38, flash_25, flash_25_lite, llama_70b, tiny_8b, broken_free]
    scored_fleet = [
        m.model_copy(update={"quality_score": compute_model_quality(m, m.last_status, m.last_latency_ms)})
        for m in raw_fleet
    ]

    seqs = optimize_tier_sequences(scored_fleet, [], {})
    free_seq = seqs[BrainTier.FREE].model_sequence
    paid_seq = seqs[BrainTier.PAID].paid_model_sequence

    # Free ($0): strikt Best → Worst der besten Free-Modelle, kein Paid-Only Argon, tiny 8B am Ende
    assert "gemini-4-argon" not in free_seq
    assert free_seq[0] == "gemini-4-hydrogen"
    assert free_seq.index("gemini-4-hydrogen") < free_seq.index("gemini-3.8-flash")
    assert free_seq.index("gemini-3.8-flash") < free_seq.index("groq/llama-3.3-70b-versatile")
    assert free_seq.index("groq/llama-3.3-70b-versatile") < free_seq.index("gemini-2.5-flash")
    assert free_seq.index("gemini-2.5-flash") < free_seq.index("gemini-2.5-flash-lite")
    assert free_seq[-1] == "groq/llama-3.1-8b-instant"
    assert seqs[BrainTier.FREE].paid_model_sequence == []
    assert seqs[BrainTier.FREE].slot2_model_sequence == []

    # Paid (= altes Standard 1:1): Bestes Preis-Leistungs-Verhältnis im oberen Segment (Hydrogen $3 > 3.8-Flash $1.50 > Argon $8 > 8B)
    assert paid_seq[0] == "gemini-4-hydrogen"
    assert paid_seq.index("gemini-4-hydrogen") < paid_seq.index("gemini-3.8-flash")
    assert paid_seq.index("gemini-3.8-flash") < paid_seq.index("gemini-4-argon")
    assert paid_seq[-1] == "groq/llama-3.1-8b-instant"
    assert "or/broken/model-free" not in free_seq


def test_model_sequencing_best_to_worst_free_and_value_for_money_paid(monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_brain.benchmark import BrainBenchmarkRunner
    from ai_brain.capability import estimate_model_capability, infer_model_tier
    from ai_brain.discovery import _discover_groq_models
    from ai_brain.optimizer import compute_model_quality, optimize_tier_sequences
    from ai_brain.quotas import select_grounding_model

    gpt_oss_20b = AIModelSpec(
        id="groq/openai/gpt-oss-20b",
        name="Groq: openai/gpt-oss-20b",
        provider=ModelProvider.OPENAI_COMPATIBLE,
        model_id="openai/gpt-oss-20b",
        tier_hint=BrainTier.FREE,
        api_key_env="GROQ_API_KEY",
        base_url="https://api.groq.com/openai/v1",
        source="auto_discovered",
        last_status=ProbeStatus.OK,
        last_latency_ms=220,
    )
    gpt_oss_120b = AIModelSpec(
        id="groq/openai/gpt-oss-120b",
        name="Groq: openai/gpt-oss-120b",
        provider=ModelProvider.OPENAI_COMPATIBLE,
        model_id="openai/gpt-oss-120b",
        tier_hint=BrainTier.FREE,
        api_key_env="GROQ_API_KEY",
        base_url="https://api.groq.com/openai/v1",
        source="auto_discovered",
        last_status=ProbeStatus.OK,
        last_latency_ms=480,
    )
    allam_7b = AIModelSpec(
        id="groq/allam-2-7b",
        name="Groq: allam-2-7b",
        provider=ModelProvider.OPENAI_COMPATIBLE,
        model_id="allam-2-7b",
        tier_hint=BrainTier.PAID,  # Altlast / Fehlklassifizierung
        api_key_env="GROQ_API_KEY",
        base_url="https://api.groq.com/openai/v1",
        source="auto_discovered",
        last_status=ProbeStatus.OK,
        last_latency_ms=170,
    )
    flash_31_lite = AIModelSpec(
        id="gemini-3.1-flash-lite",
        name="Gemini 3.1 Flash-Lite",
        model_id="gemini-3.1-flash-lite",
        tier_hint=BrainTier.FREE,
        last_status=ProbeStatus.OK,
        last_latency_ms=420,
    )
    gemma_4_31b = AIModelSpec(
        id="gemma-4-31b-it",
        name="Gemma 4 31B",
        model_id="gemma-4-31b-it",
        tier_hint=BrainTier.FREE,
        source="auto_discovered",
        last_status=ProbeStatus.OK,
        last_latency_ms=1800,
    )
    flash_35_lite = AIModelSpec(
        id="gemini-3.5-flash-lite",
        name="Gemini 3.5 Flash-Lite",
        model_id="gemini-3.5-flash-lite",
        tier_hint=BrainTier.FREE,
        last_status=ProbeStatus.OK,
        last_latency_ms=950,
    )

    assert estimate_model_capability(gpt_oss_120b) > estimate_model_capability(gemma_4_31b)
    assert estimate_model_capability(gemma_4_31b) > estimate_model_capability(flash_35_lite)
    assert estimate_model_capability(flash_35_lite) > estimate_model_capability(flash_31_lite)
    assert estimate_model_capability(flash_31_lite) > estimate_model_capability(gpt_oss_20b)
    assert estimate_model_capability(gpt_oss_20b) > estimate_model_capability(allam_7b)

    fleet = [
        m.model_copy(update={"quality_score": compute_model_quality(m, m.last_status, m.last_latency_ms)})
        for m in (gpt_oss_20b, gpt_oss_120b, allam_7b, flash_31_lite, gemma_4_31b, flash_35_lite)
    ]
    seqs = optimize_tier_sequences(fleet, [], {})

    # Free & Paid Slot 1: strikt Best → Worst (provider-neutral: 120B vor Gemma 31B vor 3.5 vor 3.1 vor 20B vor 7B)
    expected_best_to_worst = [
        "groq/openai/gpt-oss-120b",
        "gemma-4-31b-it",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "groq/openai/gpt-oss-20b",
        "groq/allam-2-7b",
    ]
    assert seqs[BrainTier.FREE].model_sequence == expected_best_to_worst
    assert seqs[BrainTier.PAID].model_sequence == expected_best_to_worst

    # Paid: Power/P-L-First (120B & Gemma 31B oben, 7B am Ende)
    assert seqs[BrainTier.PAID].paid_model_sequence[:2] == ["groq/openai/gpt-oss-120b", "gemma-4-31b-it"]
    assert seqs[BrainTier.PAID].paid_model_sequence[-1] == "groq/allam-2-7b"

    # Grounding bevorzugt gemini-3.5-flash-lite vor gemini-3.1-flash-lite
    g_pick = select_grounding_model(
        [flash_31_lite, flash_35_lite],
        BrainSecrets(gemini_api_key="AIzaSyTestKey123"),
        executor_type="gemini_google_search",
        allow_paid=False,
    )
    assert g_pick is not None and g_pick.id == "gemini-3.5-flash-lite"

    # Discovery ordnet Free/Paid sauber zu & sortiert stärkste Modelle zuerst
    assert infer_model_tier("allam-2-7b") == BrainTier.FREE
    assert infer_model_tier("openai/gpt-oss-20b") == BrainTier.FREE
    assert infer_model_tier("openai/gpt-oss-120b") == BrainTier.FREE
    assert infer_model_tier("gemini-4-hydrogen") == BrainTier.FREE
    assert infer_model_tier("gemini-4-neon") == BrainTier.PAID
    assert infer_model_tier("gemini-4-argon") == BrainTier.PAID

    groq_payload = (
        b'{"data": [{"id": "allam-2-7b"}, {"id": "openai/gpt-oss-20b"}, '
        b'{"id": "openai/gpt-oss-120b"}, {"id": "llama-3.3-70b-versatile"}]}'
    )
    monkeypatch.setattr(
        "ai_brain.discovery.safe_http_request",
        lambda *_a, **_kw: (200, "https://api.groq.com/openai/v1/models", "application/json", groq_payload),
    )
    discovered = _discover_groq_models("gsk_test_key")
    assert [m.id for m in discovered] == [
        "groq/openai/gpt-oss-120b",
        "groq/llama-3.3-70b-versatile",
        "groq/openai/gpt-oss-20b",
        "groq/allam-2-7b",
    ]
    by_id = {m.id: m for m in discovered}
    assert by_id["groq/allam-2-7b"].tier_hint == BrainTier.FREE
    assert by_id["groq/openai/gpt-oss-120b"].tier_hint == BrainTier.FREE

    # Benchmark-Record heilt veralteten auto_discovered tier_hint, lässt custom-Modelle aber unverändert
    healed, _ = BrainBenchmarkRunner._record_model_result(allam_7b, ProbeStatus.OK, 180, "OK", "2026-11-22T12:00:00+00:00")
    assert healed.tier_hint == BrainTier.FREE
    custom_small = allam_7b.model_copy(update={"source": "custom", "tier_hint": BrainTier.PAID})
    kept_custom, _ = BrainBenchmarkRunner._record_model_result(custom_small, ProbeStatus.OK, 180, "OK", "2026-11-22T12:00:00+00:00")
    assert kept_custom.tier_hint == BrainTier.PAID


def test_google_maps_grounding_citations_geo_smart_and_gemini3_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_brain.llm_runner import (
        extract_citations_from_interaction,
        extract_grounding_tool_counts,
    )
    from ai_brain.models import BrainCitation
    from ai_brain.quotas import is_gemini_3_or_newer, is_geo_or_maps_query, select_grounding_model

    # 1. Citation & Grounding-Query-Count-Extraktion inkl. google_maps_result & place_citation
    fake_interaction = SimpleNamespace(
        usage=SimpleNamespace(
            grounding_tool_count=[
                SimpleNamespace(type="google_maps", count=2),
                SimpleNamespace(type="google_search", count=1),
            ]
        ),
        steps=[
            SimpleNamespace(
                type="google_maps_result",
                result=[
                    SimpleNamespace(
                        places=[
                            SimpleNamespace(
                                name="Zeit für Brot Berlin",
                                place_id="places/ChIJTestAlex1",
                                url="",
                                review_snippets=[SimpleNamespace(title="Tolle Zimtschnecken")],
                            )
                        ]
                    )
                ],
            ),
            SimpleNamespace(
                type="model_output",
                content=[
                    SimpleNamespace(
                        type="text",
                        annotations=[
                            SimpleNamespace(
                                type="place_citation",
                                name="Cafe Einstein",
                                url="https://maps.google.com/?cid=4242",
                                place_id="",
                                review_snippets=[SimpleNamespace(title="Klassiker")],
                            ),
                            SimpleNamespace(
                                type="url_citation",
                                url="https://example.org/cafe-guide",
                                title="Café Guide",
                            ),
                        ],
                    )
                ],
            ),
        ],
    )
    cites = extract_citations_from_interaction(fake_interaction)
    assert len(cites) == 3
    assert cites[0].source_tool == "gemini_google_maps"
    assert "place_id:ChIJTestAlex1" in cites[0].url
    assert "Zimtschnecken" in cites[0].snippet
    assert cites[1].title == "Cafe Einstein" and cites[1].source_tool == "gemini_google_maps"
    assert cites[2].source_tool == "gemini_google_search"
    assert extract_grounding_tool_counts(fake_interaction) == {"google_maps": 2, "google_search": 1}

    # 2. Gemini-3+-Guard für kostenfreies Maps Grounding & Geo-Smart-Erkennung
    m25 = AIModelSpec(id="gemini-2.5-flash", name="G2.5", model_id="gemini-2.5-flash")
    m35 = AIModelSpec(id="gemini-3.5-flash-lite", name="G3.5 Lite", model_id="gemini-3.5-flash-lite")
    gemma3 = AIModelSpec(id="gemma-3-27b-it", name="Gemma 3", model_id="gemma-3-27b-it")
    assert is_gemini_3_or_newer(m25) is False
    assert is_gemini_3_or_newer(gemma3) is False
    assert is_gemini_3_or_newer(m35) is True
    assert is_geo_or_maps_query("Cafés am Alexanderplatz in Berlin") is True
    assert is_geo_or_maps_query("Python 3.13 asyncio Änderungen") is False

    secrets = BrainSecrets(gemini_api_key="AIzaSyTestKey123")
    assert select_grounding_model([m25], secrets, executor_type="gemini_google_maps", allow_paid=False) is None
    assert select_grounding_model([m25], secrets, executor_type="gemini_google_maps", allow_paid=True) == m25
    assert select_grounding_model([m25, m35], secrets, executor_type="gemini_google_maps", allow_paid=False) == m35

    # 3. Geo-Smart-Routing + Kontingent-Abbuchung über usage.grounding_tool_count
    repo = create_brain_repository(sqlite_path=":memory:")
    seen_create_calls: list[dict[str, Any]] = []

    def _fake_maps_create(**kwargs: Any) -> SimpleNamespace:
        seen_create_calls.append(kwargs)
        return SimpleNamespace(
            status="completed",
            output_text="Empfehlung am Alexanderplatz: Zeit für Brot.",
            usage=SimpleNamespace(grounding_tool_count=[SimpleNamespace(type="google_maps", count=2)]),
            steps=fake_interaction.steps,
        )

    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = _fake_maps_create
    brain = AIWebsearchBrain.for_dashboard(repo, secrets, genai_client=mock_client)

    def _fake_non_ai_search(tool: ToolSpec, q: str, **_kw: object) -> list[BrainCitation]:
        if tool.executor_type in {"gemini_google_search", "gemini_google_maps"}:
            from ai_brain.tools.registry import execute_search_tool as real_exec

            return real_exec(tool, q, **_kw)  # type: ignore[arg-type]
        return [BrainCitation(url=f"https://example.org/{tool.id}", title=tool.name, snippet="OK", source_tool=tool.id)]

    monkeypatch.setattr("ai_brain.execution.execute_search_tool", _fake_non_ai_search)

    seq_free = brain.get_sequence(BrainTier.FREE)
    brain.update_sequence(
        seq_free.model_copy(
            update={
                "search_tool_sequence": ["yahoo_search", "gemini_google_maps", "searxng_public"],
                "max_search_tools": 3,
                "manual_override": True,
            }
        )
    )

    non_geo = brain.search("Python 3.13 asyncio Neuerungen", tier=BrainTier.FREE)
    assert "gemini_google_maps" not in non_geo.tools_executed
    assert seen_create_calls == []

    geo = brain.search("Cafés am Alexanderplatz in Berlin", tier=BrainTier.FREE)
    assert "gemini_google_maps" in geo.tools_executed
    assert seen_create_calls[-1]["tools"] == [{"type": "google_maps"}]
    maps_hits = [c for c in geo.citations if c.source_tool == "gemini_google_maps"]
    assert maps_hits and "Empfehlung am Alexanderplatz" in maps_hits[0].snippet
    assert "Tolle Zimtschnecken" in maps_hits[0].snippet
    quotas = brain.load_usage_quotas()
    assert quotas["tools"]["gemini_google_maps"]["used"] == 2

    forced = brain.search(
        "Python Konferenz",
        tier=BrainTier.FREE,
        use_maps=True,
        latitude=52.5219,
        longitude=13.4132,
    )
    assert "gemini_google_maps" in forced.tools_executed
    assert seen_create_calls[-1]["tools"] == [{"type": "google_maps", "latitude": 52.5219, "longitude": 13.4132}]

    suppressed = brain.search("Cafés am Alexanderplatz in Berlin", tier=BrainTier.FREE, use_maps=False)
    assert "gemini_google_maps" not in suppressed.tools_executed
    brain.close()


def test_strict_zero_cost_enforcement_quota_exhaustion_and_allow_paid_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import datetime

    from ai_brain import evaluate_tool_quota
    from ai_brain.models import BrainCitation
    from ai_brain.quotas import record_quota_usage

    repo = create_brain_repository(sqlite_path=":memory:")
    mock_client = MagicMock()
    called_models: list[str] = []

    def _fake_create(**kwargs: Any) -> SimpleNamespace:
        target = str(kwargs.get("model") or kwargs.get("agent") or "")
        called_models.append(target)
        if kwargs.get("agent"):
            return SimpleNamespace(id="bg_run_1", status="completed", output_text="Deep Research Paid Ergebnis", steps=[])
        if kwargs.get("response_format"):
            return SimpleNamespace(status="completed", output_text='{"topic": "Budget", "score": 100}', steps=[])
        return SimpleNamespace(status="completed", output_text=f"Antwort von {target}", steps=[])

    mock_client.interactions.create.side_effect = _fake_create
    mock_client.interactions.get.return_value = SimpleNamespace(
        id="bg_run_1", status="completed", output_text="Deep Research Paid Ergebnis", steps=[]
    )
    mock_client.models.list.return_value = [SimpleNamespace(name="models/gemini-3.5-flash-lite")]

    brain = AIWebsearchBrain.for_dashboard(repo, BrainSecrets(gemini_api_key="AIzaSyTestKey123"), genai_client=mock_client)
    paid_model = AIModelSpec(
        id="gemini-4-neon",
        name="Gemini 4 Neon",
        model_id="gemini-4-neon",
        tier_hint=BrainTier.PAID,
        is_free=False,
        free_quota_period="none",
        last_status=ProbeStatus.OK,
    )
    paid_tool = ToolSpec(
        id="paid_premium_api",
        name="Paid Premium Search",
        category=ToolCategory.WEB_SEARCH,
        executor_type="custom_json_api",
        endpoint_url="https://api.example.com/paid",
        is_free=False,
        free_quota_period="none",
        paid_cost_per_1k=15.0,
        last_status=ProbeStatus.OK,
    )
    brain.add_or_update_model(paid_model)
    brain.add_or_update_tool(paid_tool)

    # Manuell erzwungene Paid-Sequenz mit Paid-Only vorne + Fallback auf Free-Modell
    paid_seq = brain.get_sequence(BrainTier.PAID)
    brain.update_sequence(
        paid_seq.model_copy(
            update={
                "search_tool_sequence": ["paid_premium_api", "gemini_google_search", "wikipedia_api"],
                "paid_search_tool_sequence": ["paid_premium_api", "gemini_google_search", "wikipedia_api"],
                "model_sequence": ["gemini-4-neon", "deep-research-preview-04-2026", "gemini-3.8-flash"],
                "paid_model_sequence": ["gemini-4-neon", "deep-research-preview-04-2026", "gemini-3.8-flash"],
                "slot1_model_sequence": ["gemini-4-neon", "deep-research-preview-04-2026", "gemini-3.8-flash"],
                "slot2_model_sequence": ["gemini-4-neon", "deep-research-preview-04-2026", "gemini-3.8-flash"],
                "enable_page_scraping": False,
                "manual_override": True,
            }
        )
    )

    executed_tool_ids: list[str] = []

    def _fake_exec(tool: ToolSpec, *_a: object, **_kw: object) -> list[BrainCitation]:
        executed_tool_ids.append(tool.id)
        return [BrainCitation(url=f"https://example.org/{tool.id}", title=tool.id, snippet="Treffer", source_tool=tool.id)]

    monkeypatch.setattr("ai_brain.execution.execute_search_tool", _fake_exec)
    monkeypatch.setattr("ai_brain.benchmark.execute_search_tool", _fake_exec)
    monkeypatch.setattr(
        "ai_brain.benchmark.execute_extractor_tool",
        lambda tool, url, **_kw: SimpleNamespace(text_content="Volltext Inhalt " * 20),
    )

    # 1. Strikter 0%-Modus via free_only=True (oder ohne Paid-Key): Paid-Only Neon, Deep-Agent & Paid-Tool bleiben außen vor
    res_search_free = brain.search("KI Sicherheit", tier=BrainTier.PAID, free_only=True)
    assert "paid_premium_api" not in res_search_free.tools_executed
    assert "wikipedia_api" in res_search_free.tools_executed

    res_text_free = brain.generate_text("Hallo", tier=BrainTier.PAID, free_only=True)
    assert "gemini-3.8-flash" in res_text_free.model_used
    assert res_text_free.estimated_cost_usd == 0.0

    parsed, used_struct = brain.generate_structured("Bewerte", _SampleSchema, tier=BrainTier.PAID, free_only=True)
    assert parsed.score == 100 and "gemini-3.8-flash" in used_struct

    res_ask_free = brain.ask("KI Trends", tier=BrainTier.PAID, free_only=True)
    assert "gemini-3.8-flash" in res_ask_free.model_used
    assert res_ask_free.estimated_cost_usd == 0.0
    assert "gemini-4-neon" not in called_models
    assert "deep-research-preview-04-2026" not in called_models

    # 2. Tools bleiben auch mit Paid-Key Free-First; Paid-LLMs greifen erst mit explizitem *_PAID_API_KEY im PAID-Modus
    res_ask_still_free = brain.ask("KI Trends", tier=BrainTier.PAID, allow_paid=True)
    assert "paid_premium_api" not in res_ask_still_free.tools_executed
    assert "gemini-4-neon" not in called_models

    brain_paid = AIWebsearchBrain.for_dashboard(
        repo,
        BrainSecrets(gemini_free_api_key="AIzaSyTestKey123", gemini_paid_api_key="AIzaSyPaidKey456"),
        genai_client=mock_client,
    )
    # FREE-Modus nutzt selbst mit Paid-Key im Vault NIEMALS Paid-Only Neon!
    res_free_tier = brain_paid.ask("KI Trends", tier=BrainTier.FREE)
    assert res_free_tier.estimated_cost_usd == 0.0
    assert "gemini-4-neon" not in called_models

    res_ask_paid = brain_paid.ask("KI Trends", tier=BrainTier.PAID)
    assert "paid_premium_api" not in res_ask_paid.tools_executed  # Tools bleiben strikt Free-First
    assert "gemini-4-neon" in res_ask_paid.model_used
    assert "gemini-4-neon" in called_models

    # 3. Free-Kontingent erschöpfen (5.000/5.000) -> 0%-Sperre bis Periodenwechsel oder Reset
    record_quota_usage(repo, tool_counts={"gemini_google_search": 5000})
    gg_spec = brain.get_tool("gemini_google_search")
    assert gg_spec is not None
    cur_snap = evaluate_tool_quota(gg_spec, brain.load_usage_quotas())
    assert cur_snap.exhausted is True and cur_snap.remaining == 0 and cur_snap.is_free_available is False

    future_month = datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=35)
    rollover_snap = evaluate_tool_quota(gg_spec, brain.load_usage_quotas(), now=future_month)
    assert rollover_snap.exhausted is False and rollover_snap.remaining == 5000 and rollover_snap.is_free_available is True

    executed_tool_ids.clear()
    brain.search("Python Release", tier=BrainTier.PAID, free_only=True)
    assert "gemini_google_search" not in executed_tool_ids

    # Mit Paid-Key bleiben Suchtools weiterhin auf dem Free-Kontingent (kein teures Paid-Grounding bei erschöpftem Free-Kontingent)
    executed_tool_ids.clear()
    brain_paid.search("Python Release", tier=BrainTier.PAID)
    assert "gemini_google_search" not in executed_tool_ids

    # 4. Benchmark im 0%-Modus schützt vor kostenpflichtigen Probes, ohne Status zu zerstören (kein Löschen bei Prune Failing)
    called_models.clear()
    bench_report = brain.run_benchmark(force_overwrite_sequences=True, include_paid=False)
    assert "gemini-4-neon" not in called_models
    neon_after = brain.get_model("gemini-4-neon")
    gg_after = brain.get_tool("gemini_google_search")
    assert neon_after is not None and neon_after.last_status == ProbeStatus.OK
    assert gg_after is not None and gg_after.last_status != ProbeStatus.QUOTA_LIMITED
    paid_opt = bench_report.sequences[BrainTier.PAID.value]
    assert "gemini_google_search" not in paid_opt.search_tool_sequence
    assert "gemini_google_search" in paid_opt.paid_search_tool_sequence
    assert "gemini-4-neon" not in paid_opt.model_sequence
    assert "gemini-4-neon" in paid_opt.paid_model_sequence
    free_opt = bench_report.sequences[BrainTier.FREE.value]
    assert "gemini-4-neon" not in free_opt.model_sequence
    assert free_opt.paid_model_sequence == []

    rem_m, rem_t = brain.cleanup_unhealthy_items()
    assert "gemini-4-neon" not in rem_m and "gemini_google_search" not in rem_t

    # 5. Kontingent-Reset gibt Tool wieder für 0%-Sequenz frei
    brain.reset_usage_quotas()
    reset_snap = evaluate_tool_quota(gg_spec, brain.load_usage_quotas())
    assert reset_snap.remaining == 5000 and reset_snap.is_free_available is True
    brain.close()


def test_unified_fleet_access_control_and_admin_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ai_brain
    from ai_brain import ALLOWED_CLIENT_APPS, FLEET_CLIENT_ID, BrainAuthError

    db_file = tmp_path / "access_guard.db"
    monkeypatch.delenv("AI_BRAIN_KEY", raising=False)
    assert ALLOWED_CLIENT_APPS == ("news_bot", "research_bot", "alert_bot", "youtube_upload_bot")

    # 1. Fremde oder unauthentifizierte Aufrufe schlagen fail-closed fehl
    with pytest.raises(BrainAuthError):
        AIWebsearchBrain(create_brain_repository(sqlite_path=db_file))
    with pytest.raises(BrainAuthError):
        ai_brain.connect(sqlite_path=db_file)
    with pytest.raises(BrainAuthError):
        ai_brain.connect("aib_invalid_fake_key", sqlite_path=db_file)

    # 2. Dashboard-Admin erzeugt 1 gemeinsamen, kompakten Flotten-Key für alle 3 Apps
    admin = AIWebsearchBrain.for_dashboard(create_brain_repository(sqlite_path=db_file))
    status_before = admin.get_fleet_access_status()
    assert status_before.has_key is False and status_before.enabled is False

    fleet_key, has_turso = admin.issue_fleet_key()
    assert fleet_key.startswith("aib_")
    assert len(fleet_key) <= 32  # Lokaler SQLite-Flotten-Key ist extrem kompakt (27 Zeichen)
    assert has_turso is False

    status_active = admin.get_fleet_access_status()
    assert status_active.has_key is True and status_active.enabled is True
    # Klartext-Key wird niemals in der DB gespeichert
    raw_row = admin.repository.get_fleet_client_record()
    assert raw_row is not None and fleet_key not in raw_row["token_hash"]

    # 3. Client-App verbindet sich via ENV AI_BRAIN_KEY, hat aber keine Admin-Vault-Rechte
    monkeypatch.setenv("AI_BRAIN_KEY", fleet_key)
    with ai_brain.connect(sqlite_path=db_file) as bot_brain:
        assert bot_brain.client_app_id == FLEET_CLIENT_ID
        assert bot_brain.is_admin_client is False
        assert len(bot_brain.list_models()) >= 7
        with pytest.raises(BrainAuthError):
            bot_brain.set_secret("GEMINI_FREE_API_KEY", "unauthorized")
        with pytest.raises(BrainAuthError):
            bot_brain.issue_fleet_key()

    # 4. Sperren, Freigeben, Rotieren & Widerrufen wirken sofort
    assert admin.set_fleet_enabled(False) is True
    with pytest.raises(BrainAuthError):
        ai_brain.connect(sqlite_path=db_file)

    assert admin.set_fleet_enabled(True) is True
    with ai_brain.connect(sqlite_path=db_file) as bot_again:
        assert bot_again.client_app_id == FLEET_CLIENT_ID

    rotated_key, _ = admin.issue_fleet_key()
    assert rotated_key != fleet_key
    with pytest.raises(BrainAuthError):
        ai_brain.connect(fleet_key, sqlite_path=db_file)
    with ai_brain.connect(rotated_key, sqlite_path=db_file) as bot_rot:
        assert bot_rot.client_app_id == FLEET_CLIENT_ID

    assert admin.revoke_fleet_key() is True
    with pytest.raises(BrainAuthError):
        ai_brain.connect(rotated_key, sqlite_path=db_file)
    admin.close()


def test_free_and_paid_tier_keys_isolation_and_cross_app_vault_decryption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    import ai_brain
    from ai_brain.llm_runner import UnifiedLLMRunner

    # 1. Cross-App Vault-Entschlüsselung: Dashboard hat APP_PASSWORD + BRAIN_TURSO_KEY, Bot hat nur AI_BRAIN_KEY + BRAIN_TURSO_KEY
    db_file = tmp_path / "tier_keys_vault.db"
    monkeypatch.setenv("APP_PASSWORD", "dashboard_only_admin_pw")
    monkeypatch.setenv("BRAIN_TURSO_KEY", "shared_turso_secret_token_999")
    monkeypatch.delenv("BRAIN_SECRET_KEY", raising=False)
    monkeypatch.delenv("AI_BRAIN_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_FREE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_PAID_API_KEY", raising=False)

    admin = AIWebsearchBrain.for_dashboard(create_brain_repository(sqlite_path=db_file), BrainSecrets())
    admin.set_secret("GEMINI_FREE_API_KEY", "AIzaSyFreeTierKey111")
    admin.set_secret("GEMINI_PAID_API_KEY", "AIzaSyPaidTierKey222")
    admin.add_or_update_model(
        AIModelSpec(
            id="gemini-4-argon",
            name="Gemini 4 Argon",
            model_id="gemini-4-argon",
            tier_hint=BrainTier.PAID,
            is_free=False,
            free_quota_period="none",
            paid_api_key_env="GEMINI_PAID_API_KEY",
        )
    )
    fleet_key, _ = admin.issue_fleet_key()
    admin.close()

    # Bot-Umgebung ohne Dashboard-APP_PASSWORD entschlüsselt beide Keys problemlos aus dem Vault
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    with ai_brain.connect(fleet_key, sqlite_path=db_file) as bot:
        free_model = bot.get_model("gemini-3.5-flash-lite")
        paid_model = bot.get_model("gemini-4-argon")
        assert free_model is not None and paid_model is not None
        assert bot._secrets.resolve_model_key(free_model, allow_paid=False) == "AIzaSyFreeTierKey111"  # noqa: SLF001
        assert bot._secrets.resolve_model_key(free_model, allow_paid=True) == "AIzaSyPaidTierKey222"  # noqa: SLF001
        assert bot._secrets.resolve_model_key(paid_model, allow_paid=False) == ""  # noqa: SLF001
        assert bot._secrets.resolve_model_key(paid_model, allow_paid=True) == "AIzaSyPaidTierKey222"  # noqa: SLF001

    # 2. Wenn NUR Paid-Tier-Key existiert, darf allow_paid=False ihn NIEMALS verwenden (0%-Schutz!)
    paid_only_secrets = BrainSecrets(gemini_paid_api_key="AIzaSyOnlyPaid999")
    free_spec = AIModelSpec(id="gemini-3.5-flash-lite", name="Flash Lite", model_id="gemini-3.5-flash-lite", paid_api_key_env="GEMINI_PAID_API_KEY")
    assert paid_only_secrets.resolve_model_key(free_spec, allow_paid=False) == ""
    assert paid_only_secrets.has_model_key(free_spec, allow_paid=False) is False
    assert paid_only_secrets.resolve_model_key(free_spec, allow_paid=True) == "AIzaSyOnlyPaid999"

    # 3. UnifiedLLMRunner isoliert genai.Client-Instanzen strikt nach aufgelöstem Free- vs Paid-Key
    created_keys: list[str] = []

    class _FakeGenAIClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            created_keys.append(api_key)
            self.interactions = SimpleNamespace(
                create=lambda **kw: SimpleNamespace(output_text=f"via:{api_key}", steps=[], status="completed")
            )

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _FakeGenAIClient)
    runner = UnifiedLLMRunner(
        BrainSecrets(gemini_free_api_key="AIzaSyFreeA", gemini_paid_api_key="AIzaSyPaidB")
    )
    txt_free, _ = runner.run_text(free_spec, "Hi", allow_paid=False)
    txt_paid, _ = runner.run_text(free_spec, "Hi", allow_paid=True)
    assert txt_free == "via:AIzaSyFreeA"
    assert txt_paid == "via:AIzaSyPaidB"
    assert created_keys == ["AIzaSyFreeA", "AIzaSyPaidB"]


def test_run_full_pipeline_executes_all_steps_with_automatic_basic_check(tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    from ai_brain import (
        BasicCheckItem,
        BasicCheckReport,
        BenchmarkReport,
        DiscoverySummary,
        UnblockSummary,
    )

    brain = AIWebsearchBrain.for_dashboard(create_brain_repository(sqlite_path=tmp_path / "pipe.db"), BrainSecrets())
    brain.auto_sync = MagicMock(  # type: ignore[method-assign]
        return_value=DiscoverySummary(added_models=["m1"], checked_sources=["builtins"])
    )
    brain.run_benchmark = MagicMock(  # type: ignore[method-assign]
        return_value=BenchmarkReport(
            run_id="pipe01", started_at="2026-11-19T10:00:00+00:00", finished_at="2026-11-19T10:00:02+00:00",
            test_query="Python", test_url="https://example.org", healthy_tools_count=8, healthy_models_count=4,
        )
    )
    brain.resolve_blocked_tools = MagicMock(  # type: ignore[method-assign]
        return_value=UnblockSummary(checked_blocked=["ddg"], unblocked_ids=["ddg"])
    )
    brain.cleanup_unhealthy_items_with_status = MagicMock(  # type: ignore[method-assign]
        return_value=([("bad-m", ProbeStatus.ERROR)], [])
    )
    brain.run_basic_check = MagicMock(  # type: ignore[method-assign]
        side_effect=lambda **kw: BasicCheckReport(
            checked_at="2026-11-19T10:00:04+00:00",
            include_paid=bool(kw.get("include_paid")),
            items=[BasicCheckItem(check_id="free_search", label="Search (Free · Fast)", scope="free", passed=True)],
            passed_count=1,
            failed_count=0,
        )
    )

    progress_events: list[tuple[float, str]] = []
    summary = brain.run_full_pipeline(
        include_paid=False,
        include_quota_tools=True,
        on_progress=lambda f, m: progress_events.append((f, m)),
    )
    assert summary.executed_steps == ("discover", "benchmark", "unblock", "prune", "basic_check")
    assert summary.discovery is not None and summary.discovery.added_models == ["m1"]
    assert summary.benchmark is not None and summary.benchmark.run_id == "pipe01"
    assert summary.unblock is not None and summary.unblock.unblocked_ids == ["ddg"]
    assert summary.pruned_models == (("bad-m", ProbeStatus.ERROR),)
    assert summary.basic_check is not None and summary.basic_check.include_paid is False
    assert progress_events[-1][0] == 1.0
    brain.auto_sync.assert_called_once()
    assert brain.auto_sync.call_args.kwargs["include_quota_tools"] is True
    assert brain.run_benchmark.call_args.kwargs["include_paid"] is False
    assert brain.run_benchmark.call_args.kwargs["include_quota_tools"] is True
    assert brain.run_basic_check.call_args.kwargs["include_paid"] is False

    # Auch bei Teilauswahl läuft der Basic Check automatisch mit (inkl. Paid-Option-Weitergabe)
    partial = brain.run_full_pipeline(
        run_discover=False, run_benchmark=True, run_unblock=False, run_prune=False, include_paid=True
    )
    assert partial.executed_steps == ("benchmark", "basic_check")
    assert partial.discovery is None and partial.unblock is None
    assert partial.basic_check is not None and partial.basic_check.include_paid is True
    assert brain.run_basic_check.call_args.kwargs["include_paid"] is True
    brain.close()


def test_remove_model_sanitizes_deep_agent_flags_and_rationale(tmp_path: Path) -> None:
    live_brain = AIWebsearchBrain.for_dashboard(create_brain_repository(sqlite_path=tmp_path / "live_prune.db"))
    live_brain.add_or_update_model(
        AIModelSpec(
            id="deep-research-ga",
            name="Deep Research GA",
            provider=ModelProvider.GEMINI_DEEP_AGENT,
            model_id="deep-research-ga",
            tier_hint=BrainTier.PAID,
            is_free=False,
            free_quota_period="none",
            is_deep_agent=True,
        )
    )
    live_brain.update_sequence(
        live_brain.get_sequence(BrainTier.PAID).model_copy(
            update={
                "paid_model_sequence": ["deep-research-ga", "gemini-3.5-flash-lite"],
                "paid_use_deep_agent": True,
                "optimization_rationale": "Paid | deep-research-ga",
            }
        )
    )
    assert live_brain.remove_model("deep-research-ga") is True
    paid_after = live_brain.get_sequence(BrainTier.PAID)
    assert "deep-research-ga" not in paid_after.paid_model_sequence
    assert paid_after.paid_use_deep_agent is False
    assert "deep-research-ga" not in paid_after.optimization_rationale
    live_brain.close()


def test_probe_model_minimal_thinking_fallback_and_quick_verify_single_model(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    class _FakeGenAIClient:
        def __init__(self) -> None:
            self.interactions = SimpleNamespace(create=self._create)
            self.models = SimpleNamespace(list=lambda: [])

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            calls.append(dict(kwargs))
            gc = kwargs.get("generation_config") or {}
            # Endpunkt lehnt jedes thinking_level mit HTTP 400 ab -> Runner stuft minimal -> low (+512 Headroom) -> ohne thinking_level ab
            if "thinking_level" in gc:
                raise RuntimeError("400 INVALID_ARGUMENT: thinking_level is not supported for this model")
            return SimpleNamespace(status="completed", output_text="OK", steps=[])

    fake_client = _FakeGenAIClient()
    repo = create_brain_repository(sqlite_path=tmp_path / "quick_verify.db")
    brain = AIWebsearchBrain.for_dashboard(repo, BrainSecrets(), genai_client=fake_client)

    # Unkonfigurierter Legacy GEMINI_API_KEY wird im Vault ausgeblendet
    names_before = {s.env_name for s in brain.list_secret_statuses()}
    assert "GEMINI_API_KEY" not in names_before
    assert "GEMINI_FREE_API_KEY" in names_before

    brain.set_secret("GEMINI_FREE_API_KEY", "AIzaSyQuickVerifyKey123")
    entries = brain.probe_items_for_secret("GEMINI_FREE_API_KEY", quick_verify=True)

    # quick_verify testet nur 1 schnelles Referenzmodell (gemini-3.5-flash-lite) und 0 Grounding-Tools
    assert len(entries) == 1
    assert entries[0].item_type == "model"
    assert entries[0].item_id == "gemini-3.5-flash-lite"
    assert entries[0].status == ProbeStatus.OK
    # 1. Versuch: minimal (64 Tokens) -> 2. Versuch: low (1024 Headroom) -> 3. Versuch: ohne thinking_level -> OK
    assert len(calls) == 3
    assert calls[0]["generation_config"] == {"max_output_tokens": 64, "thinking_level": "minimal"}
    assert calls[1]["generation_config"] == {"max_output_tokens": 1024, "thinking_level": "low"}
    assert "thinking_level" not in (calls[2].get("generation_config") or {})
    brain.close()


def test_openrouter_discovery_handles_large_and_truncated_json_payloads(monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from ai_brain.discovery import _discover_openrouter_free_models

    seen_max_bytes: list[int] = []
    # Erzeuge >600 KB JSON, das mitten in einem String nach dem ersten gültigen :free-Modell abgeschnitten wird
    valid_entry = {
        "id": "meta-llama/llama-4-scout:free",
        "name": "Llama 4 Scout (Free)",
        "pricing": {"prompt": "0", "completion": "0"},
        "description": "A" * 520_000,
    }
    truncated_tail = ', {"id": "broken/unterminated:free", "name": "Unterminated string...'
    raw_truncated = (
        '{"data": [' + json.dumps(valid_entry) + truncated_tail
    ).encode("utf-8")

    def _fake_http(_method: str, url: str, *, max_bytes: int = 0, **_kw: object) -> tuple[int, str, str, bytes]:
        seen_max_bytes.append(max_bytes)
        return 200, url, "application/json", raw_truncated

    monkeypatch.setattr("ai_brain.discovery.safe_http_request", _fake_http)
    found = _discover_openrouter_free_models("sk-or-test-key")
    assert seen_max_bytes == [5_000_000]
    assert len(found) == 1
    assert found[0].id == "or/meta-llama/llama-4-scout-free"
    assert found[0].model_id == "meta-llama/llama-4-scout:free"


def test_openrouter_discovery_sanitizes_special_chars_and_skips_invalid_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from ai_brain.discovery import _discover_openrouter_free_models

    payload = json.dumps(
        {
            "data": [
                {
                    "id": "~recursive/flint-latest:free",
                    "name": "Flint Latest",
                    "pricing": {"prompt": "0", "completion": "0"},
                },
                {
                    "id": "..",
                    "name": "Broken",
                    "pricing": {"prompt": "0", "completion": "0"},
                },
                {
                    "id": "meta-llama/llama-3.3-70b-instruct:free",
                    "name": "Llama 3.3 70B",
                    "pricing": {"prompt": "0", "completion": "0"},
                },
            ]
        }
    ).encode("utf-8")

    monkeypatch.setattr(
        "ai_brain.discovery.safe_http_request",
        lambda *_a, **_kw: (200, "https://openrouter.ai/api/v1/models", "application/json", payload),
    )

    found = _discover_openrouter_free_models("sk-or-test-key")
    by_id = {m.id: m for m in found}
    assert "or/recursive/flint-latest-free" in by_id
    assert by_id["or/recursive/flint-latest-free"].model_id == "~recursive/flint-latest:free"
    assert "or/meta-llama/llama-3.3-70b-instruct-free" in by_id
    assert len(found) == 2


def test_dynamic_vault_hides_unconfigured_tool_keys_when_tool_removed(tmp_path: Path) -> None:
    brain = AIWebsearchBrain.for_dashboard(
        create_brain_repository(sqlite_path=tmp_path / "vault_dyn.db"), BrainSecrets()
    )
    init_names = {s.env_name for s in brain.list_secret_statuses()}
    assert "BRAVE_SEARCH_API_KEY" not in init_names
    assert {"TAVILY_API_KEY", "SERPER_API_KEY", "BROWSERBASE_API_KEY"} <= init_names

    # Entfernt man ein Tool ohne konfigurierten Key, verschwindet dessen Vault-Eintrag sofort
    assert brain.remove_tool("serper_search") is True
    after_rm = {s.env_name for s in brain.list_secret_statuses()}
    assert "SERPER_API_KEY" not in after_rm
    assert "TAVILY_API_KEY" in after_rm

    # Ist ein Key hingegen im Vault hinterlegt, bleibt er auch nach Tool-Löschung löschbar sichtbar
    brain.set_secret("TAVILY_API_KEY", "tvly_stored_123")
    assert brain.remove_tool("tavily_search") is True
    assert "TAVILY_API_KEY" in {s.env_name for s in brain.list_secret_statuses()}
    assert brain.delete_secret("TAVILY_API_KEY") is True
    assert "TAVILY_API_KEY" not in {s.env_name for s in brain.list_secret_statuses()}
    brain.close()


def test_quota_tool_protection_single_tool_probe_and_passive_live_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_brain.models import BrainCitation, BrainFetchedPage

    db_file = tmp_path / "quota_protect.db"
    secrets = BrainSecrets(
        gemini_free_api_key="AIzaSyFreeKey123",
        browserbase_api_key="bb_live_123",
        tavily_api_key="tvly_live_123",
        serper_api_key="srp_live_123",
    )
    mock_client = MagicMock()
    mock_client.models.list.return_value = [SimpleNamespace(name="models/gemini-3.5-flash-lite")]
    mock_client.interactions.create.return_value = SimpleNamespace(status="completed", output_text="OK", steps=[])
    brain = AIWebsearchBrain.for_dashboard(
        create_brain_repository(sqlite_path=db_file), secrets, genai_client=mock_client
    )

    # Browserbase bereits OK mit bestehender Latenz/Score
    bb_orig = brain.get_tool("browserbase_fetch")
    assert bb_orig is not None
    brain.add_or_update_tool(
        bb_orig.model_copy(
            update={"last_status": ProbeStatus.OK, "last_latency_ms": 304, "quality_score": 98.4, "reliability_score": 100.0}
        )
    )

    called_search: list[str] = []
    called_extract: list[str] = []

    def _fake_search(tool: ToolSpec, *_a: object, **_kw: object) -> list[BrainCitation]:
        called_search.append(tool.id)
        return [BrainCitation(url=f"https://example.org/{tool.id}", title=tool.id, snippet="Hit", source_tool=tool.id)]

    def _fake_extract(tool: ToolSpec, url: str, **_kw: object) -> BrainFetchedPage:
        called_extract.append(tool.id)
        return BrainFetchedPage(
            url=url, title="Page", text_content="Sauberer Seiteninhalt " * 25, extractor_used=tool.id, latency_ms=140
        )

    monkeypatch.setattr("ai_brain.benchmark.execute_search_tool", _fake_search)
    monkeypatch.setattr("ai_brain.benchmark.execute_extractor_tool", _fake_extract)
    monkeypatch.setattr("ai_brain.execution.execute_search_tool", _fake_search)
    monkeypatch.setattr("ai_brain.execution.execute_extractor_tool", _fake_extract)

    # 1. Standard-Benchmark (include_quota_tools=False): 0 Verbrauch bei allen Kontingent-Tools, Status bleibt erhalten
    rep_safe = brain.run_benchmark()
    assert "browserbase_fetch" not in called_extract
    assert "tavily_search" not in called_search
    assert "serper_search" not in called_search
    assert brain.load_usage_quotas()["tools"] == {}
    bb_after_safe = brain.get_tool("browserbase_fetch")
    assert bb_after_safe is not None and bb_after_safe.last_status == ProbeStatus.OK and bb_after_safe.last_latency_ms == 304
    bb_entry = next(e for e in rep_safe.entries if e.item_id == "browserbase_fetch")
    assert "Kontingent-Schutz" in bb_entry.details and "0 Verbrauch" in bb_entry.details

    # 2. Gezielter Einzel-Test prüft NUR browserbase_fetch (+1 Verbrauch, andere Kontingent-Tools unberührt)
    single_entry = brain.probe_single_tool("browserbase_fetch")
    assert single_entry.status == ProbeStatus.OK
    assert called_extract.count("browserbase_fetch") == 1
    assert "tavily_search" not in called_search
    quotas_after_single = brain.load_usage_quotas()["tools"]
    assert quotas_after_single["browserbase_fetch"]["used"] == 1
    assert "tavily_search" not in quotas_after_single

    # 3. Passives Live-Health-Tracking im Echtbetrieb aktualisiert Status/Latenz mit 0 Extra-Probes
    tv_before = brain.get_tool("tavily_search")
    assert tv_before is not None and tv_before.last_status == ProbeStatus.UNTESTED
    brain.update_sequence(
        brain.get_sequence(BrainTier.FREE).model_copy(
            update={"search_tool_sequence": ["tavily_search"], "manual_override": True}
        )
    )
    res_search = brain.search("Python Release", tier=BrainTier.FREE)
    assert "tavily_search" in res_search.tools_executed
    tv_after = brain.get_tool("tavily_search")
    assert tv_after is not None and tv_after.last_status == ProbeStatus.OK and tv_after.last_tested_at != ""
    assert brain.load_usage_quotas()["tools"]["tavily_search"]["used"] == 1

    # 4. Explizites Opt-In (include_quota_tools=True) testet Kontingent-Tools im Benchmark mit
    called_extract.clear()
    called_search.clear()
    brain.run_benchmark(include_quota_tools=True)
    assert "browserbase_fetch" in called_extract
    assert "tavily_search" in called_search
    assert "serper_search" in called_search
    assert brain.load_usage_quotas()["tools"]["browserbase_fetch"]["used"] == 2
    brain.close()


def test_paid_benchmark_keeps_free_models_and_tools_on_free_key_and_blocks_discover_paid_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls_by_key: list[tuple[str, str]] = []

    class _TrackingGenAIClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.interactions = SimpleNamespace(create=self._create)
            self.models = SimpleNamespace(
                list=lambda: [
                    SimpleNamespace(name="models/gemini-4-argon", display_name="Gemini 4 Argon", supported_actions=["generateContent"]),
                    SimpleNamespace(name="models/gemini-4.5-pro", display_name="Gemini 4.5 Pro", supported_actions=["generateContent"]),
                    SimpleNamespace(name="models/gemini-2.5-pro", display_name="Gemini 2.5 Pro", supported_actions=["generateContent"]),
                    SimpleNamespace(name="models/gemini-3.5-flash-lite", display_name="Gemini 3.5 Flash-Lite", supported_actions=["generateContent"]),
                ]
            )

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            calls_by_key.append((self.api_key, str(kwargs.get("model") or "")))
            return SimpleNamespace(status="completed", output_text="OK", steps=[])

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _TrackingGenAIClient)
    monkeypatch.setattr("ai_brain.discovery.genai.Client", _TrackingGenAIClient)
    monkeypatch.setattr("ai_brain.discovery.safe_http_request", lambda *_a, **_kw: (404, "https://searx.space", "text/plain", b""))
    monkeypatch.setattr("ai_brain.benchmark.execute_search_tool", lambda *_a, **_kw: [])
    monkeypatch.setattr(
        "ai_brain.benchmark.execute_extractor_tool",
        lambda tool, url, **_kw: SimpleNamespace(text_content="OK Inhalt " * 20),
    )

    secrets = BrainSecrets(
        gemini_free_api_key="AIzaSyStrictFreeKey",
        gemini_paid_api_key="AIzaSyStrictPaidKey",
    )
    brain = AIWebsearchBrain.for_dashboard(
        create_brain_repository(sqlite_path=tmp_path / "paid_iso.db"), secrets
    )

    # 1. Discover mit vorhandenem Paid-Key darf KEINEN einzigen Call über den Paid-Key auslösen (Falle-2-Fix!)
    #    Mit Standard-Kostenlimit ($0.025) werden teure Modelle (> $0.025) bereits bei Discover übersprungen.
    sync_default = brain.auto_sync(verify_discovered=True)
    assert {"gemini-4-argon", "gemini-4.5-pro"} <= set(sync_default.skipped_too_expensive)
    assert not any(key == "AIzaSyStrictPaidKey" for key, _ in calls_by_key)

    # Mit angehobenem Kostenlimit werden die Paid-Modelle aufgenommen (weiterhin ohne Paid-Probes beim Discover)
    brain.set_paid_budget_policy(PaidBudgetPolicy(max_cost_per_query_usd=0.05))
    sync_res = brain.auto_sync(verify_discovered=True)
    assert "gemini-4.5-pro" in set(sync_res.added_models)
    assert "gemini-2.5-pro" not in set(sync_res.added_models)  # Deprecated/Rerouted
    assert not any(key == "AIzaSyStrictPaidKey" for key, _ in calls_by_key)

    # 2. Benchmark mit include_paid=True + include_quota_tools=True:
    #    - Free-Modelle & AI-Grounding-Tools nutzen STRIKT den Free-Key
    #    - NUR Paid-Only-Modelle (is_free=False) nutzen den Paid-Key (Falle-1-Fix!)
    calls_by_key.clear()
    brain.run_benchmark(include_paid=True, include_quota_tools=True)
    paid_models_called = {mid for key, mid in calls_by_key if key == "AIzaSyStrictPaidKey"}
    free_models_called = {mid for key, mid in calls_by_key if key == "AIzaSyStrictFreeKey"}
    expected_paid_only = {"gemini-4-neon", "gemini-4-argon", "gemini-4.5-pro"}
    assert paid_models_called == expected_paid_only
    assert "gemini-3.5-flash-lite" in free_models_called
    assert "gemini-4-hydrogen" in free_models_called
    assert not (expected_paid_only & free_models_called)

    # 3. Vault 'Speichern & testen' für GEMINI_PAID_API_KEY prüft gezielt den Paid-Key direkt (force_paid_key=True)
    calls_by_key.clear()
    quick_entries = brain.probe_items_for_secret("GEMINI_PAID_API_KEY", quick_verify=True)
    assert len(quick_entries) == 1 and quick_entries[0].status == ProbeStatus.OK
    assert all(key == "AIzaSyStrictPaidKey" for key, _ in calls_by_key)
    brain.close()


def test_compact_fleet_ai_brain_key_half_length_jwt_roundtrip_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64
    import json
    import secrets as py_secrets

    import ai_brain
    from ai_brain import (
        FLEET_CLIENT_ID,
        BrainAuthError,
        decode_connection_key,
        encode_connection_key,
    )

    # 1. Fail-closed Validierung für ungültige / manipulierte AI_BRAIN_KEY-Strings
    for bad_key in ("", "invalid_prefix", "aib_!!!notbase64!!!", "aib_" + ("a" * 5000), "aib_AA"):
        with pytest.raises(BrainAuthError):
            decode_connection_key(bad_key)

    bad_ver = "aib_" + base64.urlsafe_b64encode(bytes([0xE0]) + b"\x00" * 16).decode().rstrip("=")
    with pytest.raises(BrainAuthError):
        decode_connection_key(bad_ver)

    # 2. Kompakter binärer AI_BRAIN_KEY ist >50% kürzer als JSON-Base64 & 100% verlustfrei für Turso-EdDSA-JWTs
    hdr = "eyJhbGciOiJFZERTQSIsInR5cCI6IkpXVCJ9"
    pay = base64.urlsafe_b64encode(
        json.dumps(
            {
                "a": "rw",
                "iat": 1730000000,
                "id": "12345678-1234-1234-1234-123456789abc",
                "p": {"rw": {"ns": ["default"]}},
            },
            separators=(",", ":"),
        ).encode()
    ).decode().rstrip("=")
    sig = base64.urlsafe_b64encode(py_secrets.token_bytes(64)).decode().rstrip("=")
    turso_jwt = f"{hdr}.{pay}.{sig}"
    turso_url = "https://bot-dashboard-hschenke.aws-eu-west-1.turso.io"
    fleet_sec = py_secrets.token_bytes(16)

    old_json_key = "aibk1_" + base64.urlsafe_b64encode(
        json.dumps(
            {
                "v": 1,
                "a": "alert_bot",
                "t": f"aib_alert_bot_{py_secrets.token_urlsafe(32)}",
                "u": turso_url,
                "k": turso_jwt,
            },
            separators=(",", ":"),
        ).encode()
    ).decode().rstrip("=")

    compact_cloud_key = encode_connection_key(
        fleet_sec, turso_url=turso_url, turso_auth_token=turso_jwt
    )
    assert compact_cloud_key.startswith("aib_")
    assert len(compact_cloud_key) < len(old_json_key) * 0.50

    decoded_cloud = decode_connection_key(compact_cloud_key)
    assert decoded_cloud.fleet_secret == fleet_sec
    assert decoded_cloud.turso_url == turso_url
    assert decoded_cloud.turso_auth_token == turso_jwt
    assert decoded_cloud.effective_vault_passphrase == turso_jwt
    assert turso_jwt not in repr(decoded_cloud)
    assert fleet_sec.hex() not in repr(decoded_cloud)

    # Auch Nicht-EdDSA-Tokens & expliziter vault_passphrase runden verlustfrei
    custom_key = encode_connection_key(
        fleet_sec,
        turso_url="https://db.custom.example.org",
        turso_auth_token="custom_opaque_token_abc",
        vault_passphrase="explicit_vault_secret_123",
    )
    decoded_custom = decode_connection_key(custom_key)
    assert decoded_custom.turso_url == "https://db.custom.example.org"
    assert decoded_custom.turso_auth_token == "custom_opaque_token_abc"
    assert decoded_custom.effective_vault_passphrase == "explicit_vault_secret_123"
    assert "explicit_vault_secret_123" not in repr(decoded_custom)

    # 3. End-to-End Plug-&-Play Isolation: Host-App hat eigenes TURSO_URL / TURSO_KEY / APP_PASSWORD
    db_file = tmp_path / "compact_fleet_brain.db"
    monkeypatch.setenv("APP_PASSWORD", "dashboard_only_admin_pw_123")
    monkeypatch.setenv("BRAIN_TURSO_KEY", "brain_shared_turso_key_xyz")
    monkeypatch.delenv("BRAIN_SECRET_KEY", raising=False)
    monkeypatch.delenv("AI_BRAIN_KEY", raising=False)
    monkeypatch.delenv("GEMINI_FREE_API_KEY", raising=False)

    admin_repo = create_brain_repository(sqlite_path=db_file)
    admin = AIWebsearchBrain.for_dashboard(
        admin_repo,
        BrainSecrets(),
        vault_passphrase="brain_shared_turso_key_xyz",
        explicit_vault_key="brain_shared_turso_key_xyz",
    )
    admin.set_secret("GEMINI_FREE_API_KEY", "AIzaSyVaultCompactKey")
    fleet_key, has_turso = admin.issue_fleet_key()
    assert fleet_key.startswith("aib_") and has_turso is False

    # Host-App (z. B. alert-bot) hat völlig andere eigene DB-Secrets
    monkeypatch.setenv("APP_PASSWORD", "alert_bot_different_pw")
    monkeypatch.setenv("TURSO_URL", "libsql://alert-bot-own-db.turso.io")
    monkeypatch.setenv("TURSO_KEY", "alert_bot_completely_different_turso_key")
    monkeypatch.delenv("BRAIN_TURSO_KEY", raising=False)
    monkeypatch.delenv("BRAIN_TURSO_URL", raising=False)
    assert ai_brain.is_configured() is False

    # 3a. ENV AI_BRAIN_KEY
    monkeypatch.setenv("AI_BRAIN_KEY", fleet_key)
    assert ai_brain.is_configured() is True
    with ai_brain.connect(sqlite_path=db_file) as bot:
        assert bot.client_app_id == FLEET_CLIENT_ID
        assert bot.is_admin_client is False
        assert bot._secrets.resolve_key("GEMINI_FREE_API_KEY") == "AIzaSyVaultCompactKey"  # noqa: SLF001

    # 3b. Lokales .streamlit/secrets.toml (ohne ENV)
    monkeypatch.delenv("AI_BRAIN_KEY", raising=False)
    st_dir = tmp_path / "alert_app_root" / ".streamlit"
    st_dir.mkdir(parents=True)
    (st_dir / "secrets.toml").write_text(f'AI_BRAIN_KEY = "{fleet_key}"\n', encoding="utf-8")
    assert ai_brain.is_configured(base_dir=tmp_path / "alert_app_root") is True
    with ai_brain.connect(sqlite_path=db_file, base_dir=tmp_path / "alert_app_root") as bot_toml:
        assert bot_toml.client_app_id == FLEET_CLIENT_ID

    # 3c. Streamlit st.secrets (ohne ENV)
    import streamlit as st

    monkeypatch.setattr(st, "secrets", {"AI_BRAIN_KEY": fleet_key})
    assert ai_brain.is_configured() is True
    with ai_brain.connect(sqlite_path=db_file) as bot_st:
        assert bot_st.client_app_id == FLEET_CLIENT_ID

    # 4. Sofortige Sperrung im Vault blockiert alle 3 Apps sofort
    admin.set_fleet_enabled(False)
    with pytest.raises(BrainAuthError):
        ai_brain.connect(sqlite_path=db_file)
    admin.close()


def test_ai_brain_package_is_lightweight_and_version_synced() -> None:
    import tomllib

    import ai_brain
    from src.__version__ import __version__ as dashboard_version

    root = Path(__file__).resolve().parent.parent
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    assert ai_brain.__version__ == dashboard_version == project["version"]

    core_deps = [d.lower() for d in project["dependencies"]]
    assert not any(d.startswith("streamlit") for d in core_deps)
    assert not any(d.startswith("cryptography") for d in core_deps)
    dashboard_deps = [d.lower() for d in project["optional-dependencies"]["dashboard"]]
    assert any(d.startswith("streamlit") for d in dashboard_deps)
    assert any(d.startswith("cryptography") for d in dashboard_deps)

    # Streamlit Community Cloud nutzt requirements.txt (nicht uv.lock), damit streamlit installiert bleibt
    req_txt = (root / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "streamlit" in req_txt and "cryptography" in req_txt
    gitignore_lines = {ln.strip() for ln in (root / ".gitignore").read_text(encoding="utf-8").splitlines()}
    assert "uv.lock" in gitignore_lines


def test_access_logging_auto_detects_caller_env_records_success_failure_and_redacts_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ai_brain
    from ai_brain import (
        BrainAuthError,
        BrainCitation,
        BrainGenerationResult,
        BrainProviderError,
        BrainSearchResult,
    )
    from ai_brain.telemetry import (
        detect_caller_app,
        detect_runtime_environment,
        sanitize_log_summary,
        sanitize_url_for_log,
    )

    # 1. Herkunfts-Erkennung (Wer & Wo) ohne explizite Parameter
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_REPOSITORY", "hschenke/alert-bot")
    monkeypatch.setenv("GITHUB_WORKFLOW", "Check Alerts")
    assert detect_caller_app() == "Alert-Bot"
    assert detect_runtime_environment() == "GitHub Actions · Check Alerts"
    assert detect_caller_app(is_admin=True) == "Dashboard"

    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)
    monkeypatch.setenv("STREAMLIT_APP_URL", "https://holli-research-bot.streamlit.app")
    monkeypatch.setenv("STREAMLIT_SHARING_MODE", "streamlit")
    assert detect_caller_app() == "Research-Bot"
    assert detect_runtime_environment() == "Streamlit Cloud"

    # 2. Secret-Redaction & Query-String-Stripping
    assert "[REDACTED]" in sanitize_log_summary("Fehler mit aib_SecretToken123456 und AIzaSy1234567890abcdef")
    assert "aib_SecretToken123456" not in sanitize_log_summary("aib_SecretToken123456")
    assert sanitize_url_for_log("https://example.org/prices?api_key=supersecret") == "example.org/prices"

    # 3. End-to-End Log-Aufzeichnung für Alert-Bot (Success, Failed & Auth-Denied)
    db_file = tmp_path / "access_logs.db"
    admin = AIWebsearchBrain.for_dashboard(create_brain_repository(sqlite_path=db_file))
    fleet_key, _ = admin.issue_fleet_key()

    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_REPOSITORY", "hschenke/alert-bot")
    monkeypatch.setenv("GITHUB_WORKFLOW", "check_alerts")
    monkeypatch.delenv("STREAMLIT_SHARING_MODE", raising=False)
    monkeypatch.setenv("AI_BRAIN_KEY", fleet_key)

    monkeypatch.setattr(
        "ai_brain.brain.execute_tiered_search",
        lambda *_a, **_kw: BrainSearchResult(
            query="Goldpreis EUR",
            tier=BrainTier.FREE,
            citations=[BrainCitation(title="Gold", url="https://example.org/gold", source_tool="yahoo_search")],
            tools_executed=["yahoo_search"],
            latency_ms=145,
        ),
    )
    monkeypatch.setattr(
        "ai_brain.brain.execute_tiered_structured",
        lambda *_a, **_kw: (_SampleSchema(topic="Gold", score=99), "gemini-3.5-flash-lite"),
    )
    monkeypatch.setattr(
        "ai_brain.brain.execute_tiered_text",
        lambda *_a, **_kw: BrainGenerationResult(
            text="Kurze Antwort",
            tier=BrainTier.PAID,
            model_used="gemini-3.8-flash",
            latency_ms=320,
        ),
    )

    with ai_brain.connect(sqlite_path=db_file) as bot:
        bot.search("Goldpreis EUR", tier="free", allow_paid=False)
        bot.generate_structured("Analysiere Gold", _SampleSchema, tier="free", allow_paid=False)
        bot.generate_text("Fasse zusammen", tier="paid", allow_paid=False)

        # Fehlerhafter Aufruf wird ebenfalls mit status='Failed' protokolliert
        monkeypatch.setattr(
            "ai_brain.brain.execute_tiered_search",
            lambda *_a, **_kw: (_ for _ in ()).throw(BrainProviderError("Timeout mit AIzaSySecretKey999999")),
        )
        with pytest.raises(BrainProviderError):
            bot.search("Fehler-Query", tier="paid", allow_paid=False)

        # Client darf Logs nicht löschen
        with pytest.raises(BrainAuthError):
            bot.clear_access_logs()

    # Gesperrter Key protokolliert fehlgeschlagenen Auth-Versuch
    admin.set_fleet_enabled(False)
    with pytest.raises(BrainAuthError):
        ai_brain.connect(sqlite_path=db_file)

    logs = admin.list_access_logs(limit=20)
    assert len(logs) == 5
    assert all(row.caller_app == "Alert-Bot" for row in logs)
    assert all(row.environment == "GitHub Actions · check_alerts" for row in logs)
    assert all(row.budget_mode == "free" for row in logs)

    by_action = {(row.action, row.status): row for row in logs}
    assert ("search", "Success") in by_action
    assert by_action[("search", "Success")].tools_used == ["yahoo_search"]
    assert by_action[("search", "Success")].latency_ms == 145
    assert ("generate_structured", "Success") in by_action
    assert by_action[("generate_structured", "Success")].model_used == "gemini-3.5-flash-lite"
    assert ("generate_text", "Success") in by_action
    assert ("search", "Failed") in by_action
    assert "AIzaSySecretKey999999" not in by_action[("search", "Failed")].summary
    assert "[REDACTED]" in by_action[("search", "Failed")].summary
    assert ("auth", "Failed") in by_action

    # Admin kann Logs leeren
    cleared = admin.clear_access_logs()
    assert cleared == 5
    assert admin.list_access_logs() == []
    admin.close()


def test_app_brain_policy_defaults_persistence_auto_tier_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ai_brain
    from ai_brain import (
        AppBrainPolicy,
        BrainAuthError,
        BrainGenerationResult,
        BrainSearchResult,
        default_app_policy,
    )

    # 1. Kostenfreie Standard-Defaults je App
    assert default_app_policy("Alert-Bot") == AppBrainPolicy(
        llm_tier=BrainTier.FREE, search_tier=BrainTier.FREE, allow_paid=False, maps_mode="auto"
    )
    assert default_app_policy("News-Bot") == AppBrainPolicy(
        llm_tier=BrainTier.FREE, search_tier=BrainTier.FREE, allow_paid=False, maps_mode="off"
    )
    assert default_app_policy("Research-Bot") == AppBrainPolicy(
        llm_tier=BrainTier.FREE, search_tier=BrainTier.FREE, allow_paid=False, maps_mode="auto"
    )

    # 2. App speichert eigene Optionen in Turso/SQLite & tier='auto' übernimmt sie automatisch
    db_file = tmp_path / "app_policies.db"
    admin = AIWebsearchBrain.for_dashboard(create_brain_repository(sqlite_path=db_file))
    fleet_key, _ = admin.issue_fleet_key()

    monkeypatch.setenv("GITHUB_REPOSITORY", "hschenke/alert-bot")
    monkeypatch.setenv("AI_BRAIN_KEY", fleet_key)

    captured_search: list[tuple[BrainTier, bool, bool | None]] = []
    captured_struct: list[tuple[BrainTier, bool]] = []

    def _fake_search(_r: Any, _s: Any, query: str, tier: BrainTier, **kw: Any) -> BrainSearchResult:
        captured_search.append((tier, bool(kw.get("allow_paid")), kw.get("use_maps")))
        return BrainSearchResult(query=query, tier=tier, citations=[], tools_executed=["yahoo_search"], latency_ms=50)

    def _fake_struct(_r: Any, _s: Any, _run: Any, _p: str, _cls: Any, **kw: Any) -> tuple[_SampleSchema, str]:
        captured_struct.append((kw["tier"], bool(kw.get("paid_allowed"))))
        return _SampleSchema(topic="OK", score=10), "gemini-3.8-flash"

    def _fake_ask(_r: Any, _s: Any, _run: Any, _q: str, **kw: Any) -> BrainGenerationResult:
        return BrainGenerationResult(text="OK", tier=kw["tier"], model_used="gemini-3.8-flash", latency_ms=90)

    monkeypatch.setattr("ai_brain.brain.execute_tiered_search", _fake_search)
    monkeypatch.setattr("ai_brain.brain.execute_tiered_structured", _fake_struct)
    monkeypatch.setattr("ai_brain.brain.execute_tiered_ask", _fake_ask)

    with ai_brain.connect(sqlite_path=db_file) as alert_bot:
        # Anfangs greift der Default (Free / Free)
        assert alert_bot.get_app_policy().llm_tier == BrainTier.FREE
        alert_bot.search("Test", tier="auto")
        alert_bot.generate_structured("Test", _SampleSchema, tier="auto")
        assert captured_search[-1] == (BrainTier.FREE, False, None)
        assert captured_struct[-1] == (BrainTier.FREE, False)

        # App ändert eigene Optionen auf Paid + Maps Aus
        saved = alert_bot.set_app_policy(
            AppBrainPolicy(
                llm_tier=BrainTier.PAID,
                search_tier=BrainTier.PAID,
                allow_paid=True,
                maps_mode="off",
            )
        )
        assert saved.llm_tier == BrainTier.PAID and saved.resolved_use_maps is False

        # Cross-App-Schutz: Alert-Bot darf nicht die Optionen von News-Bot überschreiben!
        with pytest.raises(BrainAuthError):
            alert_bot.set_app_policy(AppBrainPolicy(allow_paid=True), app_name="News-Bot")

    # Nach Neustart (z. B. GitHub Actions Worker) greifen gespeicherte Modus-/Maps-Optionen automatisch; Search bleibt Free-First
    with ai_brain.connect(sqlite_path=db_file) as worker_bot:
        worker_bot.search("Test 2", tier="auto")
        worker_bot.generate_structured("Test 2", _SampleSchema, tier="auto")
        assert captured_search[-1] == (BrainTier.PAID, False, False)
        assert captured_struct[-1] == (BrainTier.PAID, False)

        # Explizite Übergabe überschreibt Tier/free_only sauber; Legacy-Strings ("standard"/"fast"/"deep") werden normalisiert
        worker_bot.search("Test 3", tier="auto", allow_paid=False, free_only=True)
        assert captured_search[-1] == (BrainTier.PAID, False, False)

        # News-Bot bleibt unberührt auf seinem eigenen 0%-Default
        assert worker_bot.get_app_policy("News-Bot").allow_paid is False
        assert worker_bot.get_app_policy("News-Bot").llm_tier == BrainTier.FREE

    # Dashboard-Admin darf Policies für jede App setzen; Änderungen erscheinen im Zugriffs-Log (ohne Paid-Call-Zählung)
    admin.set_app_policy(AppBrainPolicy(llm_tier=BrainTier.FREE, allow_paid=False), app_name="Alert-Bot")
    assert admin.get_app_policy("Alert-Bot").llm_tier == BrainTier.FREE
    assert admin.get_app_policy("Alert-Bot").allow_paid is False
    policy_logs = [row for row in admin.list_access_logs(limit=20) if row.action == "policy_update"]
    assert len(policy_logs) >= 2
    assert all(row.budget_mode == "free" for row in policy_logs)
    admin.close()


def test_firecrawl_search_and_scrape_tools_catalog_vault_ssrf_and_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from ai_brain import BrainProviderError, BrainSSRFError, ToolCategory, is_quota_limited_tool
    from ai_brain.tools.registry import execute_extractor_tool, execute_search_tool

    brain = AIWebsearchBrain.for_dashboard(
        create_brain_repository(sqlite_path=tmp_path / "firecrawl.db"),
        BrainSecrets(),
    )
    fc_search = brain.get_tool("firecrawl_search")
    fc_scrape = brain.get_tool("firecrawl_scrape")
    assert fc_search is not None
    assert fc_scrape is not None
    assert fc_search.category == ToolCategory.WEB_SEARCH
    assert fc_search.api_key_env == "FIRECRAWL_API_KEY"
    assert fc_search.free_quota_limit == 500 and fc_search.free_quota_period == "monthly"
    assert fc_scrape.category == ToolCategory.PAGE_EXTRACTOR
    assert fc_scrape.api_key_env == "FIRECRAWL_API_KEY"
    assert fc_scrape.free_quota_limit == 1000 and fc_scrape.free_quota_period == "monthly"
    assert is_quota_limited_tool(fc_search) and is_quota_limited_tool(fc_scrape)
    assert "firecrawl_scrape" in brain.get_sequence(BrainTier.PAID).paid_extractor_tool_sequence

    secret_envs = {s.env_name: s for s in brain.list_secret_statuses()}
    assert "FIRECRAWL_API_KEY" in secret_envs
    assert secret_envs["FIRECRAWL_API_KEY"].key_tier == "tool"
    assert "Tool: firecrawl_search" in secret_envs["FIRECRAWL_API_KEY"].affected_items
    assert "Tool: firecrawl_scrape" in secret_envs["FIRECRAWL_API_KEY"].affected_items

    # Fehlender Key -> klare BrainProviderError-Diagnose
    with pytest.raises(BrainProviderError, match="FIRECRAWL_API_KEY"):
        execute_search_tool(fc_search, "Python 3.13", secrets=BrainSecrets())
    with pytest.raises(BrainProviderError, match="FIRECRAWL_API_KEY"):
        execute_extractor_tool(fc_scrape, "https://example.com/article", secrets=BrainSecrets())

    # SSRF-Guard blockiert private Ziel-URLs noch vor dem API-Aufruf
    secrets = BrainSecrets(firecrawl_api_key="fc-test-secret-key")
    with pytest.raises(BrainSSRFError):
        execute_extractor_tool(fc_scrape, "http://127.0.0.1:8080/admin", secrets=secrets)

    # Firecrawl v2 Search + Scrape Erfolgsfall
    captured_requests: list[tuple[str, str, dict[str, Any]]] = []

    def _fake_http(
        method: str,
        url: str,
        *,
        json_body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        **_kw: Any,
    ) -> tuple[int, str, str, bytes]:
        assert (headers or {}).get("Authorization") == "Bearer fc-test-secret-key"
        captured_requests.append((method, url, dict(json_body or {})))
        if url.endswith("/v2/search"):
            payload = {
                "success": True,
                "data": {
                    "web": [
                        {
                            "url": "https://docs.python.org/3/",
                            "title": "Python Docs",
                            "description": "Offizielle Python Dokumentation.",
                        }
                    ]
                },
            }
            return 200, url, "application/json", json.dumps(payload).encode("utf-8")
        payload = {
            "success": True,
            "data": {
                "markdown": "# Beispielartikel\n\nSauberer Markdown-Inhalt via Firecrawl.",
                "metadata": {"title": "Beispielartikel"},
            },
        }
        return 200, url, "application/json", json.dumps(payload).encode("utf-8")

    monkeypatch.setattr("ai_brain.tools.search_apis.safe_http_request", _fake_http)
    monkeypatch.setattr("ai_brain.tools.extractors.safe_http_request", _fake_http)
    monkeypatch.setattr("ai_brain.tools.extractors.validate_safe_external_url", lambda u: u)

    hits = execute_search_tool(fc_search, "Python Docs", secrets=secrets, limit=3)
    assert len(hits) == 1
    assert hits[0].url == "https://docs.python.org/3/"
    assert hits[0].source_tool == "firecrawl_search"
    assert captured_requests[0][1] == "https://api.firecrawl.dev/v2/search"
    assert captured_requests[0][2] == {"query": "Python Docs", "limit": 3}

    page = execute_extractor_tool(fc_scrape, "https://example.com/post", secrets=secrets)
    assert page.extractor_used == "firecrawl_scrape"
    assert page.title == "Beispielartikel"
    assert "Sauberer Markdown-Inhalt" in page.text_content
    assert captured_requests[1][1] == "https://api.firecrawl.dev/v2/scrape"
    assert captured_requests[1][2] == {
        "url": "https://example.com/post",
        "formats": ["markdown"],
        "onlyMainContent": True,
    }

    # HTTP 429 Rate-Limit-Fehler wird korrekt als Quota/Rate-Limit gemeldet
    monkeypatch.setattr(
        "ai_brain.tools.extractors.safe_http_request",
        lambda *_a, **_kw: (429, "https://api.firecrawl.dev/v2/scrape", "application/json", b'{"error":"rate limit"}'),
    )
    with pytest.raises(BrainProviderError, match="HTTP 429"):
        execute_extractor_tool(fc_scrape, "https://example.com/post", secrets=secrets)

    brain.close()


def test_ai_grounding_search_enriches_maps_and_search_snippets() -> None:
    from ai_brain.models import BrainCitation

    maps_tool = ToolSpec(
        id="gemini_google_maps",
        name="Gemini Google Maps Grounding",
        category=ToolCategory.AI_GROUNDING,
        executor_type="gemini_google_maps",
        requires_api_key=True,
        api_key_env="GEMINI_API_KEY",
    )
    search_tool = ToolSpec(
        id="gemini_google_search",
        name="Gemini Google Search Grounding",
        category=ToolCategory.AI_GROUNDING,
        executor_type="gemini_google_search",
        requires_api_key=True,
        api_key_env="GEMINI_API_KEY",
    )
    secrets = BrainSecrets(gemini_api_key="AIzaSyTestKey123")

    # 1. Strukturierte Multi-Place Maps-Antwort -> pro Ort eigenes Snippet (Sterne, Adresse, Öffnungszeiten) + Review-Snippet erhalten
    structured_maps_text = (
        "Hier sind passende Cafés am Alexanderplatz in Berlin:\n\n"
        "1. **Zeit für Brot**\n"
        "  - **Bewertung:** 4,6 Sterne (2.100 Bewertungen)\n"
        "  - **Adresse:** Alte Schönhauser Str. 4, 10119 Berlin\n"
        "  - **Öffnungszeiten:** Mo–Sa 07:00–20:00\n"
        "  - **Preisniveau:** €€\n\n"
        "2. **Café Einstein**\n"
        "  - **Bewertung:** 4,3 Sterne (1.450 Bewertungen)\n"
        "  - **Adresse:** Kurfürstenstraße 58, 10785 Berlin\n"
        "  - **Öffnungszeiten:** Täglich 08:00–22:00\n"
    )
    maps_citations = [
        BrainCitation(
            url="https://www.google.com/maps/place/?q=place_id:ChIJZeit1",
            title="Zeit für Brot Berlin",
            snippet="Tolle Zimtschnecken",
            source_tool="gemini_google_maps",
        ),
        BrainCitation(
            url="https://maps.google.com/?cid=4242",
            title="Cafe Einstein",
            snippet="",
            source_tool="gemini_google_maps",
        ),
    ]
    runner_structured = SimpleNamespace(run_text=lambda *_a, **_kw: (structured_maps_text, maps_citations))
    hits = execute_search_tool(
        maps_tool,
        "Cafés am Alexanderplatz in Berlin",
        secrets=secrets,
        limit=5,
        runner=runner_structured,
    )
    assert len(hits) == 2
    assert "4,6 Sterne" in hits[0].snippet
    assert "Alte Schönhauser Str. 4" in hits[0].snippet
    assert "07:00–20:00" in hits[0].snippet
    assert "Tolle Zimtschnecken" in hits[0].snippet
    assert "Kurfürstenstraße" not in hits[0].snippet

    assert "4,3 Sterne" in hits[1].snippet
    assert "Kurfürstenstraße 58" in hits[1].snippet
    assert "08:00–22:00" in hits[1].snippet
    assert "Alte Schönhauser" not in hits[1].snippet

    # 2. Einzeilige Bullet-Liste ohne Leerzeilen -> saubere Trennung ohne Cross-Bleed
    bullet_text = (
        "Empfehlungen:\n"
        "- **Bäckerei Siebert** – 4,7 Sterne, Schönfließer Str. 12, Mo–Fr 06:30–18:00\n"
        "- **Bonanza Coffee** – 4,5 Sterne, Adalbertstraße 70, Täglich 08:30–18:00\n"
    )
    bullet_cites = [
        BrainCitation(url="https://maps.google.com/?cid=101", title="Bäckerei Siebert", source_tool="gemini_google_maps"),
        BrainCitation(url="https://maps.google.com/?cid=102", title="Bonanza Coffee", source_tool="gemini_google_maps"),
    ]
    runner_bullets = SimpleNamespace(run_text=lambda *_a, **_kw: (bullet_text, bullet_cites))
    bullet_hits = execute_search_tool(maps_tool, "Kaffee Berlin", secrets=secrets, runner=runner_bullets)
    assert "4,7 Sterne" in bullet_hits[0].snippet and "Adalbertstraße" not in bullet_hits[0].snippet
    assert "4,5 Sterne" in bullet_hits[1].snippet and "Schönfließer" not in bullet_hits[1].snippet

    # 3. Generische/nicht zuordenbare Titel -> Maps-Text als Fallback am ersten Treffer (nicht verworfen, nicht dupliziert)
    generic_cites = [
        BrainCitation(url="https://maps.google.com/?cid=201", title="Google Maps Place", source_tool="gemini_google_maps"),
        BrainCitation(url="https://maps.google.com/?cid=202", title="Google Maps Place", source_tool="gemini_google_maps"),
    ]
    generic_text = "Top-Empfehlung vor Ort: 4,8 Sterne, Friedrichstraße 100, Mo–So 09:00–21:00."
    runner_generic = SimpleNamespace(run_text=lambda *_a, **_kw: (generic_text, generic_cites))
    generic_hits = execute_search_tool(maps_tool, "Restaurant Mitte", secrets=secrets, runner=runner_generic)
    assert "4,8 Sterne" in generic_hits[0].snippet and "Friedrichstraße 100" in generic_hits[0].snippet
    assert generic_hits[1].snippet == ""

    # 4. Leere Citations bei Maps -> Fallback-Maps-Citation mit Detailtext; bei Web Search keine erfundene URL
    runner_no_cites = SimpleNamespace(run_text=lambda *_a, **_kw: (generic_text, []))
    maps_fallback = execute_search_tool(maps_tool, "Restaurant Mitte Berlin", secrets=secrets, runner=runner_no_cites)
    assert len(maps_fallback) == 1
    assert maps_fallback[0].url.startswith("https://www.google.com/maps/search/?api=1&query=")
    assert "4,8 Sterne" in maps_fallback[0].snippet

    search_empty = execute_search_tool(search_tool, "Python 3.13", secrets=secrets, runner=runner_no_cites)
    assert search_empty == []

    # 5. Google Search Grounding: leere url_citation-Snippets werden ebenfalls mit Kontexttext angereichert
    search_cites = [
        BrainCitation(url="https://docs.python.org/3.13/", title="Python 3.13 Release Notes", source_tool="gemini_google_search"),
    ]
    search_text = "Python 3.13 Release Notes: Neuer interaktiver Interpreter und experimentelles Free-Threading (PEP 703)."
    runner_search = SimpleNamespace(run_text=lambda *_a, **_kw: (search_text, search_cites))
    search_hits = execute_search_tool(search_tool, "Python 3.13", secrets=secrets, runner=runner_search)
    assert len(search_hits) == 1
    assert "PEP 703" in search_hits[0].snippet


def test_thinking_matrix_probe_configs_and_tier_levels() -> None:
    from ai_brain.thinking import (
        build_inference_generation_config,
        build_probe_generation_config,
        get_supported_thinking_levels,
        next_fallback_generation_config,
        resolve_thinking_level,
    )

    # Offizielle Nov/Dez 2026 Matrix: Gemini 4 & 3.8 unterstützen KEIN 'minimal'
    assert get_supported_thinking_levels("gemini-4-carbon") == ("low", "medium", "high")
    assert get_supported_thinking_levels("gemini-4-argon") == ("low", "medium", "high")
    assert get_supported_thinking_levels("gemini-4-neon") == ("low", "medium", "high", "xhigh")
    assert get_supported_thinking_levels("gemini-4-hydrogen") == ("low", "medium", "high", "xhigh")
    assert get_supported_thinking_levels("gemini-3.8-flash") == ("low", "medium", "high")
    assert get_supported_thinking_levels("gemini-3.5-flash-lite") == ("minimal", "low", "medium", "high")
    assert get_supported_thinking_levels("gemma-4-31b-it") == ()

    carbon = AIModelSpec(id="gemini-4-carbon", name="Carbon", model_id="gemini-4-carbon", is_free=False)
    neon = AIModelSpec(id="gemini-4-neon", name="Neon", model_id="gemini-4-neon", is_free=False)
    hydro = AIModelSpec(id="gemini-4-hydrogen", name="Hydrogen", model_id="gemini-4-hydrogen", is_free=True)
    lite = AIModelSpec(id="gemini-3.5-flash-lite", name="3.5 Lite", model_id="gemini-3.5-flash-lite", is_free=True)
    gemma = AIModelSpec(id="gemma-4-31b-it", name="Gemma 4", model_id="gemma-4-31b-it", is_free=True)

    # Probe-Configs verhindern Thinking-Token-Truncation bei Gemini 4 & vermeiden 400 bei Gemma
    assert build_probe_generation_config(carbon) == {"max_output_tokens": 1024, "thinking_level": "low"}
    assert build_probe_generation_config(neon) == {"max_output_tokens": 1024, "thinking_level": "low"}
    assert build_probe_generation_config(hydro) == {"max_output_tokens": 1024, "thinking_level": "low"}
    assert build_probe_generation_config(lite) == {"max_output_tokens": 64, "thinking_level": "minimal"}
    assert build_probe_generation_config(gemma) == {"max_output_tokens": 64}

    # Free vs Paid Thinking-Skalierung (Paid bekommt spürbar mehr Reasoning-Power; Merge/Media+Structured = low)
    assert resolve_thinking_level(lite, BrainTier.FREE, allow_paid=False) == "medium"
    assert resolve_thinking_level(hydro, BrainTier.FREE, allow_paid=False) == "medium"
    assert resolve_thinking_level(hydro, BrainTier.PAID, allow_paid=False) == "medium"
    assert resolve_thinking_level(hydro, BrainTier.PAID, allow_paid=True) == "high"
    assert resolve_thinking_level(neon, BrainTier.PAID, allow_paid=True) == "high"
    assert resolve_thinking_level(neon, BrainTier.PAID, allow_paid=True, structured=True) == "medium"
    assert resolve_thinking_level(neon, BrainTier.PAID, allow_paid=True, merge=True) == "low"
    assert resolve_thinking_level(carbon, BrainTier.PAID, allow_paid=True) == "medium"
    assert resolve_thinking_level(gemma, BrainTier.PAID, allow_paid=True) is None
    assert build_inference_generation_config(neon, BrainTier.PAID, allow_paid=True) == {"thinking_level": "high"}

    # Fallback-Kette: minimal -> low (+1024) -> strip; xhigh -> high -> strip
    assert next_fallback_generation_config({"max_output_tokens": 64, "thinking_level": "minimal"}) == {
        "max_output_tokens": 1024,
        "thinking_level": "low",
    }
    assert next_fallback_generation_config({"thinking_level": "xhigh"}) == {"thinking_level": "high"}
    assert next_fallback_generation_config({"max_output_tokens": 1024, "thinking_level": "low"}) == {"max_output_tokens": 1024}
    assert next_fallback_generation_config({"max_output_tokens": 64}) is None


def test_paid_power_first_sequencing_and_untested_frontier_not_buried() -> None:
    from ai_brain.catalog import build_default_models, build_default_tools
    from ai_brain.optimizer import compute_model_quality, optimize_tier_sequences

    # Realistisches Szenario nach einem $0-Benchmark: Free-Modelle sind OK, Paid-Only-Frontier bleiben UNTESTED
    fleet: list[AIModelSpec] = []
    for m in build_default_models():
        if m.is_free:
            lat = 280 if "lite" in m.id else (650 if "flash" in m.id or "hydrogen" in m.id else 1100)
            fleet.append(
                m.model_copy(
                    update={
                        "last_status": ProbeStatus.OK,
                        "last_latency_ms": lat,
                        "quality_score": compute_model_quality(m, ProbeStatus.OK, lat),
                    }
                )
            )
        else:
            # Paid-Only im $0-Benchmark übersprungen -> UNTESTED
            fleet.append(m.model_copy(update={"last_status": ProbeStatus.UNTESTED, "quality_score": 0.0}))

    tools = [
        t.model_copy(update={"last_status": ProbeStatus.OK, "last_latency_ms": 220, "quality_score": 88.0})
        for t in build_default_tools()
    ]
    seqs = optimize_tier_sequences(fleet, tools, {})

    # Free-Sequenzen dürfen NIEMALS Paid-Only-Modelle enthalten
    for tier in (BrainTier.FREE, BrainTier.PAID):
        assert "gemini-4-neon" not in set(seqs[tier].model_sequence)
    assert seqs[BrainTier.FREE].paid_model_sequence == []
    assert seqs[BrainTier.FREE].slot2_model_sequence == []

    # Paid (= altes Standard 1:1): Bestes P/L -> Hydrogen ($3) & Neon ($6) vorne (UNTESTED Paid-Only wird nicht begraben!)
    paid_seq = seqs[BrainTier.PAID].paid_model_sequence
    assert paid_seq[:2] == ["gemini-4-hydrogen", "gemini-4-neon"]

    # Paid Search (bei freiem Google-Kontingent): Google Search ($0) & Serper ($1/1k) vor Scrapern; Extraktor: Jina vor Firecrawl
    paid_search = seqs[BrainTier.PAID].paid_search_tool_sequence
    assert paid_search.index("gemini_google_search") < paid_search.index("duckduckgo_html")
    assert paid_search.index("serper_search") < paid_search.index("duckduckgo_html")
    paid_ext = seqs[BrainTier.PAID].paid_extractor_tool_sequence
    assert paid_ext.index("jina_reader") < paid_ext.index("firecrawl_scrape")
    assert paid_ext.index("firecrawl_scrape") < paid_ext.index("browserbase_fetch")

    # Überzogenes Google-Search-Kontingent ($35/1k!) -> günstigeres Serper ($1/1k) & Tavily ($8/1k) überholen Google Search automatisch!
    import datetime

    cur_month = datetime.datetime.now(datetime.UTC).strftime("%Y-%m")
    exhausted_usage = {"tools": {"gemini_google_search": {"period_key": cur_month, "used": 5000}}}
    seqs_over_quota = optimize_tier_sequences(fleet, tools, {}, usage_state=exhausted_usage)
    paid_search_over = seqs_over_quota[BrainTier.PAID].paid_search_tool_sequence
    assert paid_search_over.index("serper_search") < paid_search_over.index("gemini_google_search")
    assert paid_search_over.index("tavily_search") < paid_search_over.index("gemini_google_search")


def test_catalog_v2_auto_healing_restores_errored_builtins_and_keeps_manual_exclusions(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy_pre_v024.db"
    repo = create_brain_repository(sqlite_path=db_file)

    # Simuliere beschädigte Pre-v0.24.0-DB: nur 2 Flash-Lite-Modelle übrig, Rest wegen altem Probe-Bug gelöscht/ausgeschlossen
    for mid in (
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemma-4-31b-it",
        "gemma-4-26b-a4b-it",
        "gemini-2.5-flash-lite",
    ):
        repo.delete_model(mid)
    repo.add_excluded_ids(model_ids=["gemini-4-hydrogen", "gemini-3.8-flash"], reason="error")
    repo.add_excluded_ids(model_ids=["gemini-3.6-flash"], reason="quota_limited")
    repo.add_excluded_ids(model_ids=["gemini-2.5-flash-lite"], reason="manual")
    # Setze Migrations-Flag zurück um Pre-v0.24.0-Upgrade zu simulieren
    repo.set_meta("catalog_v2_healed", "")
    repo.close()

    # Beim nächsten Öffnen heilt _reconcile_catalog_v2() den Katalog automatisch einmalig
    healed_repo = create_brain_repository(sqlite_path=db_file)
    restored_ids = {m.id for m in healed_repo.list_models()}
    for expected in (
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemma-4-31b-it",
        "gemma-4-26b-a4b-it",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ):
        assert expected in restored_ids

    # Manuell vom Nutzer gelöschtes Modell bleibt strikt ausgeschlossen!
    assert "gemini-2.5-flash-lite" not in restored_ids
    assert healed_repo.get_meta("catalog_v2_healed") == "1"
    assert healed_repo.get_meta("paid_value_v1") == "1"
    paid_seq = healed_repo.get_sequence(BrainTier.PAID)
    assert "gemini-4-neon" in paid_seq.paid_model_sequence

    # Teste auch paid_value_v1 Migration: überschreibt Auto-Sequenz, respektiert aber manual_override=True
    free_manual = healed_repo.get_sequence(BrainTier.FREE).model_copy(
        update={"model_sequence": ["gemini-3.8-flash"], "manual_override": True}
    )
    paid_auto_old = paid_seq.model_copy(
        update={"paid_model_sequence": ["gemini-4-carbon", "gemini-4-argon"], "manual_override": False}
    )
    healed_repo.upsert_sequence(free_manual)
    healed_repo.upsert_sequence(paid_auto_old)
    healed_repo.set_meta("paid_value_v1", "")
    healed_repo.close()

    migrated_repo = create_brain_repository(sqlite_path=db_file)
    assert migrated_repo.get_sequence(BrainTier.FREE).model_sequence == ["gemini-3.8-flash"]
    assert "gemini-4-neon" in migrated_repo.get_sequence(BrainTier.PAID).paid_model_sequence
    migrated_repo.close()


def test_paid_deep_followup_grounding_single_model_probe_and_compare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_brain.discovery import _discover_openrouter_paid_models
    from ai_brain.models import BrainCitation
    from ai_brain.quotas import record_quota_usage

    calls: list[dict[str, Any]] = []

    class _PowerGenAIClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.interactions = SimpleNamespace(create=self._create)
            self.models = SimpleNamespace(list=lambda: [])

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            rec = {"api_key": self.api_key, **kwargs}
            calls.append(rec)
            if kwargs.get("response_format"):
                return SimpleNamespace(
                    status="completed",
                    output_text='{"queries": ["KI Agenten Benchmarks 2026 Vergleich"]}',
                    steps=[],
                )
            model_name = str(kwargs.get("model") or "")
            return SimpleNamespace(
                status="completed",
                output_text=f"Antwort von {model_name} (key={self.api_key})",
                steps=[],
            )

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _PowerGenAIClient)
    searched_queries: list[str] = []

    def _fake_search(tool: ToolSpec, q: str, **_kw: object) -> list[BrainCitation]:
        searched_queries.append(q)
        return [
            BrainCitation(
                url=f"https://example.org/{tool.id}/{len(searched_queries)}",
                title=f"Treffer {tool.id}",
                snippet=f"Kontext zu {q}",
                source_tool=tool.id,
            )
        ]

    monkeypatch.setattr("ai_brain.execution.execute_search_tool", _fake_search)
    monkeypatch.setattr(
        "ai_brain.execution.execute_extractor_tool",
        lambda tool, url, **_kw: SimpleNamespace(
            url=url, title="Artikel", text_content="Ausführlicher Volltext " * 25, extractor_used=tool.id, latency_ms=40
        ),
    )

    secrets = BrainSecrets(
        gemini_free_api_key="AIzaSyFreeTestKey",
        gemini_paid_api_key="AIzaSyPaidFrontierKey",
    )
    brain = AIWebsearchBrain.for_dashboard(
        create_brain_repository(sqlite_path=tmp_path / "power_paid.db"), secrets
    )
    # Nutze nur Wikipedia in Paid-Suche, damit klarer Test der Grounding-Logik möglich ist
    paid_seq = brain.get_sequence(BrainTier.PAID)
    brain.update_sequence(
        paid_seq.model_copy(
            update={
                "search_tool_sequence": ["wikipedia_api"],
                "paid_search_tool_sequence": ["wikipedia_api"],
                "manual_override": True,
            }
        )
    )

    # 1. Einzel-Modell-Test für Paid-Only Gemini 4 Neon (nutzt automatisch Paid-Key & thinking_level='low' + 1024 Headroom)
    entry = brain.probe_single_model("gemini-4-neon")
    assert entry.status == ProbeStatus.OK
    assert calls[-1]["api_key"] == "AIzaSyPaidFrontierKey"
    assert calls[-1]["model"] == "gemini-4-neon"
    assert calls[-1]["generation_config"] == {"max_output_tokens": 1024, "thinking_level": "low"}

    # 2. Paid Hybrid: Slot 1 (Free) + Slot 2 (Paid != Slot 1 durch aktive Diversität, mit nativem google_search-Grounding)
    calls.clear()
    res_paid = brain.ask("Aktueller Status Quantencomputer", tier=BrainTier.PAID)
    assert res_paid.merge_strategy == "dual_merged"
    paid_calls = [c for c in calls if c.get("api_key") == "AIzaSyPaidFrontierKey"]
    assert paid_calls
    assert paid_calls[0]["model"] != "gemini-4-hydrogen"
    assert any(c.get("tools") == [{"type": "google_search"}] for c in paid_calls)

    # 2c. Ist das 5.000/Mo Google-Search-Kontingent erschöpft ($14/1k), greift im Paid-Modus genau 1 sparsamer Paid-Grounding-Fallback
    record_quota_usage(brain.repository, tool_counts={"gemini_google_search": 5000})
    calls.clear()
    brain.ask("Aktueller Status Quantencomputer 2", tier=BrainTier.PAID)
    grounding_calls = [c for c in calls if c.get("tools")]
    assert len(grounding_calls) == 1
    assert grounding_calls[0]["api_key"] == "AIzaSyPaidFrontierKey"
    assert grounding_calls[0]["tools"] == [{"type": "google_search"}]

    # 3. Free (`BrainTier.FREE`) vs Paid (`BrainTier.PAID`) nutzen getrennt Keys & Merging (compare_free_vs_paid entfernt)
    assert not hasattr(brain, "compare_free_vs_paid")
    res_free = brain.ask("Aktuelle KI Entwicklungen", tier=BrainTier.FREE)
    res_paid_2 = brain.ask("Aktuelle KI Entwicklungen", tier=BrainTier.PAID)
    assert "gemini-4-hydrogen" in res_free.model_used
    assert res_free.estimated_cost_usd == 0.0
    assert res_free.merge_strategy == "single"
    assert res_paid_2.merge_strategy == "dual_merged"
    assert res_paid_2.budget_mode in {"paid", "hybrid"}

    # 4. OpenRouter Paid Frontier Discovery kuratiert Top-Paid-Modelle sauber mit is_free=False
    or_payload = (
        b'{"data": ['
        b'{"id": "anthropic/claude-opus-4.5", "name": "Claude Opus 4.5", "pricing": {"prompt": "0.000015", "completion": "0.000075"}},'
        b'{"id": "openai/gpt-5", "name": "GPT-5", "pricing": {"prompt": "0.000005", "completion": "0.000015"}},'
        b'{"id": "random/tiny-free:free", "name": "Tiny Free", "pricing": {"prompt": "0", "completion": "0"}}'
        b"]}"
    )
    monkeypatch.setattr(
        "ai_brain.discovery.safe_http_request",
        lambda *_a, **_kw: (200, "https://openrouter.ai/api/v1/models", "application/json", or_payload),
    )
    or_paid = _discover_openrouter_paid_models("sk-or-paid-key")
    or_ids = [m.id for m in or_paid]
    assert "or/anthropic/claude-opus-4.5" in or_ids
    assert "or/openai/gpt-5" in or_ids
    assert all(m.is_free is False and m.paid_api_key_env == "OPENROUTER_PAID_API_KEY" for m in or_paid)
    brain.close()


def test_v025_resilient_sync_empty_text_retry_paid_token_cost_and_90_day_log_retention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import datetime
    import sqlite3

    from ai_brain import BrainAccessLogEntry

    probe_calls: list[dict[str, Any]] = []
    free_hydro_quota_blocked = {"active": False}

    class _ResilientGenAIClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.interactions = SimpleNamespace(create=self._create)
            self.models = SimpleNamespace(list=lambda: [])

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            probe_calls.append({"api_key": self.api_key, **kwargs})
            model_name = str(kwargs.get("model") or "")
            gc = kwargs.get("generation_config") or {}
            # 1) Simuliere Thinking-Truncation bei Hydrogen-Probe: erster Call mit max_output_tokens liefert leeren Text,
            #    zweiter Call ohne max_output_tokens liefert sauber 'OK'!
            if model_name == "gemini-4-hydrogen" and "max_output_tokens" in gc:
                return SimpleNamespace(status="completed", output_text="", steps=[])
            if (
                free_hydro_quota_blocked["active"]
                and model_name == "gemini-4-hydrogen"
                and self.api_key == "AIzaSyResilientFree"
            ):
                raise RuntimeError("429 RESOURCE_EXHAUSTED free tier quota")
            # 2) Echte Token-Usage-Metadaten für Paid-Verbrauchs-Tracking zurückgeben
            return SimpleNamespace(
                status="completed",
                output_text=f"OK ({model_name})",
                steps=[],
                usage=SimpleNamespace(
                    total_input_tokens=2000,
                    total_output_tokens=500,
                    total_thought_tokens=500,
                ),
            )

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _ResilientGenAIClient)

    secrets = BrainSecrets(
        gemini_free_api_key="AIzaSyResilientFree",
        gemini_paid_api_key="AIzaSyResilientPaid",
    )
    db_file = tmp_path / "resilient_v025.db"
    brain = AIWebsearchBrain.for_dashboard(create_brain_repository(sqlite_path=db_file), secrets)

    # 1. Empty-text retry ohne max_output_tokens rettet gemini-4-hydrogen statt falschem ERROR!
    entry_hydro = brain.probe_single_model("gemini-4-hydrogen")
    assert entry_hydro.status == ProbeStatus.OK
    hydro_calls = [c for c in probe_calls if c.get("model") == "gemini-4-hydrogen"]
    assert len(hydro_calls) == 2
    assert "max_output_tokens" in (hydro_calls[0].get("generation_config") or {})
    assert "max_output_tokens" not in (hydro_calls[1].get("generation_config") or {})

    # 2. Free-Tier 429 auf Hydrogen: Prune löscht Hydrogen NICHT und Paid Standard nutzt Hydrogen weiter über Paid-Key!
    free_hydro_quota_blocked["active"] = True
    hydro_spec = brain.get_model("gemini-4-hydrogen")
    assert hydro_spec is not None
    brain.add_or_update_model(
        hydro_spec.model_copy(update={"last_status": ProbeStatus.QUOTA_LIMITED, "last_error": "429 RESOURCE_EXHAUSTED"})
    )
    rem_m, _ = brain.cleanup_unhealthy_items()
    assert "gemini-4-hydrogen" not in rem_m
    assert brain.get_model("gemini-4-hydrogen") is not None

    from ai_brain.optimizer import optimize_tier_sequences

    seqs = optimize_tier_sequences(brain.list_models(), brain.list_tools(), {})
    assert "gemini-4-hydrogen" in seqs[BrainTier.PAID].paid_model_sequence
    assert seqs[BrainTier.PAID].paid_model_sequence[0] == "gemini-4-hydrogen"

    # 3. Hybrid-/Paid-Verbrauch (Tokens + USD-Kosten) wird im Ergebnis & Zugriffs-Log exakt protokolliert (FREE bleibt $0)
    res_paid = brain.generate_text("Analysiere Quartalszahlen", tier=BrainTier.PAID)
    # Slot 2 + Merge (oder Fallback) verbrauchen Paid-Tokens > 0 USD
    assert res_paid.input_tokens >= 2000
    assert res_paid.output_tokens >= 1000
    assert res_paid.estimated_cost_usd > 0.0

    res_free = brain.generate_text("Kurzer Check", tier=BrainTier.FREE)
    assert res_free.estimated_cost_usd == 0.0
    assert res_free.input_tokens == 2000

    logs = brain.list_access_logs(limit=10)
    paid_log = next(row for row in logs if row.budget_mode in {"paid", "hybrid"})
    free_log = next(row for row in logs if row.budget_mode == "free")
    assert paid_log.input_tokens == res_paid.input_tokens and paid_log.output_tokens == res_paid.output_tokens
    assert abs(paid_log.estimated_cost_usd - res_paid.estimated_cost_usd) < 1e-6
    assert free_log.estimated_cost_usd == 0.0

    # 4. Automatische 90-Tage-Bereinigung löscht >90 Tage alte Logs & behält aktuelle
    old_95d = (datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=95)).isoformat(timespec="seconds")
    fresh_1d = (datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1)).isoformat(timespec="seconds")
    brain.repository._executor.execute(  # noqa: SLF001
        """
        INSERT INTO brain_access_logs (
            id, created_at, caller_app, environment, action, tier,
            budget_mode, status, latency_ms, model_used, tools_used,
            result_count, input_tokens, output_tokens, estimated_cost_usd, summary
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("expired_95d", old_95d, "Old-Bot", "CLI", "ask", "fast", "free", "Success", 50, "", "", 0, 0, 0, 0.0, "alt"),
    )
    brain.repository.append_access_log(
        BrainAccessLogEntry(
            id="fresh_1d",
            created_at=fresh_1d,
            caller_app="Fresh-Bot",
            environment="CLI",
            action="ask",
            tier="fast",
            budget_mode="free",
            status="Success",
            latency_ms=40,
        )
    )
    log_ids = {row.id for row in brain.list_access_logs(limit=50)}
    assert "expired_95d" not in log_ids
    assert "fresh_1d" in log_ids
    brain.close()

    # 5. Schema-Auto-Migration auf einer Alt-DB ohne Token-/Kosten-Spalten funktioniert verlustfrei
    legacy_db = tmp_path / "legacy_logs_schema.db"
    conn = sqlite3.connect(legacy_db)
    conn.execute(
        """
        CREATE TABLE brain_access_logs (
            id TEXT PRIMARY KEY, created_at TEXT NOT NULL, caller_app TEXT NOT NULL,
            environment TEXT NOT NULL, action TEXT NOT NULL, tier TEXT NOT NULL DEFAULT '',
            budget_mode TEXT NOT NULL DEFAULT 'free', status TEXT NOT NULL,
            latency_ms INTEGER NOT NULL DEFAULT 0, model_used TEXT NOT NULL DEFAULT '',
            tools_used TEXT NOT NULL DEFAULT '', result_count INTEGER NOT NULL DEFAULT 0,
            summary TEXT NOT NULL DEFAULT ''
        )
        """
    )
    conn.execute(
        "INSERT INTO brain_access_logs VALUES ('leg1', ?, 'Alert-Bot', 'CLI', 'search', 'fast', 'free', 'Success', 90, '', 'yahoo_search', 3, 'ok')",
        (fresh_1d,),
    )
    conn.commit()
    conn.close()

    migrated_repo = create_brain_repository(sqlite_path=legacy_db)
    migrated_logs = migrated_repo.list_access_logs(limit=10)
    assert len(migrated_logs) == 1
    assert migrated_logs[0].id == "leg1"
    assert migrated_logs[0].estimated_cost_usd == 0.0
    migrated_repo.close()


def test_v026_automatic_basic_check_free_and_paid_best_pl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_brain.exceptions import BrainProviderError
    from ai_brain.models import BenchmarkReport, BrainCitation, BrainFetchedPage
    from src.ui.views.ai_task_overlay import format_pipeline_feedback

    llm_calls: list[dict[str, Any]] = []

    class _BasicCheckGenAIClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.interactions = SimpleNamespace(create=self._create)
            self.models = SimpleNamespace(list=lambda: [])

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            llm_calls.append({"api_key": self.api_key, **kwargs})
            model_name = str(kwargs.get("model") or "")
            if kwargs.get("response_format"):
                text = '{"status": "ok", "ok": true}'
            else:
                text = f"OK ({model_name})"
            return SimpleNamespace(
                status="completed",
                output_text=text,
                steps=[],
                usage=SimpleNamespace(
                    total_input_tokens=1000,
                    total_output_tokens=200,
                    total_thought_tokens=100,
                ),
            )

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _BasicCheckGenAIClient)
    monkeypatch.setattr(
        "ai_brain.execution.execute_search_tool",
        lambda tool, query, **_kw: [
            BrainCitation(
                title=f"Hit {tool.id}",
                url=f"https://example.org/{tool.id}",
                snippet=f"Fakten zu {query}",
                source_tool=tool.id,
            )
        ],
    )
    monkeypatch.setattr(
        "ai_brain.execution.execute_extractor_tool",
        lambda tool, url, **_kw: BrainFetchedPage(
            url=url,
            title="Beispielseite",
            text_content="Ausführlicher extrahierter Inhalt für den automatischen Basic-Check " * 3,
            extractor_used=tool.id,
            latency_ms=42,
        ),
    )

    # 1. Free-Only Basic Check ($0): 6 Checks (Integrity + 5 Free-Kernfunktionen), garantiert $0.00
    secrets = BrainSecrets(
        gemini_free_api_key="AIzaSyBasicFreeKey",
        gemini_paid_api_key="AIzaSyBasicPaidKey",
    )
    from ai_brain import YesNoDecision

    brain = AIWebsearchBrain.for_dashboard(
        create_brain_repository(sqlite_path=tmp_path / "basic_check.db"), secrets
    )
    monkeypatch.setattr(
        brain,
        "decide_yes_no",
        lambda *_a, **_kw: YesNoDecision(
            question_id="decision",
            probability=0.98,
            confidence=0.98,
            answer=True,
            model="gemini-decision-2",
            input_tokens=50,
            estimated_cost_usd=0.000005,
            latency_ms=85,
        ),
    )
    report_free = brain.run_basic_check(include_paid=False)
    assert report_free.include_paid is False
    assert len(report_free.items) == 6
    assert report_free.failed_count == 0
    assert report_free.skipped_count == 0
    assert report_free.passed_count == 6
    assert report_free.total_cost_usd == 0.0
    assert [it.check_id for it in report_free.items] == [
        "variant_integrity",
        "search",
        "fetch_page",
        "free_generate_text",
        "free_generate_structured",
        "free_ask",
    ]
    assert brain.get_latest_basic_check() is not None
    assert brain.repository.load_dashboard_state().latest_basic_check is not None
    assert brain.repository.load_dashboard_state().latest_basic_check.passed_count == 6

    # 2. Hybrid Free+Paid Basic Check: 9 Checks (6 Free/Core + 3 Paid) mit präzisem Kosten-Tracking
    llm_calls.clear()
    report_paid = brain.run_basic_check(include_paid=True)
    assert report_paid.include_paid is True
    assert len(report_paid.items) == 9
    assert report_paid.failed_count == 0
    assert report_paid.skipped_count == 0
    assert report_paid.passed_count == 9
    assert report_paid.total_cost_usd > 0.0
    by_id = {it.check_id: it for it in report_paid.items}
    assert "+" in by_id["paid_generate_text"].model_used
    assert "+" in by_id["paid_ask"].model_used
    assert by_id["paid_generate_text"].estimated_cost_usd > 0.0
    assert by_id["search"].estimated_cost_usd == 0.0

    # 3. Vollständige Pipeline führt `basic_check` automatisch nach Optimize/Prune mit `include_paid=None` (auto) aus
    from ai_brain import DiscoverySummary, UnblockSummary

    monkeypatch.setattr(brain, "auto_sync", lambda **_kw: DiscoverySummary())
    monkeypatch.setattr(
        brain,
        "run_benchmark",
        lambda **_kw: BenchmarkReport(
            run_id="bc-run-1",
            started_at="2026-12-01T10:00:00+00:00",
            finished_at="2026-12-01T10:00:05+00:00",
            test_query="Python",
            test_url="https://example.org",
            entries=[],
        ),
    )
    monkeypatch.setattr(brain, "resolve_blocked_tools", lambda **_kw: UnblockSummary())
    summary = brain.run_full_pipeline(
        run_discover=True,
        run_benchmark=True,
        run_unblock=True,
        run_prune=True,
        include_paid=None,
    )
    assert summary.executed_steps[-1] == "basic_check"
    assert summary.basic_check is not None
    assert summary.basic_check.include_paid is True
    assert summary.basic_check.passed_count == 9
    assert summary.basic_check.failed_count == 0
    assert not summary.warnings
    lvl, fb_msg = format_pipeline_feedback(summary)
    assert lvl == "success"
    assert "Basic Check (Hybrid): 9/9 OK" in fb_msg

    # 4. Fehler im Basic Check propagiert sauber in PipelineSummary.warnings & Warning-Feedback
    monkeypatch.setattr(
        "ai_brain.execution.execute_extractor_tool",
        lambda *_a, **_kw: (_ for _ in ()).throw(BrainProviderError("Extractor down")),
    )
    summary_warn = brain.run_full_pipeline(
        run_discover=False,
        run_benchmark=False,
        run_unblock=False,
        run_prune=True,
        include_paid=False,
    )
    assert summary_warn.basic_check is not None
    assert summary_warn.basic_check.failed_count == 1
    assert any("Fetch Page" in w for w in summary_warn.warnings)
    lvl_w, fb_warn = format_pipeline_feedback(summary_warn)
    assert lvl_w == "warning"
    assert "Basic Check (Free): 5/6 OK" in fb_warn
    assert "Extractor down" in fb_warn
    brain.close()

    # 5. Fehlende LLM-Keys überspringen LLM-Checks sauber ohne Crash (Heuristik-Ask + Search/Fetch laufen trotzdem)
    monkeypatch.setattr(
        "ai_brain.execution.execute_extractor_tool",
        lambda tool, url, **_kw: BrainFetchedPage(
            url=url,
            title="Beispielseite",
            text_content="Ausführlicher extrahierter Inhalt ohne LLM-Keys im Vault " * 3,
            extractor_used=tool.id,
            latency_ms=25,
        ),
    )
    brain_nokey = AIWebsearchBrain.for_dashboard(
        create_brain_repository(sqlite_path=tmp_path / "basic_check_nokey.db"), BrainSecrets()
    )
    report_nokey = brain_nokey.run_basic_check(include_paid=True)
    assert report_nokey.failed_count == 0
    assert report_nokey.skipped_count == 2  # Free generate_text & generate_structured
    assert report_nokey.passed_count == 4  # integrity + search + fetch + heuristic ask
    assert report_nokey.total_cost_usd == 0.0
    brain_nokey.close()


def test_v026_all_app_variants_hardening_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_brain.enums import ModelProvider
    from ai_brain.exceptions import BrainProviderError, BrainValidationError
    from ai_brain.llm_runner import UnifiedLLMRunner, extract_json_object
    from ai_brain.models import AppBrainPolicy, BrainCitation, BrainFetchedPage
    from ai_brain.quotas import select_grounding_model
    from ai_brain.telemetry import sanitize_log_summary
    from ai_brain.tools.extractors import execute_custom_rss_feed
    from ai_brain.tools.grounding import execute_ai_grounding_search
    from ai_brain.tools.registry import execute_extractor_tool
    from ai_brain.tools.search_apis import search_brave
    from pydantic import BaseModel

    class _AlertItem(BaseModel):
        headline: str
        score: int

    # 1. Grounding-Auswahl schließt Gemma 4 strikt aus & wählt Paid Best-P/L auch bei Free-429
    repo = create_brain_repository(sqlite_path=tmp_path / "hardening.db")
    secrets = BrainSecrets(
        gemini_free_api_key="AIzaSyMatrixFree",
        gemini_paid_api_key="AIzaSyMatrixPaid",
        extra_keys={"OPENROUTER_API_KEY": "sk-or-v1-secret-token-123456"},
    )
    # Markiere alle Free-Gemini-Modelle als QUOTA_LIMITED, aber Gemma als OK
    for m in repo.list_models():
        if m.id.startswith("gemini-") and m.is_free:
            repo.upsert_model(m.model_copy(update={"last_status": ProbeStatus.QUOTA_LIMITED}))
        elif m.id.startswith("gemma-"):
            repo.upsert_model(m.model_copy(update={"last_status": ProbeStatus.OK, "quality_score": 99.0}))

    free_gm = select_grounding_model(repo.list_models(), secrets, allow_paid=False)
    paid_gm = select_grounding_model(repo.list_models(), secrets, allow_paid=True)
    assert free_gm is not None and not free_gm.id.startswith("gemma-")
    assert free_gm.supports_google_search is True
    assert paid_gm is not None and not paid_gm.id.startswith("gemma-")
    assert paid_gm.id in {"gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash"}

    # Reset model statuses back to OK for matrix tests
    for m in repo.list_models():
        repo.upsert_model(m.model_copy(update={"last_status": ProbeStatus.OK}))

    # 2. Grounding-Suche setzt leichtgewichtiges `thinking_level` (minimal/low) statt teurer Default-Denkbudgets
    grounding_kwargs: list[dict[str, Any]] = []

    class _StubGroundingRunner:
        def run_text(self, model: AIModelSpec, prompt: str, **kwargs: Any) -> tuple[str, list[BrainCitation]]:
            grounding_kwargs.append({"model": model.id, **kwargs})
            return (
                "Fakten",
                [BrainCitation(title="G", url="https://example.org/g", snippet="S", source_tool="gemini_google_search")],
            )

    gs_tool = repo.get_tool("gemini_google_search")
    assert gs_tool is not None
    execute_ai_grounding_search(
        gs_tool,
        "Test Query",
        secrets=secrets,
        max_res=5,
        runner=_StubGroundingRunner(),
        grounding_model=repo.get_model("gemini-3.8-flash"),
        allow_paid=True,
    )
    execute_ai_grounding_search(
        gs_tool,
        "Test Query Lite",
        secrets=secrets,
        max_res=5,
        runner=_StubGroundingRunner(),
        grounding_model=repo.get_model("gemini-3.5-flash-lite"),
        allow_paid=True,
    )
    assert len(grounding_kwargs) == 2
    assert grounding_kwargs[0]["generation_config"] == {"thinking_level": "low"}
    assert grounding_kwargs[1]["generation_config"] == {"thinking_level": "minimal"}

    # 3. Parallele ThreadPoolExecutor-Wellen (Search + Fetch + Followup) verlieren KEINE Worker-Tokens/Kosten
    class _MatrixGenAIClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.interactions = SimpleNamespace(create=self._create)
            self.models = SimpleNamespace(list=lambda: [])

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            model_name = str(kwargs.get("model") or "")
            if kwargs.get("response_format"):
                if "queries" in str(kwargs.get("response_format")):
                    out = '{"queries": ["Followup Detail 2026"]}'
                else:
                    out = '{"headline": "Marktupdate", "score": 9}'
            else:
                out = f"Synthese [{self.api_key}:{model_name}]"
            return SimpleNamespace(
                status="completed",
                output_text=out,
                steps=[],
                usage=SimpleNamespace(total_input_tokens=1000, total_output_tokens=200, total_thought_tokens=0),
            )

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _MatrixGenAIClient)

    # Search-Tool 1: Paid Gemini Grounding (erzeugt Tokens im Worker-Thread), Search-Tool 2: Yahoo
    def _fake_search_tool(tool: ToolSpec, query: str, **kwargs: Any) -> list[BrainCitation]:
        if tool.executor_type == "gemini_google_search" and kwargs.get("runner") is not None:
            kwargs["runner"].run_text(
                kwargs["grounding_model"],
                query,
                allow_paid=kwargs.get("allow_paid", False),
            )
        return [
            BrainCitation(
                title=f"Hit {tool.id}",
                url=f"https://example.org/{tool.id}/{abs(hash(query)) % 999}",
                snippet="Kontext",
                source_tool=tool.id,
            )
        ]

    monkeypatch.setattr("ai_brain.execution.execute_search_tool", _fake_search_tool)
    monkeypatch.setattr(
        "ai_brain.execution.execute_extractor_tool",
        lambda tool, url, **_kw: BrainFetchedPage(
            url=url,
            title="Artikel",
            text_content="Solider extrahierter Quelltext für die parallele Pipeline " * 4,
            extractor_used=tool.id,
            latency_ms=30,
        ),
    )

    brain = AIWebsearchBrain.for_dashboard(repo, secrets)
    # Konfiguriere Paid-Extractor mit Kosten >0 und erschöpftem Free-Kontingent für Parallel-Kosten-Test
    fc_tool = brain.get_tool("firecrawl_scrape")
    if fc_tool is not None:
        brain.add_or_update_tool(
            fc_tool.model_copy(
                update={
                    "enabled": True,
                    "is_free": False,
                    "free_quota_period": "none",
                    "requires_api_key": False,
                    "free_quota_limit": 0,
                    "paid_cost_per_1k": 10.0,
                }
            )
        )
    paid_seq = brain.get_sequence(BrainTier.PAID)
    brain.update_sequence(
        paid_seq.model_copy(
            update={
                "search_tool_sequence": ["gemini_google_search", "yahoo_search"],
                "extractor_tool_sequence": ["trafilatura_fetch"],
                "paid_search_tool_sequence": ["gemini_google_search", "yahoo_search"],
                "paid_extractor_tool_sequence": ["firecrawl_scrape", "trafilatura_fetch"],
                "max_pages_to_scrape": 2,
                "manual_override": True,
            }
        )
    )

    # 3a. Search mit 2 parallelen Tools (Free-First): Worker-Thread Grounding-Tokens werden sauber im Access-Log gespeichert
    s_res = brain.search("KI Marktdaten", tier=BrainTier.PAID)
    assert len(s_res.tools_executed) >= 2
    latest_s_log = brain.list_access_logs(limit=1)[0]
    assert latest_s_log.action == "search"
    assert latest_s_log.input_tokens >= 1000
    assert latest_s_log.estimated_cost_usd == 0.0

    # 3b. Research-Bot Matrix: Hybrid Paid Ask (Dual Free+Paid Slots + Merge + Parallel Extractors) + on_action
    actions_seen: list[str] = []
    ask_paid = brain.ask(
        "Vergleiche KI Chips 2026",
        tier="PAID",  # Großbuchstaben-Tier wird sauber normalisiert
        on_action=actions_seen.append,
    )
    assert "+" in ask_paid.model_used
    assert ask_paid.input_tokens >= 3000
    assert ask_paid.estimated_cost_usd > 0.0
    assert len(actions_seen) >= 2

    # 3c. News-Bot Matrix: `tier="auto"`, `free_only=True`, `maps_mode="off"`, `generate_text`
    brain.set_app_policy(
        AppBrainPolicy(llm_tier=BrainTier.PAID, search_tier=BrainTier.FREE, allow_paid=False, maps_mode="off")
    )
    news_res = brain.generate_text("Fasse News zusammen", tier="auto", free_only=True)
    assert news_res.tier == BrainTier.PAID
    assert news_res.estimated_cost_usd == 0.0

    # 3d. Alert-Bot Matrix: `generate_structured` (Legacy "FAST" -> FREE, `free_only=True`), `fetch_page`, empty URL guard
    alert_obj, alert_model = brain.generate_structured("Bewerte Meldung", _AlertItem, tier="FAST", free_only=True)
    assert alert_obj.headline == "Marktupdate" and alert_obj.score == 9 and bool(alert_model)
    fetched = brain.fetch_page("https://example.org/news", allow_paid=None)
    assert fetched.url == "https://example.org/news"
    with pytest.raises(BrainValidationError):
        brain.fetch_page("   ")

    # 4. OpenAI-Compat Hardening: HTTP 400 json_mode-Fallback + Prose-JSON-Extraktion + transienter 503-Retry
    assert extract_json_object('Hier ist das Ergebnis:\n```json\n{"headline": "Test", "score": 7}\n```\nFertig!') == '{"headline": "Test", "score": 7}'
    compat_model = AIModelSpec(
        id="or/test/compat",
        name="Compat Test",
        provider=ModelProvider.OPENAI_COMPATIBLE,
        model_id="test/compat",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
    )
    compat_calls: list[dict[str, Any]] = []

    def _fake_compat_http(_method: str, _url: str, **kwargs: Any) -> tuple[int, str, str, bytes]:
        payload = kwargs.get("json_body") or {}
        compat_calls.append(payload)
        if len(compat_calls) == 1:
            return 503, _url, "application/json", b'{"error": "overloaded"}'
        if "response_format" in payload:
            return 400, _url, "application/json", b'{"error": "response_format json_object unsupported"}'
        body = (
            b'{"choices": [{"message": {"content": "Ergebnis: {\\"headline\\": \\"Stabil\\", \\"score\\": 10} Ende"}}], '
            b'"usage": {"prompt_tokens": 50, "completion_tokens": 20}}'
        )
        return 200, _url, "application/json", body

    monkeypatch.setattr("ai_brain.llm_runner.safe_http_request", _fake_compat_http)
    monkeypatch.setattr("ai_brain.llm_runner.time.sleep", lambda *_a: None)
    runner = UnifiedLLMRunner(secrets)
    parsed_compat = runner.run_structured(compat_model, "Liefere JSON", _AlertItem, allow_paid=False)
    assert parsed_compat == _AlertItem(headline="Stabil", score=10)
    assert len(compat_calls) == 3  # 503 retry -> 400 with response_format -> 200 without response_format
    assert "response_format" not in compat_calls[-1]

    # 5. Defekte Upstream-JSON/XML-Antworten in Search/Extractor werfen niemals rohe JSONDecodeError/ParseError
    monkeypatch.setattr(
        "ai_brain.tools.search_apis.safe_http_request",
        lambda *_a, **_kw: (200, "https://api.search.brave.com/res/v1/web/search", "text/html", b"<html>not-json"),
    )
    with pytest.raises(BrainProviderError, match="ungültiges JSON"):
        search_brave("Python", secrets=BrainSecrets(extra_keys={"BRAVE_SEARCH_API_KEY": "BSA-test"}))

    monkeypatch.setattr("ai_brain.tools.extractors.validate_safe_external_url", lambda u, **_kw: u)
    monkeypatch.setattr(
        "ai_brain.tools.extractors.safe_http_request",
        lambda *_a, **_kw: (200, "https://api.firecrawl.dev/v2/scrape", "text/html", b"<html>broken"),
    )
    rss_tool = ToolSpec(
        id="custom_rss_broken",
        name="Broken RSS",
        category=ToolCategory.NEWS_SEARCH,
        executor_type="custom_rss_feed",
        endpoint_url="https://example.org/feed.xml",
    )
    assert execute_custom_rss_feed(rss_tool, "Python") == []

    fc_err_tool = ToolSpec(
        id="fc_broken",
        name="FC",
        category=ToolCategory.PAGE_EXTRACTOR,
        executor_type="firecrawl_scrape",
        endpoint_url="https://api.firecrawl.dev/v2/scrape",
        requires_api_key=True,
        api_key_env="FIRECRAWL_API_KEY",
    )
    with pytest.raises(BrainProviderError, match="ungültiges JSON"):
        execute_extractor_tool(
            fc_err_tool,
            "https://example.org",
            secrets=BrainSecrets(extra_keys={"FIRECRAWL_API_KEY": "fc-secret1234567890"}),
        )

    # 6. Erweiterte Log-Redaktion schützt OpenRouter, Firecrawl, OpenAI, Groq, Gemini & Fleet Keys
    raw_err = "Failed keys: sk-or-v1-abc12345678901234567 fc-deadbeef1234567890 sk-proj-99999999999999999 AIzaSySecretKey12345678 aib_live_123456789012 gsk_secret1234567890"
    clean_err = sanitize_log_summary(raw_err)
    for leaked in ("sk-or-v1-", "fc-deadbeef", "sk-proj-", "AIzaSySecret", "aib_live_", "gsk_secret"):
        assert leaked not in clean_err
    assert clean_err.count("[REDACTED]") >= 6
    brain.close()


def test_v027_latency_aware_power_and_pl_scores_and_per_query_costs() -> None:
    from ai_brain import (
        AIModelSpec,
        BrainTier,
        ModelProvider,
        ProbeStatus,
        compute_latency_adjustment,
        compute_model_power_score,
        compute_paid_value_score,
        estimate_cost_per_query_cents,
        estimate_cost_per_query_usd,
        estimate_model_capability,
        format_cost_per_query,
    )
    from ai_brain.optimizer import compute_tool_quality

    # 1. Ungemessene Latenz (0 ms) ist exakt neutral
    assert compute_latency_adjustment(0) == 0.0
    assert compute_latency_adjustment(800) > 0.0
    assert compute_latency_adjustment(8500) < 0.0

    # 2. Power & P/L berücksichtigen gemessene Latenz indirekt (schneller > langsamer bei gleicher Basis)
    untested = AIModelSpec(
        id="gemini-4-neon",
        name="Gemini 4 Neon",
        provider=ModelProvider.GOOGLE_GEMINI,
        model_id="gemini-4-neon",
        tier_hint=BrainTier.PAID,
        is_free=False,
        last_latency_ms=0,
    )
    fast_neon = untested.model_copy(update={"last_latency_ms": 900})
    slow_neon = untested.model_copy(update={"last_latency_ms": 8400})

    assert compute_model_power_score(untested) == estimate_model_capability(untested)
    assert compute_model_power_score(fast_neon) > compute_model_power_score(untested)
    assert compute_model_power_score(untested) > compute_model_power_score(slow_neon)

    for tier in (BrainTier.FREE, BrainTier.PAID):
        assert compute_paid_value_score(fast_neon, tier) > compute_paid_value_score(untested, tier)
        assert compute_paid_value_score(untested, tier) > compute_paid_value_score(slow_neon, tier)

    # 3. Realistische Kosten pro Abfrage (3k Input + 1k Output = 4k Tokens)
    carbon = AIModelSpec(
        id="gemini-4-carbon",
        name="Gemini 4 Carbon",
        provider=ModelProvider.GOOGLE_GEMINI,
        model_id="gemini-4-carbon",
        tier_hint=BrainTier.PAID,
        is_free=False,
    )
    free_gemma = AIModelSpec(
        id="gemma-4-31b-it",
        name="Gemma 4 31B",
        provider=ModelProvider.GOOGLE_GEMINI,
        model_id="gemma-4-31b-it",
        tier_hint=BrainTier.FREE,
        is_free=True,
    )
    assert estimate_cost_per_query_usd(carbon) == 0.032
    assert estimate_cost_per_query_cents(carbon) == 3.2
    assert format_cost_per_query(carbon) == "~$0.032"
    assert estimate_cost_per_query_cents(untested) == 2.4
    assert format_cost_per_query(untested) == "~$0.024"
    assert estimate_cost_per_query_cents(free_gemma) == 0.0
    assert format_cost_per_query(free_gemma) == "$0"

    # 4. Tool-Score berücksichtigt Latenz weiterhin deutlich
    assert compute_tool_quality(ProbeStatus.OK, 250, 5) > compute_tool_quality(ProbeStatus.OK, 5500, 5)


def test_v028_hybrid_free_503_paid_verification_sequencing_and_free_first_failover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from ai_brain import (
        BrainSecrets,
        BrainTier,
        ProbeStatus,
        format_cost_per_query,
        format_model_budget_label,
    )
    from ai_brain.optimizer import optimize_tier_sequences

    calls: list[tuple[str, str]] = []
    free_503_models = {"gemini-4-hydrogen", "gemini-3.8-flash", "gemma-4-31b-it"}

    class _Hybrid503Client:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.interactions = SimpleNamespace(create=self._create)
            self.models = SimpleNamespace(list=lambda: [])

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            mid = str(kwargs.get("model") or "")
            calls.append((self.api_key, mid))
            if self.api_key == "AIzaSyHybridFree" and mid in free_503_models:
                raise RuntimeError(
                    f"Error code: 503 - {{'error': {{'message': '{mid} is currently experiencing high demand, "
                    "spikes in demand are usually temporary.', 'code': 'service_unavailable'}}"
                )
            return SimpleNamespace(
                status="completed",
                output_text=f"OK:{self.api_key}:{mid}",
                steps=[],
                usage=SimpleNamespace(total_input_tokens=1000, total_output_tokens=400),
            )

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _Hybrid503Client)
    secrets = BrainSecrets(
        gemini_free_api_key="AIzaSyHybridFree",
        gemini_paid_api_key="AIzaSyHybridPaid",
    )
    brain = AIWebsearchBrain.for_dashboard(
        create_brain_repository(sqlite_path=tmp_path / "hybrid_503.db"), secrets
    )

    # 1. Einzel-Test bei Free 503 prüft automatisch über Paid-Key und markiert paid_status=OK
    entry_h = brain.probe_single_model("gemini-4-hydrogen")
    assert entry_h.status == ProbeStatus.OK
    hydro = brain.get_model("gemini-4-hydrogen")
    assert hydro is not None
    assert hydro.last_status == ProbeStatus.ERROR
    assert hydro.paid_status == ProbeStatus.OK
    assert format_model_budget_label(hydro) == "🌱 Free / 💰 Paid"
    assert format_cost_per_query(hydro) == "~$0.012"
    assert ("AIzaSyHybridFree", "gemini-4-hydrogen") in calls
    assert ("AIzaSyHybridPaid", "gemini-4-hydrogen") in calls

    # 2. Auch bei Free 503 verschwindet Hydrogen weder aus Paid- noch aus Free-Sequencing (und wird nicht gepruned!)
    brain.probe_single_model("gemini-3.8-flash")
    brain.probe_single_model("gemma-4-31b-it")
    brain.probe_single_model("gemini-3.5-flash-lite")  # Free OK -> 0 Paid-Calls!
    assert ("AIzaSyHybridPaid", "gemini-3.5-flash-lite") not in calls

    rem_m, _ = brain.cleanup_unhealthy_items()
    assert not ({"gemini-4-hydrogen", "gemini-3.8-flash", "gemma-4-31b-it"} & set(rem_m))

    seqs = optimize_tier_sequences(brain.list_models(), brain.list_tools(), {})
    assert seqs[BrainTier.PAID].paid_model_sequence[0] == "gemini-4-hydrogen"
    assert seqs[BrainTier.FREE].paid_model_sequence == []
    # Free-Sequencing: aktuell OK-Modelle zuerst, temporär 503-busy Modelle bleiben als Fallback erhalten
    free_seq = seqs[BrainTier.FREE].model_sequence
    assert "gemini-4-hydrogen" in free_seq
    assert free_seq.index("gemini-3.5-flash-lite") < free_seq.index("gemini-4-hydrogen")

    # 3. Hybrider Paid-Ablauf: Slot 2 Paid nutzt Paid-Key direkt auch bei Free-503!
    calls.clear()
    res_failover = brain.generate_text("Test 503 Failover", tier=BrainTier.PAID)
    assert "gemini-4-hydrogen" in res_failover.model_used
    assert res_failover.estimated_cost_usd > 0.0
    assert ("AIzaSyHybridPaid", "gemini-4-hydrogen") in calls

    # 4. Sobald der 503-Spike weg ist, erholt sich Free-Hydrogen per Probe & Slot 1 nutzt wieder Free ($0)!
    free_503_models.discard("gemini-4-hydrogen")
    brain.probe_single_model("gemini-4-hydrogen")
    for seq in optimize_tier_sequences(brain.list_models(), brain.list_tools(), {}).values():
        brain.update_sequence(seq)
    calls.clear()
    res_free_saved = brain.generate_text("Test Free-First", tier=BrainTier.PAID)
    assert "gemini-4-hydrogen" in res_free_saved.model_used
    assert ("AIzaSyHybridFree", "gemini-4-hydrogen") in calls

    # 5. Bei tier=BrainTier.FREE oder free_only=True darf trotz 503 NIEMALS der Paid-Key genutzt werden!
    free_503_models.add("gemini-4-hydrogen")
    calls.clear()
    res_strict_free = brain.generate_text("Strikt Free", tier=BrainTier.FREE)
    assert res_strict_free.estimated_cost_usd == 0.0
    assert all(k == "AIzaSyHybridFree" for k, _ in calls)
    calls.clear()
    res_strict_paid_free_only = brain.generate_text("Strikt Free via Flag", tier=BrainTier.PAID, free_only=True)
    assert res_strict_paid_free_only.estimated_cost_usd == 0.0
    assert all(k == "AIzaSyHybridFree" for k, _ in calls)
    brain.close()


def test_v030_video_analysis_structured_text_failover_cleanup_and_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifiziert v0.30.0: multimodale Videoanalyse (Structured & Text), Upload-Reuse, Cleanup & Paid-503-Failover."""
    import ai_brain
    from ai_brain import AppBrainPolicy
    from ai_brain.exceptions import BrainProviderError, BrainValidationError
    from ai_brain.telemetry import detect_caller_app, normalize_caller_label

    # 1. Caller-Erkennung für youtube-upload-bot
    assert normalize_caller_label("youtube-upload-bot") == "YouTube-Upload-Bot"
    assert normalize_caller_label("hschenke/youtube-upload-bot") == "YouTube-Upload-Bot"
    assert detect_caller_app(explicit_caller="YouTube-Upload-Bot") == "YouTube-Upload-Bot"

    db_file = tmp_path / "video_brain.db"
    admin = AIWebsearchBrain.for_dashboard(
        create_brain_repository(sqlite_path=db_file),
        BrainSecrets(
            gemini_free_api_key="AIzaSyVideoFreeKey",
            gemini_paid_api_key="AIzaSyVideoPaidKey",
        ),
    )
    admin.set_secret("GEMINI_FREE_API_KEY", "AIzaSyVideoFreeKey")
    admin.set_secret("GEMINI_PAID_API_KEY", "AIzaSyVideoPaidKey")
    fleet_key, _ = admin.issue_fleet_key()
    admin.close()

    uploads_by_key: list[tuple[str, str]] = []
    deletes_by_key: list[tuple[str, str]] = []
    interactions_by_key: list[dict[str, Any]] = []
    poll_counts: dict[str, int] = {}
    fail_first_free_model: dict[str, bool] = {"active": True}
    free_503_all: dict[str, bool] = {"active": False}
    fail_processing: dict[str, bool] = {"active": False}

    class _VideoFakeGenAIClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.files = SimpleNamespace(
                upload=self._upload,
                get=self._get_file,
                delete=self._delete_file,
            )
            self.interactions = SimpleNamespace(create=self._create_interaction)
            self.models = SimpleNamespace(list=lambda: [])

        def _upload(self, *, file: str, config: dict[str, Any]) -> SimpleNamespace:
            idx = len(uploads_by_key) + 1
            fname = f"files/{self.api_key[-7:].lower()}_{idx}"
            uploads_by_key.append((self.api_key, fname))
            return SimpleNamespace(
                name=fname,
                uri=f"https://generativelanguage.googleapis.com/v1beta/{fname}",
                mime_type=config.get("mime_type", "video/mp4"),
                state=SimpleNamespace(name="PROCESSING"),
            )

        def _get_file(self, *, name: str) -> SimpleNamespace:
            poll_counts[name] = poll_counts.get(name, 0) + 1
            state_name = "FAILED" if fail_processing["active"] else "ACTIVE"
            return SimpleNamespace(
                name=name,
                uri=f"https://generativelanguage.googleapis.com/v1beta/{name}",
                mime_type="video/mp4",
                state=SimpleNamespace(name=state_name),
            )

        def _delete_file(self, *, name: str) -> None:
            deletes_by_key.append((self.api_key, name))

        def _create_interaction(self, **kwargs: Any) -> SimpleNamespace:
            model = str(kwargs.get("model") or "")
            interactions_by_key.append({"api_key": self.api_key, **kwargs})
            if self.api_key == "AIzaSyVideoFreeKey":
                if free_503_all["active"]:
                    raise RuntimeError("503 UNAVAILABLE: Free tier overloaded")
                if fail_first_free_model["active"]:
                    fail_first_free_model["active"] = False
                    raise RuntimeError("429 RESOURCE_EXHAUSTED: try next free model")
            if kwargs.get("response_format"):
                text = f'{{"topic": "Short ({model})", "score": 92}}'
            else:
                text = f"Video summary via {model}"
            return SimpleNamespace(
                status="completed",
                output_text=text,
                steps=[],
                usage=SimpleNamespace(
                    total_input_tokens=1500,
                    total_output_tokens=250,
                    total_thought_tokens=50,
                ),
            )

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _VideoFakeGenAIClient)

    empty_file = tmp_path / "empty.mp4"
    empty_file.write_bytes(b"")
    video_file = tmp_path / "clip_berlin.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 64)

    with ai_brain.connect(fleet_key, caller="YouTube-Upload-Bot", sqlite_path=db_file) as brain:
        # 2. Validierungsfehler vor jedem Netzwerkaufruf
        with pytest.raises(BrainValidationError):
            brain.analyze_video_structured(tmp_path / "missing.mp4", "Prompt", _SampleSchema)
        with pytest.raises(BrainValidationError):
            brain.analyze_video_structured(empty_file, "Prompt", _SampleSchema)
        with pytest.raises(BrainValidationError):
            brain.analyze_video_structured(video_file, "Prompt", _SampleSchema, mime_type="text/plain")
        assert uploads_by_key == []

        # 3. Structured Video-Analyse im Modus `FREE` ($0), Upload-Reuse bei Model-Fallback & Cleanup
        brain.set_app_policy(AppBrainPolicy(llm_tier=BrainTier.FREE, allow_paid=False))
        parsed, model_used = brain.analyze_video_structured(
            video_file,
            "Erstelle Metadaten",
            _SampleSchema,
            mime_type="video/mp4",
            tier="auto",
            free_only=True,
            system_instruction="YouTube Metadata",
        )
        assert parsed.score == 92
        assert model_used.startswith("gemini-")
        assert all(not str(c["model"]).startswith("gemma-") for c in interactions_by_key)
        assert len(uploads_by_key) == 1  # Nur 1 Upload für denselben Free-Client trotz Model-Fallback
        assert len(interactions_by_key) == 2
        first_input = interactions_by_key[0]["input"]
        assert first_input[0]["type"] == "video" and first_input[0]["uri"].startswith("https://")
        assert first_input[1] == {"type": "text", "text": "Erstelle Metadaten"}
        assert interactions_by_key[0]["response_format"]["mime_type"] == "application/json"
        assert deletes_by_key == uploads_by_key  # Temp-Datei sauber gelöscht

        logs = brain.list_access_logs(limit=10)
        v_log = next(entry for entry in logs if entry.action == "analyze_video_structured")
        assert v_log.caller_app == "YouTube-Upload-Bot"
        assert v_log.status == "Success"
        assert v_log.budget_mode == "free"
        assert v_log.estimated_cost_usd == 0.0

        # 4. Cleanup auch bei FAILED File-Processing (Free-Slot + Paid-Slot Uploads in PAID werden beide bereinigt)
        uploads_by_key.clear()
        deletes_by_key.clear()
        fail_processing["active"] = True
        with pytest.raises(BrainProviderError):
            brain.analyze_video_structured(video_file, "Fail", _SampleSchema, tier=BrainTier.PAID)
        assert len(uploads_by_key) == 2
        assert set(deletes_by_key) == set(uploads_by_key)
        fail_processing["active"] = False

        # 5. Paid-Modus: Free-503-Ausfall in Slot 1 -> Slot 2 Paid übernimmt nahtlos + Cleanup beider Uploads + USD-Kostenlog
        uploads_by_key.clear()
        deletes_by_key.clear()
        interactions_by_key.clear()
        free_503_all["active"] = True
        paid_obj, paid_model = brain.analyze_video_structured(
            video_file,
            "Analyse bei 503",
            _SampleSchema,
            tier=BrainTier.PAID,
        )
        assert paid_obj.score == 92
        assert paid_model.startswith("gemini-")
        assert {k for k, _ in uploads_by_key} == {"AIzaSyVideoFreeKey", "AIzaSyVideoPaidKey"}
        assert set(deletes_by_key) == set(uploads_by_key)
        paid_log = brain.list_access_logs(limit=1)[0]
        assert paid_log.action == "analyze_video_structured"
        assert paid_log.budget_mode == "paid"
        assert paid_log.estimated_cost_usd > 0.0

        # 6. Freie Text-Videoanalyse (`analyze_video_text` im Modus `FREE`)
        free_503_all["active"] = False
        uploads_by_key.clear()
        deletes_by_key.clear()
        txt_res = brain.analyze_video_text(video_file, "Beschreibe den Clip", tier=BrainTier.FREE)
        assert "Video summary via gemini-" in txt_res.text
        assert txt_res.input_tokens > 0 and txt_res.output_tokens > 0
        assert txt_res.estimated_cost_usd == 0.0
        assert deletes_by_key == uploads_by_key
        assert brain.list_access_logs(limit=1)[0].action == "analyze_video_text"


def test_access_logs_preserve_insertion_order_within_same_second() -> None:
    import datetime

    from ai_brain.models import BrainAccessLogEntry

    repo = create_brain_repository(sqlite_path=":memory:")
    same_ts = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    older = BrainAccessLogEntry(
        id="999_older",
        created_at=same_ts,
        caller_app="Dashboard",
        environment="Local / CLI",
        action="older_action",
        status="Success",
    )
    newer = BrainAccessLogEntry(
        id="001_newer",
        created_at=same_ts,
        caller_app="Dashboard",
        environment="Local / CLI",
        action="newer_action",
        status="Success",
    )
    repo.append_access_log(older)
    repo.append_access_log(newer)

    logs = repo.list_access_logs(limit=2)
    assert [entry.id for entry in logs] == ["001_newer", "999_older"]
    assert [entry.action for entry in logs] == ["newer_action", "older_action"]
    repo.close()


def test_v033_video_priority_cooldown_thinking_budget_and_details_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifiziert v0.33.0: Video-Modellpriorität, Cooldown-Handling, schlankes Thinking & BrainVideoResult."""
    import datetime

    import ai_brain
    from ai_brain import BrainVideoResult, build_inference_generation_config, resolve_thinking_level
    from ai_brain.models import TierSequenceConfig
    from ai_brain.video import _select_video_candidates

    now = datetime.datetime(2026, 12, 5, 12, 0, 0, tzinfo=datetime.UTC)
    expired_ts = (now - datetime.timedelta(hours=2)).isoformat()
    fresh_ts = (now - datetime.timedelta(minutes=3)).isoformat()

    repo = create_brain_repository(sqlite_path=tmp_path / "v033_video.db")
    # Grundsequenzen explizit definieren (Medien-Sequenzen folgen ab v0.44.0 direkt der gewählten Grundsequenz!)
    repo.upsert_sequence(
        TierSequenceConfig(
            tier=BrainTier.FREE,
            model_sequence=[
                "gemini-3.8-flash",
                "gemini-4-hydrogen",
                "gemini-3.6-flash",
                "gemini-3.5-flash-lite",
            ],
            slot1_model_sequence=[
                "gemini-3.8-flash",
                "gemini-4-hydrogen",
                "gemini-3.6-flash",
                "gemini-3.5-flash-lite",
            ],
            slot1_uses_paid=False,
            slot2_uses_paid=False,
        )
    )
    repo.upsert_sequence(
        TierSequenceConfig(
            tier=BrainTier.PAID,
            model_sequence=[
                "gemini-3.8-flash",
                "gemini-4-hydrogen",
                "gemini-3.6-flash",
                "gemini-3.5-flash-lite",
            ],
            paid_model_sequence=[
                "gemini-4-neon",
                "gemini-4-hydrogen",
                "gemini-3.8-flash",
                "gemini-3.6-flash",
                "gemini-3.5-flash-lite",
            ],
            slot1_model_sequence=[
                "gemini-3.8-flash",
                "gemini-4-hydrogen",
                "gemini-3.6-flash",
                "gemini-3.5-flash-lite",
            ],
            slot2_model_sequence=[
                "gemini-4-neon",
                "gemini-4-hydrogen",
                "gemini-3.8-flash",
                "gemini-3.6-flash",
                "gemini-3.5-flash-lite",
            ],
            merge_model_sequence=["gemini-3.8-flash", "gemini-4-hydrogen"],
            slot1_uses_paid=False,
            slot2_uses_paid=True,
        )
    )

    # 1. Free-Tier: abgelaufener 429-Cooldown auf gemini-3.8-flash -> bleibt #1 entlang Free-Grundsequenz
    m38 = repo.get_model("gemini-3.8-flash")
    m4h = repo.get_model("gemini-4-hydrogen")
    m36 = repo.get_model("gemini-3.6-flash")
    m35 = repo.get_model("gemini-3.5-flash-lite")
    m4n = repo.get_model("gemini-4-neon")
    assert m38 and m4h and m36 and m35 and m4n

    repo.upsert_model(
        m38.model_copy(
            update={
                "last_status": ProbeStatus.QUOTA_LIMITED,
                "last_tested_at": expired_ts,
                "last_error": "429 free rpm",
            }
        )
    )
    secrets_both = BrainSecrets(
        gemini_free_api_key="AIzaSyV033Free",
        gemini_paid_api_key="AIzaSyV033Paid",
    )
    free_candidates = _select_video_candidates(
        repo,
        secrets_both,
        BrainTier.FREE,
        allow_paid=False,
        require_structured=True,
        usage_state=None,
        now=now,
    )
    free_ids = [m.id for m in free_candidates]
    assert free_ids[:4] == [
        "gemini-3.8-flash",
        "gemini-4-hydrogen",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
    ]
    assert "gemini-4-neon" not in free_ids

    # 2a. Frischer 429-Cooldown (3 Min alt) im strikten Free-Modus: gesunde Modelle zuerst
    repo.upsert_model(
        m38.model_copy(
            update={"last_status": ProbeStatus.QUOTA_LIMITED, "last_tested_at": fresh_ts}
        )
    )
    free_fresh = [
        m.id
        for m in _select_video_candidates(
            repo,
            secrets_both,
            BrainTier.FREE,
            allow_paid=False,
            require_structured=True,
            usage_state=None,
            now=now,
        )
    ]
    assert free_fresh[0] == "gemini-4-hydrogen"
    assert free_fresh.index("gemini-3.5-flash-lite") < free_fresh.index("gemini-3.8-flash")

    # 2b. Im PAID-Modus folgt die Kandidatenliste der Paid-Grundsequenz inkl. gemini-4-neon
    paid_ids = [
        m.id
        for m in _select_video_candidates(
            repo,
            secrets_both,
            BrainTier.PAID,
            allow_paid=True,
            require_structured=True,
            usage_state=None,
            now=now,
        )
    ]
    assert paid_ids[:3] == ["gemini-4-neon", "gemini-4-hydrogen", "gemini-3.8-flash"]

    # 2c. Permanenter 404-Fehler verbannt gemini-3.8-flash dauerhaft ans Ende
    repo.upsert_model(
        m38.model_copy(
            update={
                "last_status": ProbeStatus.ERROR,
                "last_tested_at": expired_ts,
                "last_error": "404 NOT_FOUND: model retired",
            }
        )
    )
    perm_ids = [
        m.id
        for m in _select_video_candidates(
            repo,
            secrets_both,
            BrainTier.PAID,
            allow_paid=True,
            require_structured=True,
            usage_state=None,
            now=now,
        )
    ]
    assert perm_ids[0] == "gemini-4-neon"
    assert perm_ids[-1] == "gemini-3.8-flash"

    # 3. Nach Wiederherstellung bleibt PAID-Reihenfolge strikt synchron zur Grundsequenz
    repo.upsert_model(m38.model_copy(update={"last_status": ProbeStatus.OK, "last_error": ""}))
    paid_restored_ids = [
        m.id
        for m in _select_video_candidates(
            repo,
            secrets_both,
            BrainTier.PAID,
            allow_paid=True,
            require_structured=True,
            usage_state=None,
            now=now,
        )
    ]
    assert paid_restored_ids[:3] == [
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
    ]

    # 4. Schlankeres Thinking-Budget für video=True, structured=True (Text nutzt medium/high je nach Modus)
    assert resolve_thinking_level(m36, BrainTier.FREE, structured=True, video=True) == "low"
    assert resolve_thinking_level(m38, BrainTier.FREE, structured=True, video=True) == "low"
    assert resolve_thinking_level(m4h, BrainTier.PAID, allow_paid=True, structured=True, video=True) == "low"
    assert resolve_thinking_level(m4h, BrainTier.FREE, structured=True, video=False) == "medium"
    assert (
        resolve_thinking_level(m4n, BrainTier.PAID, allow_paid=True, structured=True, video=True)
        == "low"
    )
    assert (
        resolve_thinking_level(m4n, BrainTier.PAID, allow_paid=True, structured=True, video=False)
        == "medium"
    )
    assert (
        resolve_thinking_level(m4n, BrainTier.PAID, allow_paid=True, structured=False, video=False)
        == "high"
    )
    assert build_inference_generation_config(m4h, BrainTier.PAID, allow_paid=True, structured=True, video=True) == {
        "thinking_level": "low"
    }

    # 5. End-to-End Telemetrie über analyze_video_structured_with_details + Rückwärtskompatibilität
    admin = AIWebsearchBrain.for_dashboard(repo, secrets_both)
    admin.set_secret("GEMINI_FREE_API_KEY", "AIzaSyV033Free")
    admin.set_secret("GEMINI_PAID_API_KEY", "AIzaSyV033Paid")
    fleet_key, _ = admin.issue_fleet_key()
    admin.close()

    recorded_calls: list[dict[str, Any]] = []
    free_fails_503 = {"active": False}

    class _V033GenAIClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.files = SimpleNamespace(
                upload=self._upload,
                get=self._get_file,
                delete=lambda **_k: None,
            )
            self.interactions = SimpleNamespace(create=self._create_interaction)
            self.models = SimpleNamespace(list=lambda: [])

        def _upload(self, *, file: str, config: dict[str, Any]) -> SimpleNamespace:
            return SimpleNamespace(
                name="files/v033_1",
                uri="https://generativelanguage.googleapis.com/v1beta/files/v033_1",
                mime_type=config.get("mime_type", "video/mp4"),
                state=SimpleNamespace(name="ACTIVE"),
            )

        def _get_file(self, *, name: str) -> SimpleNamespace:
            return SimpleNamespace(name=name, state=SimpleNamespace(name="ACTIVE"))

        def _create_interaction(self, **kwargs: Any) -> SimpleNamespace:
            recorded_calls.append({"api_key": self.api_key, **kwargs})
            if self.api_key == "AIzaSyV033Free" and free_fails_503["active"]:
                raise RuntimeError("503 UNAVAILABLE: overloaded")
            return SimpleNamespace(
                status="completed",
                output_text='{"topic": "Berlin Clip", "score": 97}',
                steps=[],
                usage=SimpleNamespace(
                    total_input_tokens=1800,
                    total_output_tokens=180,
                    total_thought_tokens=77,
                ),
            )

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _V033GenAIClient)
    clip_path = tmp_path / "berlin_short.mp4"
    clip_path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 64)

    with ai_brain.connect(fleet_key, caller="YouTube-Upload-Bot", sqlite_path=tmp_path / "v033_video.db") as brain:
        free_res = brain.analyze_video_structured_with_details(
            clip_path,
            "Analysiere Clip",
            _SampleSchema,
            tier=BrainTier.FREE,
        )
        assert isinstance(free_res, BrainVideoResult)
        assert free_res.parsed == _SampleSchema(topic="Berlin Clip", score=97)
        assert free_res.model_used == "gemini-3.8-flash"
        assert free_res.tier == BrainTier.FREE
        assert free_res.budget_mode == "free"
        assert free_res.thinking_level == "low"
        assert free_res.input_tokens == 1800
        assert free_res.output_tokens == 257  # 180 + 77
        assert free_res.thought_tokens == 77
        assert free_res.estimated_cost_usd == 0.0
        assert free_res.latency_ms >= 0
        assert recorded_calls[-1]["generation_config"] == {"thinking_level": "low"}

        # Abwärtskompatibles Tupel bleibt identisch
        compat_obj, compat_model = brain.analyze_video_structured(
            clip_path, "Analysiere Clip", _SampleSchema, tier=BrainTier.FREE
        )
        assert compat_obj == free_res.parsed
        assert compat_model == "gemini-3.8-flash"

        # Paid-Modus: Free-503 in Slot 1 -> Slot 2 Paid übernimmt mit budget_mode="paid" & USD-Kosten
        free_fails_503["active"] = True
        paid_res = brain.analyze_video_structured_with_details(
            clip_path,
            "Analysiere Clip",
            _SampleSchema,
            tier=BrainTier.PAID,
        )
        assert paid_res.model_used == "gemini-4-neon"
        assert paid_res.budget_mode == "paid"
        assert paid_res.thought_tokens == 77
        assert paid_res.estimated_cost_usd > 0.0


def test_v035_general_telemetry_thought_tokens_budget_mode_and_structured_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifiziert v0.35.0: thought_tokens & budget_mode in BrainGenerationResult + generate_structured_with_details."""
    import ai_brain
    from ai_brain import BrainGenerationResult, BrainStructuredResult, BrainVideoResult
    from ai_brain.models import BrainCitation, BrainFetchedPage

    db_file = tmp_path / "v035_telemetry.db"
    secrets = BrainSecrets(
        gemini_free_api_key="AIzaSyV035Free",
        gemini_paid_api_key="AIzaSyV035Paid",
    )
    admin = AIWebsearchBrain.for_dashboard(create_brain_repository(sqlite_path=db_file), secrets)
    admin.set_secret("GEMINI_FREE_API_KEY", "AIzaSyV035Free")
    admin.set_secret("GEMINI_PAID_API_KEY", "AIzaSyV035Paid")
    fleet_key, _ = admin.issue_fleet_key()
    admin.close()

    free_503 = {"active": False}

    class _V035GenAIClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.files = SimpleNamespace(
                upload=lambda *, file, config: SimpleNamespace(
                    name="files/v035_1",
                    uri="https://generativelanguage.googleapis.com/v1beta/files/v035_1",
                    mime_type=config.get("mime_type", "video/mp4"),
                    state=SimpleNamespace(name="ACTIVE"),
                ),
                get=lambda *, name: SimpleNamespace(name=name, state=SimpleNamespace(name="ACTIVE")),
                delete=lambda **_k: None,
            )
            self.interactions = SimpleNamespace(create=self._create)
            self.models = SimpleNamespace(list=lambda: [])

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            if self.api_key == "AIzaSyV035Free" and free_503["active"]:
                raise RuntimeError("503 UNAVAILABLE: overloaded")
            text = '{"topic": "Agenten", "score": 94}' if kwargs.get("response_format") else "Antwort mit Fakten"
            return SimpleNamespace(
                status="completed",
                output_text=text,
                steps=[],
                usage=SimpleNamespace(
                    total_input_tokens=900,
                    total_output_tokens=120,
                    total_thought_tokens=45,
                ),
            )

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _V035GenAIClient)
    monkeypatch.setattr(
        "ai_brain.execution.execute_search_tool",
        lambda tool, q, **_kw: [
            BrainCitation(url=f"https://example.org/{tool.id}", title=f"{tool.id} {q}", snippet="Info", source_tool=tool.id)
        ],
    )
    monkeypatch.setattr(
        "ai_brain.execution.execute_extractor_tool",
        lambda tool, url, **_kw: BrainFetchedPage(
            url=url, title="Page", text_content="Volltext " * 15, extractor_used=tool.id, latency_ms=20
        ),
    )

    clip_path = tmp_path / "v035_clip.mp4"
    clip_path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 64)

    with ai_brain.connect(fleet_key, caller="News-Bot", sqlite_path=db_file) as brain:
        # 1. Free generate_text & ask -> budget_mode="free", thought_tokens=45
        txt_free = brain.generate_text("Kurztest", tier=BrainTier.FREE)
        assert isinstance(txt_free, BrainGenerationResult)
        assert txt_free.budget_mode == "free"
        assert txt_free.thought_tokens == 45
        assert txt_free.estimated_cost_usd == 0.0

        ask_free = brain.ask("Was gibt es Neues?", tier=BrainTier.FREE)
        assert ask_free.budget_mode == "free"
        assert ask_free.thought_tokens == 45
        assert ask_free.estimated_cost_usd == 0.0

        # 2. generate_structured_with_details (Free) + Rückwärtskompatibilität von generate_structured
        struct_free = brain.generate_structured_with_details(
            "Strukturiere", _SampleSchema, tier=BrainTier.FREE
        )
        assert isinstance(struct_free, BrainStructuredResult)
        assert struct_free.parsed == _SampleSchema(topic="Agenten", score=94)
        assert struct_free.tier == BrainTier.FREE
        assert struct_free.budget_mode == "free"
        assert struct_free.thinking_level == "medium"
        assert struct_free.input_tokens == 900
        assert struct_free.output_tokens == 165  # 120 + 45
        assert struct_free.thought_tokens == 45
        assert struct_free.estimated_cost_usd == 0.0
        assert struct_free.latency_ms >= 0

        compat_obj, compat_model = brain.generate_structured(
            "Strukturiere", _SampleSchema, tier=BrainTier.FREE
        )
        assert compat_obj == struct_free.parsed
        assert compat_model == struct_free.model_used

        # 3. Paid-Modus & Free-503 -> Paid-Slot übernimmt bei generate_text & generate_structured_with_details
        free_503["active"] = True
        txt_paid = brain.generate_text("Paid-Failover", tier=BrainTier.PAID)
        assert txt_paid.budget_mode == "paid"
        assert txt_paid.thought_tokens == 45
        assert txt_paid.estimated_cost_usd > 0.0

        struct_paid = brain.generate_structured_with_details(
            "Paid-Struct", _SampleSchema, tier=BrainTier.PAID
        )
        assert struct_paid.budget_mode == "paid"
        assert struct_paid.thought_tokens == 45
        assert struct_paid.estimated_cost_usd > 0.0
        assert brain.list_access_logs(limit=1)[0].budget_mode == "paid"

        # 4. BrainVideoResult erbt sauber von BrainStructuredResult
        free_503["active"] = False
        vid_res = brain.analyze_video_structured_with_details(
            clip_path, "Video", _SampleSchema, tier=BrainTier.FREE
        )
        assert isinstance(vid_res, BrainVideoResult)
        assert isinstance(vid_res, BrainStructuredResult)


def test_v036_blended_tiers_parallel_dual_merge_diversity_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifiziert 2-Modus-Architektur: FREE ($0 Single-Sequenz) & PAID (Dual-Slot + aktive Diversität + Smart-Merge)."""
    from ai_brain.exceptions import BrainProviderError
    from ai_brain.merger import (
        SlotOutcome,
        merge_text_outcomes,
    )
    from ai_brain.models import AppBrainPolicy, BrainCitation, BrainFetchedPage

    db_file = tmp_path / "v036_dual_merge.db"
    secrets = BrainSecrets(
        gemini_free_api_key="AIzaSyV036Free",
        gemini_paid_api_key="AIzaSyV036Paid",
    )
    repo = create_brain_repository(sqlite_path=db_file)
    brain = AIWebsearchBrain.for_dashboard(repo, secrets)

    # 1. FREE ist strikt Single-Slot ($0), PAID nutzt Dual-Slot mit aktiver Diversität + Merge
    seqs = brain.list_sequences()
    assert set(seqs.keys()) == {BrainTier.FREE, BrainTier.PAID}
    free_seq = seqs[BrainTier.FREE]
    assert free_seq.slot1_model_sequence and not free_seq.slot2_model_sequence and not free_seq.paid_model_sequence
    assert free_seq.slot1_uses_paid is False and free_seq.slot2_uses_paid is False

    paid_seq = seqs[BrainTier.PAID]
    assert paid_seq.slot1_model_sequence and paid_seq.slot2_model_sequence and paid_seq.merge_model_sequence
    if len(paid_seq.slot2_model_sequence) > 1 or paid_seq.slot2_model_sequence[0] != paid_seq.slot1_model_sequence[0]:
        assert paid_seq.slot1_model_sequence[0] != paid_seq.slot2_model_sequence[0]

    seen_calls: list[dict[str, Any]] = []
    search_counter = {"count": 0}
    scrape_counter = {"count": 0}
    empty_slot2 = {"active": False}
    identical_mode = {"active": False}
    merge_fails = {"active": False}

    class _DualGenAIClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.interactions = SimpleNamespace(create=self._create)
            self.models = SimpleNamespace(list=lambda: [])

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            model = str(kwargs.get("model") or "")
            raw_in = kwargs.get("input")
            prompt_str = str(raw_in)
            seen_calls.append({"api_key": self.api_key, "model": model, "prompt": prompt_str})
            is_merge_call = "JSON-Entwurf A" in prompt_str or "--- Antwort A" in prompt_str
            if kwargs.get("response_format"):
                if is_merge_call:
                    return SimpleNamespace(
                        status="completed",
                        output_text='{"topic": "MergedTopic", "score": 99}',
                        steps=[],
                        usage=SimpleNamespace(total_input_tokens=400, total_output_tokens=80, total_thought_tokens=10),
                    )
                score_val = 77 if self.api_key == "AIzaSyV036Free" else 88
                topic_val = "SameTopic" if identical_mode["active"] else ("FreeTopic" if score_val == 77 else "PaidTopic")
                if identical_mode["active"]:
                    score_val = 88
                return SimpleNamespace(
                    status="completed",
                    output_text=f'{{"topic": "{topic_val}", "score": {score_val}}}',
                    steps=[],
                    usage=SimpleNamespace(total_input_tokens=500, total_output_tokens=90, total_thought_tokens=10),
                )
            if is_merge_call:
                if merge_fails["active"]:
                    raise RuntimeError("503 MERGE_OVERLOADED")
                return SimpleNamespace(
                    status="completed",
                    output_text="Perfekt zusammengefuehrte Best-of-Both-Antwort.",
                    steps=[],
                    usage=SimpleNamespace(total_input_tokens=450, total_output_tokens=110, total_thought_tokens=5),
                )
            if empty_slot2["active"] and self.api_key == "AIzaSyV036Paid":
                return SimpleNamespace(status="completed", output_text="Ich kann Ihnen dabei nicht helfen.", steps=[])
            if identical_mode["active"]:
                return SimpleNamespace(
                    status="completed",
                    output_text="Exakt identische fundierte Analyse fuer beide Slots mit vielen Fakten.",
                    steps=[],
                    usage=SimpleNamespace(total_input_tokens=500, total_output_tokens=90, total_thought_tokens=5),
                )
            txt = f"Antwort ({self.api_key[-4:]} / {model}) mit fundierten Details."
            return SimpleNamespace(
                status="completed",
                output_text=txt,
                steps=[],
                usage=SimpleNamespace(total_input_tokens=600, total_output_tokens=120, total_thought_tokens=20),
            )

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _DualGenAIClient)

    def _fake_search(tool: ToolSpec, q: str, **_kw: Any) -> list[BrainCitation]:
        search_counter["count"] += 1
        return [BrainCitation(url="https://example.org/doc1", title=tool.id, snippet=q, source_tool=tool.id)]

    def _fake_scrape(tool: ToolSpec, url: str, **_kw: Any) -> BrainFetchedPage:
        scrape_counter["count"] += 1
        return BrainFetchedPage(
            url=url,
            title="Doc",
            text_content="Ausfuehrlicher Artikeltext fuer parallele Synthese " * 5,
            extractor_used=tool.id,
            latency_ms=12,
        )

    monkeypatch.setattr("ai_brain.execution.execute_search_tool", _fake_search)
    monkeypatch.setattr("ai_brain.execution.execute_extractor_tool", _fake_scrape)

    # 2. FREE (Single $0) vs PAID (Dual-Merge Text + Structured + Ask inkl. einmaliger Tool-Ausführung)
    seen_calls.clear()
    res_free = brain.generate_text("Kostenfreie Analyse", tier=BrainTier.FREE)
    assert res_free.merge_strategy == "single"
    assert res_free.slot_results_count == 1
    assert res_free.budget_mode == "free"
    assert res_free.estimated_cost_usd == 0.0
    assert all(c["api_key"] == "AIzaSyV036Free" for c in seen_calls)

    res_paid_txt = brain.generate_text("Bezahlte Dual-Analyse", tier=BrainTier.PAID)
    assert res_paid_txt.merge_strategy == "dual_merged"
    assert res_paid_txt.slot_results_count == 2
    assert "+" in res_paid_txt.model_used
    assert res_paid_txt.budget_mode == "hybrid"

    res_paid_struct = brain.generate_structured_with_details("Struktur", _SampleSchema, tier=BrainTier.PAID)
    assert res_paid_struct.merge_strategy == "dual_merged"
    assert res_paid_struct.parsed.topic == "MergedTopic"
    assert res_paid_struct.parsed.score == 99

    search_counter["count"] = 0
    scrape_counter["count"] = 0
    # Stelle genau 1 Suchtool ein um einmaligen Aufruf in Paid-Ask zu verifizieren
    paid_seq_cfg = brain.get_sequence(BrainTier.PAID)
    brain.update_sequence(
        paid_seq_cfg.model_copy(
            update={
                "search_tool_sequence": ["wikipedia_api"],
                "max_search_tools": 1,
                "max_pages_to_scrape": 1,
                "manual_override": True,
            }
        )
    )
    res_ask = brain.ask("Vergleiche Architektur", tier=BrainTier.PAID, use_maps=False)
    assert res_ask.merge_strategy == "dual_merged"
    assert search_counter["count"] == 1
    assert scrape_counter["count"] == 1

    # 3. Policy mit PAID ignoriert altes allow_paid=False; free_only=True oder FREE erzwingt strikt $0
    seen_calls.clear()
    brain.set_app_policy(AppBrainPolicy(llm_tier=BrainTier.PAID, allow_paid=False))
    res_legacy_ignored = brain.generate_text("Legacy Test", tier="auto", allow_paid=False)
    assert res_legacy_ignored.merge_strategy == "dual_merged"
    assert any(c["api_key"] == "AIzaSyV036Paid" for c in seen_calls)

    seen_calls.clear()
    res_strict_free = brain.generate_text("Nur Free Test", tier=BrainTier.PAID, free_only=True)
    assert res_strict_free.estimated_cost_usd == 0.0
    assert res_strict_free.budget_mode == "free"
    assert all(c["api_key"] == "AIzaSyV036Free" for c in seen_calls)
    assert res_strict_free.merge_strategy == "single"
    assert res_strict_free.slot_results_count == 1

    # 4. Qualitäts-Guard, Identisch-Fast-Path & Verlustfreier Merge-Fallback
    empty_slot2["active"] = True
    seen_calls.clear()
    res_guard = brain.generate_text("Guard Test", tier=BrainTier.PAID)
    assert res_guard.merge_strategy == "dual_guard_slot1"
    assert not any("--- Antwort A" in c["prompt"] for c in seen_calls)
    empty_slot2["active"] = False

    identical_mode["active"] = True
    seen_calls.clear()
    res_ident = brain.generate_text("Identisch Test", tier=BrainTier.PAID)
    assert res_ident.merge_strategy == "dual_identical"
    assert not any("--- Antwort A" in c["prompt"] for c in seen_calls)
    identical_mode["active"] = False

    merge_fails["active"] = True
    res_fallback = brain.generate_text("Merge Failure Test", tier=BrainTier.PAID)
    assert res_fallback.merge_strategy == "dual_fallback_slot2"
    assert res_fallback.text.startswith("Antwort (Paid")
    merge_fails["active"] = False

    # 5. Direct unit test: Single-Slot Survival (wenn ein Slot None ist) & Totalausfall
    only_s1 = SlotOutcome(slot_name="Slot 1", value="Einziger Treffer", model_id="m1", model_name="M1", used_paid=False)
    single_merged = merge_text_outcomes(
        only_s1,
        None,
        original_prompt="Q",
        runner=brain._runner,  # noqa: SLF001
        tier=BrainTier.FREE,
        merge_candidates=[],
    )
    assert single_merged.merge_strategy == "single" and single_merged.text == "Einziger Treffer"
    with pytest.raises(BrainProviderError):
        merge_text_outcomes(
            None,
            None,
            original_prompt="Q",
            runner=brain._runner,  # noqa: SLF001
            tier=BrainTier.FREE,
            merge_candidates=[],
            prior_warnings=["Boom"],
        )

    # 6. Ohne Paid-Key fällt auch PAID verlustfrei auf Free-Single-Slot ($0) zurück
    brain_free_only = AIWebsearchBrain.for_dashboard(
        create_brain_repository(sqlite_path=":memory:"),
        BrainSecrets(gemini_free_api_key="AIzaSyV036Free"),
    )
    seen_calls.clear()
    res_paid_no_key = brain_free_only.generate_text("Ohne Paid Key", tier=BrainTier.PAID)
    assert res_paid_no_key.slot_results_count == 1 and res_paid_no_key.estimated_cost_usd == 0.0
    assert res_paid_no_key.budget_mode == "free"
    brain_free_only.close()
    brain.close()


def test_v036_multimodal_audio_image_video_tiers_inline_vs_files_and_generation_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifiziert v0.36.0: Video/Audio/Image Fast vs Standard/Deep Dual+Merge, Inline<=20MiB vs Files API & Gen-Registry."""
    import ai_brain.media.generation as media_gen
    import ai_brain.media.transport as media_transport
    from ai_brain import (
        BrainMediaGenerationResult,
        BrainMediaResult,
        MediaGenerationRequest,
        MediaKind,
        get_media_generator,
        list_supported_generation_kinds,
        register_media_generator,
    )
    from ai_brain.exceptions import BrainProviderError, BrainValidationError
    from ai_brain.media.generation import execute_media_generation

    db_file = tmp_path / "v036_media.db"
    secrets = BrainSecrets(
        gemini_free_api_key="AIzaSyMediaFree",
        gemini_paid_api_key="AIzaSyMediaPaid",
    )
    brain = AIWebsearchBrain.for_dashboard(create_brain_repository(sqlite_path=db_file), secrets)

    uploads: list[tuple[str, str]] = []
    deletes: list[tuple[str, str]] = []
    interactions: list[dict[str, Any]] = []
    fail_fast_free = {"active": False}

    class _MultimodalFakeClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.files = SimpleNamespace(
                upload=self._upload,
                get=lambda *, name: SimpleNamespace(name=name, state=SimpleNamespace(name="ACTIVE")),
                delete=self._delete,
            )
            self.interactions = SimpleNamespace(create=self._create)
            self.models = SimpleNamespace(list=lambda: [])

        def _upload(self, *, file: str, config: dict[str, Any]) -> SimpleNamespace:
            idx = len(uploads) + 1
            fname = f"files/up_{idx}"
            uploads.append((self.api_key, fname))
            return SimpleNamespace(
                name=fname,
                uri=f"https://generativelanguage.googleapis.com/v1beta/{fname}",
                mime_type=config.get("mime_type", "application/octet-stream"),
                state=SimpleNamespace(name="ACTIVE"),
            )

        def _delete(self, *, name: str) -> None:
            deletes.append((self.api_key, name))

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            raw_in = kwargs.get("input")
            interactions.append({"api_key": self.api_key, "model": kwargs.get("model"), "input": raw_in})
            if fail_fast_free["active"] and self.api_key == "AIzaSyMediaFree":
                raise RuntimeError("429 RESOURCE_EXHAUSTED: audio quota")
            is_merge = isinstance(raw_in, str) and ("JSON-Entwurf A" in raw_in or "--- Antwort A" in raw_in)
            if kwargs.get("response_format"):
                if is_merge:
                    out = '{"topic": "MergedMedia", "score": 96}'
                else:
                    sc = 75 if self.api_key == "AIzaSyMediaFree" else (81 if "flash" in str(kwargs.get("model") or "") else 89)
                    out = f'{{"topic": "MediaSlot", "score": {sc}}}'
            else:
                out = "Gemergter Medienbericht" if is_merge else f"Analyse ({self.api_key[-4:]})"
            return SimpleNamespace(
                status="completed",
                output_text=out,
                steps=[],
                usage=SimpleNamespace(total_input_tokens=800, total_output_tokens=150, total_thought_tokens=20),
            )

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _MultimodalFakeClient)

    img_path = tmp_path / "chart.jpg"
    img_path.write_bytes(b"\xff\xd8\xff\xe0" + b"J" * 32)
    audio_path = tmp_path / "voice.mp3"
    audio_path.write_bytes(b"ID3" + b"A" * 32)

    # 1. Validierungs-Checks (MIME-Whitelist, Normalisierung image/jpg -> image/jpeg, leere Bytes)
    with pytest.raises(BrainValidationError):
        brain.analyze_image_structured(b"", "Prompt", _SampleSchema)
    with pytest.raises(BrainValidationError):
        brain.analyze_audio_structured(b"abc", "Prompt", _SampleSchema, mime_type="application/pdf")

    # 2. Inline-Transport <= 20 MiB fuer Image (Path & image/jpg Normalisierung) im FREE-Modus ($0, 0 Uploads!)
    free_img = brain.analyze_image_structured_with_details(
        img_path, "Lies Diagramm", _SampleSchema, mime_type="image/jpg", tier=BrainTier.FREE
    )
    assert isinstance(free_img, BrainMediaResult)
    assert free_img.media_kind == MediaKind.IMAGE
    assert free_img.merge_strategy == "single"
    assert free_img.estimated_cost_usd == 0.0
    assert uploads == []
    assert interactions[-1]["input"][0]["type"] == "image"
    assert interactions[-1]["input"][0]["mime_type"] == "image/jpeg"
    assert "data" in interactions[-1]["input"][0]

    # PAID Audio bei Free-429 in Slot 1 -> Slot 2 Paid übernimmt nahtlos (ohne Files-Upload)
    fail_fast_free["active"] = True
    paid_audio_bytes = brain.analyze_audio_text(b"RIFFWAVE", "Transkribiere", mime_type="audio/wav", tier=BrainTier.PAID)
    assert paid_audio_bytes.estimated_cost_usd > 0.0
    assert uploads == []
    assert interactions[-1]["input"][0]["type"] == "audio"
    assert interactions[-1]["input"][0]["mime_type"] == "audio/wav"
    fail_fast_free["active"] = False

    # 3. PAID Image & Audio: Parallel Dual-Analysis + reiner Text/JSON-Merge (KEIN 3. Medien-Call)
    interactions.clear()
    paid_img = brain.analyze_image_structured_with_details(
        b"\x89PNG\r\n\x1a\n" + b"P" * 24,
        "Analysiere PNG",
        _SampleSchema,
        mime_type="image/png",
        tier=BrainTier.PAID,
    )
    assert paid_img.merge_strategy == "dual_merged"
    assert paid_img.slot_results_count == 2
    assert paid_img.parsed.topic == "MergedMedia"
    assert uploads == []
    assert len(interactions) == 3  # Slot 1 + Slot 2 + Merge
    merge_input = interactions[-1]["input"]
    assert isinstance(merge_input, str) and "JSON-Entwurf A" in merge_input  # Kein Binary-Block im Merge-Call!

    interactions.clear()
    paid_audio = brain.analyze_audio_structured_with_details(
        audio_path, "Tiefenanalyse", _SampleSchema, tier=BrainTier.PAID
    )
    assert paid_audio.merge_strategy == "dual_merged"
    assert paid_audio.media_kind == MediaKind.AUDIO
    assert uploads == []
    assert isinstance(interactions[-1]["input"], str)

    # 4. >20 MiB Fallback auf Gemini Files API + garantierter Delete-Cleanup
    monkeypatch.setattr(media_transport, "INLINE_MEDIA_MAX_BYTES", 10)
    big_audio = tmp_path / "large_podcast.mp3"
    big_audio.write_bytes(b"ID3" + b"L" * 64)
    uploads.clear()
    deletes.clear()
    interactions.clear()
    big_res = brain.analyze_audio_text(big_audio, "Grosses Audio", tier=BrainTier.FREE)
    assert len(uploads) == 1
    assert deletes == uploads
    assert interactions[-1]["input"][0]["type"] == "audio"
    assert interactions[-1]["input"][0]["uri"].startswith("https://")
    assert big_res.text

    # 5. Erweiterbares Interface fuer spaetere Generierung (Image/Audio/Video)
    prev_registry = dict(media_gen._GENERATOR_REGISTRY)  # noqa: SLF001
    try:
        media_gen._GENERATOR_REGISTRY.clear()  # noqa: SLF001
        req = MediaGenerationRequest(kind=MediaKind.IMAGE, prompt="Clean architecture diagram", tier=BrainTier.PAID)
        with pytest.raises(BrainProviderError, match="vorbereitet"):
            execute_media_generation(brain.repository, secrets, brain._runner, req)  # noqa: SLF001

        def _fake_img_gen(_r: Any, _s: Any, _run: Any, request: MediaGenerationRequest) -> BrainMediaGenerationResult:
            return BrainMediaGenerationResult(
                kind=request.kind,
                model_used="gemini-nano-banana-2.1",
                mime_type="image/png",
                data=b"\x89PNG\r\n",
                tier=request.tier,
            )

        register_media_generator(MediaKind.IMAGE, _fake_img_gen)
        assert get_media_generator(MediaKind.IMAGE) is _fake_img_gen
        assert MediaKind.IMAGE in list_supported_generation_kinds()
        gen_out = execute_media_generation(brain.repository, secrets, brain._runner, req)  # noqa: SLF001
        assert gen_out.model_used == "gemini-nano-banana-2.1"
        assert gen_out.data.startswith(b"\x89PNG")
    finally:
        media_gen._GENERATOR_REGISTRY.clear()  # noqa: SLF001
        media_gen._GENERATOR_REGISTRY.update(prev_registry)  # noqa: SLF001
        brain.close()


def test_v036_paid_usage_daily_rollups_backfill_and_budget_protection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifiziert v0.36.0: persistentes `brain_usage_daily`, Backfill, globale Paid-Pause & Monats-Limit."""
    import datetime

    import ai_brain
    from ai_brain import BrainAccessLogEntry, PaidBudgetPolicy

    db_file = tmp_path / "v036_usage_budget.db"
    secrets = BrainSecrets(
        gemini_free_api_key="AIzaSyUsageFree",
        gemini_paid_api_key="AIzaSyUsagePaid",
    )

    class _UsageFakeClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.interactions = SimpleNamespace(create=self._create)
            self.models = SimpleNamespace(list=lambda: [])

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            model = str(kwargs.get("model") or "")
            return SimpleNamespace(
                status="completed",
                output_text=f"Antwort von {model} ({self.api_key[-4:]})",
                steps=[],
                usage=SimpleNamespace(
                    total_input_tokens=10_000,
                    total_output_tokens=2_000,
                    total_thought_tokens=500,
                ),
            )

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _UsageFakeClient)

    admin = AIWebsearchBrain.for_dashboard(create_brain_repository(sqlite_path=db_file), secrets)
    admin.set_secret("GEMINI_FREE_API_KEY", "AIzaSyUsageFree")
    admin.set_secret("GEMINI_PAID_API_KEY", "AIzaSyUsagePaid")
    fleet_key, _ = admin.issue_fleet_key()

    with ai_brain.connect(fleet_key, caller="Research-Bot", sqlite_path=db_file) as bot_brain:
        res_1 = bot_brain.generate_text("Erster bezahlter Lauf", tier=BrainTier.PAID)
        assert res_1.estimated_cost_usd > 0.0

    summary = admin.get_paid_usage_summary()
    assert summary.is_paid_active is True
    assert summary.total_paid_calls >= 1
    assert summary.today_usd > 0.0
    assert summary.current_month_usd == pytest.approx(summary.today_usd, rel=1e-4)
    assert summary.total_usd >= summary.current_month_usd
    assert any(r.caller_app == "Research-Bot" and r.budget_kind == "paid" for r in summary.rows)

    # 1. Globale Paid-Pause schaltet sofort kostenfrei auf Free-Fallback
    admin.set_paid_budget_policy(PaidBudgetPolicy(paid_enabled=False, monthly_limit_usd=50.0))
    res_paused = admin.generate_text("Unter Paid-Pause", tier=BrainTier.PAID)
    assert res_paused.estimated_cost_usd == 0.0
    assert res_paused.budget_mode == "free"
    paused_summary = admin.get_paid_usage_summary()
    assert paused_summary.is_paid_active is False
    assert "pausiert" in paused_summary.paid_block_reason

    # 2. Monats-Budgetlimit unter aktuellem Verbrauch sperrt Paid automatisch
    admin.set_paid_budget_policy(
        PaidBudgetPolicy(
            paid_enabled=True,
            monthly_limit_usd=round(max(0.0001, summary.current_month_usd * 0.5), 6),
        )
    )
    res_capped = admin.generate_text("Unter Monatslimit", tier=BrainTier.PAID)
    assert res_capped.estimated_cost_usd == 0.0
    assert res_capped.budget_mode == "free"
    capped_summary = admin.get_paid_usage_summary()
    assert capped_summary.is_paid_active is False
    assert "Limit" in capped_summary.paid_block_reason
    admin.close()

    # 3. Einmal-Backfill übernimmt bestehende `brain_access_logs` in `brain_usage_daily`
    legacy_db = tmp_path / "v036_backfill.db"
    repo_old = create_brain_repository(sqlite_path=legacy_db)
    now_iso = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    repo_old.append_access_log(
        BrainAccessLogEntry(
            id="bf_1",
            created_at=now_iso,
            caller_app="Alert-Bot",
            environment="GitHub Actions",
            action="ask",
            tier="deep",
            budget_mode="paid",
            status="Success",
            latency_ms=400,
            model_used="gemini-3.8-flash + gemini-4-carbon",
            input_tokens=4000,
            output_tokens=1000,
            estimated_cost_usd=0.042,
        )
    )
    # Simuliere Migration auf Altdaten ohne `usage_daily_backfilled_v1`
    repo_old._executor.execute("DELETE FROM brain_usage_daily", ())  # noqa: SLF001
    repo_old._executor.execute("DELETE FROM brain_meta WHERE key = 'usage_daily_backfilled_v1'", ())  # noqa: SLF001
    repo_old.close()

    reopened = create_brain_repository(sqlite_path=legacy_db)
    rows_after_backfill = reopened.list_usage_daily()
    assert len(rows_after_backfill) >= 1
    paid_bf = [r for r in rows_after_backfill if r.budget_kind == "paid" and r.caller_app == "Alert-Bot"]
    assert paid_bf and abs(paid_bf[0].estimated_cost_usd - 0.042) < 1e-6
    reopened.close()


def test_retired_model_marked_retired_and_skipped_on_paid_retry(tmp_path: Path) -> None:
    from ai_brain.discovery import _resolve_retry_model_ids

    brain = AIWebsearchBrain.for_dashboard(
        create_brain_repository(sqlite_path=tmp_path / "retired_prune.db"), BrainSecrets()
    )
    retired_custom = AIModelSpec(
        id="gemini-4-retired-test",
        name="Gemini 4 Retired Test",
        model_id="gemini-4-retired-test",
        tier_hint=BrainTier.PAID,
        is_free=False,
        free_quota_period="none",
        paid_api_key_env="GEMINI_PAID_API_KEY",
        input_cost_per_1m=1.0,
        output_cost_per_1m=5.0,
        last_status=ProbeStatus.ERROR,
        paid_status=ProbeStatus.ERROR,
        last_error="404 NOT_FOUND: model retired",
    )
    brain.repository.upsert_model(retired_custom)
    # Simuliere ein zweites Paid-Modell mit temporärem/normalem Fehler (nicht retired)
    neon = brain.get_model("gemini-4-neon")
    assert neon is not None
    brain.repository.upsert_model(
        neon.model_copy(
            update={
                "last_status": ProbeStatus.ERROR,
                "paid_status": ProbeStatus.ERROR,
                "last_error": "unexpected schema validation error",
            }
        )
    )

    removed_models, _ = brain.cleanup_unhealthy_items_with_status()
    removed_ids = {mid for mid, _ in removed_models}
    assert "gemini-4-retired-test" in removed_ids
    assert brain.get_model("gemini-4-retired-test") is None

    excluded_m_reasons, _ = brain.repository.list_excluded_reasons()
    assert excluded_m_reasons.get("gemini-4-retired-test") == "retired"

    excluded_models, _ = brain.repository.list_excluded_ids()
    retry_ids = _resolve_retry_model_ids(
        excluded_models,
        excluded_m_reasons,
        quota_recovered=True,
        include_paid=True,
    )
    assert "gemini-4-retired-test" not in retry_ids
    if "gemini-4-neon" in excluded_models:
        assert excluded_m_reasons.get("gemini-4-neon") == "error"
        assert "gemini-4-neon" in retry_ids
    brain.close()


def test_basic_check_hybrid_uses_low_cost_probe_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_brain.models import BrainCitation, BrainFetchedPage

    llm_calls: list[dict[str, Any]] = []
    scraped_urls: list[str] = []

    class _ProbeModeClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.interactions = SimpleNamespace(create=self._create)
            self.models = SimpleNamespace(list=lambda: [])

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            llm_calls.append({"api_key": self.api_key, **kwargs})
            text = '{"status": "ok", "ok": true}' if kwargs.get("response_format") else "OK"
            return SimpleNamespace(
                status="completed",
                output_text=text,
                steps=[],
                usage=SimpleNamespace(
                    total_input_tokens=400,
                    total_output_tokens=20,
                    total_thought_tokens=10,
                ),
            )

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _ProbeModeClient)
    monkeypatch.setattr(
        "ai_brain.execution.execute_search_tool",
        lambda tool, query, **_kw: [
            BrainCitation(
                title=f"Hit {i} ({tool.id})",
                url=f"https://example.org/hit-{tool.id}-{i}",
                snippet=f"Fakten zu {query}",
                source_tool=tool.id,
            )
            for i in range(4)
        ],
    )

    def _fake_extract(tool: Any, url: str, **_kw: object) -> BrainFetchedPage:
        scraped_urls.append(url)
        return BrainFetchedPage(
            url=url,
            title="Beispielseite",
            text_content="Kompakter Inhalt " * 100,
            extractor_used=tool.id,
            latency_ms=25,
        )

    monkeypatch.setattr("ai_brain.execution.execute_extractor_tool", _fake_extract)

    secrets = BrainSecrets(
        gemini_free_api_key="AIzaSyBasicFreeKey",
        gemini_paid_api_key="AIzaSyBasicPaidKey",
    )
    brain = AIWebsearchBrain.for_dashboard(
        create_brain_repository(sqlite_path=tmp_path / "basic_probe_mode.db"), secrets
    )
    report = brain.run_basic_check(include_paid=True)
    assert report.passed_count == 9
    assert report.failed_count == 0
    assert llm_calls

    for call in llm_calls:
        gen_cfg = call.get("generation_config") or {}
        level = str(gen_cfg.get("thinking_level") or "")
        assert level in {"", "minimal", "low"}
        if "max_output_tokens" in gen_cfg:
            assert int(gen_cfg["max_output_tokens"]) <= 1024
        assert not call.get("tools")

    ask_scrapes = [u for u in scraped_urls if "example.org/hit-" in u]
    assert len(ask_scrapes) <= 2  # Free Ask (max 1) + Paid Ask (max 1)
    brain.close()


def test_v042_cost_cap_pruning_discovery_migration_and_basic_test_only_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifiziert v0.42.0: Max-Kosten-Limit ($0.025), DB-Migration, Discovery-Filter & Basic-Test-Einzelschritt."""
    from ai_brain import (
        DEFAULT_MAX_COST_PER_QUERY_USD,
        exceeds_query_cost_limit,
    )
    from ai_brain.models import BrainCitation, BrainFetchedPage

    assert DEFAULT_MAX_COST_PER_QUERY_USD == 0.025

    carbon = AIModelSpec(
        id="gemini-4-carbon",
        name="Gemini 4 Carbon",
        provider=ModelProvider.GOOGLE_GEMINI,
        model_id="gemini-4-carbon",
        tier_hint=BrainTier.PAID,
        is_free=False,
    )
    neon = AIModelSpec(
        id="gemini-4-neon",
        name="Gemini 4 Neon",
        provider=ModelProvider.GOOGLE_GEMINI,
        model_id="gemini-4-neon",
        tier_hint=BrainTier.PAID,
        is_free=False,
    )
    hydro = AIModelSpec(
        id="gemini-4-hydrogen",
        name="Gemini 4 Hydrogen",
        provider=ModelProvider.GOOGLE_GEMINI,
        model_id="gemini-4-hydrogen",
        tier_hint=BrainTier.FREE,
        is_free=True,
    )
    assert exceeds_query_cost_limit(carbon, 0.025) is True
    assert exceeds_query_cost_limit(neon, 0.025) is False
    assert exceeds_query_cost_limit(hydro, 0.025) is False
    assert exceeds_query_cost_limit(carbon, 0.0) is False

    # 1. Bestehende DB mit Altdaten (> $0.025) & Sequenz-Referenzen wird beim Öffnen automatisch bereinigt
    db_file = tmp_path / "cost_cap_migrate.db"
    repo = create_brain_repository(sqlite_path=db_file)
    repo.upsert_model(carbon)
    paid_seq = repo.get_sequence(BrainTier.PAID)
    repo.upsert_sequence(
        paid_seq.model_copy(
            update={
                "paid_model_sequence": ["gemini-4-carbon", "gemini-4-neon"],
                "slot2_model_sequence": ["gemini-4-carbon", "gemini-4-neon"],
                "merge_model_sequence": ["gemini-4-carbon", "gemini-4-neon"],
            }
        )
    )
    repo.set_meta("cost_cap_v1_pruned", "")
    repo.close()

    migrated_repo = create_brain_repository(sqlite_path=db_file)
    assert migrated_repo.get_meta("cost_cap_v1_pruned") == "1"
    assert migrated_repo.get_model("gemini-4-carbon") is None
    assert migrated_repo.get_model("gemini-4-neon") is not None
    m_reasons, _ = migrated_repo.list_excluded_reasons()
    assert m_reasons.get("gemini-4-carbon") == "too_expensive"
    paid_after = migrated_repo.get_sequence(BrainTier.PAID)
    assert "gemini-4-carbon" not in paid_after.paid_model_sequence
    assert "gemini-4-carbon" not in paid_after.slot2_model_sequence
    assert "gemini-4-carbon" not in paid_after.merge_model_sequence

    # 2. run_full_pipeline nur mit Basic Test + dynamischem Kostenlimit ($0.015 entfernt auch Neon $0.024)
    class _PipeClient:
        def __init__(self, **_kw: object) -> None:
            self.interactions = SimpleNamespace(
                create=lambda **ckw: SimpleNamespace(
                    status="completed",
                    output_text='{"status": "ok", "ok": true}' if ckw.get("response_format") else "OK",
                    steps=[],
                )
            )
            self.models = SimpleNamespace(list=lambda: [])

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _PipeClient)
    monkeypatch.setattr(
        "ai_brain.execution.execute_search_tool",
        lambda tool, q, **_kw: [
            BrainCitation(title="Hit", url="https://example.org/a", snippet="Info", source_tool=tool.id)
        ],
    )
    monkeypatch.setattr(
        "ai_brain.execution.execute_extractor_tool",
        lambda tool, url, **_kw: BrainFetchedPage(
            url=url, title="T", text_content="Text " * 30, extractor_used=tool.id, latency_ms=20
        ),
    )

    brain = AIWebsearchBrain.for_dashboard(migrated_repo, BrainSecrets(gemini_free_api_key="AIzaSyFreeTest"))
    summary = brain.run_full_pipeline(
        run_discover=False,
        run_benchmark=False,
        run_unblock=False,
        run_prune=False,
        run_basic_check=True,
        max_cost_per_query_usd=0.015,
    )
    assert summary.executed_steps == ("basic_check",)
    assert summary.basic_check is not None and summary.basic_check.passed_count >= 1
    assert any(mid == "gemini-4-neon" for mid, _ in summary.pruned_models)
    assert brain.get_model("gemini-4-neon") is None
    assert brain.get_model("gemini-4-hydrogen") is not None
    assert abs(brain.get_paid_budget_policy().max_cost_per_query_usd - 0.015) < 1e-6
    brain.close()


def test_v044_two_tier_free_paid_migration_legacy_normalization_and_media_base_alignment(
    tmp_path: Path,
) -> None:
    """Verifiziert v0.44.0: 2-Modus-Architektur (Free/Paid), DB-Migration von Altdaten & Medien-Grundsequenz-Sync."""
    import json

    from ai_brain import MediaKind, normalize_brain_tier, preview_media_sequences

    # 1. Nur noch 2 Tiers + verlustfreie Legacy-Normalisierung
    assert list(BrainTier) == [BrainTier.FREE, BrainTier.PAID]
    assert normalize_brain_tier("free") == BrainTier.FREE
    assert normalize_brain_tier("paid") == BrainTier.PAID
    assert normalize_brain_tier("fast") == BrainTier.FREE
    assert normalize_brain_tier("FAST") == BrainTier.FREE
    assert normalize_brain_tier("standard") == BrainTier.PAID
    assert normalize_brain_tier("deep") == BrainTier.PAID
    assert normalize_brain_tier(None, default=BrainTier.FREE) == BrainTier.FREE
    assert normalize_brain_tier("", default=BrainTier.PAID) == BrainTier.PAID
    with pytest.raises(ValueError):
        normalize_brain_tier("unknown_value")

    # 2. Bestehende SQLite-DB mit Alt-Tiers (fast/standard/deep) in sequences, models & app_policies migriert sauber
    db_file = tmp_path / "v044_legacy_migration.db"
    repo = create_brain_repository(sqlite_path=db_file)
    now_iso = "2026-12-01T10:00:00+00:00"
    for old_tier in ("fast", "standard", "deep"):
        repo._executor.execute(  # noqa: SLF001
            "INSERT OR REPLACE INTO brain_sequences (tier, payload_json, updated_at) VALUES (?, ?, ?)",
            (old_tier, json.dumps({"tier": old_tier, "model_sequence": ["gemini-4-hydrogen"]}), now_iso),
        )
    repo._executor.execute(  # noqa: SLF001
        "UPDATE brain_models SET payload_json = replace(payload_json, '\"tier_hint\": \"paid\"', '\"tier_hint\": \"deep\"') WHERE id = 'gemini-4-neon'",
        (),
    )
    repo.set_meta(
        "app_policies",
        json.dumps(
            {
                "Research-Bot": {"llm_tier": "deep", "search_tier": "standard", "allow_paid": True, "maps_mode": "auto"},
                "News-Bot": {"llm_tier": "fast", "search_tier": "fast", "allow_paid": False, "maps_mode": "off"},
            }
        ),
    )
    repo.set_meta("two_tier_v1", "")
    repo.close()

    migrated = create_brain_repository(sqlite_path=db_file)
    assert migrated.get_meta("two_tier_v1") == "1"
    seqs = migrated.list_sequences()
    assert set(seqs.keys()) == {BrainTier.FREE, BrainTier.PAID}
    raw_tiers = [r["tier"] for r in migrated._executor.execute("SELECT tier FROM brain_sequences", ()).rows]  # noqa: SLF001
    assert set(raw_tiers) == {"free", "paid"}
    assert migrated.get_sequence("fast").tier == BrainTier.FREE
    assert migrated.get_sequence("standard").tier == BrainTier.PAID
    assert migrated.get_sequence("deep").tier == BrainTier.PAID
    neon = migrated.get_model("gemini-4-neon")
    assert neon is not None and neon.tier_hint == BrainTier.PAID
    assert migrated.get_app_policy("Research-Bot").llm_tier == BrainTier.PAID
    assert migrated.get_app_policy("News-Bot").llm_tier == BrainTier.FREE

    # 3. Medien-Sequenzen (Video/Audio/Image) folgen exakt der gewählten Grundsequenz (inkl. Neon in PAID, $0 in FREE)
    custom_seqs = {
        BrainTier.FREE: seqs[BrainTier.FREE].model_copy(
            update={
                "model_sequence": ["gemini-3.6-flash", "gemini-4-hydrogen", "gemini-3.8-flash"],
                "slot1_model_sequence": ["gemini-3.6-flash", "gemini-4-hydrogen", "gemini-3.8-flash"],
            }
        ),
        BrainTier.PAID: seqs[BrainTier.PAID].model_copy(
            update={
                "slot1_model_sequence": ["gemini-4-hydrogen", "gemini-3.8-flash"],
                "slot2_model_sequence": ["gemini-4-neon", "gemini-3.8-flash"],
            }
        ),
    }
    for kind in (MediaKind.VIDEO, MediaKind.AUDIO, MediaKind.IMAGE):
        preview = preview_media_sequences(migrated.list_models(), custom_seqs, media_kind=kind)
        free_s1, free_s2 = preview[BrainTier.FREE]
        paid_s1, paid_s2 = preview[BrainTier.PAID]
        assert free_s2 == []
        assert [m.id for m in free_s1[:3]] == ["gemini-3.6-flash", "gemini-4-hydrogen", "gemini-3.8-flash"]
        assert all(m.is_free for m in free_s1)
        assert [m.id for m in paid_s1[:2]] == ["gemini-4-hydrogen", "gemini-3.8-flash"]
        assert paid_s2[0].id == "gemini-4-neon"
    migrated.close()


def test_paid_timeout_does_not_retry_and_records_fallback_usage() -> None:
    from ai_brain.llm_runner import UnifiedLLMRunner, pop_usage_snapshot, reset_usage_accumulator

    spec = AIModelSpec(
        id="gemini-4-hydrogen",
        name="Gemini 4 Hydrogen",
        provider=ModelProvider.GOOGLE_GEMINI,
        model_id="gemini-4-hydrogen",
        paid_api_key_env="GEMINI_PAID_API_KEY",
    )
    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = TimeoutError("Read timed out")
    runner = UnifiedLLMRunner(
        BrainSecrets(gemini_paid_api_key="AIzaSyPaidTestKey"),
        genai_client=mock_client,
    )

    reset_usage_accumulator()
    with pytest.raises(TimeoutError):
        runner.run_text(spec, "Analysiere ausführlich " * 40, allow_paid=True, max_attempts=3)
    assert mock_client.interactions.create.call_count == 1
    snap = pop_usage_snapshot()
    assert snap.input_tokens > 0
    assert snap.cost_usd > 0.0
    assert len(snap.events) == 1
    assert snap.events[0].is_paid is True

    # 503 Service Unavailable wird im Paid-Modus weiterhin wiederholt
    flaky_calls = {"count": 0}

    def _flaky_503(**_kwargs: Any) -> SimpleNamespace:
        flaky_calls["count"] += 1
        if flaky_calls["count"] == 1:
            raise RuntimeError("503 UNAVAILABLE temporary spike")
        return SimpleNamespace(status="completed", output_text="OK", steps=[])

    mock_client.interactions.create.side_effect = _flaky_503
    txt, _ = runner.run_text(spec, "Ping", allow_paid=True, max_attempts=3)
    assert txt == "OK"
    assert flaky_calls["count"] == 2
    pop_usage_snapshot()


def test_genai_client_cache_respects_larger_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_brain.llm_runner import UnifiedLLMRunner

    created: list[dict[str, Any]] = []

    class _RecordingClient:
        def __init__(self, api_key: str, http_options: dict[str, Any] | None = None) -> None:
            created.append({"api_key": api_key, "http_options": http_options})

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _RecordingClient)
    runner = UnifiedLLMRunner(BrainSecrets(gemini_paid_api_key="AIzaSyPaidTimeoutTest"))
    c1 = runner.get_genai_client(timeout_seconds=30.0, allow_paid=True)
    c2 = runner.get_genai_client(timeout_seconds=180.0, allow_paid=True)
    c3 = runner.get_genai_client(timeout_seconds=180.0, allow_paid=True)
    assert c1 is not c2
    assert c2 is c3
    assert len(created) == 2
    assert created[0]["http_options"]["timeout"] == 60_000
    assert created[1]["http_options"]["timeout"] == 180_000


def test_excluded_google_search_not_attached_and_paid_timeout_skips_notools_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_brain.exceptions import BrainProviderError
    from ai_brain.execution import _execute_text_slot_chain, _should_attach_synthesis_grounding
    from ai_brain.llm_runner import UnifiedLLMRunner, pop_usage_snapshot, reset_usage_accumulator
    from ai_brain.models import BrainCitation

    recorded_calls: list[dict[str, Any]] = []

    class _FakeGenAIClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.interactions = SimpleNamespace(create=self._create)

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            recorded_calls.append({"api_key": self.api_key, **kwargs})
            if kwargs.get("response_format"):
                return SimpleNamespace(status="completed", output_text='{"ok": true}', steps=[])
            return SimpleNamespace(status="completed", output_text="Synthese fertig", steps=[])

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _FakeGenAIClient)
    monkeypatch.setattr(
        "ai_brain.execution.execute_search_tool",
        lambda tool, q, **_kw: [
            BrainCitation(url="https://example.org/1", title="Quelle", snippet=q, source_tool=tool.id)
        ],
    )
    monkeypatch.setattr(
        "ai_brain.execution.execute_extractor_tool",
        lambda tool, url, **_kw: SimpleNamespace(
            url=url, title="Seite", text_content="Inhalt " * 20, extractor_used=tool.id, latency_ms=10
        ),
    )

    secrets = BrainSecrets(
        gemini_free_api_key="AIzaSyFreeKey",
        gemini_paid_api_key="AIzaSyPaidKey",
    )
    brain = AIWebsearchBrain.for_dashboard(
        create_brain_repository(sqlite_path=tmp_path / "excluded_gs.db"),
        secrets,
    )
    paid_seq = brain.get_sequence(BrainTier.PAID)
    brain.update_sequence(
        paid_seq.model_copy(
            update={
                "search_tool_sequence": ["wikipedia_api"],
                "paid_search_tool_sequence": ["wikipedia_api"],
                "manual_override": True,
            }
        )
    )
    assert brain.repository.delete_tool("gemini_google_search") is True
    hydrogen = brain.repository.get_model("gemini-4-hydrogen")
    assert hydrogen is not None
    assert (
        _should_attach_synthesis_grounding(
            brain.repository,
            hydrogen,
            BrainTier.PAID,
            allow_paid=True,
            citations=[],
        )
        is False
    )

    brain.ask("Test ohne ausgeschlossenes Google Search", tier=BrainTier.PAID)
    assert recorded_calls
    assert not any(c.get("tools") == [{"type": "google_search"}] for c in recorded_calls)

    # Wenn Grounding aktiviert ist und Paid per Timeout scheitert, kein zweiter Call ohne Tools
    timeout_client = MagicMock()
    timeout_client.interactions.create.side_effect = TimeoutError("ReadTimeout")
    runner = UnifiedLLMRunner(secrets, genai_client=timeout_client)
    reset_usage_accumulator()
    with pytest.raises(BrainProviderError):
        _execute_text_slot_chain(
            brain.repository,
            runner,
            [hydrogen],
            slot_name="Slot 2",
            use_paid=True,
            prompt="Suche etwas",
            tier=BrainTier.PAID,
            system_instruction="Kurz",
            timeout_seconds=180.0,
            tools_fn=lambda _m: [{"type": "google_search"}],
        )
    assert timeout_client.interactions.create.call_count == 1
    pop_usage_snapshot()
    brain.close()


def test_extract_interaction_token_usage_accounts_for_total_tokens_overhead() -> None:
    from ai_brain.llm_runner import extract_interaction_token_usage

    interaction = SimpleNamespace(
        usage=SimpleNamespace(
            total_input_tokens=4000,
            total_output_tokens=1000,
            total_thought_tokens=2000,
            total_tokens=15000,
        )
    )
    in_tok, eff_out = extract_interaction_token_usage(interaction)
    assert in_tok == 12000
    assert eff_out == 3000


def test_probe_items_for_secret_records_paid_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _UsageClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.interactions = SimpleNamespace(create=self._create)
            self.models = SimpleNamespace(list=lambda: [])

        def _create(self, **_kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(
                status="completed",
                output_text="OK",
                steps=[],
                usage=SimpleNamespace(
                    total_input_tokens=250,
                    total_output_tokens=20,
                    total_thought_tokens=10,
                    total_tokens=280,
                ),
            )

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _UsageClient)
    brain = AIWebsearchBrain.for_dashboard(
        create_brain_repository(sqlite_path=tmp_path / "probe_secret_usage.db"),
        BrainSecrets(gemini_paid_api_key="AIzaSyPaidSecretProbe"),
    )
    entries = brain.probe_items_for_secret("GEMINI_PAID_API_KEY", quick_verify=True)
    assert entries
    rows = brain.repository.list_usage_daily(budget_kind="paid", limit=50)
    probe_rows = [r for r in rows if r.action == "probe"]
    assert probe_rows
    assert sum(r.call_count for r in probe_rows) >= 1
    assert sum(r.estimated_cost_usd for r in probe_rows) > 0.0
    brain.close()


def test_flash_36_38_pricing_switches_on_2027_01_01() -> None:
    import datetime

    from ai_brain.pricing import resolve_model_token_costs

    for mid in ("gemini-3.6-flash", "gemini-3.8-flash"):
        spec = AIModelSpec(
            id=mid,
            name=mid,
            provider=ModelProvider.GOOGLE_GEMINI,
            model_id=mid,
        )
        assert resolve_model_token_costs(spec, as_of=datetime.date(2026, 12, 31)) == (0.75, 3.75)
        assert resolve_model_token_costs(spec, as_of=datetime.date(2027, 1, 1)) == (1.50, 7.50)


def test_paid_ask_with_use_maps_attaches_search_and_maps_grounding_and_tracks_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_brain.execution import _resolve_synthesis_grounding_tools
    from ai_brain.models import BrainCitation

    calls: list[dict[str, Any]] = []

    class _MapsGenAIClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.interactions = SimpleNamespace(create=self._create)

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            calls.append({"api_key": self.api_key, **kwargs})
            tools = kwargs.get("tools") or []
            if any(t.get("type") == "google_maps" for t in tools):
                return SimpleNamespace(
                    status="completed",
                    output_text="1. Pho Mahlsdorf (4,7 Sterne)",
                    steps=[
                        SimpleNamespace(
                            type="google_maps_result",
                            result=[
                                SimpleNamespace(
                                    places=[
                                        SimpleNamespace(
                                            name="Pho Mahlsdorf",
                                            url="https://maps.google.com/?cid=999",
                                            review_snippets=[SimpleNamespace(title="4.7 Sterne")],
                                        )
                                    ]
                                )
                            ],
                        ),
                        SimpleNamespace(
                            type="model_output",
                            content=[
                                SimpleNamespace(
                                    type="text",
                                    text="1. Pho Mahlsdorf",
                                    annotations=[
                                        SimpleNamespace(
                                            type="url_citation",
                                            url="https://vertexaisearch.cloud.google.com/grounding-api-redirect/pho1",
                                            title="Pho Mahlsdorf Web",
                                        )
                                    ],
                                )
                            ],
                        ),
                    ],
                    usage=SimpleNamespace(
                        total_input_tokens=400,
                        total_output_tokens=120,
                        total_thought_tokens=0,
                        total_tokens=520,
                        grounding_tool_count=[
                            SimpleNamespace(type="google_search", count=1),
                            SimpleNamespace(type="google_maps", count=1),
                        ],
                    ),
                )
            return SimpleNamespace(
                status="completed",
                output_text="Synthese ohne Maps",
                steps=[],
                usage=SimpleNamespace(
                    total_input_tokens=200,
                    total_output_tokens=80,
                    total_thought_tokens=0,
                    total_tokens=280,
                ),
            )

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _MapsGenAIClient)
    def _fake_maps_presearch(tool: ToolSpec, q: str, **kw: Any) -> list[BrainCitation]:
        if tool.executor_type in {"gemini_google_search", "gemini_google_maps"} and not kw.get("allow_paid"):
            raise RuntimeError("503 Free tier busy")
        return [
            BrainCitation(url=f"https://example.org/{tool.id}", title=tool.id, snippet=q, source_tool=tool.id)
        ]

    monkeypatch.setattr("ai_brain.execution.execute_search_tool", _fake_maps_presearch)

    secrets = BrainSecrets(gemini_free_api_key="AIzaSyFreeMapsKey", gemini_paid_api_key="AIzaSyPaidMapsKey")
    brain = AIWebsearchBrain.for_dashboard(create_brain_repository(sqlite_path=tmp_path / "maps_paid.db"), secrets)
    paid_seq = brain.get_sequence(BrainTier.PAID)
    brain.update_sequence(
        paid_seq.model_copy(
            update={
                "search_tool_sequence": ["wikipedia_api"],
                "paid_search_tool_sequence": ["wikipedia_api"],
                "max_search_tools": 1,
                "enable_page_scraping": False,
                "manual_override": True,
            }
        )
    )

    res = brain.ask(
        "Top 10 vietnamesische Restaurants im Bereich Berlin-Mahlsdorf",
        tier=BrainTier.PAID,
        use_maps=True,
        latitude=52.505,
        longitude=13.612,
    )
    free_calls = [c for c in calls if c["api_key"] == "AIzaSyFreeMapsKey"]
    paid_calls = [c for c in calls if c["api_key"] == "AIzaSyPaidMapsKey"]
    assert free_calls and all(not c.get("tools") for c in free_calls)
    grounding_calls = [c for c in paid_calls if c.get("tools")]
    assert len(grounding_calls) == 1
    assert grounding_calls[0]["tools"] == [{"type": "google_search"}]
    assert "gemini_google_search" in res.tools_executed

    # Ist google_search deaktiviert, nutzt Paid-Synthese gezielt google_maps mit Koordinaten
    gs_tool = brain.get_tool("gemini_google_search")
    assert gs_tool is not None
    brain.add_or_update_tool(gs_tool.model_copy(update={"enabled": False}))
    calls.clear()
    res_maps_only = brain.ask(
        "Top 10 vietnamesische Restaurants im Bereich Berlin-Mahlsdorf",
        tier=BrainTier.PAID,
        use_maps=True,
        latitude=52.505,
        longitude=13.612,
    )
    maps_calls = [c for c in calls if c["api_key"] == "AIzaSyPaidMapsKey" and c.get("tools")]
    assert len(maps_calls) == 1
    assert maps_calls[0]["tools"] == [{"type": "google_maps", "latitude": 52.505, "longitude": 13.612}]
    assert "gemini_google_maps" in res_maps_only.tools_executed
    assert any(c.source_tool == "gemini_google_maps" for c in res_maps_only.citations)
    assert any(c.source_tool == "gemini_google_search" for c in res_maps_only.citations)
    quotas = brain.load_usage_quotas()
    assert quotas["tools"]["gemini_google_search"]["used"] >= 1
    assert quotas["tools"]["gemini_google_maps"]["used"] == 1
    tool_rows = [
        r
        for r in brain.repository.list_usage_daily(budget_kind="paid", limit=50)
        if r.model_id in {"gemini_google_search", "gemini_google_maps"}
    ]
    assert tool_rows == []
    brain.add_or_update_tool(gs_tool.model_copy(update={"enabled": True}))

    # use_maps=False unterdrückt google_maps selbst bei Restaurant-/Berlin-Query
    calls.clear()
    brain.ask(
        "Top 10 vietnamesische Restaurants im Bereich Berlin-Mahlsdorf",
        tier=BrainTier.PAID,
        use_maps=False,
    )
    paid_no_maps = [c for c in calls if c["api_key"] == "AIzaSyPaidMapsKey" and c.get("tools")]
    assert len(paid_no_maps) == 1
    assert paid_no_maps[0]["tools"] == [{"type": "google_search"}]

    # Wenn google_search deaktiviert ist, wählt _resolve_synthesis_grounding_tools google_maps
    brain.add_or_update_tool(gs_tool.model_copy(update={"enabled": False}))
    m31 = brain.repository.get_model("gemini-3.1-flash-lite")
    assert m31 is not None
    assert _resolve_synthesis_grounding_tools(
        brain.repository, m31, BrainTier.PAID, allow_paid=True, citations=[], wants_maps=True
    ) == [{"type": "google_maps"}]
    brain.close()


def test_paid_ask_with_exhausted_free_quota_allows_at_most_one_paid_grounding_and_bills_accurately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_brain.execution import _compute_billable_tool_units
    from ai_brain.models import BrainCitation
    from ai_brain.quotas import record_quota_usage

    calls: list[dict[str, Any]] = []
    fail_first_with_timeout = {"active": False}

    class _ExhaustedQuotaClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.interactions = SimpleNamespace(create=self._create)

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            calls.append({"api_key": self.api_key, **kwargs})
            if fail_first_with_timeout["active"] and self.api_key == "AIzaSyPaidExhaustKey" and kwargs.get("tools"):
                fail_first_with_timeout["active"] = False
                raise TimeoutError("ReadTimeout during grounded call")
            return SimpleNamespace(
                status="completed",
                output_text="Synthese Ergebnis",
                steps=[],
                usage=SimpleNamespace(
                    total_input_tokens=500,
                    total_output_tokens=100,
                    total_thought_tokens=0,
                    total_tokens=600,
                    grounding_tool_count=[
                        SimpleNamespace(type="google_search", count=2),
                        SimpleNamespace(type="google_maps", count=1),
                    ]
                    if kwargs.get("tools")
                    else [],
                ),
            )

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _ExhaustedQuotaClient)
    monkeypatch.setattr(
        "ai_brain.execution.execute_search_tool",
        lambda tool, q, **_kw: [
            BrainCitation(url=f"https://example.org/{tool.id}", title="T", snippet=q, source_tool=tool.id)
        ],
    )

    secrets = BrainSecrets(gemini_free_api_key="AIzaSyFreeExhaustKey", gemini_paid_api_key="AIzaSyPaidExhaustKey")
    brain = AIWebsearchBrain.for_dashboard(create_brain_repository(sqlite_path=tmp_path / "exhausted_paid.db"), secrets)
    paid_seq = brain.get_sequence(BrainTier.PAID)
    brain.update_sequence(
        paid_seq.model_copy(
            update={
                "search_tool_sequence": ["wikipedia_api"],
                "paid_search_tool_sequence": ["wikipedia_api"],
                "slot1_model_sequence": ["gemini-4-hydrogen"],
                "slot2_model_sequence": ["gemini-3.8-flash", "gemini-4-neon"],
                "enable_page_scraping": False,
                "manual_override": True,
            }
        )
    )
    record_quota_usage(brain.repository, tool_counts={"gemini_google_search": 5000, "gemini_google_maps": 5000})

    res = brain.ask("Vietnamesische Restaurants Berlin-Mahlsdorf", tier=BrainTier.PAID, use_maps=True)
    grounding_calls = [c for c in calls if c.get("tools")]
    assert len(grounding_calls) == 1
    assert grounding_calls[0]["api_key"] == "AIzaSyPaidExhaustKey"
    assert grounding_calls[0]["tools"] == [{"type": "google_search"}]
    tool_rows = {
        r.model_id: r.estimated_cost_usd
        for r in brain.repository.list_usage_daily(budget_kind="paid", limit=50)
        if r.model_id in {"gemini_google_search", "gemini_google_maps"}
    }
    assert tool_rows["gemini_google_search"] == pytest.approx(0.028, abs=1e-6)
    assert tool_rows["gemini_google_maps"] == pytest.approx(0.014, abs=1e-6)
    assert res.estimated_cost_usd >= 0.042

    # Grenzfall-Prüfung ohne Off-by-One: used=4999, count=3 -> genau 2 kostenpflichtige Einheiten
    gs_spec = brain.get_tool("gemini_google_search")
    assert gs_spec is not None
    brain.reset_usage_quotas()
    near_limit = record_quota_usage(brain.repository, tool_counts={"gemini_google_search": 4999})
    assert _compute_billable_tool_units(gs_spec, 3, near_limit) == 2

    # Fallback auf 2. Paid-Slot-Modell nach Timeout: zweites Modell bekommt tools=None (max 1 Versuch)
    record_quota_usage(brain.repository, tool_counts={"gemini_google_search": 1, "gemini_google_maps": 5000})
    calls.clear()
    fail_first_with_timeout["active"] = True
    res_retry = brain.ask("Vietnamesische Restaurants Berlin-Mahlsdorf 2", tier=BrainTier.PAID, use_maps=True)
    assert res_retry.text
    retry_grounding = [c for c in calls if c.get("tools")]
    assert len(retry_grounding) == 1
    paid_slot_calls = [c for c in calls if c["api_key"] == "AIzaSyPaidExhaustKey" and not c.get("tools")]
    assert any(c["model"] == "gemini-4-neon" for c in paid_slot_calls)
    brain.close()


def test_free_tier_ask_strictly_zero_paid_grounding_even_when_quota_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_brain.models import BrainCitation
    from ai_brain.quotas import record_quota_usage

    calls: list[dict[str, Any]] = []

    class _FreeGuardClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.interactions = SimpleNamespace(create=self._create)

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            calls.append({"api_key": self.api_key, **kwargs})
            return SimpleNamespace(status="completed", output_text="Free Antwort", steps=[])

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _FreeGuardClient)
    monkeypatch.setattr(
        "ai_brain.execution.execute_search_tool",
        lambda tool, q, **_kw: [
            BrainCitation(url="https://example.org/wiki", title="Wiki", snippet=q, source_tool=tool.id)
        ],
    )
    secrets = BrainSecrets(gemini_free_api_key="AIzaSyFreeOnly", gemini_paid_api_key="AIzaSyPaidNeverUsed")
    brain = AIWebsearchBrain.for_dashboard(create_brain_repository(sqlite_path=tmp_path / "free_guard.db"), secrets)
    free_seq = brain.get_sequence(BrainTier.FREE)
    brain.update_sequence(
        free_seq.model_copy(update={"search_tool_sequence": ["wikipedia_api"], "enable_page_scraping": False, "manual_override": True})
    )
    record_quota_usage(brain.repository, tool_counts={"gemini_google_search": 5000, "gemini_google_maps": 5000})

    res = brain.ask("Top 10 vietnamesische Restaurants Berlin-Mahlsdorf", tier=BrainTier.FREE, use_maps=True)
    assert res.estimated_cost_usd == 0.0
    assert calls
    assert all(c["api_key"] == "AIzaSyFreeOnly" for c in calls)
    assert all(not c.get("tools") for c in calls)
    brain.close()


def test_paid_ask_free_first_skips_redundant_grounding_when_presearch_already_has_hits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_brain.models import BrainCitation

    calls: list[dict[str, Any]] = []

    class _SkipRedundantClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.interactions = SimpleNamespace(create=self._create)

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            calls.append({"api_key": self.api_key, **kwargs})
            return SimpleNamespace(status="completed", output_text="Synthese komplett", steps=[])

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _SkipRedundantClient)

    def _presearch_hits(tool: ToolSpec, q: str, **_kw: object) -> list[BrainCitation]:
        if tool.id == "gemini_google_search":
            return [
                BrainCitation(url="https://example.org/gs1", title="GS1", snippet=q, source_tool="gemini_google_search"),
                BrainCitation(url="https://example.org/gs2", title="GS2", snippet=q, source_tool="gemini_google_search"),
            ]
        if tool.id == "gemini_google_maps":
            return [
                BrainCitation(url="https://maps.google.com/?cid=1", title="Pho 1", snippet=q, source_tool="gemini_google_maps"),
            ]
        return [BrainCitation(url="https://example.org/other", title="Other", snippet=q, source_tool=tool.id)]

    monkeypatch.setattr("ai_brain.execution.execute_search_tool", _presearch_hits)
    secrets = BrainSecrets(gemini_free_api_key="AIzaSyFreePreKey", gemini_paid_api_key="AIzaSyPaidPreKey")
    brain = AIWebsearchBrain.for_dashboard(create_brain_repository(sqlite_path=tmp_path / "skip_redundant.db"), secrets)
    paid_seq = brain.get_sequence(BrainTier.PAID)
    brain.update_sequence(
        paid_seq.model_copy(
            update={
                "search_tool_sequence": ["gemini_google_search", "gemini_google_maps", "wikipedia_api"],
                "enable_page_scraping": False,
                "manual_override": True,
            }
        )
    )

    from ai_brain.quotas import record_quota_usage

    res = brain.ask("Restaurants in Berlin-Mahlsdorf", tier=BrainTier.PAID, use_maps=True)
    assert res.text
    assert calls
    # Innerhalb des 5.000/Mo-Freikontingents bleibt google_search-Grounding auf dem Paid-Frontier-Modell aktiv
    grounding_calls = [c for c in calls if c.get("tools")]
    assert len(grounding_calls) == 1
    assert grounding_calls[0]["tools"] == [{"type": "google_search"}]
    assert "[Live-Grounding aktiv:" in str(grounding_calls[0].get("input") or "")

    # Bei erschöpftem 5.000/Mo-Kontingent + >=3 Vorab-Treffern inkl. google_search wird kostenpflichtiges Grounding gespart
    from ai_brain import PaidSearchMode, build_task_preset

    record_quota_usage(brain.repository, tool_counts={"gemini_google_search": 5000, "gemini_google_maps": 5000})
    calls.clear()
    task_ff = build_task_preset(
        "grounded_ask",
        task_id="inv_ff",
        search={"paid_search": PaidSearchMode.FREE_FIRST, "max_search_tools": 3},
    )
    res_exhausted = brain.ask("Restaurants in Berlin-Mahlsdorf 2", tier=BrainTier.PAID, use_maps=True, task=task_ff)
    assert res_exhausted.text
    assert not any(c.get("tools") for c in calls)
    brain.close()


def test_synthesis_grounding_staged_fallback_logs_warning_and_falls_back_to_google_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ai_brain.execution import _run_text_with_grounding_fallback
    from ai_brain.models import BrainCitation

    seen_tools: list[list[dict[str, Any]] | None] = []
    seen_inputs: list[str] = []

    class _FakeRunner:
        def run_text(self, model: AIModelSpec, prompt: str, **kw: Any) -> tuple[str, list[BrainCitation]]:
            tools = kw.get("tools")
            seen_tools.append(tools)
            seen_inputs.append(prompt)
            if tools and any(t.get("type") == "google_maps" for t in tools):
                raise RuntimeError("400 google_maps and google_search cannot be combined")
            return "Ergebnis mit google_search", [
                BrainCitation(url="https://example.org/r", title="R", snippet="S", source_tool="gemini_google_search")
            ]

    warnings: list[str] = []
    model = AIModelSpec(id="gemini-4-hydrogen", name="Gemini 4 Hydrogen", model_id="gemini-4-hydrogen")
    txt, cites, used_tools = _run_text_with_grounding_fallback(
        _FakeRunner(),  # type: ignore[arg-type]
        model,
        "Basis-Prompt",
        system_instruction="Sys",
        timeout_seconds=30.0,
        synth_tools=[{"type": "google_search"}, {"type": "google_maps"}],
        use_paid=True,
        gen_cfg={"thinking_level": "high"},
        warnings=warnings,
    )
    assert txt == "Ergebnis mit google_search"
    assert len(cites) == 1
    assert used_tools == [{"type": "google_search"}]
    assert seen_tools == [[{"type": "google_search"}, {"type": "google_maps"}], [{"type": "google_search"}]]
    assert "[Live-Grounding aktiv:" in seen_inputs[1]
    assert warnings and "Kombi-Grounding-Fallback auf google_search" in warnings[0]


def test_paid_ask_non_gemini_paid_slot_uses_single_presearch_grounding_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json as _json

    from ai_brain.models import BrainCitation

    genai_calls: list[dict[str, Any]] = []
    oai_calls: list[dict[str, Any]] = []

    class _FallbackGenAIClient:
        def __init__(self, api_key: str, **_kw: object) -> None:
            self.api_key = api_key
            self.interactions = SimpleNamespace(create=self._create)

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            genai_calls.append({"api_key": self.api_key, **kwargs})
            return SimpleNamespace(
                status="completed",
                output_text="1. An La No",
                steps=[
                    SimpleNamespace(
                        type="google_maps_result",
                        result=[
                            SimpleNamespace(
                                places=[
                                    SimpleNamespace(
                                        name="An La No",
                                        url="https://maps.google.com/?cid=555",
                                        review_snippets=[SimpleNamespace(title="4.8 Sterne")],
                                    )
                                ]
                            )
                        ],
                    )
                ],
                usage=SimpleNamespace(
                    total_input_tokens=150,
                    total_output_tokens=60,
                    total_thought_tokens=0,
                    total_tokens=210,
                    grounding_tool_count=[SimpleNamespace(type="google_maps", count=1)],
                ),
            )

    def _fake_oai_http(method: str, url: str, **kwargs: Any) -> tuple[int, dict[str, str], str, bytes]:
        oai_calls.append({"method": method, "url": url, **kwargs})
        body = _json.dumps(
            {
                "choices": [{"message": {"content": "OpenAI-Compat Paid Synthese"}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 40},
            }
        ).encode("utf-8")
        return 200, {}, url, body

    from ai_brain.tools.registry import execute_search_tool as _real_execute_search_tool

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _FallbackGenAIClient)
    monkeypatch.setattr("ai_brain.llm_runner.safe_http_request", _fake_oai_http)
    monkeypatch.setattr(
        "ai_brain.execution.execute_search_tool",
        lambda tool, q, **kw: (
            _real_execute_search_tool(tool, q, **kw)
            if tool.executor_type in {"gemini_google_search", "gemini_google_maps"} and kw.get("allow_paid")
            else (
                []
                if tool.executor_type in {"gemini_google_search", "gemini_google_maps"}
                else [BrainCitation(url=f"https://example.org/{tool.id}", title="Wiki", snippet=q, source_tool=tool.id)]
            )
        ),
    )

    secrets = BrainSecrets(
        gemini_free_api_key="AIzaSyFreeFallback",
        gemini_paid_api_key="AIzaSyPaidFallback",
        openrouter_paid_api_key="sk-or-paid-key",
    )
    brain = AIWebsearchBrain.for_dashboard(create_brain_repository(sqlite_path=tmp_path / "non_gemini_paid.db"), secrets)
    oai_paid = AIModelSpec(
        id="or/test-paid-model",
        name="OR Test Paid",
        provider=ModelProvider.OPENAI_COMPATIBLE,
        model_id="test/paid-model",
        is_free=False,
        free_quota_period="none",
        api_key_env="OPENROUTER_API_KEY",
        paid_api_key_env="OPENROUTER_PAID_API_KEY",
        base_url="https://openrouter.ai/api/v1",
        last_status=ProbeStatus.OK,
    )
    brain.add_or_update_model(oai_paid)
    paid_seq = brain.get_sequence(BrainTier.PAID)
    brain.update_sequence(
        paid_seq.model_copy(
            update={
                "search_tool_sequence": ["wikipedia_api"],
                "paid_search_tool_sequence": ["wikipedia_api"],
                "max_search_tools": 1,
                "slot1_model_sequence": ["gemini-4-hydrogen"],
                "slot2_model_sequence": ["or/test-paid-model"],
                "enable_page_scraping": False,
                "manual_override": True,
            }
        )
    )

    res = brain.ask("Vietnamesische Restaurants in Mahlsdorf", tier=BrainTier.PAID, use_maps=True)
    assert "gemini_google_maps" in res.tools_executed
    assert any(c.source_tool == "gemini_google_maps" for c in res.citations)
    paid_grounding_calls = [c for c in genai_calls if c.get("tools")]
    assert len(paid_grounding_calls) == 1
    assert paid_grounding_calls[0]["api_key"] == "AIzaSyPaidFallback"
    assert paid_grounding_calls[0]["tools"] == [{"type": "google_maps"}]
    assert oai_calls
    brain.close()


def test_reconcile_grounding_tools_v1_heals_auto_excluded_but_respects_manual_and_prune_guard(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "heal_grounding.db"
    repo = create_brain_repository(sqlite_path=db_file)
    assert repo.delete_tool("gemini_google_search") is True
    assert repo.delete_tool("gemini_google_maps") is True
    repo.add_excluded_ids(
        tool_ids=["gemini_google_maps"],
        tool_reasons={"gemini_google_maps": "quota_limited"},
    )
    repo.add_excluded_ids(tool_ids=["gemini_google_search"])
    repo.set_meta("grounding_tools_healed_v1", "0")
    repo.close()

    healed = create_brain_repository(sqlite_path=db_file)
    assert healed.get_tool("gemini_google_search") is not None
    assert healed.get_tool("gemini_google_maps") is not None
    _, excl_t = healed.list_excluded_ids()
    assert "gemini_google_search" not in excl_t
    assert "gemini_google_maps" not in excl_t
    assert healed.get_meta("grounding_tools_healed_v1") == "1"

    # Manuelle Admin-Entfernung wird bei erneutem Sync respektiert
    assert healed.delete_tool("gemini_google_maps") is True
    healed.add_excluded_ids(tool_ids=["gemini_google_maps"], reason="manual")
    healed.set_meta("grounding_tools_healed_v1", "0")
    healed.close()

    reopened = create_brain_repository(sqlite_path=db_file)
    assert reopened.get_tool("gemini_google_maps") is None
    assert "gemini_google_maps" in reopened.list_excluded_ids()[1]
    reopened.close()

    # Prune-Guard schützt Builtin-Grounding-Tools bei nicht-retired ProbeStatus.ERROR
    guard_brain = AIWebsearchBrain.for_dashboard(
        create_brain_repository(sqlite_path=tmp_path / "prune_guard.db"),
        BrainSecrets(gemini_api_key="AIzaSyGuardTest"),
    )
    gs = guard_brain.get_tool("gemini_google_search")
    assert gs is not None
    guard_brain.add_or_update_tool(
        gs.model_copy(update={"last_status": ProbeStatus.ERROR, "last_error": "API_KEY_INVALID temporary"})
    )
    _, rem_tools = guard_brain.cleanup_unhealthy_items()
    assert "gemini_google_search" not in rem_tools
    assert guard_brain.get_tool("gemini_google_search") is not None
    guard_brain.close()


def test_deepseek_paid_secrets_settings_and_cerebras_mistral_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.ai.brain_bridge import build_brain_secrets
    from src.config.settings import AppSettings, load_app_settings

    monkeypatch.setenv("DEEPSEEK_PAID_API_KEY", "sk-ds-paid-test-123")
    monkeypatch.delenv("CEREBRAS_API_KEY", raising=False)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)

    env_secrets = BrainSecrets.from_env()
    assert env_secrets.resolve_key("DEEPSEEK_PAID_API_KEY") == "sk-ds-paid-test-123"
    assert "DEEPSEEK_PAID_API_KEY" in env_secrets.list_configured_paid_key_envs()
    assert not hasattr(env_secrets, "cerebras_api_key")
    assert not hasattr(env_secrets, "mistral_api_key")
    assert "sk-ds-paid-test-123" not in repr(env_secrets)

    settings = load_app_settings()
    assert settings.deepseek_paid_api_key == "sk-ds-paid-test-123"
    assert settings.has_any_ai_key_configured is True
    assert not hasattr(settings, "cerebras_api_key")
    assert not hasattr(settings, "mistral_api_key")

    only_ds = AppSettings(deepseek_paid_api_key="sk-ds-only")
    assert only_ds.has_any_ai_key_configured is True
    bridged = build_brain_secrets(only_ds)
    assert bridged.resolve_key("DEEPSEEK_PAID_API_KEY") == "sk-ds-only"

    repo = create_brain_repository(sqlite_path=tmp_path / "vault_ds.db")
    brain = AIWebsearchBrain.for_dashboard(repo, BrainSecrets())
    statuses = {s.env_name: s for s in brain.list_secret_statuses()}
    assert "DEEPSEEK_PAID_API_KEY" in statuses
    assert statuses["DEEPSEEK_PAID_API_KEY"].category == "ai"
    assert statuses["DEEPSEEK_PAID_API_KEY"].key_tier == "paid"
    assert "CEREBRAS_API_KEY" not in statuses
    assert "CEREBRAS_PAID_API_KEY" not in statuses
    assert "MISTRAL_API_KEY" not in statuses
    assert "MISTRAL_PAID_API_KEY" not in statuses
    brain.close()


def test_deepseek_paid_discovery_pricing_capability_and_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_brain.capability import estimate_model_capability, is_deliberate_reasoning_model
    from ai_brain.discovery import _discover_deepseek_models, auto_sync_catalog
    from ai_brain.llm_runner import (
        UnifiedLLMRunner,
        infer_usage_provider,
        pop_usage_snapshot,
        reset_usage_accumulator,
    )
    from ai_brain.pricing import (
        estimate_cost_per_query_usd,
        infer_model_is_free,
        resolve_model_token_costs,
    )

    models_payload = json.dumps(
        {
            "data": [
                {"id": "deepseek-flash"},
                {"id": "deepseek-v4-pro"},
                {"id": "deepseek-preview-exp"},
                {"id": "deepseek-embedding"},
            ]
        }
    ).encode("utf-8")

    def _fake_discovery_http(
        method: str, url: str, headers: dict[str, str] | None = None, **_kw: Any
    ) -> tuple[int, str, str, bytes]:
        assert method == "GET"
        assert url == "https://api.deepseek.com/v1/models"
        assert (headers or {}).get("Authorization") == "Bearer sk-ds-live"
        return 200, url, "application/json", models_payload

    monkeypatch.setattr("ai_brain.discovery.safe_http_request", _fake_discovery_http)
    found = _discover_deepseek_models("sk-ds-live")
    by_id = {m.id: m for m in found}
    assert set(by_id) == {"deepseek/deepseek-flash", "deepseek/deepseek-v4-pro"}

    ds_flash = by_id["deepseek/deepseek-flash"]
    ds_pro = by_id["deepseek/deepseek-v4-pro"]
    assert ds_flash.is_free is False and ds_pro.is_free is False
    assert ds_flash.api_key_env == "DEEPSEEK_PAID_API_KEY"
    assert ds_flash.paid_api_key_env == "DEEPSEEK_PAID_API_KEY"
    assert ds_flash.base_url == "https://api.deepseek.com/v1"

    peak_utc = datetime.datetime(2026, 12, 21, 2, 0, tzinfo=datetime.UTC)
    offpeak_utc = datetime.datetime(2026, 12, 21, 18, 0, tzinfo=datetime.UTC)
    assert resolve_model_token_costs(ds_flash, at_utc=peak_utc) == (0.30, 1.20)
    assert resolve_model_token_costs(ds_pro, at_utc=peak_utc) == (1.32, 3.96)
    assert resolve_model_token_costs(ds_flash, at_utc=offpeak_utc) == (0.15, 0.60)
    assert resolve_model_token_costs(ds_pro, at_utc=offpeak_utc) == (0.66, 1.98)
    avg_flash = resolve_model_token_costs(ds_flash)
    avg_pro = resolve_model_token_costs(ds_pro)
    assert 0.15 < avg_flash[0] < 0.30 and 0.60 < avg_flash[1] < 1.20
    assert 0.66 < avg_pro[0] < 1.32 and 1.98 < avg_pro[1] < 3.96
    assert estimate_cost_per_query_usd(ds_flash) < 0.002
    assert estimate_cost_per_query_usd(ds_pro) < 0.006
    assert infer_model_is_free("deepseek/deepseek-flash") is False
    assert estimate_model_capability(ds_pro) > estimate_model_capability(ds_flash)
    assert is_deliberate_reasoning_model(ds_flash.model_copy(update={"model_id": "deepseek-reasoner"})) is True
    assert infer_usage_provider(ds_flash) == "deepseek"
    or_ds = ds_flash.model_copy(
        update={"id": "or/deepseek/deepseek-r1", "base_url": "https://openrouter.ai/api/v1"}
    )
    assert infer_usage_provider(or_ds) == "openrouter"

    repo = create_brain_repository(sqlite_path=tmp_path / "sync_ds.db")
    summary = auto_sync_catalog(
        repo,
        BrainSecrets(deepseek_paid_api_key="sk-ds-live"),
        verify_discovered=False,
        include_paid=True,
    )
    assert "deepseek-paid" in summary.checked_sources
    assert "deepseek/deepseek-flash" in summary.added_models
    assert "deepseek/deepseek-v4-pro" in summary.added_models

    brain = AIWebsearchBrain.for_dashboard(repo, BrainSecrets(deepseek_paid_api_key="sk-ds-live"))
    secret_names = {s.env_name for s in brain.list_secret_statuses()}
    assert "DEEPSEEK_PAID_API_KEY" in secret_names
    assert "DEEPSEEK_API_KEY" not in secret_names
    brain.close()

    # Runner: blocks free-only, calls DeepSeek endpoint, and records reasoning_tokens under provider "deepseek"
    ds_no_base = ds_flash.model_copy(update={"base_url": ""})
    runner = UnifiedLLMRunner(BrainSecrets(deepseek_paid_api_key="sk-ds-live"))
    assert BrainSecrets(deepseek_paid_api_key="sk-ds-live").resolve_model_key(ds_no_base, allow_paid=False) == ""

    def _fake_chat_http(
        method: str, url: str, json_body: dict[str, Any] | None = None, headers: dict[str, str] | None = None, **_kw: Any
    ) -> tuple[int, str, str, bytes]:
        assert method == "POST"
        assert url == "https://api.deepseek.com/v1/chat/completions"
        assert (headers or {}).get("Authorization") == "Bearer sk-ds-live"
        assert (json_body or {}).get("model") == "deepseek-flash"
        resp = {
            "choices": [{"message": {"content": "OK"}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "completion_tokens_details": {"reasoning_tokens": 15},
            },
        }
        return 200, url, "application/json", json.dumps(resp).encode("utf-8")

    monkeypatch.setattr("ai_brain.llm_runner.safe_http_request", _fake_chat_http)
    reset_usage_accumulator()
    text, _ = runner.run_text(ds_no_base, "Antworte nur mit OK.", allow_paid=True, strict_paid_key=True)
    snap = pop_usage_snapshot()
    assert text == "OK"
    assert snap.input_tokens == 100
    assert snap.output_tokens == 40
    assert snap.thought_tokens == 15
    assert snap.events and snap.events[0].provider == "deepseek"


def test_deepseek_probe_items_for_secret_auto_discovers_and_handles_invalid_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = create_brain_repository(sqlite_path=tmp_path / "probe_ds_ok.db")
    brain = AIWebsearchBrain.for_dashboard(repo, BrainSecrets())
    brain.set_secret("DEEPSEEK_PAID_API_KEY", "sk-ds-valid")

    monkeypatch.setattr(
        "ai_brain.discovery.safe_http_request",
        lambda _m, url, **_kw: (
            200,
            url,
            "application/json",
            json.dumps({"data": [{"id": "deepseek-flash"}, {"id": "deepseek-v4-pro"}]}).encode("utf-8"),
        ),
    )
    monkeypatch.setattr(
        "ai_brain.llm_runner.safe_http_request",
        lambda _m, url, **_kw: (
            200,
            url,
            "application/json",
            json.dumps(
                {
                    "choices": [{"message": {"content": "OK"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
            ).encode("utf-8"),
        ),
    )
    entries = brain.probe_items_for_secret("DEEPSEEK_PAID_API_KEY", quick_verify=True)
    assert len(entries) == 1
    assert entries[0].item_id == "deepseek/deepseek-flash"
    assert entries[0].status == ProbeStatus.OK
    assert brain.get_model("deepseek/deepseek-flash") is not None
    brain.close()

    # Invalid key: discovery returns empty -> transient fallback probes and surfaces HTTP 401 without polluting DB
    repo_bad = create_brain_repository(sqlite_path=tmp_path / "probe_ds_bad.db")
    brain_bad = AIWebsearchBrain.for_dashboard(repo_bad, BrainSecrets())
    brain_bad.set_secret("DEEPSEEK_PAID_API_KEY", "sk-ds-invalid")
    monkeypatch.setattr(
        "ai_brain.discovery.safe_http_request",
        lambda _m, url, **_kw: (401, url, "application/json", b'{"error": "unauthorized"}'),
    )
    monkeypatch.setattr(
        "ai_brain.llm_runner.safe_http_request",
        lambda _m, url, **_kw: (401, url, "application/json", b'{"error": "unauthorized"}'),
    )
    bad_entries = brain_bad.probe_items_for_secret("DEEPSEEK_PAID_API_KEY", quick_verify=True)
    assert len(bad_entries) == 1
    assert bad_entries[0].status == ProbeStatus.ERROR
    assert "401" in bad_entries[0].details
    assert brain_bad.get_model("deepseek/deepseek-flash") is None
    brain_bad.close()


def test_storage_migration_removes_cerebras_mistral_and_keeps_openrouter(tmp_path: Path) -> None:
    db_file = tmp_path / "migrate_providers.db"
    repo = create_brain_repository(sqlite_path=db_file)
    repo.upsert_encrypted_secret("CEREBRAS_API_KEY", "enc_v2:dummy1")
    repo.upsert_encrypted_secret("MISTRAL_API_KEY", "enc_v2:dummy2")
    repo.upsert_model(
        AIModelSpec(
            id="cerebras/llama-3.3-70b",
            name="Cerebras Llama",
            provider=ModelProvider.OPENAI_COMPATIBLE,
            model_id="llama-3.3-70b",
            api_key_env="CEREBRAS_API_KEY",
            base_url="https://api.cerebras.ai/v1",
        )
    )
    repo.upsert_model(
        AIModelSpec(
            id="mistral/mistral-large",
            name="Mistral Direct",
            provider=ModelProvider.OPENAI_COMPATIBLE,
            model_id="mistral-large-latest",
            api_key_env="MISTRAL_API_KEY",
            base_url="https://api.mistral.ai/v1",
        )
    )
    repo.upsert_model(
        AIModelSpec(
            id="or/mistralai/mistral-small-free",
            name="OpenRouter Mistral Free",
            provider=ModelProvider.OPENAI_COMPATIBLE,
            model_id="mistralai/mistral-small:free",
            api_key_env="OPENROUTER_API_KEY",
            base_url="https://openrouter.ai/api/v1",
        )
    )
    repo.set_meta("providers_deepseek_v1", "0")
    repo.close()

    migrated = create_brain_repository(sqlite_path=db_file)
    ts = migrated.list_secret_timestamps()
    assert "CEREBRAS_API_KEY" not in ts
    assert "MISTRAL_API_KEY" not in ts
    assert migrated.get_model("cerebras/llama-3.3-70b") is None
    assert migrated.get_model("mistral/mistral-large") is None
    assert migrated.get_model("or/mistralai/mistral-small-free") is not None
    assert migrated.get_meta("providers_deepseek_v1") == "1"
    migrated.close()


def test_deepseek_peak_offpeak_cache_hit_and_variant_slugs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ai_brain.capability import estimate_model_capability
    from ai_brain.llm_runner import (
        UnifiedLLMRunner,
        pop_usage_snapshot,
        record_llm_usage,
        reset_usage_accumulator,
    )
    from ai_brain.pricing import (
        is_deepseek_peak_utc,
        is_direct_deepseek_model,
        resolve_deepseek_cache_hit_cost_per_1m,
        resolve_model_token_costs,
    )

    # Peak windows: Mon-Fri 01:00-04:00 & 06:00-10:00 UTC
    peak_samples = (
        datetime.datetime(2026, 12, 21, 1, 0, tzinfo=datetime.UTC),
        datetime.datetime(2026, 12, 21, 3, 59, tzinfo=datetime.UTC),
        datetime.datetime(2026, 12, 25, 6, 0, tzinfo=datetime.UTC),
        datetime.datetime(2026, 12, 25, 9, 59, tzinfo=datetime.UTC),
    )
    offpeak_samples = (
        datetime.datetime(2026, 12, 21, 0, 59, tzinfo=datetime.UTC),
        datetime.datetime(2026, 12, 21, 4, 0, tzinfo=datetime.UTC),
        datetime.datetime(2026, 12, 21, 5, 59, tzinfo=datetime.UTC),
        datetime.datetime(2026, 12, 21, 10, 0, tzinfo=datetime.UTC),
        datetime.datetime(2026, 12, 21, 20, 0, tzinfo=datetime.UTC),
        datetime.datetime(2026, 12, 19, 2, 0, tzinfo=datetime.UTC),
        datetime.datetime(2026, 12, 20, 8, 0, tzinfo=datetime.UTC),
    )
    assert all(is_deepseek_peak_utc(ts) for ts in peak_samples)
    assert all(not is_deepseek_peak_utc(ts) for ts in offpeak_samples)

    peak_ts = peak_samples[0]
    offpeak_ts = offpeak_samples[4]

    def _ds_spec(mid: str) -> AIModelSpec:
        return AIModelSpec(
            id=f"deepseek/{mid}",
            name=f"DeepSeek: {mid}",
            provider=ModelProvider.OPENAI_COMPATIBLE,
            model_id=mid,
            tier_hint=BrainTier.PAID,
            is_free=False,
            api_key_env="DEEPSEEK_PAID_API_KEY",
            paid_api_key_env="DEEPSEEK_PAID_API_KEY",
            base_url="https://api.deepseek.com/v1",
        )

    for flash_mid in ("deepseek-v4.1-flash", "deepseek-v4.1-flash-1214", "deepseek-v4"):
        spec = _ds_spec(flash_mid)
        assert resolve_model_token_costs(spec, at_utc=peak_ts) == (0.30, 1.20)
        assert resolve_model_token_costs(spec, at_utc=offpeak_ts) == (0.15, 0.60)
        assert estimate_model_capability(spec) == 88.5

    for pro_mid in ("deepseek-v4.1-pro", "deepseek-pro"):
        spec = _ds_spec(pro_mid)
        assert resolve_model_token_costs(spec, at_utc=peak_ts) == (1.32, 3.96)
        assert resolve_model_token_costs(spec, at_utc=offpeak_ts) == (0.66, 1.98)
        assert estimate_model_capability(spec) == 93.5

    or_ds = AIModelSpec(
        id="or/deepseek/deepseek-r1",
        name="OpenRouter DeepSeek R1",
        provider=ModelProvider.OPENAI_COMPATIBLE,
        model_id="deepseek/deepseek-r1",
        tier_hint=BrainTier.PAID,
        is_free=False,
        api_key_env="OPENROUTER_API_KEY",
        paid_api_key_env="OPENROUTER_PAID_API_KEY",
        base_url="https://openrouter.ai/api/v1",
    )
    assert is_direct_deepseek_model(or_ds) is False
    assert resolve_deepseek_cache_hit_cost_per_1m(or_ds, at_utc=peak_ts) is None
    assert resolve_model_token_costs(or_ds, at_utc=peak_ts) == (0.55, 2.19)
    assert resolve_model_token_costs(or_ds, at_utc=offpeak_ts) == (0.55, 2.19)

    ds_flash = _ds_spec("deepseek-flash")
    assert resolve_deepseek_cache_hit_cost_per_1m(ds_flash, at_utc=peak_ts) == 0.006
    assert resolve_deepseek_cache_hit_cost_per_1m(ds_flash, at_utc=offpeak_ts) == 0.003

    reset_usage_accumulator()
    record_llm_usage(
        ds_flash,
        input_tokens=1000,
        output_tokens=500,
        cached_input_tokens=800,
        allow_paid=True,
        at_utc=peak_ts,
    )
    snap_peak = pop_usage_snapshot()
    expected_peak = (800 * 0.006 + 200 * 0.30 + 500 * 1.20) / 1_000_000.0
    assert snap_peak.cost_usd == pytest.approx(expected_peak, abs=1e-6)

    reset_usage_accumulator()
    record_llm_usage(
        ds_flash,
        input_tokens=1000,
        output_tokens=500,
        cached_input_tokens=800,
        allow_paid=True,
        at_utc=offpeak_ts,
    )
    snap_offpeak = pop_usage_snapshot()
    assert snap_offpeak.cost_usd == pytest.approx(expected_peak * 0.5, abs=1e-6)

    runner = UnifiedLLMRunner(BrainSecrets(deepseek_paid_api_key="sk-ds-live"))
    usage_payloads = [
        {
            "prompt_tokens": 1000,
            "completion_tokens": 500,
            "prompt_cache_hit_tokens": 800,
            "prompt_cache_miss_tokens": 200,
        },
        {
            "prompt_tokens": 1000,
            "completion_tokens": 500,
            "prompt_tokens_details": {"cached_tokens": 800},
        },
    ]
    recorded_cached: list[int] = []
    orig_record = record_llm_usage

    def _spy_record(model: AIModelSpec, **kwargs: Any) -> None:
        recorded_cached.append(int(kwargs.get("cached_input_tokens", 0)))
        orig_record(model, **kwargs, at_utc=peak_ts)

    monkeypatch.setattr("ai_brain.llm_runner.record_llm_usage", _spy_record)
    call_idx = {"n": 0}

    def _fake_chat_http(method: str, url: str, **_kw: Any) -> tuple[int, str, str, bytes]:
        idx = call_idx["n"]
        call_idx["n"] += 1
        resp = {"choices": [{"message": {"content": "OK"}}], "usage": usage_payloads[idx]}
        return 200, url, "application/json", json.dumps(resp).encode("utf-8")

    monkeypatch.setattr("ai_brain.llm_runner.safe_http_request", _fake_chat_http)
    for _ in range(2):
        reset_usage_accumulator()
        runner.run_text(ds_flash, "Ping", allow_paid=True, strict_paid_key=True)
        snap = pop_usage_snapshot()
        assert snap.cost_usd == pytest.approx(expected_peak, abs=1e-6)
    assert recorded_cached == [800, 800]

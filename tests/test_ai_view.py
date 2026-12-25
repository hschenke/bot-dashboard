"""UI- & AppTest-Tests für das AI-Brain (Sequencing, AI, Tools, Vault, Logs & Navigation)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from ai_brain import (
    AIWebsearchBrain,
    BasicCheckItem,
    BasicCheckReport,
    PipelineSummary,
    create_brain_repository,
)
from src.ai.brain_bridge import create_dashboard_brain
from src.config.settings import AppSettings
from src.domain.enums import AuthRole
from src.ui.views.ai_view import AI_TAB_LABELS, render_ai_view


class _RerunCalled(Exception):
    pass


def test_create_dashboard_brain_bridge_and_apptest_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    assert AI_TAB_LABELS == ("🎯 Sequencing", "🧩 AI", "🔧 Tools", "🔐 Vault", "💰 Verbrauch", "📜 Logs")

    db_file = tmp_path / "ui_brain.db"
    monkeypatch.setenv("BRAIN_SQLITE_PATH", str(db_file))
    settings = AppSettings(brain_sqlite_path=str(db_file))
    brain = create_dashboard_brain(settings)
    assert len(brain.list_models()) >= 7
    assert len(brain.list_tools()) >= 15
    brain.close()

    def _app() -> None:
        import os

        from src.config.settings import AppSettings
        from src.domain.enums import AuthRole
        from src.ui.views.ai_view import render_ai_view

        app_settings = AppSettings(brain_sqlite_path=os.environ["BRAIN_SQLITE_PATH"])
        render_ai_view(app_settings, role=AuthRole.ADMIN)

    at = AppTest.from_function(_app).run(timeout=15)
    assert not at.exception

    headers = [h.value for h in at.header]
    assert "🧠 AI-Brain" in headers

    # Bild 1: Top-Status-Caption & 3er KPI-Block (AI-Modelle, Tools, Letzter Testlauf) komplett entfernt
    top_metric_labels = [m.label for m in at.metric]
    assert "AI-Modelle" not in top_metric_labels
    assert "Tools" not in top_metric_labels
    assert "Letzter Testlauf" not in top_metric_labels
    assert not any("Speicher-Backend" in c.value for c in at.caption)
    assert not any("Paid Frontier:" in c.value for c in at.caption)
    assert not any("Basic-Check:" in c.value for c in at.caption)

    # 1 vereinter Ablauf-Button statt 4 Einzelbuttons; Clean Previews & Retry Excluded entfernt
    btn_labels = [b.label for b in at.button]
    assert "🚀 Sync & Optimize" in btn_labels
    assert "🔎 Discover" not in btn_labels
    assert "🚀 Benchmark & Optimize" not in btn_labels
    assert "🧹 Prune Failing" not in btn_labels
    assert "🔓 Unblock Tools" not in btn_labels
    assert not any("Clean Previews" in lbl for lbl in btn_labels)
    assert not any("Retry Excluded" in lbl for lbl in btn_labels)

    pipeline_btn = next(b for b in at.button if b.label == "🚀 Sync & Optimize")
    assert "ai_top_btn_pipeline" in pipeline_btn.proto.id
    assert pipeline_btn.proto.type == "secondary"

    # Ablauf-Optionen im eingeklappten Expander: 5 Schritte (inkl. Basic Test), Kontingent-Checkbox entfernt (immer aktiv), Max. Kosten pro Abfrage ($)
    options_exp = next(e for e in at.expander if "Ablauf-Optionen" in e.label)
    assert options_exp.proto.expanded is False
    exp_cb_labels = [c.label for c in options_exp.checkbox]
    assert not any("Preview" in lbl for lbl in exp_cb_labels)
    assert "🔎 Discover" in exp_cb_labels
    assert "🚀 Benchmark" in exp_cb_labels
    assert "🔓 Unblock" in exp_cb_labels
    assert "🧹 Prune Failing" in exp_cb_labels
    assert "🧪 Basic Test" in exp_cb_labels
    assert not any(c.key == "ai_opt_include_quota_tools" for c in options_exp.checkbox)
    free_sync_cb = next(c for c in options_exp.checkbox if c.key == "ai_opt_free_only_sync")
    assert free_sync_cb.value is False
    max_cost_inp = next(n for n in options_exp.number_input if n.key == "ai_opt_max_cost_per_query")
    assert abs(float(max_cost_inp.value) - 0.025) < 1e-6
    assert not any("Ausgeschlossene Modelle erneut prüfen" in c.label for c in at.checkbox)

    # 6 zustandslose Tabs (0-ms Client-Wechsel, F5-Persistenz via `?tab=...`): Sequencing (0), AI (1), Tools (2), Vault (3), Verbrauch (4), Logs (5)
    assert len(at.tabs) == 6
    ai_tc = at.get("tab_container")[0]
    assert ai_tc.proto.tab_container.id == ""
    assert ai_tc.proto.tab_container.query_param_key == ""
    assert "ai_brain_tabs" in ai_tc.proto.id

    # Tab 0 (Sequencing): Default Fallback Expander (keine separaten Video/Audio/Image-Expander mehr)
    assert [e.label for e in at.tabs[0].expander] == ["⚙️ Default Fallback"]
    fallback_exp = at.tabs[0].expander[0]
    assert fallback_exp.proto.expanded is True
    fallback_html = "\n".join(m.value for m in fallback_exp.markdown)
    assert "🌱 Free" in fallback_html
    assert "💰 Paid" in fallback_html
    assert "ai-seq-grid" in fallback_html

    # Tab 1 (AI) & Tab 2 (Tools): ohne Tier-/Latenz-/ID-Spalten, mit USD-Kosten/Abfrage & Einzel-Test-Button
    assert not any("0%-Standard" in c.value for c in at.tabs[1].caption)
    models_df = at.tabs[1].dataframe[0].value
    tools_df = at.tabs[2].dataframe[0].value
    assert "Tier" not in models_df.columns
    assert "Latenz (ms)" not in models_df.columns
    assert "Kosten (~$/1M)" not in models_df.columns
    assert "Kosten/Abfrage" in models_df.columns
    assert "Budget" in models_df.columns
    assert any("🌱 Free / 💰 Paid" in str(val) for val in models_df["Budget"])
    assert any(abs(float(val) - 0.012) < 1e-6 for val in models_df["Kosten/Abfrage"])
    assert "ID" not in tools_df.columns
    assert "Latenz (ms)" not in tools_df.columns
    assert "Score" in tools_df.columns
    assert "Kontingent / Kosten" in tools_df.columns
    tool_sel = next(s for s in at.tabs[2].selectbox if s.key == "ai_tool_quick_sel")
    assert "searxng_public" in list(tool_sel.options)
    assert "gemini_google_maps" in list(tool_sel.options)
    assert "brave_search" not in list(tool_sel.options)
    assert any("5000/5000/Mo" in str(val) for val in tools_df["Kontingent / Kosten"])
    assert any(b.key == "ai_tool_probe_btn" and b.label == "🧪 Testen" for b in at.tabs[2].button)

    for non_vault_idx in (0, 1, 2, 4, 5):
        assert not any("Missing Key" in b.label for b in at.tabs[non_vault_idx].button)

    # Manuelles Modell-Anlage-Formular im AI-Tab entfernt (Discovery + Schnellsteuerung bleiben aktiv)
    assert len(at.tabs[1].text_input) == 0
    assert not any("Neues AI-Modell" in e.label for e in at.tabs[1].expander)

    # Tab 3 (Vault): kompakt ohne Modell-Auflistungen, mit Free/Paid/Tool-Keys & 1 Flotten-Key
    vault_btn_keys = [b.key for b in at.tabs[3].button]
    assert "ai_vault_row_btn_GEMINI_FREE_API_KEY" in vault_btn_keys
    assert "ai_vault_row_btn_GEMINI_PAID_API_KEY" in vault_btn_keys
    assert "ai_vault_row_btn_GEMINI_API_KEY" not in vault_btn_keys
    assert "ai_vault_row_btn_GROQ_API_KEY" in vault_btn_keys
    assert "ai_vault_row_btn_GROQ_PAID_API_KEY" in vault_btn_keys
    assert "ai_vault_row_btn_DEEPSEEK_PAID_API_KEY" in vault_btn_keys
    assert "ai_vault_row_btn_CEREBRAS_API_KEY" not in vault_btn_keys
    assert "ai_vault_row_btn_MISTRAL_API_KEY" not in vault_btn_keys
    assert "ai_vault_row_btn_TAVILY_API_KEY" in vault_btn_keys
    assert "ai_vault_row_btn_BRAVE_SEARCH_API_KEY" not in vault_btn_keys
    assert "ai_vault_row_btn_SERPER_API_KEY" in vault_btn_keys
    assert "ai_vault_row_btn_BROWSERBASE_API_KEY" in vault_btn_keys
    assert "ai_fleet_issue_btn" in vault_btn_keys
    assert any(b.label == "🔒 Secret sicher speichern / ersetzen" for b in at.tabs[3].button)
    vault_captions = [c.value for c in at.tabs[3].caption]
    assert not any("Model:" in cap for cap in vault_captions)
    assert any(cap == "Nicht gesetzt" for cap in vault_captions)
    vault_texts = [s.value for s in at.tabs[3].subheader] + vault_captions + [m.value for m in at.tabs[3].markdown]
    assert not any(name in txt for txt in vault_texts for name in ("News-Bot", "Research-Bot", "Alert-Bot", "alle 3 Apps"))

    # Tab 5 (Logs): generische Info-Texte ohne Check-Tab-Verweis und ohne feste 3-App-Namen
    logs_texts = [c.value for c in at.tabs[5].caption] + [i.value for i in at.tabs[5].info]
    assert not any(name in txt for txt in logs_texts for name in ("News-Bot", "Research-Bot", "Alert-Bot", "🧪 Check"))

    # Read-Only Nutzer sieht deaktivierte Buttons
    def _app_ro() -> None:
        import os

        from src.config.settings import AppSettings
        from src.domain.enums import AuthRole
        from src.ui.views.ai_view import render_ai_view

        app_settings = AppSettings(brain_sqlite_path=os.environ["BRAIN_SQLITE_PATH"])
        render_ai_view(app_settings, role=AuthRole.READONLY)

    at_ro = AppTest.from_function(_app_ro).run(timeout=15)
    assert not at_ro.exception
    assert any(b.disabled for b in at_ro.button)


def test_ai_brain_unified_pipeline_button_runs_overlay_outside_columns(tmp_path: Path) -> None:
    from ai_brain import BenchmarkReport, DiscoverySummary, UnblockSummary

    repo = create_brain_repository(sqlite_path=tmp_path / "pipe_ui.db")
    brain = AIWebsearchBrain.for_dashboard(repo)
    fake_bench = BenchmarkReport(
        run_id="run999",
        started_at="2026-11-19T10:00:00+00:00",
        finished_at="2026-11-19T10:00:03+00:00",
        test_query="Python",
        test_url="https://example.org",
        healthy_tools_count=10,
        healthy_models_count=3,
    )
    fake_basic = BasicCheckReport(
        checked_at="2026-11-19T10:00:04+00:00",
        include_paid=False,
        items=[
            BasicCheckItem(check_id="free_search", label="Search (Free · Fast)", scope="free", passed=True),
            BasicCheckItem(check_id="free_ask", label="Ask E2E (Free · Standard)", scope="free", passed=True),
        ],
        passed_count=2,
        failed_count=0,
        skipped_count=0,
        total_cost_usd=0.0,
    )
    brain.run_full_pipeline = MagicMock(  # type: ignore[method-assign]
        return_value=PipelineSummary(
            executed_steps=("discover", "benchmark", "unblock", "prune", "basic_check"),
            discovery=DiscoverySummary(added_models=["m1"], checked_sources=["builtins"]),
            benchmark=fake_bench,
            unblock=UnblockSummary(checked_blocked=["ddg"], unblocked_ids=["ddg"]),
            basic_check=fake_basic,
        )
    )

    col_depth = {"current": 0}
    spinner_depths: list[int] = []
    session_state: dict[str, Any] = {}

    class _TrackedCol:
        def __enter__(self) -> _TrackedCol:
            col_depth["current"] += 1
            return self

        def __exit__(self, *args: object) -> bool:
            col_depth["current"] -= 1
            return False

    class _TrackedSpinner:
        def __enter__(self) -> _TrackedSpinner:
            spinner_depths.append(col_depth["current"])
            return self

        def __exit__(self, *args: object) -> bool:
            return False

    settings = AppSettings(brain_sqlite_path=str(tmp_path / "pipe_ui.db"))
    with (
        patch("src.ui.views.ai_view.create_dashboard_brain", return_value=brain),
        patch("streamlit.session_state", session_state),
        patch("streamlit.columns", side_effect=lambda spec, **kw: [_TrackedCol() for _ in range(spec if isinstance(spec, int) else len(spec))]),
        patch("streamlit.spinner", return_value=_TrackedSpinner()),
        patch("streamlit.button", side_effect=lambda label, **kw: label == "🚀 Sync & Optimize"),
        patch("streamlit.rerun", side_effect=_RerunCalled),
        pytest.raises(_RerunCalled),
    ):
        render_ai_view(settings, role=AuthRole.ADMIN)

    brain.run_full_pipeline.assert_called_once()
    assert brain.run_full_pipeline.call_args.kwargs["run_basic_check"] is True
    assert brain.run_full_pipeline.call_args.kwargs["include_quota_tools"] is True
    assert abs(brain.run_full_pipeline.call_args.kwargs["max_cost_per_query_usd"] - 0.025) < 1e-6
    assert spinner_depths == [0]
    assert session_state["ai_brain_feedback"]["level"] == "success"
    assert "run999" in session_state["ai_brain_feedback"]["message"]
    assert "Basic Check (Free): 2/2 OK" in session_state["ai_brain_feedback"]["message"]


def test_ai_brain_sequences_auto_managed_with_expandable_overflow_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    db_file = tmp_path / "ui_seq_auto.db"
    monkeypatch.setenv("BRAIN_SQLITE_PATH", str(db_file))

    def _app() -> None:
        from src.config.settings import load_app_settings
        from src.domain.enums import AuthRole
        from src.ui.views.ai_view import render_ai_view

        render_ai_view(load_app_settings(allow_sibling_env_fallback=False), role=AuthRole.ADMIN)

    at = AppTest.from_function(_app).run()
    assert not at.exception

    # Manueller Sequenz-Editor existiert nicht mehr (vollautomatisch durch AI-Brain verwaltet)
    assert len(at.tabs[0].text_input) == 0
    assert not any("Sequenz speichern" in b.label for b in at.tabs[0].button)

    # Hinter dem aufklappbaren +N-Badge liegen alle weiteren Fallback-Modelle & Such-Tools direkt im HTML-Details-Element
    seq_html = "\n".join(m.value for m in at.tabs[0].markdown)
    assert '<details class="ai-seq-more">' in seq_html
    assert "ai-seq-more-list" in seq_html
    assert '<details class="ai-seq-inline">' in seq_html
    assert "#5 " in seq_html
    assert "gemini-3.6-flash" in seq_html
    assert "gemini-4-neon" in seq_html
    assert "gemini-4-argon" not in seq_html
    assert "gemini-4-carbon" not in seq_html


def test_ai_vault_tab_secret_dialog_and_three_app_token_management(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_brain import BrainAuthError, ProbeStatus
    from ai_brain.models import BrainFetchedPage
    from streamlit.testing.v1 import AppTest

    db_file = tmp_path / "ui_vault_flow.db"
    monkeypatch.setenv("BRAIN_SQLITE_PATH", str(db_file))
    monkeypatch.delenv("BROWSERBASE_API_KEY", raising=False)
    monkeypatch.setattr(
        "ai_brain.benchmark.execute_extractor_tool",
        lambda tool, url, secrets=None: BrainFetchedPage(
            url=url, title="Python", text_content="Python Inhalt " * 12, extractor_used=tool.id, latency_ms=80
        ),
    )

    def _app() -> None:
        import os

        from src.config.settings import AppSettings
        from src.domain.enums import AuthRole
        from src.ui.views.ai_view import render_ai_view

        render_ai_view(AppSettings(brain_sqlite_path=os.environ["BRAIN_SQLITE_PATH"]), role=AuthRole.ADMIN)

    at = AppTest.from_function(_app).run()
    assert not at.exception
    tab_id_before = at.get("tab_container")[0].proto.id

    # 1. Im Vault-Tab (tabs[3]) Missing-Key anklicken -> Dialog öffnet sich, Tab-ID bleibt stabil
    bb_btn = next(b for b in at.tabs[3].button if b.key == "ai_vault_row_btn_BROWSERBASE_API_KEY")
    at = bb_btn.click().run()
    assert not at.exception
    assert at.get("tab_container")[0].proto.id == tab_id_before
    assert at.session_state["ai_active_dialog_env"] == "BROWSERBASE_API_KEY"

    dlg_input = next(t for t in at.text_input if "BROWSERBASE_API_KEY" in t.label)
    dlg_input.set_value("bb_live_dialog_key_777")
    save_and_test_btn = next(b for b in at.button if b.label == "🔒 Speichern & testen")
    at = save_and_test_btn.click().run()
    assert not at.exception
    assert "ai_active_dialog_env" not in at.session_state
    assert any("BROWSERBASE_API_KEY" in t.value and "OK" in t.value for t in at.toast)
    assert len(at.success) == 0

    reopened = create_dashboard_brain(AppSettings(brain_sqlite_path=str(db_file)))
    assert reopened._secrets.resolve_key("BROWSERBASE_API_KEY") == "bb_live_dialog_key_777"  # noqa: SLF001
    bb_tool = reopened.get_tool("browserbase_fetch")
    assert bb_tool is not None and bb_tool.last_status == ProbeStatus.OK
    reopened.close()

    # 2. Im Vault-Tab 1 gemeinsamen kompakten AI_BRAIN_KEY erzeugen -> einmalig anzeigen & funktionsfähig
    import ai_brain
    from ai_brain import FLEET_CLIENT_ID

    issue_btn = next(b for b in at.tabs[3].button if b.key == "ai_fleet_issue_btn")
    at = issue_btn.click().run()
    assert not at.exception
    issued_info = at.session_state["ai_vault_issued_fleet_key"]
    issued_conn_key = str(issued_info["connection_key"])
    assert issued_conn_key.startswith("aib_")
    assert len(issued_conn_key) <= 32
    assert any(f'AI_BRAIN_KEY = "{issued_conn_key}"' in c.value for c in at.tabs[3].code)

    with ai_brain.connect(issued_conn_key, sqlite_path=db_file) as bot:
        assert bot.client_app_id == FLEET_CLIENT_ID

    # 3. Sperren über Vault-Button entzieht sofort den Zugriff für alle 3 Apps
    revoke_btn = next(b for b in at.tabs[3].button if b.key == "ai_fleet_revoke_btn")
    at = revoke_btn.click().run()
    assert not at.exception
    with pytest.raises(BrainAuthError):
        ai_brain.connect(issued_conn_key, sqlite_path=db_file)


def test_app_sidebar_has_three_pages_ai_brain_and_divider_before_logout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("BRAIN_SQLITE_PATH", str(tmp_path / "nav_brain.db"))
    monkeypatch.setenv("SQLITE_PATH", ":memory:")
    monkeypatch.setenv("APP_PASSWORD", "SecretAdminPass123!")

    def _app() -> None:
        from unittest.mock import patch

        import streamlit as st
        from src.security.auth import generate_admin_token
        from src.ui.app import run_streamlit_app

        st.session_state["auth_token"] = generate_admin_token("SecretAdminPass123!")
        with patch("src.checks.coordinator.FleetCheckCoordinator.check_all_apps", return_value=[]):
            run_streamlit_app()

    at = AppTest.from_function(_app).run()
    assert not at.exception

    sidebar_labels = [b.label for b in at.sidebar.button]
    assert sidebar_labels == ["Dashboard", "Alerts", "Research", "Turso DB", "AI-Brain", "Abmelden"]
    assert "System & Historie" not in sidebar_labels
    assert "KI-View" not in sidebar_labels
    assert [b.proto.icon for b in at.sidebar.button] == ["📡", "🔔", "🔬", "🗄️", "🧠", "🚪"]
    assert at.sidebar.button[0].proto.type == "primary"
    # Trennlinie (st.divider) unterhalb von AI-Brain vor Abmelden vorhanden
    assert len(at.sidebar.divider) == 1

    ai_nav_btn = next(b for b in at.sidebar.button if b.label == "AI-Brain")
    at = ai_nav_btn.click().run()
    assert not at.exception
    assert "🧠 AI-Brain" in [h.value for h in at.header]
    active_ai_btn = next(b for b in at.sidebar.button if b.label == "AI-Brain")
    assert active_ai_btn.proto.type == "primary"


def test_no_deprecated_use_container_width_and_modern_ui_css() -> None:
    from src.ui.styles import _STATIC_CSS

    src_root = Path(__file__).resolve().parent.parent / "src"
    offenders = [
        str(p)
        for p in src_root.rglob("*.py")
        if "use_container_width" in p.read_text(encoding="utf-8")
    ]
    assert offenders == []
    assert ".st-key-ai_kpi_row" not in _STATIC_CSS
    assert "st-key-dismissible_alert_" in _STATIC_CSS


def test_ai_ui_cache_prevents_redundant_loads_and_invalidates_on_write(tmp_path: Path) -> None:
    from src.ui.views.ai_task_overlay import invalidate_ai_ui_cache, load_cached_ui_state

    repo = create_brain_repository(sqlite_path=tmp_path / "cache_ui.db")
    brain = AIWebsearchBrain.for_dashboard(repo)
    orig_load = brain.load_ui_state
    mock_load = MagicMock(side_effect=orig_load)
    brain.load_ui_state = mock_load  # type: ignore[method-assign]

    session_state: dict[str, Any] = {}
    with patch("streamlit.session_state", session_state):
        load_cached_ui_state(brain)
        load_cached_ui_state(brain)
        assert mock_load.call_count == 1

        invalidate_ai_ui_cache()
        load_cached_ui_state(brain)
        assert mock_load.call_count == 2
    brain.close()


def test_ai_view_quota_reset_and_dismissible_warning_banner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_brain.quotas import record_quota_usage
    from streamlit.testing.v1 import AppTest

    db_file = tmp_path / "bench_basic_check.db"
    monkeypatch.setenv("BRAIN_SQLITE_PATH", str(db_file))
    repo = create_brain_repository(sqlite_path=db_file)
    record_quota_usage(repo, tool_counts={"gemini_google_maps": 25})
    repo.close()

    def _app() -> None:
        import os

        from src.config.settings import AppSettings
        from src.domain.enums import AuthRole
        from src.ui.views.ai_view import render_ai_view

        render_ai_view(AppSettings(brain_sqlite_path=os.environ["BRAIN_SQLITE_PATH"]), role=AuthRole.ADMIN)

    at = AppTest.from_function(_app).run()
    assert not at.exception
    assert len(at.tabs) == 6

    # Keine Top-KPI-Boxen mehr oberhalb der Tabs
    assert not any(m.label in {"AI-Modelle", "Tools", "Letzter Testlauf"} for m in at.metric)

    # Tools-Tab (tabs[2]) zeigt Kontingent & Reset-Button (Bestätigung als Toast)
    tools_df_before = at.tabs[2].dataframe[0].value
    assert any("4975/5000/Mo" in str(v) for v in tools_df_before["Kontingent / Kosten"])
    reset_q_btn = next(b for b in at.tabs[2].button if b.key == "ai_reset_usage_quotas_btn")
    at = reset_q_btn.click().run()
    assert not at.exception
    assert any("Free-Kontingent-Zähler zurückgesetzt" in t.value for t in at.toast)
    tools_df_after = at.tabs[2].dataframe[0].value
    assert any("5000/5000/Mo" in str(v) for v in tools_df_after["Kontingent / Kosten"])

    # Warnungen im AI-Brain sind wegklickbar (✕ Button)
    at.session_state["ai_brain_feedback"] = {"level": "warning", "message": "Test-Warnung zum Wegklicken"}
    at = at.run()
    assert any("Test-Warnung zum Wegklicken" in w.value for w in at.warning)
    dismiss_btn = next(b for b in at.button if b.key == "dismiss_btn_ai_brain_feedback")
    at = dismiss_btn.click().run()
    assert not at.exception
    assert not any("Test-Warnung zum Wegklicken" in w.value for w in at.warning)


def test_ai_vault_shows_gemini_env_redundancy_and_readonly_dialog_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    db_file = tmp_path / "vault_env_hint.db"
    monkeypatch.setenv("BRAIN_SQLITE_PATH", str(db_file))
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyLegacyEnvKey")
    with create_dashboard_brain(AppSettings(brain_sqlite_path=str(db_file))) as b:
        b.set_secret("GEMINI_FREE_API_KEY", "AIzaSyVaultFreeKey")

    def _app() -> None:
        from src.config.settings import load_app_settings
        from src.domain.enums import AuthRole
        from src.ui.views.ai_view import render_ai_view

        render_ai_view(load_app_settings(allow_sibling_env_fallback=False), role=AuthRole.ADMIN)

    at = AppTest.from_function(_app).run()
    assert not at.exception
    assert any("App Settings → Secrets" in i.value for i in at.tabs[3].info)
    # Legacy-Hinweis im Vault ist wegklickbar
    dismiss_legacy = next(b for b in at.tabs[3].button if b.key == "dismiss_btn_vault_legacy_gemini")
    at = dismiss_legacy.click().run()
    assert not at.exception
    assert not any("App Settings → Secrets" in i.value for i in at.tabs[3].info)

    # Klick auf Legacy GEMINI_API_KEY (stammt nur aus ENV/Secrets) zeigt klaren Hinweis statt Dialog-Lösch-Button
    legacy_btn = next(b for b in at.tabs[3].button if b.key == "ai_vault_row_btn_GEMINI_API_KEY")
    at = legacy_btn.click().run()
    assert not at.exception
    assert not any(b.key == "ai_dlg_del_btn_GEMINI_API_KEY" for b in at.button)
    assert any("stammt aktuell aus **Streamlit Secrets" in i.value for i in at.info)


def test_ai_tools_tab_single_tool_probe_button(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_brain.models import BrainFetchedPage, ProbeStatus
    from streamlit.testing.v1 import AppTest

    db_file = tmp_path / "single_probe_ui.db"
    monkeypatch.setenv("BRAIN_SQLITE_PATH", str(db_file))
    with create_dashboard_brain(AppSettings(brain_sqlite_path=str(db_file))) as b:
        b.set_secret("BROWSERBASE_API_KEY", "bb_ui_single_test_key")

    monkeypatch.setattr(
        "ai_brain.benchmark.execute_extractor_tool",
        lambda tool, url, secrets=None: BrainFetchedPage(
            url=url, title="Wiki", text_content="Sauberer Testtext " * 15, extractor_used=tool.id, latency_ms=95
        ),
    )

    def _app() -> None:
        import os

        from src.config.settings import AppSettings
        from src.domain.enums import AuthRole
        from src.ui.views.ai_view import render_ai_view

        render_ai_view(AppSettings(brain_sqlite_path=os.environ["BRAIN_SQLITE_PATH"]), role=AuthRole.ADMIN)

    at = AppTest.from_function(_app).run()
    assert not at.exception
    tool_sel = next(s for s in at.tabs[2].selectbox if s.key == "ai_tool_quick_sel")
    tool_sel.set_value("browserbase_fetch").run()
    probe_btn = next(b for b in at.tabs[2].button if b.key == "ai_tool_probe_btn")
    at = probe_btn.click().run()
    assert not at.exception
    assert any("browserbase_fetch" in t.value and "OK" in t.value for t in at.toast)

    reopened = create_dashboard_brain(AppSettings(brain_sqlite_path=str(db_file)))
    bb = reopened.get_tool("browserbase_fetch")
    assert bb is not None and bb.last_status == ProbeStatus.OK
    assert reopened.load_usage_quotas()["tools"]["browserbase_fetch"]["used"] == 1
    reopened.close()


def test_ai_logs_tab_renders_paid_usage_90d_retention_and_no_clear_button(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import datetime

    from ai_brain import BrainAccessLogEntry
    from streamlit.testing.v1 import AppTest

    db_file = tmp_path / "logs_tab_ui.db"
    monkeypatch.setenv("BRAIN_SQLITE_PATH", str(db_file))
    now_utc = datetime.datetime.now(datetime.UTC)
    recent_1 = (now_utc - datetime.timedelta(minutes=5)).isoformat(timespec="seconds")
    recent_2 = (now_utc - datetime.timedelta(minutes=2)).isoformat(timespec="seconds")
    expired_95d = (now_utc - datetime.timedelta(days=95)).isoformat(timespec="seconds")

    repo = create_brain_repository(sqlite_path=db_file)
    # 95 Tage alter Eintrag wird beim Schreiben/Laden automatisch entfernt
    repo.append_access_log(
        BrainAccessLogEntry(
            id="log_old_95d",
            created_at=expired_95d,
            caller_app="Old-Bot",
            environment="GitHub Actions",
            action="search",
            tier="fast",
            budget_mode="free",
            status="Success",
            latency_ms=100,
        )
    )
    repo.append_access_log(
        BrainAccessLogEntry(
            id="log_1",
            created_at=recent_1,
            caller_app="Alert-Bot",
            environment="GitHub Actions · check_alerts",
            action="search",
            tier="fast",
            budget_mode="free",
            status="Success",
            latency_ms=180,
            tools_used=["yahoo_search"],
            result_count=4,
            summary="4 Treffer · Goldpreis EUR",
        )
    )
    repo.append_access_log(
        BrainAccessLogEntry(
            id="log_2",
            created_at=recent_2,
            caller_app="Research-Bot",
            environment="Streamlit Cloud",
            action="ask",
            tier="deep",
            budget_mode="paid",
            status="Success",
            latency_ms=920,
            model_used="gemini-4-neon",
            input_tokens=1200,
            output_tokens=600,
            estimated_cost_usd=0.0126,
            summary="6 Quellen · Deep Analyse",
        )
    )
    repo.close()

    def _app() -> None:
        import os

        from src.config.settings import AppSettings
        from src.domain.enums import AuthRole
        from src.ui.views.ai_view import render_ai_view

        render_ai_view(AppSettings(brain_sqlite_path=os.environ["BRAIN_SQLITE_PATH"]), role=AuthRole.ADMIN)

    at = AppTest.from_function(_app).run()
    assert not at.exception

    logs_tab = at.tabs[5]
    assert any("AI-Brain Zugriffs-Logs" in s.value for s in logs_tab.subheader)
    assert any("90 Tage" in s.proto.help for s in logs_tab.subheader)
    log_metrics = {m.label: m.value for m in logs_tab.metric}
    assert log_metrics["Zugriffe"] == "2"
    assert log_metrics["Success-Rate"] == "100%"
    assert "1 · $0.013" in log_metrics["Paid-Calls"]
    assert log_metrics["Letzter Zugriff"].startswith("Research-Bot · ")

    logs_df = logs_tab.dataframe[0].value
    assert list(logs_df["Wer"]) == ["Research-Bot", "Alert-Bot"]
    assert "Old-Bot" not in list(logs_df["Wer"])
    assert "Verbrauch" in list(logs_df.columns)
    assert "$0.013 · 1.8k Tok" in list(logs_df["Verbrauch"])
    assert "$0" in list(logs_df["Verbrauch"])

    # Der manuelle Button 'Leeren' ist komplett entfernt (ersetzt durch 90-Tage-Automatismus)
    assert not any(b.key == "ai_logs_clear_btn" for b in logs_tab.button)
    assert any(b.key == "ai_logs_refresh_btn" for b in logs_tab.button)


def test_ai_view_v024_models_filter_single_probe_and_paid_sequences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from ai_brain import ProbeStatus
    from src.ui.styles import _STATIC_CSS
    from streamlit.testing.v1 import AppTest

    db_file = tmp_path / "ai_view_v024.db"
    monkeypatch.setenv("BRAIN_SQLITE_PATH", str(db_file))
    with create_dashboard_brain(AppSettings(brain_sqlite_path=str(db_file))) as b:
        b.set_secret("GEMINI_FREE_API_KEY", "AIzaSyFreeUiKey123")
        b.set_secret("GEMINI_PAID_API_KEY", "AIzaSyPaidUiKey123")

    class _FakeUiGenAI:
        def __init__(self, **_kw: object) -> None:
            self.interactions = SimpleNamespace(
                create=lambda **_ckw: SimpleNamespace(status="completed", output_text="OK", steps=[])
            )
            self.models = SimpleNamespace(list=lambda: [])

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _FakeUiGenAI)

    def _app() -> None:
        import os

        from src.config.settings import AppSettings
        from src.domain.enums import AuthRole
        from src.ui.views.ai_view import render_ai_view

        render_ai_view(AppSettings(brain_sqlite_path=os.environ["BRAIN_SQLITE_PATH"]), role=AuthRole.ADMIN)

    at = AppTest.from_function(_app).run()
    assert not at.exception
    assert len(at.tabs) == 6

    # 1. Sequencing-Tab zeigt hybride Slot 1 + Slot 2 + Merge-Karten & Video/Audio/Image-Expander
    seq_markdowns = "\n".join(m.value for m in at.tabs[0].markdown)
    assert "ai-seq-grid" in seq_markdowns
    assert "ai-seq-box--paid" in seq_markdowns
    assert "ai-seq-merge-bar" in seq_markdowns
    assert "Slot 1" in seq_markdowns
    assert "Slot 2" in seq_markdowns
    assert "🔀 Merge:" in seq_markdowns
    assert "/Abfrage" in seq_markdowns
    assert "¢/Abfrage" not in seq_markdowns
    assert "/1M" not in seq_markdowns
    assert "gemini-4-neon" in seq_markdowns
    assert '<details class="ai-seq-more">' in seq_markdowns
    assert len(at.tabs[0].text_input) == 0

    # 2. AI-Tab zeigt alle 9 Werkskatalog-Modelle (<= $0.025/Abfrage) inkl. Power, P/L, Kosten/Abfrage
    all_models_df = at.tabs[1].dataframe[0].value
    assert len(all_models_df) == 9
    assert "Power" in list(all_models_df.columns)
    assert "P/L" in list(all_models_df.columns)
    assert "Kosten/Abfrage" in list(all_models_df.columns)
    assert "Tier" not in list(all_models_df.columns)
    assert "Latenz (ms)" not in list(all_models_df.columns)
    budget_radio = next(r for r in at.tabs[1].radio if r.key == "ai_models_budget_filter")
    at = budget_radio.set_value("💰 Paid").run()
    assert not at.exception
    paid_df = at.tabs[1].dataframe[0].value
    assert len(paid_df) == 1
    assert set(paid_df["Name"]) == {"Gemini 4 Neon"}

    # Einzel-Test für Paid-Modell gemini-4-neon (Routine-Erfolg als Toast-Popup)
    model_sel = next(s for s in at.tabs[1].selectbox if s.key == "ai_model_quick_sel")
    at = model_sel.set_value("gemini-4-neon").run()
    probe_btn = next(b for b in at.tabs[1].button if b.key == "ai_model_probe_btn")
    at = probe_btn.click().run()
    assert not at.exception
    assert any("gemini-4-neon" in t.value and "OK" in t.value for t in at.toast)

    reopened = create_dashboard_brain(AppSettings(brain_sqlite_path=str(db_file)))
    neon = reopened.get_model("gemini-4-neon")
    assert neon is not None and neon.last_status == ProbeStatus.OK
    reopened.close()

    # 3. Mobile-First, Streamlit-Header-Clearance & Dismissible-Alert-CSS-Selektoren sind verankert
    for css_hook in (
        "ai_opt_steps_row",
        "ai_logs_kpi_row",
        "ai_model_actions",
        "ai_tool_actions",
        "ai_vault_list_",
        "dismissible_alert_",
        ".ai-seq-grid",
        "details.ai-seq-more",
        "text-overflow: clip",
        "stMainBlockContainer",
        "calc(3.75rem + 0.9rem)",
        "safe-area-inset-top",
        ".st-key-auth_login_gate",
    ):
        assert css_hook in _STATIC_CSS


def test_v028_f5_persistence_prominent_dismissible_sync_banner_and_css_overlap_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_brain import AIModelSpec, BrainTier, ModelProvider, ProbeStatus
    from src.ui.styles import _STATIC_CSS
    from src.ui.views.ai_models_tab import format_model_status_badge
    from streamlit.testing.v1 import AppTest

    # 1. CSS-Fix gegen Überschneidung im Vault & Beschnitt in mehrzeiligen Alerts
    assert '[class*="st-key-ai_vault_list_"] [data-testid="stCaptionContainer"]' in _STATIC_CSS
    assert 'div[data-testid="stAlert"] [data-testid="stMarkdownContainer"]' in _STATIC_CSS

    # 2. Hybrid-Status-Badge für Free 503 + Paid OK
    hybrid_503_paid_ok = AIModelSpec(
        id="gemini-4-hydrogen",
        name="Gemini 4 Hydrogen",
        provider=ModelProvider.GOOGLE_GEMINI,
        model_id="gemini-4-hydrogen",
        tier_hint=BrainTier.FREE,
        is_free=True,
        paid_api_key_env="GEMINI_PAID_API_KEY",
        last_status=ProbeStatus.ERROR,
        last_error="Error code: 503 - high demand service_unavailable",
        paid_status=ProbeStatus.OK,
    )
    assert format_model_status_badge(hybrid_503_paid_ok) == "🟡 Free 503 · 🟢 Paid OK"
    hybrid_503_only = hybrid_503_paid_ok.model_copy(update={"paid_status": ProbeStatus.UNTESTED})
    assert format_model_status_badge(hybrid_503_only) == "🟡 Free 503"

    # 3. F5-Refresh-Persistenz: URL-Query-Params halten Seite (`?page=ai`) & AI-Tab (`?ai_brain_tabs=🔐 Vault`)
    monkeypatch.setenv("BRAIN_SQLITE_PATH", str(tmp_path / "f5_nav.db"))
    monkeypatch.setenv("SQLITE_PATH", ":memory:")
    monkeypatch.setenv("APP_PASSWORD", "SecretAdminPass123!")

    def _full_app() -> None:
        from unittest.mock import patch

        import streamlit as st
        from src.security.auth import generate_admin_token
        from src.ui.app import run_streamlit_app

        st.session_state["auth_token"] = generate_admin_token("SecretAdminPass123!")
        with patch("src.checks.coordinator.FleetCheckCoordinator.check_all_apps", return_value=[]):
            run_streamlit_app()

    # Erstes Laden -> Klick auf AI-Brain schreibt `?page=ai`
    at = AppTest.from_function(_full_app).run()
    assert not at.exception
    ai_nav_btn = next(b for b in at.sidebar.button if b.label == "AI-Brain")
    at = ai_nav_btn.click().run()
    assert not at.exception
    assert at.query_params["page"] == "ai"

    # Simulierter F5-Refresh (frischer AppTest ohne session_state, nur URL-Query-Params aus dem Browser)
    at_f5_ai = AppTest.from_function(_full_app)
    at_f5_ai.query_params["page"] = "ai"
    at_f5_ai.query_params["ai_brain_tabs"] = "🔐 Vault"
    at_f5_ai = at_f5_ai.run()
    assert not at_f5_ai.exception
    assert "🧠 AI-Brain" in [h.value for h in at_f5_ai.header]
    assert at_f5_ai.get("tab_container")[0].proto.tab_container.default_tab_index == 3

    at_f5_db = AppTest.from_function(_full_app)
    at_f5_db.query_params["page"] = "db"
    at_f5_db = at_f5_db.run()
    assert not at_f5_db.exception
    assert any("Turso DB" in h.value for h in at_f5_db.header)

    # 4. Sync & Optimize Ergebnis (persistent=True) bleibt als großes, wegklickbares Banner sichtbar (kein Toast)
    at_f5_ai.session_state["ai_brain_feedback"] = {
        "level": "success",
        "message": "**🚀 Sync & Optimize abgeschlossen**\n- **Discover:** +0M / +0T\n- **Basic Check (Free+Paid): 11/11 OK**",
        "persistent": True,
    }
    at_f5_ai = at_f5_ai.run()
    assert not at_f5_ai.exception
    assert any("Sync & Optimize abgeschlossen" in s.value for s in at_f5_ai.success)
    assert len(at_f5_ai.toast) == 0
    dismiss_sync = next(b for b in at_f5_ai.button if b.key == "dismiss_btn_ai_brain_feedback")
    at_f5_ai = dismiss_sync.click().run()
    assert not at_f5_ai.exception
    assert not any("Sync & Optimize abgeschlossen" in s.value for s in at_f5_ai.success)


def test_v029_reload_cache_zero_rerun_ai_tabs_vault_align_usd_and_portal_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifiziert alle v0.29.0-UX- & Performance-Fixes end-to-end."""
    from src.storage.auth_sessions import reset_auth_session_stores
    from src.ui.auth_bridge_js import AUTH_BRIDGE_JS
    from src.ui.fleet_cache import clear_fleet_cache
    from src.ui.styles import _STATIC_CSS
    from src.ui.task_overlay import INSTANT_OVERLAY_HTML
    from src.ui.views import ai_view
    from src.ui.views.ai_task_overlay import invalidate_ai_ui_cache
    from streamlit.testing.v1 import AppTest

    brain_db = tmp_path / "brain_v029.db"
    monkeypatch.setattr("src.storage.auth_sessions.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("src.storage.repository.PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("SQLITE_PATH", "dash_v029.db")
    monkeypatch.setenv("BRAIN_SQLITE_PATH", str(brain_db))
    monkeypatch.setenv("APP_PASSWORD", "SecretAdminPass123!")

    fleet_calls = {"count": 0}
    brain_creations = {"count": 0}
    real_create_brain = ai_view.create_dashboard_brain

    def _counting_check_all(self: object, **_kw: object) -> list[object]:
        fleet_calls["count"] += 1
        return []

    def _counting_create_brain(settings: AppSettings, **kw: object) -> object:
        brain_creations["count"] += 1
        return real_create_brain(settings, **kw)

    monkeypatch.setattr("src.checks.coordinator.FleetCheckCoordinator.check_all_apps", _counting_check_all)
    monkeypatch.setattr("src.ui.views.ai_view.create_dashboard_brain", _counting_create_brain)

    def _full_app() -> None:
        import streamlit as st
        from src.security.auth import generate_admin_token
        from src.ui.app import run_streamlit_app

        st.session_state["auth_token"] = generate_admin_token("SecretAdminPass123!")
        run_streamlit_app()

    clear_fleet_cache()
    invalidate_ai_ui_cache()
    try:
        # 1. Erster Kaltstart auf Dashboard prüft Flotte genau 1x
        at1 = AppTest.from_function(_full_app).run()
        assert not at1.exception
        assert fleet_calls["count"] == 1

        # 2. F5-Reload auf Dashboard (leerer session_state) nutzt Prozess-Cache -> KEIN erneuter Worker-/App-Check!
        at_f5_dash = AppTest.from_function(_full_app).run()
        assert not at_f5_dash.exception
        assert fleet_calls["count"] == 1

        # 3. Manueller Klick auf `⚡ Check All` triggert expliziten Check & aktualisiert Cache
        check_all_btn = next(b for b in at_f5_dash.button if b.label == "⚡ Check All")
        at_f5_dash = check_all_btn.click().run()
        assert not at_f5_dash.exception
        assert fleet_calls["count"] == 2

        # 4. F5-Reload auf `?page=ai&tab=vault`: 0 Fleet-Checks, zustandslose Tabs (id == ""), öffnet direkt Tab 3 (Vault)
        at_ai = AppTest.from_function(_full_app)
        at_ai.query_params["page"] = "ai"
        at_ai.query_params["tab"] = "vault"
        at_ai = at_ai.run()
        assert not at_ai.exception
        assert fleet_calls["count"] == 2
        assert brain_creations["count"] == 1
        ai_tc = at_ai.get("tab_container")[0]
        assert ai_tc.proto.tab_container.id == ""
        assert ai_tc.proto.tab_container.default_tab_index == 3

        # 5. Aktionen in AI-Brain (Ablauf-Optionen / Filter) nutzen Cache + Lazy-Brain -> 0 neue Brain-/Vault-Instanziierungen!
        free_sync_cb = next(c for c in at_ai.checkbox if c.key == "ai_opt_free_only_sync")
        assert free_sync_cb.label == "🌱 Nur Free testen (Paid-Probes überspringen)"
        at_ai = free_sync_cb.set_value(True).run()
        assert not at_ai.exception
        assert brain_creations["count"] == 1

        budget_radio = next(r for r in at_ai.tabs[1].radio if r.key == "ai_models_budget_filter")
        at_ai = budget_radio.set_value("🌱 Free").run()
        assert not at_ai.exception
        assert brain_creations["count"] == 1

        # 6. Vault-Texte ohne Füllwort 'strikt', eindeutige Free/Paid-Icons (🌱 / 💰), keine Tier-Spalte
        vault_captions = "\n".join(c.value for c in at_ai.tabs[3].caption)
        vault_markdowns = "\n".join(m.value for m in at_ai.tabs[3].markdown)
        assert "strikt" not in vault_captions.lower()
        assert "🌱 Free" in vault_markdowns
        assert "💰 Paid" in vault_markdowns
        assert "🆓" not in vault_markdowns
        assert "💳" not in vault_markdowns
        assert "Tier" not in list(at_ai.tabs[1].dataframe[0].value.columns)

        # 7. CSS & JS: Vault-Flush-Alignment, Body-Portal-Backdrop ohne Flackern & Login-Anti-Flash
        assert '[class*="st-key-ai_vault_list_"] code' in _STATIC_CSS
        assert "padding: 0 !important;" in _STATIC_CSS
        assert "ai-brain-global-backdrop" in INSTANT_OVERLAY_HTML
        assert "document.body.appendChild" in INSTANT_OVERLAY_HTML
        assert "pointerdown" in INSTANT_OVERLAY_HTML
        assert "#ai-brain-global-backdrop.priming" in _STATIC_CSS
        assert "body:has(#ai-brain-global-backdrop.active) .ai-task-backdrop" in _STATIC_CSS
        assert "@keyframes botDashLoginReveal" in _STATIC_CSS
        assert "bot-dash-login-ready" in _STATIC_CSS
        assert "bot-dash-login-ready" in AUTH_BRIDGE_JS
        assert "SameSite=None; Secure" in AUTH_BRIDGE_JS
    finally:
        clear_fleet_cache()
        invalidate_ai_ui_cache()
        reset_auth_session_stores()




def test_v036_usage_tab_budget_controls_multimodal_sequences_and_zero_extra_brain_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifiziert v0.36.0: Tab `💰 Verbrauch`, Budget-Schutz-Form, Cache-0-Reruns & Audio/Image-Sequencing."""
    import datetime

    from ai_brain import PaidBudgetPolicy, create_brain_repository
    from ai_brain.llm_runner import UsageEvent
    from src.storage.auth_sessions import reset_auth_session_stores
    from src.ui.styles import _STATIC_CSS
    from src.ui.views import ai_view
    from src.ui.views.ai_task_overlay import invalidate_ai_ui_cache
    from streamlit.testing.v1 import AppTest

    brain_db = tmp_path / "ui_usage_v036.db"
    now_utc = datetime.datetime.now(datetime.UTC)
    repo = create_brain_repository(sqlite_path=brain_db)
    repo.record_usage_events(
        caller_app="Research-Bot",
        tier="deep",
        action="ask",
        events=[
            UsageEvent(
                provider="google_gemini",
                model_id="gemini-4-carbon",
                is_paid=True,
                input_tokens=5000,
                output_tokens=1500,
                thought_tokens=300,
                cost_usd=0.088,
            )
        ],
        now=now_utc,
    )
    repo.close()

    monkeypatch.setenv("BRAIN_SQLITE_PATH", str(brain_db))
    monkeypatch.setenv("SQLITE_PATH", ":memory:")
    monkeypatch.setenv("APP_PASSWORD", "SecretAdminPass123!")
    monkeypatch.setenv("GEMINI_PAID_API_KEY", "AIzaSyUiV036Paid")

    brain_creations = {"count": 0}
    real_create_brain = ai_view.create_dashboard_brain

    def _counting_create(settings: AppSettings, **kw: object) -> object:
        brain_creations["count"] += 1
        return real_create_brain(settings, **kw)

    monkeypatch.setattr("src.ui.views.ai_view.create_dashboard_brain", _counting_create)

    def _admin_app() -> None:
        from unittest.mock import patch

        import streamlit as st
        from src.security.auth import generate_admin_token
        from src.ui.app import run_streamlit_app

        st.session_state["auth_token"] = generate_admin_token("SecretAdminPass123!")
        with patch("src.checks.coordinator.FleetCheckCoordinator.check_all_apps", return_value=[]):
            run_streamlit_app()

    invalidate_ai_ui_cache()
    try:
        # 1. URL `?page=ai&tab=usage` öffnet direkt Tab 4 (`💰 Verbrauch`, hinter `🔐 Vault` & neben `📜 Logs`)
        at = AppTest.from_function(_admin_app)
        at.query_params["page"] = "ai"
        at.query_params["tab"] = "usage"
        at = at.run(timeout=15)
        assert not at.exception
        assert brain_creations["count"] == 1
        assert at.get("tab_container")[0].proto.tab_container.default_tab_index == 4

        usage_tab = at.tabs[4]
        assert any("Paid-Verbrauch" in s.value for s in usage_tab.subheader)
        usage_metrics = {m.label: m.value for m in usage_tab.metric}
        assert usage_metrics["Heute"] == "$0.088"
        assert usage_metrics["Dieser Monat"] == "$0.088"
        assert usage_metrics["30 Tage"] == "$0.088"
        assert usage_metrics["Gesamt"] == "$0.088"

        # Aufschlüsselungen nach App, Provider/Modell & Modus/Aktion
        assert len(usage_tab.dataframe) == 3
        assert "Research-Bot" in list(usage_tab.dataframe[0].value["App"])
        assert "gemini-4-carbon" in list(usage_tab.dataframe[1].value["Modell"])
        assert "Deep" in list(usage_tab.dataframe[2].value["Modus"])

        # Sequencing zeigt Default Fallback Expander ohne eigenstaendige Media-Expander
        assert [e.label for e in at.tabs[0].expander] == ["⚙️ Default Fallback"]
        assert ".st-key-ai_usage_kpi_row" in _STATIC_CSS
        assert ".ai-seq-merge-bar" in _STATIC_CSS

        # Kompaktes horizontales Vega-Lite-Balkendiagramm im Verbrauch-Tab (labelAngle=0, DD.MM.)
        import json

        from src.ui.views.ai_usage_tab import _format_short_date

        assert _format_short_date("2026-12-05") == "05.12."
        assert _format_short_date("2026-12-05", include_year=True) == "05.12.26"
        vega_charts = usage_tab.get("vega_lite_chart")
        assert len(vega_charts) == 1
        vega_spec = json.loads(vega_charts[0].proto.spec)
        assert vega_spec["encoding"]["x"]["axis"]["labelAngle"] == 0
        assert vega_spec["encoding"]["x"]["axis"]["title"] is None

        # 2. Zeitraum-Wechsel im Verbrauch-Tab verursacht 0 Extra-Brain-Instanziierungen (Cache-Hit!)
        period_radio = next(r for r in usage_tab.radio if r.key == "ai_usage_period_filter")
        at = period_radio.set_value("Heute").run()
        assert not at.exception
        assert brain_creations["count"] == 1

        # 3. Admin speichert Budget-Regeln (Global Pause + $25 Limit + E-Mail-Alert) & DB übernimmt Werte persistent
        assert not any(t.key == "ai_usage_alert_email" for t in at.tabs[4].text_input)
        assert not any("Send Test Email" in b.label for b in at.tabs[4].button)
        assert not any("Resend ready" in c.value for c in at.tabs[4].caption)

        paid_toggle = next(c for c in at.tabs[4].checkbox if c.key == "ai_usage_paid_enabled")
        email_toggle = next(c for c in at.tabs[4].checkbox if c.key == "ai_usage_email_enabled")
        limit_input = next(n for n in at.tabs[4].number_input if n.key == "ai_usage_monthly_limit")
        save_btn = next(b for b in at.tabs[4].button if "Budget-Regeln speichern" in b.label)
        paid_toggle.set_value(False)
        email_toggle.set_value(True)
        limit_input.set_value(25.0)
        at = save_btn.click().run()
        assert not at.exception

        check_brain = create_dashboard_brain(AppSettings(brain_sqlite_path=str(brain_db)))
        pol: PaidBudgetPolicy = check_brain.get_paid_budget_policy()
        assert pol.paid_enabled is False
        assert pol.monthly_limit_usd == 25.0
        assert pol.email_enabled is True
        assert pol.alert_email == ""
        check_brain.close()

        # 4. Read-Only Nutzer sieht Budget-Steuerelemente deaktiviert
        def _ro_app() -> None:
            import os

            from src.config.settings import AppSettings
            from src.domain.enums import AuthRole
            from src.ui.views.ai_view import render_ai_view

            render_ai_view(AppSettings(brain_sqlite_path=os.environ["BRAIN_SQLITE_PATH"]), role=AuthRole.READONLY)

        at_ro = AppTest.from_function(_ro_app).run(timeout=15)
        assert not at_ro.exception
        ro_usage = at_ro.tabs[4]
        assert next(c for c in ro_usage.checkbox if c.key == "ai_usage_paid_enabled").disabled is True
        assert next(n for n in ro_usage.number_input if n.key == "ai_usage_monthly_limit").disabled is True
        assert next(b for b in ro_usage.button if "Budget-Regeln speichern" in b.label).disabled is True
    finally:
        invalidate_ai_ui_cache()
        reset_auth_session_stores()


def test_v036_usage_summary_and_cache_survive_streamlit_hot_reload_class_drift() -> None:
    """Verifiziert v0.36.3: Keine Pydantic-`model_type`-Fehler nach Streamlit-Module-Reloads im UI-Cache."""
    import datetime

    from ai_brain import PaidUsageSummary, SecretStatusEntry
    from pydantic import BaseModel, ConfigDict
    from src.ui.views.ai_task_overlay import _is_compatible_cached_state
    from src.ui.views.ai_usage_tab import build_paid_usage_summary_from_state

    # Simuliert veraltete Klassen-Objekte (identischer Name, aber andere Klassenidentität nach Hot-Reload)
    class PaidBudgetPolicy(BaseModel):  # noqa: N801
        model_config = ConfigDict(frozen=True)
        paid_enabled: bool = True
        monthly_limit_usd: float = 0.0
        warning_threshold_pct: int = 80
        updated_at: str = ""

    class PaidUsageRow(BaseModel):  # noqa: N801
        model_config = ConfigDict(frozen=True)
        usage_date: str
        caller_app: str
        provider: str
        model_id: str
        tier: str = ""
        action: str = ""
        budget_kind: str = "paid"
        call_count: int = 0
        input_tokens: int = 0
        output_tokens: int = 0
        thought_tokens: int = 0
        estimated_cost_usd: float = 0.0

    today = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d")
    stale_policy = PaidBudgetPolicy()
    stale_rows = [
        PaidUsageRow(
            usage_date=today,
            caller_app="Research-Bot",
            provider="google_gemini",
            model_id="gemini-4-carbon",
            tier="deep",
            action="ask",
            budget_kind="paid",
            call_count=2,
            input_tokens=3000,
            output_tokens=900,
            thought_tokens=100,
            estimated_cost_usd=0.022575,
        )
    ]
    statuses = [
        SecretStatusEntry(env_name="GEMINI_PAID_API_KEY", is_configured=True, category="ai", key_tier="paid")
    ]

    # 1. `build_paid_usage_summary_from_state` konvertiert veraltete Klassen verlustfrei
    summary = build_paid_usage_summary_from_state(stale_rows, stale_policy, statuses)  # type: ignore[arg-type]
    assert isinstance(summary, PaidUsageSummary)
    assert summary.is_paid_active is True
    assert abs(summary.today_usd - 0.022575) < 1e-6
    assert len(summary.rows) == 1

    # 2. Cache-Kompatibilitätsprüfung weist Objekte mit veralteter Klassenidentität sauber zurück
    class BrainDashboardState:
        paid_budget_policy = stale_policy
        usage_daily = stale_rows
        models: list[object] = []

    assert _is_compatible_cached_state(BrainDashboardState(), statuses) is False



def test_v040_usage_period_chart_strictly_chronological_and_distinct_periods(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifiziert v0.40.0: Keine verwürfelten Tage nach Heute->Zurück-Wechsel & klar unterscheidbare Zeiträume."""
    import datetime
    import json

    from ai_brain import PaidUsageRow, create_brain_repository
    from ai_brain.llm_runner import UsageEvent
    from src.ui.views.ai_task_overlay import invalidate_ai_ui_cache
    from src.ui.views.ai_usage_chart import (
        build_period_chart_rows,
        build_usage_vega_spec,
        filter_rows_by_period,
        format_period_summary_caption,
    )
    from streamlit.testing.v1 import AppTest

    fixed_today = datetime.date(2026, 12, 8)
    sample_rows = [
        PaidUsageRow(
            usage_date="2026-12-02",
            caller_app="Research-Bot",
            provider="google_gemini",
            model_id="gemini-4-carbon",
            tier="standard",
            action="ask",
            budget_kind="paid",
            call_count=1,
            input_tokens=1000,
            output_tokens=400,
            estimated_cost_usd=0.004,
        ),
        PaidUsageRow(
            usage_date="2026-12-05",
            caller_app="Research-Bot",
            provider="google_gemini",
            model_id="gemini-4-carbon",
            tier="standard",
            action="ask",
            budget_kind="paid",
            call_count=2,
            input_tokens=3000,
            output_tokens=1200,
            estimated_cost_usd=0.018,
        ),
        PaidUsageRow(
            usage_date="2026-12-07",
            caller_app="Alert-Bot",
            provider="google_gemini",
            model_id="gemini-4-neon",
            tier="deep",
            action="ask",
            budget_kind="paid",
            call_count=6,
            input_tokens=32000,
            output_tokens=35000,
            estimated_cost_usd=0.239,
        ),
        PaidUsageRow(
            usage_date="2026-12-08",
            caller_app="Research-Bot",
            provider="google_gemini",
            model_id="gemini-4-neon",
            tier="deep",
            action="ask",
            budget_kind="paid",
            call_count=18,
            input_tokens=61300,
            output_tokens=67800,
            estimated_cost_usd=0.651,
        ),
    ]

    # 1. Jeder der 5 Zeiträume liefert eine eigene, lückenlose und streng chronologische Zeitachse
    rows_today = build_period_chart_rows(
        filter_rows_by_period(sample_rows, "Heute", now=fixed_today), "Heute", now=fixed_today
    )
    rows_7d = build_period_chart_rows(
        filter_rows_by_period(sample_rows, "7 Tage", now=fixed_today), "7 Tage", now=fixed_today
    )
    rows_month = build_period_chart_rows(
        filter_rows_by_period(sample_rows, "Dieser Monat", now=fixed_today), "Dieser Monat", now=fixed_today
    )
    rows_30d = build_period_chart_rows(
        filter_rows_by_period(sample_rows, "30 Tage", now=fixed_today), "30 Tage", now=fixed_today
    )
    rows_total = build_period_chart_rows(
        filter_rows_by_period(sample_rows, "Gesamt", now=fixed_today), "Gesamt", now=fixed_today
    )

    assert [r["Tag"] for r in rows_today] == ["08.12."]
    assert [r["Tag"] for r in rows_7d] == ["02.12.", "03.12.", "04.12.", "05.12.", "06.12.", "07.12.", "08.12."]
    assert len(rows_month) == 31
    assert rows_month[0]["Tag"] == "01.12."
    assert rows_month[7]["Tag"] == "08.12."
    assert rows_month[-1]["Tag"] == "31.12."
    assert len(rows_30d) == 30
    assert rows_30d[0]["Tag"] == "09.11."
    assert rows_30d[-1]["Tag"] == "08.12."
    assert [r["Tag"] for r in rows_total] == ["07.26", "08.26", "09.26", "10.26", "11.26", "12.26"]
    assert rows_total[-1]["USD"] == 0.912

    spec_month = build_usage_vega_spec(rows_month)
    domain_month = spec_month["encoding"]["x"]["scale"]["domain"]
    assert spec_month["encoding"]["x"]["sort"] == domain_month
    assert domain_month.index("02.12.") < domain_month.index("05.12.") < domain_month.index("07.12.") < domain_month.index("08.12.")

    cap_today = format_period_summary_caption(
        filter_rows_by_period(sample_rows, "Heute", now=fixed_today), sample_rows, "Heute", now=fixed_today
    )
    cap_month = format_period_summary_caption(
        filter_rows_by_period(sample_rows, "Dieser Monat", now=fixed_today), sample_rows, "Dieser Monat", now=fixed_today
    )
    assert "$0.651" in cap_today and "08.12.2026" in cap_today
    assert "$0.912" in cap_month and "01.12. – 31.12.2026" in cap_month

    # 2. AppTest: Wechsel Dieser Monat -> Heute -> Dieser Monat wirbelt Tage NICHT durcheinander
    brain_db = tmp_path / "chron_usage.db"
    now_utc = datetime.datetime.now(datetime.UTC)
    earlier_utc = (
        now_utc - datetime.timedelta(days=2)
        if now_utc.day > 2
        else now_utc + datetime.timedelta(seconds=1)
    )
    repo = create_brain_repository(sqlite_path=brain_db)
    for ts_val, cost_val in ((earlier_utc, 0.12), (now_utc, 0.34)):
        repo.record_usage_events(
            caller_app="Research-Bot",
            tier="standard",
            action="ask",
            events=[
                UsageEvent(
                    provider="google_gemini",
                    model_id="gemini-4-carbon",
                    is_paid=True,
                    input_tokens=2000,
                    output_tokens=800,
                    thought_tokens=0,
                    cost_usd=cost_val,
                )
            ],
            now=ts_val,
        )
    repo.close()
    monkeypatch.setenv("BRAIN_SQLITE_PATH", str(brain_db))
    monkeypatch.setenv("GEMINI_PAID_API_KEY", "AIzaSyChronTest")
    invalidate_ai_ui_cache()

    def _app() -> None:
        import os

        from src.config.settings import AppSettings
        from src.domain.enums import AuthRole
        from src.ui.views.ai_view import render_ai_view

        render_ai_view(AppSettings(brain_sqlite_path=os.environ["BRAIN_SQLITE_PATH"]), role=AuthRole.ADMIN)

    at = AppTest.from_function(_app).run(timeout=15)
    assert not at.exception
    usage_tab = at.tabs[4]
    spec_initial = json.loads(usage_tab.get("vega_lite_chart")[0].proto.spec)
    domain_initial = spec_initial["encoding"]["x"]["scale"]["domain"]

    radio = next(r for r in usage_tab.radio if r.key == "ai_usage_period_filter")
    at = radio.set_value("Heute").run(timeout=15)
    assert not at.exception
    spec_today = json.loads(at.tabs[4].get("vega_lite_chart")[0].proto.spec)
    assert len(spec_today["encoding"]["x"]["scale"]["domain"]) == 1

    radio_back = next(r for r in at.tabs[4].radio if r.key == "ai_usage_period_filter")
    at = radio_back.set_value("Dieser Monat").run(timeout=15)
    assert not at.exception
    spec_after = json.loads(at.tabs[4].get("vega_lite_chart")[0].proto.spec)
    assert spec_after["encoding"]["x"]["scale"]["domain"] == domain_initial
    assert spec_after["encoding"]["x"]["sort"] == domain_initial


def test_v041_stateless_tabs_nonblocking_swr_and_live_poller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifiziert v0.41.0: 0-ms zustandslose Tabs, non-blocking SWR-Refresh & Live-Poller."""
    import datetime
    import threading
    from types import SimpleNamespace

    from ai_brain import BrainAccessLogEntry, ModelProvider, ProbeStatus, create_brain_repository
    from ai_brain.llm_runner import (
        UsageEvent,
        pop_usage_snapshot,
        record_llm_usage,
        record_tool_usage_cost,
        reset_usage_accumulator,
    )
    from src.ui.views.ai_live_poller import poll_ai_live_updates, sync_revalidated_ai_cache
    from src.ui.views.ai_task_overlay import (
        format_ai_freshness_caption,
        invalidate_ai_ui_cache,
        is_ai_revalidating,
        mark_ai_ui_cache_stale,
        resolve_ai_cache_target,
    )
    from src.ui.views.ai_view import AI_TAB_LABELS, AI_TAB_SLUGS
    from streamlit.testing.v1 import AppTest

    assert AI_TAB_LABELS == (
        "🎯 Sequencing",
        "🧩 AI",
        "🔧 Tools",
        "🔐 Vault",
        "💰 Verbrauch",
        "📜 Logs",
    )
    assert AI_TAB_SLUGS == ("seq", "ai", "tools", "vault", "usage", "logs")

    brain_db = tmp_path / "live_tab_swr.db"
    monkeypatch.setenv("BRAIN_SQLITE_PATH", str(brain_db))
    monkeypatch.setenv("GEMINI_PAID_API_KEY", "AIzaSyLiveRefreshKey")
    invalidate_ai_ui_cache()

    def _app() -> None:
        import os

        from src.config.settings import AppSettings
        from src.domain.enums import AuthRole
        from src.ui.views.ai_view import render_ai_view

        render_ai_view(AppSettings(brain_sqlite_path=os.environ["BRAIN_SQLITE_PATH"]), role=AuthRole.ADMIN)

    # 1. Start auf AI-Brain: zustandslose Tabs (`tab_container.id == ""`) & schlichte Frische-Anzeige (ohne Auto-Refresh-Text)
    at = AppTest.from_function(_app).run(timeout=15)
    assert not at.exception
    assert at.get("tab_container")[0].proto.tab_container.id == ""
    assert any("Stand:" in c.value and "Auto-Refresh" not in c.value for c in at.caption)
    assert format_ai_freshness_caption(datetime.datetime.now(datetime.UTC)).startswith("🕒 Stand:")
    assert "Auto-Refresh" not in format_ai_freshness_caption(datetime.datetime.now(datetime.UTC))
    metrics_before = {m.label: m.value for m in at.tabs[4].metric}
    assert metrics_before["Heute"] == "$0.00"
    log_metrics_before = {m.label: m.value for m in at.tabs[5].metric}
    assert log_metrics_before["Zugriffe"] == "0"

    # 2. Hintergrund-Bot schreibt Paid-Verbrauch & Log in die DB; Sidebar-Wechsel markiert Cache als stale -> 0-ms Render + SWR!
    now_utc = datetime.datetime.now(datetime.UTC)
    repo = create_brain_repository(sqlite_path=brain_db)
    repo.record_usage_events(
        caller_app="Alert-Bot",
        tier="fast",
        action="ask",
        events=[
            UsageEvent(
                provider="google_gemini",
                model_id="gemini-4-carbon",
                is_paid=True,
                input_tokens=4000,
                output_tokens=1000,
                thought_tokens=0,
                cost_usd=0.055,
            )
        ],
        now=now_utc,
    )
    repo.append_access_log(
        BrainAccessLogEntry(
            id="log_live_1",
            created_at=now_utc.isoformat(timespec="seconds"),
            caller_app="Alert-Bot",
            environment="GitHub Actions",
            action="ask",
            tier="fast",
            budget_mode="paid",
            status="Success",
            latency_ms=310,
            model_used="gemini-4-carbon",
            input_tokens=4000,
            output_tokens=1000,
            estimated_cost_usd=0.055,
            summary="Live Check",
        )
    )
    repo.close()

    # Markiere Cache stale (wie beim Klick auf `🧠 AI-Brain` in der Sidebar) & prüfe sofortiges SWR ohne Blockade
    settings = AppSettings(brain_sqlite_path=str(brain_db))
    target_key, _ = resolve_ai_cache_target(settings)
    mark_ai_ui_cache_stale()
    at_swr = AppTest.from_function(_app).run(timeout=15)
    assert not at_swr.exception
    assert at_swr.get("tab_container")[0].proto.tab_container.id == ""
    assert at_swr.session_state["_ai_swr_pending"] is True
    # Warte kurz auf den Hintergrund-SWR-Thread, dann übernimmt sync_revalidated_ai_cache() die frischen Daten
    evt = threading.Event()
    for _ in range(100):
        if not is_ai_revalidating(target_key):
            break
        evt.wait(0.02)
    assert is_ai_revalidating(target_key) is False

    fake_swr_state: dict[str, Any] = dict(at_swr.session_state)
    with patch("streamlit.session_state", fake_swr_state):
        assert sync_revalidated_ai_cache(settings) is True
        assert fake_swr_state["_ai_swr_pending"] is False
    # Nach SWR-Übernahme zeigt der nächste Render sofort $0.055 und 1 Log-Zugriff (0 Extra-DB-Calls)
    at_swr.session_state["_ai_ui_state_cache"] = fake_swr_state["_ai_ui_state_cache"]
    at_swr.session_state["_ai_swr_pending"] = False
    at_swr = at_swr.run(timeout=15)
    assert not at_swr.exception
    metrics_after = {m.label: m.value for m in at_swr.tabs[4].metric}
    assert metrics_after["Heute"] == "$0.055"
    log_metrics_after = {m.label: m.value for m in at_swr.tabs[5].metric}
    assert log_metrics_after["Zugriffe"] == "1"

    # Manueller Refresh-Button im Verbrauch-Tab funktioniert ebenfalls fehlerfrei
    refresh_usage_btn = next(b for b in at_swr.tabs[4].button if b.key == "ai_usage_refresh_btn")
    at_swr = refresh_usage_btn.click().run(timeout=15)
    assert not at_swr.exception

    # 3. Hintergrund-Live-Poller (`poll_ai_live_updates`) erkennt DB-Änderungen & pausiert bei offenem Vault-Dialog
    invalidate_ai_ui_cache()
    fake_state: dict[str, Any] = {
        "_ai_rendered_checked_at": datetime.datetime.now(datetime.UTC),
    }
    with patch("streamlit.session_state", fake_state):
        assert poll_ai_live_updates(settings) is True
        fake_state["_ai_rendered_checked_at"] = datetime.datetime.now(datetime.UTC)
        assert poll_ai_live_updates(settings) is False
        fake_state["ai_active_dialog_env"] = "GEMINI_PAID_API_KEY"
        assert poll_ai_live_updates(settings) is False
        fake_state.pop("ai_active_dialog_env")

        repo2 = create_brain_repository(sqlite_path=brain_db)
        repo2.record_usage_events(
            caller_app="Research-Bot",
            tier="deep",
            action="ask",
            events=[
                UsageEvent(
                    provider="google_gemini",
                    model_id="gemini-4-neon",
                    is_paid=True,
                    input_tokens=1000,
                    output_tokens=500,
                    thought_tokens=0,
                    cost_usd=0.020,
                )
            ],
            now=now_utc,
        )
        repo2.close()
        assert poll_ai_live_updates(settings) is True

    # 4. Paid Cost Tracking Fixes: Tool-Kosten, >200k Long-Context-Multiplikator & Paid-Probes werden erfasst
    reset_usage_accumulator()
    record_tool_usage_cost(0.035, tool_id="gemini_google_search", provider="gemini")
    tool_snap = pop_usage_snapshot()
    assert len(tool_snap.events) == 1
    assert tool_snap.events[0].model_id == "gemini_google_search"
    assert tool_snap.events[0].is_paid is True
    assert abs(tool_snap.cost_usd - 0.035) < 1e-6

    from ai_brain import AIModelSpec

    gemini_model = create_dashboard_brain(settings).get_model("gemini-4-neon")
    assert gemini_model is not None and gemini_model.provider == ModelProvider.GOOGLE_GEMINI
    reset_usage_accumulator()
    record_llm_usage(gemini_model, input_tokens=250_000, output_tokens=10_000, allow_paid=True)
    lc_snap = pop_usage_snapshot()
    # Gemini 4 nutzt einheitlichen 1M-Kontext-Preis ohne >200k-Aufschlag: 250k * $3.00/1M + 10k * $15.00/1M = $0.90
    assert abs(lc_snap.cost_usd - 0.90) < 1e-5

    pro_model = AIModelSpec(
        id="gemini-3.1-pro",
        name="Gemini 3.1 Pro",
        provider=ModelProvider.GOOGLE_GEMINI,
        model_id="gemini-3.1-pro",
    )
    reset_usage_accumulator()
    record_llm_usage(pro_model, input_tokens=250_000, output_tokens=10_000, allow_paid=True)
    pro_snap = pop_usage_snapshot()
    # Gemini 3.1 Pro >200k-Aufschlag: 250k * ($2.00*2.0)/1M + 10k * ($12.00*1.5)/1M = 1.00 + 0.18 = $1.18
    assert abs(pro_snap.cost_usd - 1.18) < 1e-5

    probe_db = tmp_path / "paid_probe_persist.db"
    monkeypatch.setenv("BRAIN_SQLITE_PATH", str(probe_db))

    class _FakeProbeGenAI:
        def __init__(self, **_kw: object) -> None:
            self.interactions = SimpleNamespace(
                create=lambda **_ckw: SimpleNamespace(
                    status="completed",
                    output_text="OK",
                    steps=[],
                    usage=SimpleNamespace(
                        total_input_tokens=1200,
                        total_output_tokens=300,
                        total_thought_tokens=200,
                    ),
                )
            )
            self.models = SimpleNamespace(list=lambda: [])

    monkeypatch.setattr("ai_brain.llm_runner.genai.Client", _FakeProbeGenAI)
    probe_brain = create_dashboard_brain(AppSettings(brain_sqlite_path=str(probe_db)))
    probe_entry = probe_brain.probe_single_model("gemini-4-neon", include_paid=True)
    assert probe_entry.status == ProbeStatus.OK
    probe_summary = probe_brain.get_paid_usage_summary()
    assert probe_summary.total_paid_calls >= 1
    assert probe_summary.total_usd > 0.0
    assert any(r.action == "probe" and r.model_id == "gemini-4-neon" for r in probe_summary.rows)
    probe_brain.close()
    invalidate_ai_ui_cache()



def test_v0411_tracks_tool_use_tokens_and_failed_empty_interaction_usage() -> None:
    """Verifiziert v0.41.1: `total_tool_use_tokens` & Kosten-Erfassung bei leeren/fehlgeschlagenen Calls."""
    from types import SimpleNamespace

    from ai_brain import AIModelSpec, BrainProviderError, BrainSecrets, BrainTier, ModelProvider
    from ai_brain.llm_runner import (
        UnifiedLLMRunner,
        extract_interaction_token_usage,
        pop_usage_snapshot,
        reset_usage_accumulator,
    )

    interaction_with_tools = SimpleNamespace(
        usage=SimpleNamespace(
            total_input_tokens=1500,
            total_tool_use_tokens=4500,
            total_output_tokens=600,
            total_thought_tokens=400,
        )
    )
    in_tok, out_tok = extract_interaction_token_usage(interaction_with_tools)
    assert in_tok == 6000
    assert out_tok == 1000

    model = AIModelSpec(
        id="gemini-4-carbon",
        name="Gemini 4 Carbon",
        provider=ModelProvider.GOOGLE_GEMINI,
        model_id="gemini-4-carbon",
        tier_hint=BrainTier.PAID,
        is_free=False,
        paid_api_key_env="GEMINI_PAID_API_KEY",
    )

    empty_interaction = SimpleNamespace(
        status="completed",
        output_text="",
        steps=[],
        usage=SimpleNamespace(
            total_input_tokens=1000,
            total_tool_use_tokens=500,
            total_output_tokens=0,
            total_thought_tokens=800,
        ),
    )
    incomplete_interaction = SimpleNamespace(
        status="incomplete",
        output_text="Teilantwort",
        steps=[],
        usage=SimpleNamespace(
            total_input_tokens=2000,
            total_tool_use_tokens=0,
            total_output_tokens=100,
            total_thought_tokens=500,
        ),
    )

    fake_client_empty = SimpleNamespace(
        interactions=SimpleNamespace(create=lambda **_kw: empty_interaction)
    )
    runner_empty = UnifiedLLMRunner(
        BrainSecrets(gemini_paid_api_key="AIzaSyFakePaidKey"),
        genai_client=fake_client_empty,
    )
    reset_usage_accumulator()
    with pytest.raises(BrainProviderError, match="Leere Antwort"):
        runner_empty.run_text(model, "Test", allow_paid=True, max_attempts=1)
    snap_empty = pop_usage_snapshot()
    assert snap_empty.input_tokens == 1500
    assert snap_empty.output_tokens == 800
    assert snap_empty.thought_tokens == 800
    assert snap_empty.cost_usd > 0.0
    assert len(snap_empty.events) == 1

    fake_client_inc = SimpleNamespace(
        interactions=SimpleNamespace(create=lambda **_kw: incomplete_interaction)
    )
    runner_inc = UnifiedLLMRunner(
        BrainSecrets(gemini_paid_api_key="AIzaSyFakePaidKey"),
        genai_client=fake_client_inc,
    )
    reset_usage_accumulator()
    with pytest.raises(BrainProviderError, match="incomplete"):
        runner_inc.run_text(model, "Test", allow_paid=True, max_attempts=1)
    snap_inc = pop_usage_snapshot()
    assert snap_inc.input_tokens == 2000
    assert snap_inc.output_tokens == 600
    assert snap_inc.thought_tokens == 500
    assert snap_inc.cost_usd > 0.0
    assert len(snap_inc.events) == 1


def test_v042_ui_options_basic_test_toggle_quota_always_on_cost_cap_and_no_manual_model_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifiziert v0.42.0 UI: 5 Ablauf-Schritte, kein Kontingent-Schalter, Max-Kosten-Input & kein manuelles Modell-Formular."""
    from unittest.mock import patch

    from ai_brain import BasicCheckItem, BasicCheckReport
    from src.config.settings import AppSettings
    from src.domain.enums import AuthRole
    from src.ui.views.ai_task_overlay import invalidate_ai_ui_cache
    from src.ui.views.ai_view import render_ai_view
    from streamlit.testing.v1 import AppTest

    invalidate_ai_ui_cache()
    db_file = tmp_path / "v042_ui.db"
    monkeypatch.setenv("BRAIN_SQLITE_PATH", str(db_file))

    def _app() -> None:
        import os

        from src.config.settings import AppSettings
        from src.domain.enums import AuthRole
        from src.ui.views.ai_view import render_ai_view

        render_ai_view(AppSettings(brain_sqlite_path=os.environ["BRAIN_SQLITE_PATH"]), role=AuthRole.ADMIN)

    at = AppTest.from_function(_app).run(timeout=15)
    assert not at.exception

    options_exp = next(e for e in at.expander if "Ablauf-Optionen" in e.label)
    assert not any(c.key == "ai_opt_include_quota_tools" for c in options_exp.checkbox)
    basic_cb = next(c for c in options_exp.checkbox if c.key == "ai_opt_basic_check")
    assert basic_cb.value is True
    cost_inp = next(n for n in options_exp.number_input if n.key == "ai_opt_max_cost_per_query")
    assert abs(float(cost_inp.value) - 0.025) < 1e-6
    assert not any("Neues AI-Modell" in e.label for e in at.tabs[1].expander)

    # Nur Basic Test aktiviert, Kostenlimit auf $0.015 gesetzt -> genau diese Werte werden an run_full_pipeline übergeben
    repo = create_brain_repository(sqlite_path=tmp_path / "v042_pipe_ui.db")
    brain = AIWebsearchBrain.for_dashboard(repo)
    brain.run_full_pipeline = MagicMock(  # type: ignore[method-assign]
        return_value=PipelineSummary(
            executed_steps=("basic_check",),
            basic_check=BasicCheckReport(
                checked_at="2026-12-09T12:00:00+00:00",
                include_paid=False,
                items=[BasicCheckItem(check_id="free_ask", label="Ask", scope="free", passed=True)],
                passed_count=1,
                failed_count=0,
                skipped_count=0,
                total_cost_usd=0.0,
            ),
        )
    )

    class _RerunCalled(Exception):
        pass

    checkbox_overrides = {
        "ai_opt_discover": False,
        "ai_opt_benchmark": False,
        "ai_opt_unblock": False,
        "ai_opt_prune": False,
        "ai_opt_basic_check": True,
        "ai_opt_free_only_sync": False,
    }
    session_state: dict[str, Any] = {}
    invalidate_ai_ui_cache()
    with (
        patch("src.ui.views.ai_view.create_dashboard_brain", return_value=brain),
        patch("streamlit.session_state", session_state),
        patch("streamlit.checkbox", side_effect=lambda label, **kw: checkbox_overrides.get(kw.get("key", ""), kw.get("value", False))),
        patch("streamlit.number_input", side_effect=lambda label, **kw: 0.015 if kw.get("key") == "ai_opt_max_cost_per_query" else kw.get("value", 0)),
        patch("streamlit.button", side_effect=lambda label, **kw: label == "🚀 Sync & Optimize"),
        patch("streamlit.rerun", side_effect=_RerunCalled),
        pytest.raises(_RerunCalled),
    ):
        render_ai_view(AppSettings(brain_sqlite_path=str(tmp_path / "v042_pipe_ui.db")), role=AuthRole.ADMIN)

    brain.run_full_pipeline.assert_called_once()
    kw = brain.run_full_pipeline.call_args.kwargs
    assert kw["run_discover"] is False
    assert kw["run_benchmark"] is False
    assert kw["run_unblock"] is False
    assert kw["run_prune"] is False
    assert kw["run_basic_check"] is True
    assert kw["include_quota_tools"] is True
    assert abs(kw["max_cost_per_query_usd"] - 0.015) < 1e-6


def test_v045_app_profiles_sequencing_tab_and_override_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies per-app expanders, version badges, admin override save/reset, and read-only hiding."""
    from ai_brain import (
        BRAIN_VERSION,
        AppProfileSpec,
        ExecutionMode,
        build_task_preset,
    )
    from src.ui.views.ai_task_overlay import invalidate_ai_ui_cache
    from streamlit.testing.v1 import AppTest

    invalidate_ai_ui_cache()
    db_file = tmp_path / "v045_app_seq.db"
    repo = create_brain_repository(sqlite_path=db_file)
    repo.publish_latest_brain_version(BRAIN_VERSION)
    repo.save_app_profile(
        AppProfileSpec(
            app_id="research-bot",
            display_name="Research-Bot",
            icon="🔬",
            description="Autonomous web research",
            app_version="0.25.0",
            installed_brain_version=BRAIN_VERSION,
            tasks=[
                build_task_preset("structured_fast", task_id="plan", label="Plan"),
                build_task_preset("structured_quality", task_id="synthesize", label="Synthesize", paid_execution_mode=ExecutionMode.DUAL_MERGE),
            ],
        )
    )
    repo.save_app_profile(
        AppProfileSpec(
            app_id="youtube-upload-bot",
            display_name="YouTube-Upload-Bot",
            icon="🎬",
            description="Video metadata extraction",
            app_version="0.18.1",
            installed_brain_version="0.44.2",
            tasks=[
                build_task_preset("video_analysis", task_id="video_metadata", label="Video Metadata"),
            ],
        )
    )
    repo.close()

    monkeypatch.setenv("BRAIN_SQLITE_PATH", str(db_file))

    def _app_admin() -> None:
        import os

        from src.config.settings import AppSettings
        from src.domain.enums import AuthRole
        from src.ui.views.ai_view import render_ai_view

        render_ai_view(AppSettings(brain_sqlite_path=os.environ["BRAIN_SQLITE_PATH"]), role=AuthRole.ADMIN)

    at = AppTest.from_function(_app_admin).run(timeout=15)
    assert not at.exception
    labels = [e.label for e in at.tabs[0].expander]
    assert any("Research-Bot" in lbl and "2 Tasks" in lbl and "🟢 Up to date" in lbl for lbl in labels)
    assert any("YouTube-Upload-Bot" in lbl and "1 Task" in lbl and "🟠 Update available" in lbl for lbl in labels)
    assert "⚙️ Default Fallback" in labels
    assert not any(lbl in {"🎬 Video", "🎙️ Audio", "🖼️ Image"} for lbl in labels)

    yt_exp = next(e for e in at.tabs[0].expander if "YouTube-Upload-Bot" in e.label)
    yt_html = "\n".join(m.value for m in yt_exp.markdown)
    assert "🎬 Video" in yt_html
    assert "Single" in yt_html
    assert any("Manage app" in w.value for w in yt_exp.warning)

    # Admin override save & reset via UI controls inside popover
    plan_mode_sel = next(s for s in at.tabs[0].selectbox if s.key == "ai_task_cfg_research-bot_plan_mode")
    plan_mode_sel.set_value("dual_merge")
    plan_save_btn = next(b for b in at.tabs[0].button if b.key == "ai_task_cfg_research-bot_plan_save")
    at = plan_save_btn.click().run(timeout=15)
    assert not at.exception
    assert any("Research-Bot" in e.label and "Customized" in e.label for e in at.tabs[0].expander)

    # Read-only view hides edit buttons while keeping Customized badge
    def _app_readonly() -> None:
        import os

        from src.config.settings import AppSettings
        from src.domain.enums import AuthRole
        from src.ui.views.ai_view import render_ai_view

        render_ai_view(AppSettings(brain_sqlite_path=os.environ["BRAIN_SQLITE_PATH"]), role=AuthRole.READONLY)

    invalidate_ai_ui_cache()
    at_ro = AppTest.from_function(_app_readonly).run(timeout=15)
    assert not at_ro.exception
    assert any("Research-Bot" in e.label and "Customized" in e.label for e in at_ro.tabs[0].expander)
    assert not any(b.label in {"Save", "Reset to default", "Confirm removal"} for b in at_ro.tabs[0].button)

    # Admin Reset to default restores clean label
    invalidate_ai_ui_cache()
    at_adm2 = AppTest.from_function(_app_admin).run(timeout=15)
    reset_btn = next(b for b in at_adm2.tabs[0].button if b.key == "ai_task_cfg_research-bot_plan_reset")
    at_adm2 = reset_btn.click().run(timeout=15)
    assert not at_adm2.exception
    assert not any("Customized" in e.label for e in at_adm2.tabs[0].expander)


def test_v0491_builtin_app_profiles_and_research_fanout_sequencing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies Built-in badges, auto-sync, external update checks, and 3-model fan-out rendering."""
    from ai_brain import BRAIN_VERSION, AppProfileSpec, build_task_preset
    from src.ai.brain_bridge import create_dashboard_brain, sync_builtin_app_profiles
    from src.alerts.detectors.brain_profile import build_alert_bot_app_profile
    from src.config.settings import AppSettings
    from src.ui.views.ai_task_overlay import invalidate_ai_ui_cache
    from streamlit.testing.v1 import AppTest

    invalidate_ai_ui_cache()
    db_file = tmp_path / "v0491_builtin_seq.db"
    repo = create_brain_repository(sqlite_path=db_file)
    repo.publish_latest_brain_version(BRAIN_VERSION)
    old_alert = build_alert_bot_app_profile()
    assert old_alert is not None
    repo.save_app_profile(
        old_alert.model_copy(update={"is_builtin": False, "installed_brain_version": "0.48.1"})
    )
    repo.save_app_profile(
        AppProfileSpec(
            app_id="youtube-upload-bot",
            display_name="YouTube-Upload-Bot",
            icon="🎬",
            description="Video metadata extraction",
            app_version="0.18.1",
            installed_brain_version="0.44.2",
            tasks=[
                build_task_preset("video_analysis", task_id="video_metadata", label="Video Metadata"),
            ],
        )
    )
    repo.close()

    with create_dashboard_brain(AppSettings(brain_sqlite_path=str(db_file))) as b:
        b.set_secret("GEMINI_FREE_API_KEY", "AIzaSyFreeTestKey")
        b.set_secret("GEMINI_PAID_API_KEY", "AIzaSyPaidTestKey")
        synced = sync_builtin_app_profiles(b)
        by_id = {p.app_id: p for p in synced}
        assert by_id["alert-bot"].is_builtin is True
        assert by_id["alert-bot"].installed_brain_version == BRAIN_VERSION
        assert by_id["research-bot"].is_builtin is True
        assert by_id["youtube-upload-bot"].is_builtin is False

    monkeypatch.setenv("BRAIN_SQLITE_PATH", str(db_file))

    def _app_admin() -> None:
        import os

        from src.config.settings import AppSettings
        from src.domain.enums import AuthRole
        from src.ui.views.ai_view import render_ai_view

        render_ai_view(AppSettings(brain_sqlite_path=os.environ["BRAIN_SQLITE_PATH"]), role=AuthRole.ADMIN)

    at = AppTest.from_function(_app_admin).run(timeout=15)
    assert not at.exception
    labels = [e.label for e in at.tabs[0].expander]
    assert any("Alert-Bot" in lbl and "🧩 Built-in" in lbl and "Update available" not in lbl for lbl in labels)
    assert any("Research-Bot" in lbl and "🧩 Built-in" in lbl and "Update available" not in lbl for lbl in labels)
    assert any("YouTube-Upload-Bot" in lbl and "🟠 Update available" in lbl for lbl in labels)

    alert_exp = next(e for e in at.tabs[0].expander if "Alert-Bot" in e.label)
    assert not alert_exp.warning
    assert not any(b.key == "ai_app_del_alert-bot" for b in alert_exp.button)

    yt_exp = next(e for e in at.tabs[0].expander if "YouTube-Upload-Bot" in e.label)
    assert any("Manage app" in w.value for w in yt_exp.warning)

    res_exp = next(e for e in at.tabs[0].expander if "Research-Bot" in e.label)
    assert not res_exp.warning
    assert not any(b.key == "ai_app_del_research-bot" for b in res_exp.button)
    res_html = "\n".join(m.value for m in res_exp.markdown)
    assert "3-Model Fan-Out" in res_html
    assert "🌐 Native Grounding" in res_html
    assert "Master Merge" in res_html
    assert "Parallel" in res_html
    assert not any(s.key == "ai_task_cfg_research-bot_model_draft_mode" for s in res_exp.selectbox)
    think_sel = next(s for s in res_exp.selectbox if s.key == "ai_task_cfg_research-bot_model_draft_think")
    think_sel.set_value("low")
    save_btn = next(b for b in res_exp.button if b.key == "ai_task_cfg_research-bot_model_draft_save")
    at = save_btn.click().run(timeout=15)
    assert not at.exception
    assert any("Research-Bot" in e.label and "Customized" in e.label for e in at.tabs[0].expander)

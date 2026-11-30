"""AI-Brain Tab 5 (Check): Live-Test (Fast/Standard/Deep), Free vs Paid Compare & Benchmark-Report."""

from __future__ import annotations

import datetime
import html

import streamlit as st
import yaml
from ai_brain import (
    AIWebsearchBrain,
    BenchmarkReport,
    BrainConfigSnapshot,
    BrainDashboardState,
    BrainError,
    BrainGenerationResult,
    BrainTier,
    estimate_blended_cost_per_1m,
)

from src.ui.formatters import format_iso_timestamp
from src.ui.views.ai_sequences_tab import format_probe_badge
from src.ui.views.ai_task_overlay import invalidate_ai_ui_cache


def _set_feedback(level: str, message: str) -> None:
    st.session_state["ai_brain_feedback"] = {"level": level, "message": message}


def _snapshot_from_state(brain: AIWebsearchBrain, ui_state: BrainDashboardState | None) -> BrainConfigSnapshot:
    if ui_state is None:
        return brain.export_snapshot()
    return BrainConfigSnapshot(
        models=ui_state.models,
        tools=ui_state.tools,
        sequences={t.value: cfg for t, cfg in ui_state.sequences.items()},
        last_benchmark=ui_state.latest_benchmark,
        exported_at=datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
    )


def _render_result_meta_pills(
    res: BrainGenerationResult,
    *,
    budget_note: str,
    is_paid: bool,
    cost_label: str = "",
) -> None:
    pill_cls = "ai-seq-pill--paid" if is_paid else "ai-seq-pill--primary"
    pills = [
        f'<span class="ai-seq-pill {pill_cls}">{html.escape(res.model_used)}</span>',
        f'<span class="ai-seq-pill">{html.escape(budget_note)}</span>',
        f'<span class="ai-seq-pill">{html.escape(res.tier.value.capitalize())}</span>',
    ]
    if cost_label:
        pills.append(f'<span class="ai-seq-pill">{html.escape(cost_label)}</span>')
    if res.thinking_level:
        pills.append(f'<span class="ai-seq-pill">🧠 {html.escape(res.thinking_level)}</span>')
    pills.append(f'<span class="ai-seq-pill">⚡ {res.latency_ms} ms</span>')
    if res.pages_fetched:
        pills.append(f'<span class="ai-seq-pill">📄 {res.pages_fetched}p</span>')
    st.markdown(f'<div class="ai-seq-pills">{"".join(pills)}</div>', unsafe_allow_html=True)


def _render_single_ask_result(
    brain: AIWebsearchBrain,
    res: BrainGenerationResult,
    *,
    budget_note: str,
    is_paid: bool,
) -> None:
    cost_lbl = ""
    if is_paid:
        spec = brain.get_model(res.model_used)
        if spec is not None:
            cost_lbl = f"~${estimate_blended_cost_per_1m(spec):.2f}/1M"
    _render_result_meta_pills(res, budget_note=budget_note, is_paid=is_paid, cost_label=cost_lbl)
    st.markdown(res.text)
    if res.citations:
        with st.expander(f"🔗 Verwendete Quellen ({len(res.citations)})", expanded=False):
            for cite in res.citations:
                st.markdown(f"- [{cite.title or cite.url}]({cite.url}) (`{cite.source_tool}`)")


def _render_live_test_section(brain: AIWebsearchBrain, is_admin: bool) -> None:
    st.subheader("🧪 Brain Live-Test (Search, Ask & Compare)")
    with st.form("ai_brain_playground_form"):
        query = st.text_input("Such- oder Forschungsfrage", placeholder="z. B. Vergleich aktueller KI-Agenten-Architekturen 2026")
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        with c1:
            tier = st.selectbox("Ausführungs-Stufe", options=[BrainTier.FAST, BrainTier.STANDARD, BrainTier.DEEP], index=1, format_func=lambda t: t.value.capitalize())
        with c2:
            mode = st.selectbox(
                "Modus",
                options=[
                    "ask (Web + AI-Synthese)",
                    "compare (🆓 Free vs 💳 Paid Vergleich)",
                    "search (nur Tool-Sequenz)",
                ],
            )
        c3, c4 = st.columns(2, vertical_alignment="bottom")
        with c3:
            maps_mode = st.selectbox(
                "🗺️ Google Maps Grounding",
                options=["Auto (Geo-Smart)", "Immer aktiv", "Aus"],
                index=0,
                help="Geo-Smart aktiviert Google Maps Grounding nur bei Orts-, Adress- oder Routenbezug.",
            )
        with c4:
            allow_paid = st.checkbox(
                "💳 Kostenpflichtige Modelle/Tools nach bestem P/L einbeziehen (allow_paid)",
                value=False,
                help="Standard ist $0 (Free). Mit Opt-In wählt das Brain das beste Preis-Leistungs-Modell je Stufe (Fast ~$1.50, Standard ~$3.00, Deep ~$6.00/1M).",
            )
        submitted = st.form_submit_button("▶️ Anfrage über Brain ausführen", disabled=not is_admin, width="stretch")

    if not submitted:
        return
    if not query.strip():
        st.warning("Bitte gib eine Such- oder Forschungsfrage ein.")
        return
    use_maps: bool | None = True if maps_mode == "Immer aktiv" else (False if maps_mode == "Aus" else None)
    try:
        if mode.startswith("search"):
            budget_note = "Paid Best-P/L" if allow_paid else "0% Kosten"
            with st.spinner(f"Führe Websearch ({tier.value.capitalize()} · {budget_note}) aus..."):
                res_s = brain.search(query, tier=tier, allow_paid=allow_paid, use_maps=use_maps)
            invalidate_ai_ui_cache()
            st.caption(f"Tier: `{res_s.tier.value}` · Modus: `{budget_note}` · Latenz: `{res_s.latency_ms} ms` · Tools: `{', '.join(res_s.tools_executed) or '–'}`")
            for cite in res_s.citations:
                st.markdown(f"- **[{cite.title or cite.url}]({cite.url})** (`{cite.source_tool}`) – {cite.snippet}")
            if not res_s.citations:
                st.info("Keine Treffer von den aktiven Suchtools erhalten.")
            return

        if mode.startswith("compare"):
            with st.spinner(f"Vergleiche Free vs Paid Best-P/L parallel ({tier.value.capitalize()})..."):
                res_free, res_paid = brain.compare_free_vs_paid(query, tier=tier, use_maps=use_maps)
            invalidate_ai_ui_cache()
            col_free, col_paid = st.columns(2)
            with col_free:
                st.markdown("#### 🆓 Free ($0)")
                _render_single_ask_result(brain, res_free, budget_note="🆓 Free ($0)", is_paid=False)
            with col_paid:
                st.markdown("#### 💳 Paid Best-P/L")
                _render_single_ask_result(brain, res_paid, budget_note="💳 Paid Best-P/L", is_paid=True)
            return

        budget_note = "💳 Paid Best-P/L" if allow_paid else "🆓 Free ($0)"
        with st.spinner(f"Führe Brain Ask ({tier.value.capitalize()} · {budget_note}) aus..."):
            res_a = brain.ask(query, tier=tier, allow_paid=allow_paid, use_maps=use_maps)
        invalidate_ai_ui_cache()
        _render_single_ask_result(brain, res_a, budget_note=budget_note, is_paid=allow_paid)
    except BrainError as exc:
        st.error(f"Fehler bei Ausführung: {exc}")


def _render_latest_benchmark_section(brain: AIWebsearchBrain, ui_state: BrainDashboardState | None = None) -> None:
    st.subheader("📊 Letzter Benchmark-Testlauf")
    report: BenchmarkReport | None = ui_state.latest_benchmark if ui_state is not None else brain.get_latest_benchmark()
    if report is None:
        st.caption("Noch kein Benchmark-Testlauf ausgeführt. Starte oben 'Sync & Optimize' zur automatischen Optimierung.")
        return
    st.caption(
        f"Lauf `{report.run_id}` · Zeit: {format_iso_timestamp(report.finished_at)} · "
        f"Gesund: {report.healthy_tools_count} Tools / {report.healthy_models_count} Modelle · Query: `{report.test_query}`"
    )
    rows = [
        {
            "Typ": "Model" if e.item_type == "model" else "Tool",
            "Name": e.name,
            "ID": e.item_id,
            "Status": format_probe_badge(e.status),
            "Latenz (ms)": e.latency_ms,
            "Treffer": e.result_count,
            "Score": e.quality_score,
            "Details": e.details,
        }
        for e in sorted(report.entries, key=lambda x: (x.item_type, -x.quality_score, x.latency_ms))
    ]
    st.dataframe(
        rows,
        width="stretch",
        hide_index=True,
        column_config={"Score": st.column_config.NumberColumn("Score", format="%.1f")},
    )


def _render_snapshot_controls(brain: AIWebsearchBrain, is_admin: bool, ui_state: BrainDashboardState | None = None) -> None:
    st.subheader("📦 Export, Import & Standardkatalog")
    snapshot = _snapshot_from_state(brain, ui_state)
    snap_json = snapshot.model_dump_json(indent=2)
    snap_yaml = yaml.safe_dump(snapshot.model_dump(mode="json"), allow_unicode=True, sort_keys=False, default_flow_style=False)
    c1, c2 = st.columns(2, vertical_alignment="bottom")
    with c1:
        st.download_button("⬇️ Snapshot (JSON)", data=snap_json, file_name="ai_brain_snapshot.json", mime="application/json", width="stretch")
    with c2:
        st.download_button("⬇️ Snapshot (YAML)", data=snap_yaml, file_name="ai_brain_snapshot.yaml", mime="text/yaml", width="stretch")
    if not is_admin:
        return
    with st.expander("📥 Brain-Snapshot (JSON) importieren", expanded=False):
        raw_import = st.text_area("JSON-Snapshot einfügen", key="ai_import_json_text")
        if st.button("📥 Snapshot importieren", key="ai_import_json_btn"):
            try:
                brain.import_snapshot_json(raw_import)
                invalidate_ai_ui_cache()
                _set_feedback("success", "Brain-Snapshot erfolgreich importiert.")
            except (BrainError, ValueError) as exc:
                _set_feedback("error", f"Import fehlgeschlagen: {exc}")
            st.rerun()
    if st.button(
        "♻️ Standardkatalog zurücksetzen",
        key="ai_reset_defaults_btn",
        help="Setzt Modelle, Tools, ausgeschlossene Einträge und Tier-Sequenzen auf den Werkskatalog zurück. API-Keys im Vault bleiben erhalten.",
    ):
        brain.reset_defaults()
        invalidate_ai_ui_cache()
        _set_feedback("success", "Standardmodelle, Tools & Startsequenzen wiederhergestellt.")
        st.rerun()


def render_playground_tab(brain: AIWebsearchBrain, is_admin: bool, *, ui_state: BrainDashboardState | None = None) -> None:
    """Ermöglicht Live-Queries (inkl. Free vs Paid Compare), Benchmark-Report & Export/Import/Reset."""
    _render_live_test_section(brain, is_admin)
    st.divider()
    _render_latest_benchmark_section(brain, ui_state=ui_state)
    st.divider()
    _render_snapshot_controls(brain, is_admin, ui_state=ui_state)

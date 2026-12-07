"""AI-Brain Tab 4 (Vault): Zentraler Write-Only API-Key-Tresor (Free/Paid) & einheitlicher Flotten-Key."""

from __future__ import annotations

from typing import Any

import streamlit as st
from ai_brain import AIWebsearchBrain, BrainError, FleetAccessStatus, SecretStatusEntry
from ai_brain.access import build_fleet_access_status

from src.ui.formatters import format_iso_timestamp
from src.ui.notifications import render_dismissible_alert
from src.ui.views.ai_secret_dialog import queue_secret_dialog_on_click
from src.ui.views.ai_task_overlay import invalidate_ai_ui_cache

_TIER_LABELS: dict[str, str] = {
    "free": "🌱 Free",
    "paid": "💰 Paid",
    "legacy": "🔁 Legacy",
    "tool": "🔧 Tool",
}
_ISSUED_KEY_SESSION_KEY = "ai_vault_issued_fleet_key"  # noqa: S105
_LEGACY_HINT_DISMISSED_KEY = "ai_vault_dismissed_legacy_gemini_hint"


def _set_feedback(level: str, message: str) -> None:
    st.session_state["ai_brain_feedback"] = {"level": level, "message": message}


def _dismiss_legacy_hint() -> None:
    st.session_state[_LEGACY_HINT_DISMISSED_KEY] = True


def _format_secret_meta(entry: SecretStatusEntry) -> str:
    """Liefert eine kompakte 1-Zeilen-Statusinfo (Set-Datum, ENV-Quelle oder Nicht gesetzt)."""
    if not entry.is_configured:
        return "Nicht gesetzt"
    if entry.updated_at:
        return f"Gesetzt: {format_iso_timestamp(entry.updated_at)}"
    if "ENV" in entry.source or "Secrets" in entry.source:
        return "ENV / Secrets"
    return "Gesetzt"


def _render_secret_table_rows(
    entries: list[SecretStatusEntry], *, is_admin: bool, section_key: str
) -> None:
    with st.container(key=f"ai_vault_list_{section_key}"):
        for s in entries:
            tier_badge = _TIER_LABELS.get(s.key_tier, "🔑 Key")
            c_info, c_action = st.columns([2.2, 1.2], vertical_alignment="center")
            with c_info:
                st.markdown(f"**`{s.env_name}`** · {tier_badge}")
                st.caption(_format_secret_meta(s))
            with c_action:
                if is_admin:
                    btn_lbl = "🔄 Set (••••)" if s.is_configured else "🔑 Missing Key"
                    st.button(
                        btn_lbl,
                        key=f"ai_vault_row_btn_{s.env_name}",
                        help="Eintragen, ersetzen & testen",
                        on_click=queue_secret_dialog_on_click,
                        args=(s.env_name, None, s.model_dump()),
                        width="stretch",
                    )
                else:
                    st.caption("🟢 Set (••••)" if s.is_configured else "🔑 Missing Key")


def _render_ai_keys_section(ai_entries: list[SecretStatusEntry], *, is_admin: bool) -> None:
    st.subheader("🧠 AI API-Keys")
    st.caption(
        "Free ($0) und Paid getrennt — aktive Paid-Keys werden automatisch in Fast, Standard & Deep eingemischt."
    )
    has_vault_gemini = any(
        s.env_name in {"GEMINI_FREE_API_KEY", "GEMINI_PAID_API_KEY", "GEMINI_API_KEY"} and "Vault" in s.source
        for s in ai_entries
    )
    has_env_gemini = any(
        s.env_name == "GEMINI_API_KEY"
        and ("ENV / Streamlit Secrets" in s.source or "überschreibt" in s.source)
        for s in ai_entries
    )
    if has_vault_gemini and has_env_gemini and not st.session_state.get(_LEGACY_HINT_DISMISSED_KEY):
        render_dismissible_alert(
            "info",
            "💡 Legacy `GEMINI_API_KEY` kann in **Streamlit Cloud → App Settings → Secrets** gelöscht werden (Vault-Key aktiv).",
            key="vault_legacy_gemini",
            on_dismiss=_dismiss_legacy_hint,
        )
    _render_secret_table_rows(ai_entries, is_admin=is_admin, section_key="ai")


def _render_tool_keys_section(tool_entries: list[SecretStatusEntry], *, is_admin: bool) -> None:
    st.subheader("🔧 Tool API-Keys")
    _render_secret_table_rows(tool_entries, is_admin=is_admin, section_key="tools")


def _render_fleet_access_section(
    brain: AIWebsearchBrain,
    fleet: FleetAccessStatus,
    *,
    is_admin: bool,
) -> None:
    st.subheader("🛡️ Flotten-Key (`AI_BRAIN_KEY`)")

    issued = st.session_state.get(_ISSUED_KEY_SESSION_KEY)
    if is_admin and isinstance(issued, dict) and issued.get("connection_key"):
        conn_key = str(issued["connection_key"])
        has_turso = bool(issued.get("has_turso", False))
        st.warning("🔑 **Neuer `AI_BRAIN_KEY`** (einmalig sichtbar — in Streamlit Cloud & GitHub Secrets einfügen):")
        st.code(f'AI_BRAIN_KEY = "{conn_key}"\n', language="toml")
        if not has_turso:
            st.info(
                "ℹ️ Aktuell lokales SQLite. Für Cloud-Apps zuerst `BRAIN_TURSO_URL` & `BRAIN_TURSO_KEY` setzen und neu erzeugen."
            )
        if st.button("✅ Key kopiert — Anzeige schließen", key="ai_vault_dismiss_token_btn"):
            st.session_state.pop(_ISSUED_KEY_SESSION_KEY, None)
            st.rerun()

    action_req: str | None = None
    c_app, c_state, c_issue, c_toggle = st.columns([1.8, 1.2, 1.4, 1.2], vertical_alignment="center")
    with c_app:
        st.markdown("**Alle Apps**")
        ts_parts = [
            f"Erstellt: {format_iso_timestamp(fleet.created_at)}" if fleet.created_at else "Kein Key",
            f"Zuletzt: {format_iso_timestamp(fleet.last_used_at)}" if fleet.last_used_at else "",
        ]
        st.caption(" · ".join(p for p in ts_parts if p))
    with c_state:
        if fleet.enabled:
            st.caption("🟢 Active")
        elif fleet.has_key:
            st.caption("⛔ Disabled")
        else:
            st.caption("⚪ No Key")
    with c_issue:
        if is_admin:
            lbl = "🔄 Key rotieren" if fleet.has_key else "🔑 Key erzeugen"
            if st.button(lbl, key="ai_fleet_issue_btn", width="stretch"):
                action_req = "issue"
    with c_toggle:
        if is_admin and fleet.has_key:
            if fleet.enabled:
                if st.button("⛔ Sperren", key="ai_fleet_revoke_btn", width="stretch"):
                    action_req = "disable"
            else:
                if st.button("✅ Freigeben", key="ai_fleet_enable_btn", width="stretch"):
                    action_req = "enable"

    if action_req is not None:
        try:
            if action_req == "issue":
                conn_key, has_turso = brain.issue_fleet_key()
                st.session_state[_ISSUED_KEY_SESSION_KEY] = {
                    "connection_key": conn_key,
                    "has_turso": has_turso,
                }
                _set_feedback("success", "Neuer kompakter `AI_BRAIN_KEY` für alle Apps erzeugt (siehe Vault).")
            elif action_req == "disable":
                brain.set_fleet_enabled(False)
                _set_feedback("info", "Flotten-Zugriff (`AI_BRAIN_KEY`) sofort gesperrt.")
            elif action_req == "enable":
                brain.set_fleet_enabled(True)
                _set_feedback("success", "Flotten-Zugriff (`AI_BRAIN_KEY`) wieder freigegeben.")
            invalidate_ai_ui_cache()
        except BrainError as exc:
            _set_feedback("error", f"Flotten-Zugriff konnte nicht aktualisiert werden: {exc}")
        st.rerun()


def _render_custom_secret_form(brain: AIWebsearchBrain, known_names: list[str]) -> None:
    with st.expander("➕ Eigenen API-Key manuell speichern, ersetzen oder löschen", expanded=False):
        secret_options = [*known_names, "➕ Eigener Key-Name..."]
        c_sel, c_custom = st.columns([2, 2], vertical_alignment="bottom")
        with c_sel:
            selected_opt = st.selectbox("Secret auswählen", options=secret_options, key="ai_secret_target_select")
        with c_custom:
            custom_name = st.text_input(
                "Eigener Secret-Name (Großbuchstaben)",
                value="",
                placeholder="z. B. PERPLEXITY_API_KEY",
                disabled=(selected_opt != "➕ Eigener Key-Name..."),
                key="ai_secret_custom_name",
            )

        target_env = custom_name.strip().upper() if selected_opt == "➕ Eigener Key-Name..." else selected_opt
        with st.form(f"ai_secret_write_only_form_{selected_opt}", clear_on_submit=True):
            new_val = st.text_input(
                f"Neuen Wert für `{target_env or 'SECRET'}` komplett eintragen (überschreibt bestehenden Wert)",
                value="",
                type="password",
                placeholder="Neuen API-Key hier einfügen (bestehender Key wird nie angezeigt)...",
            )
            b_save, b_del = st.columns([2, 1], vertical_alignment="bottom")
            with b_save:
                save_clicked = st.form_submit_button("🔒 Secret sicher speichern / ersetzen", width="stretch")
            with b_del:
                del_clicked = st.form_submit_button("🗑️ Aus Vault löschen", width="stretch")

        if save_clicked:
            try:
                brain.set_secret(target_env, new_val)
                invalidate_ai_ui_cache()
                _set_feedback("success", f"Secret `{target_env}` verschlüsselt im Vault gespeichert (Write-Only).")
            except BrainError as exc:
                _set_feedback("error", f"Secret konnte nicht gespeichert werden: {exc}")
            st.rerun()

        if del_clicked:
            try:
                removed = brain.delete_secret(target_env)
                invalidate_ai_ui_cache()
                msg = f"Secret `{target_env}` aus dem Brain-Vault entfernt." if removed else f"Kein Vault-Eintrag für `{target_env}` vorhanden."
                _set_feedback("info", msg)
            except BrainError as exc:
                _set_feedback("error", f"Löschen fehlgeschlagen: {exc}")
            st.rerun()


def render_vault_tab(
    brain: AIWebsearchBrain,
    is_admin: bool,
    *,
    statuses: list[SecretStatusEntry] | None = None,
    fleet_client_record: dict[str, Any] | None = None,
) -> None:
    """Rendert den zentralen Vault-Tab für alle API-Keys (Free/Paid) & den gemeinsamen Flotten-Key."""
    resolved = statuses if statuses is not None else brain.list_secret_statuses()
    ai_entries = [s for s in resolved if s.category == "ai"]
    tool_entries = [s for s in resolved if s.category != "ai"]
    fleet = (
        build_fleet_access_status(fleet_client_record)
        if statuses is not None
        else brain.get_fleet_access_status(client_record=fleet_client_record)
    )

    _render_ai_keys_section(ai_entries, is_admin=is_admin)
    st.divider()
    _render_tool_keys_section(tool_entries, is_admin=is_admin)
    st.divider()
    _render_fleet_access_section(brain, fleet, is_admin=is_admin)

    if is_admin:
        st.divider()
        _render_custom_secret_form(brain, [s.env_name for s in resolved])

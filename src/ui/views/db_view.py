"""Turso-Cloud-Datenbankansicht für alle angebundenen App-Datenbanken."""

from __future__ import annotations

import streamlit as st

from src.checks.coordinator import FleetCheckCoordinator
from src.checks.email_alerts import dispatch_storage_alert_email_if_needed
from src.checks.storage_limits import evaluate_storage_limit
from src.config.settings import AppSettings
from src.domain.enums import AuthRole, HealthStatus
from src.domain.models import AppFleetSnapshot, DatabaseHealthSummary, StorageLimitEvaluation
from src.security.sanitization import sanitize_display_url
from src.storage.repository import SqlDashboardRepository
from src.ui.fleet_cache import is_revalidating
from src.ui.formatters import (
    build_turso_dashboard_url,
    format_freshness_caption,
    format_health_badge,
    format_iso_timestamp,
    format_storage_size,
    latest_snapshot_checked_at,
    render_markdown_table,
)
from src.ui.views.db_storage_section import (
    load_storage_policy,
    render_storage_summary_and_controls,
)
from src.ui.views.live_poller import render_live_status_poller


def _format_app_label(snap: AppFleetSnapshot) -> str:
    icon = snap.spec.icon.strip()
    return f"{icon} {snap.spec.title}" if icon else snap.spec.title


def _turso_url_for_snapshot(snap: AppFleetSnapshot) -> str:
    repo = snap.spec.github_repo.strip()
    org_hint = repo.split("/", 1)[0].strip() if "/" in repo else ""
    return build_turso_dashboard_url(snap.spec.turso_url, org_hint=org_hint)


def _render_db_issue_breakdown(db: DatabaseHealthSummary) -> None:
    """Schlüsselt DB-Verbindungs- und App-Daten-Fehler vollbreit unter den KPIs auf."""
    if db.status == HealthStatus.OFFLINE:
        st.error(f"**Turso Connection Offline:** {db.message or 'Keine Verbindung möglich.'}")
        return
    if db.status != HealthStatus.DEGRADED:
        return

    lines = [
        "**DB Status:** 🟢 Verbindung OK — Turso Cloud ist erreichbar.",
        f"**Ursache für 🟡 Degraded:** {db.error_count} offene(r) Fehler in den gespeicherten App-Daten "
        "(wird beim nächsten Check automatisch auf 🟢 Online zurückgesetzt, sobald kein Fehler mehr vorliegt):",
    ]
    for issue in db.issues:
        ts_txt = format_iso_timestamp(issue.timestamp)
        entry = f"- **{issue.source}: {issue.title}** · Status: `{issue.status}` · Stand: {ts_txt}"
        if issue.detail:
            entry += f"  \n  Grund: {issue.detail}"
        lines.append(entry)
    if not db.issues and db.message:
        lines.append(f"- {db.message}")
    st.warning("\n\n".join(lines))


def _render_single_app_db_tab(
    snap: AppFleetSnapshot,
    evaluation: StorageLimitEvaluation,
) -> None:
    db = snap.db_check
    storage_delta = None
    if evaluation.level != "disabled" and evaluation.limit_bytes > 0:
        share_pct = (max(0, db.storage_bytes) / evaluation.limit_bytes) * 100.0
        storage_delta = f"{share_pct:.1f}% of limit"

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("DB Status", format_health_badge(db.status))
    col2.metric("Total Rows", f"{db.total_rows:,}".replace(",", "."))
    col3.metric("Active Items", db.active_count)
    col4.metric("Storage", format_storage_size(db.storage_bytes), delta=storage_delta)

    caption_parts = [
        f"**Last Activity:** {format_iso_timestamp(db.last_activity_at)}",
        f"**Checked:** {format_iso_timestamp(db.checked_at)}",
    ]
    turso_link = _turso_url_for_snapshot(snap)
    if turso_link != "#":
        caption_parts.append(f"[🔗 Open in Turso]({turso_link})")
    st.caption(" • ".join(caption_parts))
    _render_db_issue_breakdown(db)

    if db.table_metrics:
        st.markdown("#### 📊 Tables")
        table_rows = [{"Table": m.table_name, "Rows": m.row_count} for m in db.table_metrics]
        st.dataframe(table_rows, width="stretch", hide_index=True)

    st.markdown("#### 🕒 Recent Records")
    if not db.recent_items:
        st.info("Keine aktuellen Datensätze gefunden oder Datenbank noch leer.")
        return

    for item in db.recent_items:
        with st.container(border=True):
            left, right = st.columns([4, 1.2])
            with left:
                is_err = item.status.lower() in {"error", "failed"}
                prefix = "⚠️ " if is_err else ""
                st.markdown(f"**{prefix}[{item.category}] {item.title}**")
                st.caption(
                    f"{item.subtitle} • Status: `{item.status}` • "
                    f"Zeit: {format_iso_timestamp(item.timestamp)}"
                )
            with right:
                safe_link = sanitize_display_url(item.url)
                if safe_link != "#":
                    st.link_button("🔗 Source", safe_link, width="stretch")


def render_db_view(
    snapshots: list[AppFleetSnapshot],
    coordinator: FleetCheckCoordinator | None = None,
    repository: SqlDashboardRepository | None = None,
    role: AuthRole = AuthRole.ADMIN,
    settings: AppSettings | None = None,
    *,
    show_header: bool = True,
) -> None:
    """Rendert die Turso-Cloud-Datenbankansicht über alle angebundenen App-Datenbanken."""
    if show_header:
        st.header(
            "🗄️ Turso DB",
            help="Live-Status, Tabellenbestände, Speicherlimit-Überwachung und jüngste Einträge aller Turso-Cloud-DBs.",
        )

    if coordinator is not None and st.button(
        "🔄 Refresh Turso DBs",
        key="db_view_refresh_btn",
        width="stretch",
        help="Prüft alle Apps, Worker & Turso-Datenbanken neu und setzt behobene Fehler sofort auf Online zurück.",
    ):
        from src.ui.fleet_cache import get_cached_fleet_by_key, set_cached_fleet

        with st.spinner("Checking Apps, Workers & Turso DBs..."):
            refreshed = coordinator.check_all_apps(repository=repository)
        disc_err = getattr(coordinator, "last_discovery_error", "")
        st.session_state["fleet_snapshots"] = refreshed
        st.session_state["fleet_discovery_error"] = disc_err
        cache_key = st.session_state.get("_fleet_cache_key")
        if isinstance(cache_key, tuple):
            set_cached_fleet(None, refreshed, disc_err, cache_key=cache_key)
            entry = get_cached_fleet_by_key(cache_key)
            if entry is not None:
                st.session_state["_fleet_cache_ts"] = entry.cached_at_monotonic
        st.session_state.pop("_steady_poll_attempt_ts", None)
        if settings is not None:
            pol = load_storage_policy(repository)
            ev = evaluate_storage_limit(
                [s for s in refreshed if s.db_check.is_configured],
                pol,
            )
            dispatch_storage_alert_email_if_needed(ev, pol, settings, repository)
        st.rerun()

    cache_key = st.session_state.get("_fleet_cache_key")
    swr_active = bool(st.session_state.get("_fleet_swr_pending")) or is_revalidating(
        cache_key if isinstance(cache_key, tuple) else None
    )
    caption_text = format_freshness_caption(
        latest_snapshot_checked_at(snapshots),
        is_revalidating=swr_active,
    )
    st.session_state["_fleet_rendered_caption"] = caption_text
    st.session_state["_fleet_caption_external_only"] = False
    st.caption(caption_text)

    configured = [s for s in snapshots if s.db_check.is_configured]
    unconfigured = [s for s in snapshots if not s.db_check.is_configured and not s.spec.is_integrated]

    if not configured:
        st.info(
            "Aktuell ist für keine der erkannten Apps eine Turso-Datenbank angebunden. "
            "Setze `<APP_SLUG>_TURSO_URL` und `<APP_SLUG>_TURSO_KEY` in den Secrets, um eine App-DB zu inspizieren."
        )
        if coordinator is not None:
            render_live_status_poller(snapshots, coordinator, enable_steady=True)
        return

    overview_rows = []
    for s in configured:
        turso_link = _turso_url_for_snapshot(s)
        overview_rows.append(
            {
                "App": _format_app_label(s),
                "Status": format_health_badge(s.db_check.status),
                "Tables": len(s.db_check.table_metrics),
                "Rows": s.db_check.total_rows,
                "Active": s.db_check.active_count,
                "Issues": s.db_check.error_count,
                "Storage": format_storage_size(s.db_check.storage_bytes),
                "Turso": f"[Open ↗]({turso_link})" if turso_link != "#" else "–",
            }
        )
    render_markdown_table(overview_rows)
    if unconfigured:
        names = ", ".join(s.spec.title for s in unconfigured)
        st.caption(
            f"Apps without Turso DB: {names}",
            help="Set `<APP_SLUG>_TURSO_URL` and `<APP_SLUG>_TURSO_KEY` in Secrets to connect an app database.",
        )

    _, evaluation = render_storage_summary_and_controls(
        configured,
        repository=repository,
        is_admin=(role == AuthRole.ADMIN),
    )
    st.divider()

    tab_labels = [f"{_format_app_label(s)} DB" for s in configured]
    tab_slugs = [s.spec.app_id for s in configured]
    raw_db_tab = str(st.query_params.get("db_tab") or st.query_params.get("db_view_tabs") or "").strip()
    default_db_tab = tab_labels[0]
    if raw_db_tab in tab_slugs:
        default_db_tab = tab_labels[tab_slugs.index(raw_db_tab)]
    elif raw_db_tab in tab_labels:
        default_db_tab = raw_db_tab
    try:
        tabs = st.tabs(tab_labels, default=default_db_tab, key="db_view_tabs")
    except TypeError:
        try:
            tabs = st.tabs(tab_labels, key="db_view_tabs")
        except TypeError:
            tabs = st.tabs(tab_labels)
    for idx, snap in enumerate(configured):
        with tabs[idx]:
            _render_single_app_db_tab(snap, evaluation)

    from src.ui.task_overlay import render_tab_url_sync_bridge

    render_tab_url_sync_bridge("db_tab", tab_slugs)
    if coordinator is not None:
        render_live_status_poller(snapshots, coordinator, enable_steady=True)

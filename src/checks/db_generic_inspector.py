"""Generische SQLite-/Turso-Schema-Inspektion ohne feste App- oder Tabellen-Verdrahtung."""

from __future__ import annotations

from dataclasses import dataclass

from src.config.constants import (
    MAX_DB_ISSUES_PER_APP,
    MAX_INSPECTED_TABLES_PER_DB,
    MAX_RECENT_ITEMS_PER_APP,
    MAX_SAMPLED_TABLES_PER_DB,
)
from src.domain.exceptions import StorageError, ValidationError
from src.domain.models import DatabaseIssue, DatabaseRecentItem, DatabaseTableMetric
from src.security.sanitization import (
    quote_sql_identifier,
    sanitize_display_url,
    validate_sql_identifier,
)
from src.storage.executor import SqlExecutor

_TITLE_COLS = (
    "title",
    "topic",
    "headline",
    "name",
    "video_title",
    "subject",
    "rule_title",
    "briefing_date",
    "profile_name",
    "job_name",
    "video_id",
    "run_id",
    "key",
    "id",
)
_STATUS_COLS = ("status", "state", "conclusion", "result")
_ERROR_COLS = (
    "last_error",
    "error_message",
    "error",
    "error_detail",
    "error_text",
    "failure_reason",
    "reason",
    "message",
    "details",
    "summary",
)
_FAIL_COUNT_COLS = ("consecutive_failures", "failure_count", "error_count")
_TS_COLS = (
    "updated_at",
    "completed_at",
    "finished_at",
    "ended_at",
    "last_checked_at",
    "published_at",
    "executed_at",
    "run_at",
    "started_at",
    "created_at",
    "logged_at",
    "timestamp",
)
_SUBTITLE_COLS = ("subtitle", "source", "category", "phase", "last_value_text", "measured_display", "model_used", "description", "detector_type")
_URL_COLS = ("url", "target_url", "source_url", "video_url", "html_url")
_ACTIVE_STATES = ("active", "running", "queued", "pending", "scheduled")
_INACTIVE_STATES = ("paused", "disabled", "archived", "cancelled")
_ERROR_STATES = ("error", "failed")
_OK_STATES = ("completed", "success", "succeeded", "ok", "uploaded", "published", "done", "resolved")


@dataclass(frozen=True)
class GenericDbInspectionDetails:
    """Generisch ermittelte Aktivitäten, Zähler und offene Fehler einer App-Datenbank."""

    items: tuple[DatabaseRecentItem, ...] = ()
    active_count: int = 0
    error_count: int = 0
    last_activity: str = ""
    issues: tuple[DatabaseIssue, ...] = ()


def discover_database_tables(executor: SqlExecutor) -> list[str]:
    """Ermittelt alle regulären Benutzertabellen sicher über `sqlite_master`."""
    rows = executor.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
        "ORDER BY name ASC LIMIT ?",
        (MAX_INSPECTED_TABLES_PER_DB,),
    ).rows
    tables: list[str] = []
    for row in rows:
        raw_name = str(row.get("name", "") or "").strip()
        try:
            tables.append(validate_sql_identifier(raw_name))
        except ValidationError:
            continue
    return tables


def _find_col(cols_by_lower: dict[str, str], candidates: tuple[str, ...]) -> str:
    for cand in candidates:
        if cand in cols_by_lower:
            return cols_by_lower[cand]
    return ""


def _read_table_columns(executor: SqlExecutor, table_name: str) -> dict[str, str]:
    q_table = quote_sql_identifier(table_name)
    rows = executor.execute(f"PRAGMA table_info({q_table})").rows
    mapping: dict[str, str] = {}
    for row in rows:
        raw = str(row.get("name", "") or "").strip()
        try:
            safe = validate_sql_identifier(raw)
            mapping[safe.lower()] = safe
        except ValidationError:
            continue
    return mapping


def _format_table_label(table_name: str) -> str:
    return " ".join(part.capitalize() for part in table_name.split("_") if part) or table_name


def _find_fallback_ts_col(cols: dict[str, str], primary_ts_col: str) -> str:
    """Findet eine sekundäre Zeitstempel-Spalte (z. B. `started_at` wenn `finished_at` leer ist)."""
    for cand in ("started_at", "created_at", "run_at"):
        if cand in cols and cols[cand] != primary_ts_col:
            return cols[cand]
    return ""


def _build_status_error_filter(
    executor: SqlExecutor,
    q_tbl: str,
    q_st: str,
    ts_col: str,
    fallback_ts_col: str,
) -> tuple[str, str, tuple[object, ...]]:
    """Erstellt WHERE/ORDER-Klausel für Status-Fehler inkl. Auto-Resolution über Zeitstempel oder rowid."""
    err_list = ", ".join(f"'{s}'" for s in _ERROR_STATES)
    ok_list = ", ".join(f"'{s}'" for s in _OK_STATES)

    if ts_col:
        q_ts = quote_sql_identifier(ts_col)
        ts_expr = (
            f"COALESCE(NULLIF({q_ts}, ''), {quote_sql_identifier(fallback_ts_col)})"
            if fallback_ts_col
            else f"COALESCE({q_ts}, '')"
        )
        ok_rows = executor.execute(
            f"SELECT MAX({ts_expr}) AS last_ok FROM {q_tbl} WHERE LOWER(COALESCE({q_st}, '')) IN ({ok_list})"  # noqa: S608
        ).rows
        last_ok = str(ok_rows[0].get("last_ok", "") or "") if ok_rows else ""
        return (
            f"LOWER(COALESCE({q_st}, '')) IN ({err_list}) AND (? = '' OR {ts_expr} > ?)",
            f"ORDER BY {ts_expr} DESC",
            (last_ok, last_ok),
        )

    try:
        ok_rows = executor.execute(
            f"SELECT MAX(rowid) AS last_ok_rowid FROM {q_tbl} WHERE LOWER(COALESCE({q_st}, '')) IN ({ok_list})"  # noqa: S608
        ).rows
        last_ok_rowid = int(ok_rows[0].get("last_ok_rowid") or 0) if ok_rows else 0
    except StorageError:
        return f"LOWER(COALESCE({q_st}, '')) IN ({err_list})", "", ()

    if last_ok_rowid > 0:
        return (
            f"LOWER(COALESCE({q_st}, '')) IN ({err_list}) AND rowid > ?",
            "ORDER BY rowid DESC",
            (last_ok_rowid,),
        )
    return f"LOWER(COALESCE({q_st}, '')) IN ({err_list})", "ORDER BY rowid DESC", ()


def _collect_table_errors(
    executor: SqlExecutor,
    table_name: str,
    cols: dict[str, str],
) -> tuple[int, int, list[DatabaseIssue]]:
    """Zählt aktive Elemente und offene Fehler generisch anhand von Status-/Fehler-Spalten."""
    status_col = _find_col(cols, _STATUS_COLS)
    fail_col = _find_col(cols, _FAIL_COUNT_COLS)
    if not status_col and not fail_col:
        return 0, 0, []

    q_tbl = quote_sql_identifier(table_name)
    title_col = _find_col(cols, _TITLE_COLS)
    err_col = _find_col(cols, _ERROR_COLS)
    ts_col = _find_col(cols, _TS_COLS)
    fallback_ts_col = _find_fallback_ts_col(cols, ts_col) if ts_col else ""
    url_col = _find_col(cols, _URL_COLS)
    active_cnt = 0

    if status_col:
        q_st = quote_sql_identifier(status_col)
        act_list = ", ".join(f"'{s}'" for s in _ACTIVE_STATES)
        res = executor.execute(
            f"SELECT COUNT(*) AS cnt FROM {q_tbl} WHERE LOWER(COALESCE({q_st}, '')) IN ({act_list})"  # noqa: S608
        ).rows
        active_cnt = int(res[0].get("cnt", 0) or 0) if res else 0

    select_cols = [
        c for c in dict.fromkeys((title_col, status_col, err_col, fail_col, ts_col, fallback_ts_col, url_col)) if c
    ]
    if not select_cols:
        return active_cnt, 0, []
    q_select = ", ".join(quote_sql_identifier(c) for c in select_cols)

    err_list = ", ".join(f"'{s}'" for s in _ERROR_STATES)
    inactive_list = ", ".join(f"'{s}'" for s in _INACTIVE_STATES)
    params: tuple[object, ...] = ()

    if fail_col:
        q_fail = quote_sql_identifier(fail_col)
        if status_col:
            q_st = quote_sql_identifier(status_col)
            where = (
                f"LOWER(COALESCE({q_st}, '')) NOT IN ({inactive_list}) "
                f"AND (LOWER(COALESCE({q_st}, '')) IN ({err_list}) OR COALESCE({q_fail}, 0) > 0)"
            )
        else:
            where = f"COALESCE({q_fail}, 0) > 0"
        order = f"ORDER BY COALESCE({q_fail}, 0) DESC"
    else:
        where, order, params = _build_status_error_filter(
            executor, q_tbl, quote_sql_identifier(status_col), ts_col, fallback_ts_col
        )

    rows = executor.execute(
        f"SELECT {q_select} FROM {q_tbl} WHERE {where} {order} LIMIT ?",  # noqa: S608
        (*params, MAX_DB_ISSUES_PER_APP),
    ).rows
    issues: list[DatabaseIssue] = []
    source_lbl = _format_table_label(table_name)
    for row in rows:
        raw_status = str(row.get(status_col, "error") or "error") if status_col else "error"
        fails = int(row.get(fail_col, 0) or 0) if fail_col else 0
        status_txt = f"{raw_status} ({fails}× fehlgeschlagen)" if fails > 0 else raw_status
        detail = str(row.get(err_col, "") or "").strip()[:220] if err_col else ""
        ts_val = str(row.get(ts_col, "") or "") if ts_col else ""
        if not ts_val and fallback_ts_col:
            ts_val = str(row.get(fallback_ts_col, "") or "")
        issues.append(
            DatabaseIssue(
                source=source_lbl,
                title=str(row.get(title_col, source_lbl) or source_lbl)[:120] if title_col else source_lbl,
                status=status_txt,
                detail=detail or "Fehlerhafter Datensatz in der App-Datenbank.",
                timestamp=ts_val,
                url=sanitize_display_url(str(row.get(url_col, "") or "")) if url_col else "#",
            )
        )
    return active_cnt, len(rows), issues


def _sample_recent_rows(
    executor: SqlExecutor,
    table_name: str,
    cols: dict[str, str],
) -> list[DatabaseRecentItem]:
    q_tbl = quote_sql_identifier(table_name)
    title_col = _find_col(cols, _TITLE_COLS)
    sub_col = _find_col(cols, _SUBTITLE_COLS)
    status_col = _find_col(cols, _STATUS_COLS)
    err_col = _find_col(cols, _ERROR_COLS)
    ts_col = _find_col(cols, _TS_COLS)
    url_col = _find_col(cols, _URL_COLS)
    selected = [c for c in dict.fromkeys((title_col, sub_col, status_col, err_col, ts_col, url_col)) if c]
    if not selected:
        return []
    q_select = ", ".join(quote_sql_identifier(c) for c in selected)
    order = f"ORDER BY {quote_sql_identifier(ts_col)} DESC" if ts_col else "ORDER BY rowid DESC"
    rows = executor.execute(f"SELECT {q_select} FROM {q_tbl} {order} LIMIT ?", (4,)).rows  # noqa: S608
    category = _format_table_label(table_name)
    items: list[DatabaseRecentItem] = []
    for row in rows:
        title = str(row.get(title_col, "") or "").strip()[:120] if title_col else category
        subtitle = str(row.get(sub_col, "") or "").strip()[:100] if sub_col else ""
        err_txt = str(row.get(err_col, "") or "").strip()[:70] if err_col else ""
        if err_txt:
            subtitle = f"{subtitle} · ⚠️ {err_txt}" if subtitle else f"⚠️ {err_txt}"
        status = str(row.get(status_col, "saved") or "saved") if status_col else "saved"
        ts = str(row.get(ts_col, "") or "") if ts_col else ""
        url = sanitize_display_url(str(row.get(url_col, "") or "")) if url_col else "#"
        items.append(
            DatabaseRecentItem(
                category=category,
                title=title or category,
                subtitle=subtitle[:120],
                status=status,
                timestamp=ts,
                url="" if url == "#" else url,
            )
        )
    return items


def inspect_generic_database_details(
    executor: SqlExecutor,
    metrics: list[DatabaseTableMetric],
) -> GenericDbInspectionDetails:
    """Liest Aktivitäten, Zähler und akute Fehler vollständig generisch aus allen Tabellen."""
    non_empty = [m for m in metrics if m.row_count > 0][:MAX_SAMPLED_TABLES_PER_DB]
    all_items: list[DatabaseRecentItem] = []
    all_issues: list[DatabaseIssue] = []
    total_active = 0
    total_errors = 0

    for metric in non_empty:
        try:
            cols = _read_table_columns(executor, metric.table_name)
            if not cols:
                continue
            active_cnt, err_cnt, issues = _collect_table_errors(executor, metric.table_name, cols)
            total_active += active_cnt
            total_errors += err_cnt
            all_issues.extend(issues)
            all_items.extend(_sample_recent_rows(executor, metric.table_name, cols))
        except (StorageError, ValidationError):
            continue

    all_items.sort(key=lambda item: item.timestamp, reverse=True)
    trimmed_items = tuple(all_items[:MAX_RECENT_ITEMS_PER_APP])
    last_ts = next((item.timestamp for item in trimmed_items if item.timestamp), "")
    if not last_ts and all_issues:
        last_ts = next((iss.timestamp for iss in all_issues if iss.timestamp), "")

    return GenericDbInspectionDetails(
        items=trimmed_items,
        active_count=total_active or len(trimmed_items),
        error_count=total_errors,
        last_activity=last_ts,
        issues=tuple(all_issues[:MAX_DB_ISSUES_PER_APP]),
    )

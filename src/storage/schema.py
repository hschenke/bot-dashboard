"""Idempotentes Datenbankschema für die eigene Historie des Bot-Dashboards."""

from __future__ import annotations

DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS fleet_check_logs (
        id TEXT PRIMARY KEY,
        app_id TEXT NOT NULL,
        overall_status TEXT NOT NULL,
        url_status TEXT NOT NULL,
        url_latency_ms INTEGER NOT NULL DEFAULT 0,
        workflow_state TEXT NOT NULL,
        db_status TEXT NOT NULL,
        db_total_rows INTEGER NOT NULL DEFAULT 0,
        summary_text TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_fleet_check_logs_created
    ON fleet_check_logs (created_at DESC)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_fleet_check_logs_app
    ON fleet_check_logs (app_id, created_at DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS dashboard_settings (
        setting_key TEXT PRIMARY KEY,
        setting_value TEXT NOT NULL
    )
    """,
)

AUTH_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS dashboard_auth_sessions (
        session_id TEXT PRIMARY KEY,
        fp_tag TEXT NOT NULL,
        device_key_tag TEXT NOT NULL,
        issued_at INTEGER NOT NULL,
        expires_at INTEGER NOT NULL,
        revoked INTEGER NOT NULL DEFAULT 0,
        revoked_at INTEGER NOT NULL DEFAULT 0,
        last_seen_at INTEGER NOT NULL DEFAULT 0
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS dashboard_auth_policy (
        policy_key TEXT PRIMARY KEY,
        policy_value TEXT NOT NULL
    )
    """,
)

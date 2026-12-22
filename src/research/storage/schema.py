"""SQL schema DDL for SQLite and Turso (compatible with standalone research-bot DB)."""

from __future__ import annotations

SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS research_jobs (
        id TEXT PRIMARY KEY,
        topic TEXT NOT NULL,
        focus_instructions TEXT NOT NULL DEFAULT '',
        depth TEXT NOT NULL DEFAULT 'free',
        report_format TEXT NOT NULL DEFAULT 'compact',
        language TEXT NOT NULL DEFAULT 'de',
        notify_email TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL DEFAULT 'queued',
        phase TEXT NOT NULL DEFAULT 'queued',
        progress_percent INTEGER NOT NULL DEFAULT 0,
        status_message TEXT NOT NULL DEFAULT '',
        error_message TEXT NOT NULL DEFAULT '',
        cancel_requested INTEGER NOT NULL DEFAULT 0,
        email_sent INTEGER NOT NULL DEFAULT 0,
        worker_id TEXT NOT NULL DEFAULT '',
        plan_json TEXT NOT NULL DEFAULT '',
        baseline_markdown TEXT NOT NULL DEFAULT '',
        findings_json TEXT NOT NULL DEFAULT '[]',
        progress_log_json TEXT NOT NULL DEFAULT '[]',
        created_at TEXT NOT NULL,
        started_at TEXT,
        completed_at TEXT,
        heartbeat_at TEXT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS research_reports (
        job_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        topic TEXT NOT NULL,
        depth TEXT NOT NULL,
        language TEXT NOT NULL,
        executive_summary TEXT NOT NULL,
        key_takeaways_json TEXT NOT NULL DEFAULT '[]',
        content_markdown TEXT NOT NULL,
        citations_json TEXT NOT NULL DEFAULT '[]',
        duration_seconds INTEGER NOT NULL DEFAULT 0,
        estimated_cost_usd REAL,
        input_tokens INTEGER NOT NULL DEFAULT 0,
        output_tokens INTEGER NOT NULL DEFAULT 0,
        thought_tokens INTEGER NOT NULL DEFAULT 0,
        model_drafts_json TEXT NOT NULL DEFAULT '[]',
        merger_model_id TEXT NOT NULL DEFAULT '',
        models_succeeded INTEGER NOT NULL DEFAULT 0,
        models_attempted INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS app_domain_config (
        config_key TEXT PRIMARY KEY,
        config_json TEXT NOT NULL DEFAULT '{}',
        updated_at TEXT NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON research_jobs(status, created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_jobs_heartbeat ON research_jobs(status, heartbeat_at);",
    "CREATE INDEX IF NOT EXISTS idx_reports_created ON research_reports(created_at DESC);",
)

MIGRATION_STATEMENTS: tuple[str, ...] = (
    "ALTER TABLE research_jobs ADD COLUMN report_format TEXT NOT NULL DEFAULT 'compact'",
    "ALTER TABLE research_reports ADD COLUMN estimated_cost_usd REAL",
    "ALTER TABLE research_reports ADD COLUMN input_tokens INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE research_reports ADD COLUMN output_tokens INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE research_reports ADD COLUMN thought_tokens INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE research_reports ADD COLUMN model_drafts_json TEXT NOT NULL DEFAULT '[]'",
    "ALTER TABLE research_reports ADD COLUMN merger_model_id TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE research_reports ADD COLUMN models_succeeded INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE research_reports ADD COLUMN models_attempted INTEGER NOT NULL DEFAULT 0",
)

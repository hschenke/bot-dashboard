"""SQL persistence for completed research reports and model draft provenance."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime

from src.research.constants import DEFAULT_REPORTS_LIST_LIMIT
from src.research.models import ResearchReport
from src.research.storage.row_mapper import map_row_to_report
from src.storage.executor import SqlExecutor


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class ReportStore:
    """Parameterized SQL operations for `research_reports`."""

    def __init__(self, executor: SqlExecutor) -> None:
        self._executor = executor

    def _is_job_still_active(self, clean_id: str) -> bool:
        res = self._executor.execute(
            "SELECT status, cancel_requested FROM research_jobs WHERE id = ? LIMIT 1",
            (clean_id,),
        )
        if not res.rows:
            return False
        row = res.rows[0]
        return not bool(int(row.get("cancel_requested") or 0)) and row.get("status") != "cancelled"

    def persist_completed_report(
        self,
        job_id: str,
        report: ResearchReport,
        status_note: str | None = None,
    ) -> None:
        clean_id = job_id.strip()
        if not self._is_job_still_active(clean_id):
            return
        now_iso = _utc_now_iso()
        final_msg = (status_note or "Research completed.").strip()[:240]
        upsert_sql = """
            INSERT INTO research_reports (
                job_id, title, topic, depth, language, executive_summary,
                key_takeaways_json, content_markdown, citations_json,
                duration_seconds, estimated_cost_usd, input_tokens,
                output_tokens, thought_tokens, model_drafts_json,
                merger_model_id, models_succeeded, models_attempted, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                title = excluded.title,
                executive_summary = excluded.executive_summary,
                key_takeaways_json = excluded.key_takeaways_json,
                content_markdown = excluded.content_markdown,
                citations_json = excluded.citations_json,
                duration_seconds = excluded.duration_seconds,
                estimated_cost_usd = excluded.estimated_cost_usd,
                input_tokens = excluded.input_tokens,
                output_tokens = excluded.output_tokens,
                thought_tokens = excluded.thought_tokens,
                model_drafts_json = excluded.model_drafts_json,
                merger_model_id = excluded.merger_model_id,
                models_succeeded = excluded.models_succeeded,
                models_attempted = excluded.models_attempted
        """
        update_job_sql = """
            UPDATE research_jobs
            SET status = 'completed',
                phase = 'completed',
                progress_percent = 100,
                status_message = ?,
                completed_at = ?,
                heartbeat_at = ?
            WHERE id = ? AND cancel_requested = 0 AND status != 'cancelled'
        """
        drafts_json = json.dumps([d.model_dump() for d in report.model_drafts], ensure_ascii=False)
        self._executor.execute_batch(
            [
                (
                    upsert_sql,
                    (
                        report.job_id,
                        report.title,
                        report.topic,
                        report.depth.value,
                        report.language,
                        report.executive_summary,
                        json.dumps(report.key_takeaways, ensure_ascii=False),
                        report.content_markdown,
                        json.dumps([c.model_dump() for c in report.citations], ensure_ascii=False),
                        report.duration_seconds,
                        report.estimated_cost_usd,
                        report.input_tokens,
                        report.output_tokens,
                        report.thought_tokens,
                        drafts_json,
                        report.merger_model_id,
                        report.models_succeeded,
                        report.models_attempted,
                        report.created_at or now_iso,
                    ),
                ),
                (update_job_sql, (final_msg, now_iso, now_iso, clean_id)),
            ]
        )

    def get_report(self, job_id: str) -> ResearchReport | None:
        res = self._executor.execute(
            "SELECT * FROM research_reports WHERE job_id = ? LIMIT 1",
            (job_id.strip(),),
        )
        return map_row_to_report(res.rows[0]) if res.rows else None

    def get_report_costs(self, job_ids: Sequence[str]) -> dict[str, float]:
        clean_ids = list(dict.fromkeys(jid.strip() for jid in job_ids if jid and jid.strip()))
        if not clean_ids:
            return {}
        placeholders = ", ".join("?" for _ in clean_ids)
        sql = (
            f"SELECT job_id, estimated_cost_usd FROM research_reports "  # noqa: S608
            f"WHERE job_id IN ({placeholders}) AND estimated_cost_usd IS NOT NULL"
        )
        res = self._executor.execute(sql, tuple(clean_ids))
        costs: dict[str, float] = {}
        for row in res.rows:
            raw_val = row.get("estimated_cost_usd")
            if raw_val is None:
                continue
            try:
                costs[str(row["job_id"])] = max(0.0, float(raw_val))
            except (TypeError, ValueError):
                continue
        return costs

    def get_report_model_counts(self, job_ids: Sequence[str]) -> dict[str, tuple[int, int]]:
        clean_ids = list(dict.fromkeys(jid.strip() for jid in job_ids if jid and jid.strip()))
        if not clean_ids:
            return {}
        placeholders = ", ".join("?" for _ in clean_ids)
        sql = (
            f"SELECT job_id, models_succeeded, models_attempted FROM research_reports "  # noqa: S608
            f"WHERE job_id IN ({placeholders}) AND models_attempted > 0"
        )
        res = self._executor.execute(sql, tuple(clean_ids))
        out: dict[str, tuple[int, int]] = {}
        for row in res.rows:
            out[str(row["job_id"])] = (
                max(0, int(row.get("models_succeeded") or 0)),
                max(0, int(row.get("models_attempted") or 0)),
            )
        return out

    def list_reports(
        self,
        search_query: str = "",
        limit: int = DEFAULT_REPORTS_LIST_LIMIT,
    ) -> list[ResearchReport]:
        safe_limit = max(1, min(limit, 200))
        cleaned = search_query.strip()
        if cleaned:
            pattern = f"%{cleaned}%"
            sql = """
                SELECT * FROM research_reports
                WHERE title LIKE ? OR topic LIKE ? OR executive_summary LIKE ? OR content_markdown LIKE ?
                ORDER BY created_at DESC
                LIMIT ?
            """
            params: tuple[str | int, ...] = (pattern, pattern, pattern, pattern, safe_limit)
        else:
            sql = "SELECT * FROM research_reports ORDER BY created_at DESC LIMIT ?"
            params = (safe_limit,)
        res = self._executor.execute(sql, params)
        return [map_row_to_report(row) for row in res.rows]

    def delete_job_and_report(self, job_id: str) -> bool:
        clean_id = job_id.strip()
        results = self._executor.execute_batch(
            [
                ("DELETE FROM research_reports WHERE job_id = ?", (clean_id,)),
                ("DELETE FROM research_jobs WHERE id = ?", (clean_id,)),
            ]
        )
        return any(r.affected_rows > 0 for r in results)

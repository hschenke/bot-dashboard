"""Einheitliches Repository (100 % parametrisiertes SQL) für SQLite und Turso Cloud."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from src.alerts.enums import AiBrainTier, RuleStatus
from src.alerts.models import AlertEvent, AlertRule, CheckLogEntry, DiscoveredItem
from src.alerts.settings import EDITABLE_ALERT_SETTING_KEYS, AppSettings
from src.alerts.storage.row_mappers import (
    map_row_to_check_log,
    map_row_to_event,
    map_row_to_rule,
    serialize_channels,
    serialize_items,
    serialize_threshold,
)
from src.alerts.storage.schema import DDL_STATEMENTS
from src.storage.executor import SqlExecutor
from src.storage.sqlite_executor import SqliteExecutor
from src.storage.turso_executor import TursoExecutor

logger = logging.getLogger(__name__)
_INITIALIZED_ALERT_BACKENDS: set[str] = set()
_ALERT_INIT_LOCK = threading.Lock()


class SqlAlertRepository:
    """Persistenz-Fassade ohne dupliziertes SQL für Regeln, Treffer-Historie und Deduplizierung."""

    def __init__(self, executor: SqlExecutor) -> None:
        self._executor = executor
        identity = self.cache_identity
        if identity and identity.startswith("turso:"):
            with _ALERT_INIT_LOCK:
                already_ready = identity in _INITIALIZED_ALERT_BACKENDS
            if not already_ready:
                self.initialize_schema()
                with _ALERT_INIT_LOCK:
                    _INITIALIZED_ALERT_BACKENDS.add(identity)
            return
        self.initialize_schema()

    @property
    def backend_name(self) -> str:
        return self._executor.backend_name

    @property
    def cache_identity(self) -> str | None:
        val = getattr(self._executor, "cache_identity", None)
        return val if isinstance(val, str) and val else None

    @property
    def is_remote(self) -> bool:
        return bool(getattr(self._executor, "is_remote", False))

    def initialize_schema(self) -> None:
        """Führt alle DDL-Migrationen idempotent aus."""
        self._executor.execute_batch([(ddl, ()) for ddl in DDL_STATEMENTS])
        self._ensure_check_logs_details_column()
        self._ensure_rule_columns()

    def _ensure_check_logs_details_column(self) -> None:
        res = self._executor.execute("PRAGMA table_info(alert_check_logs)")
        cols = {str(row.get("name") or "") for row in res.rows}
        if "details_json" not in cols:
            self._executor.execute(
                "ALTER TABLE alert_check_logs ADD COLUMN details_json TEXT NOT NULL DEFAULT ''"
            )

    def _ensure_rule_columns(self) -> None:
        res = self._executor.execute("PRAGMA table_info(alert_rules)")
        cols = {str(row.get("name") or "") for row in res.rows}
        if "last_triggered_value" not in cols:
            self._executor.execute(
                "ALTER TABLE alert_rules ADD COLUMN last_triggered_value REAL"
            )
        if "ai_tier" not in cols:
            self._executor.execute(
                "ALTER TABLE alert_rules ADD COLUMN ai_tier TEXT NOT NULL DEFAULT 'free'"
            )
        self._migrate_legacy_ai_tiers()

    def _migrate_legacy_ai_tiers(self) -> None:
        """Migriert Legacy-Werte (`fast` -> `free`, `standard`/`deep` -> `paid`) idempotent."""
        self._executor.execute_batch(
            [
                (
                    "UPDATE alert_rules SET ai_tier = ? WHERE LOWER(ai_tier) = ?",
                    (AiBrainTier.FREE.value, "fast"),
                ),
                (
                    "UPDATE alert_rules SET ai_tier = ? WHERE LOWER(ai_tier) IN (?, ?)",
                    (AiBrainTier.PAID.value, "standard", "deep"),
                ),
            ]
        )

    def upsert_rule(self, rule: AlertRule) -> None:
        """Erstellt oder aktualisiert eine Alert-Regel vollständig parametrisiert."""
        sql = """
        INSERT INTO alert_rules (
            id, title, user_prompt, detector_type, status,
            search_query, target_url, condition_description, threshold_json,
            trigger_mode, check_interval_minutes, cooldown_minutes,
            notify_on_first_match, notify_email, channels_json,
            ai_tier,
            last_checked_at, next_check_at, last_triggered_at, last_triggered_value,
            last_condition_met, last_value_text, last_content_hash,
            last_error, consecutive_failures, total_triggers, baseline_seeded,
            created_at, updated_at
        ) VALUES (
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?,
            ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?
        )
        ON CONFLICT(id) DO UPDATE SET
            title = excluded.title,
            user_prompt = excluded.user_prompt,
            detector_type = excluded.detector_type,
            status = excluded.status,
            search_query = excluded.search_query,
            target_url = excluded.target_url,
            condition_description = excluded.condition_description,
            threshold_json = excluded.threshold_json,
            trigger_mode = excluded.trigger_mode,
            check_interval_minutes = excluded.check_interval_minutes,
            cooldown_minutes = excluded.cooldown_minutes,
            notify_on_first_match = excluded.notify_on_first_match,
            notify_email = excluded.notify_email,
            channels_json = excluded.channels_json,
            ai_tier = excluded.ai_tier,
            last_checked_at = excluded.last_checked_at,
            next_check_at = excluded.next_check_at,
            last_triggered_at = excluded.last_triggered_at,
            last_triggered_value = excluded.last_triggered_value,
            last_condition_met = excluded.last_condition_met,
            last_value_text = excluded.last_value_text,
            last_content_hash = excluded.last_content_hash,
            last_error = excluded.last_error,
            consecutive_failures = excluded.consecutive_failures,
            total_triggers = excluded.total_triggers,
            baseline_seeded = excluded.baseline_seeded,
            updated_at = excluded.updated_at
        """
        params = (
            rule.id,
            rule.title,
            rule.user_prompt,
            rule.detector_type.value,
            rule.status.value,
            rule.search_query,
            rule.target_url,
            rule.condition_description,
            serialize_threshold(rule.threshold),
            rule.trigger_mode.value,
            rule.check_interval_minutes,
            rule.cooldown_minutes,
            int(rule.notify_on_first_match),
            rule.notify_email,
            serialize_channels(rule.channels),
            rule.ai_tier.value,
            rule.last_checked_at,
            rule.next_check_at,
            rule.last_triggered_at,
            rule.last_triggered_value,
            int(rule.last_condition_met),
            rule.last_value_text,
            rule.last_content_hash,
            rule.last_error,
            rule.consecutive_failures,
            rule.total_triggers,
            int(rule.baseline_seeded),
            rule.created_at,
            rule.updated_at,
        )
        self._executor.execute(sql, params)

    def get_rule(self, rule_id: str) -> AlertRule | None:
        """Lädt eine einzelne Alert-Regel anhand ihrer ID."""
        res = self._executor.execute("SELECT * FROM alert_rules WHERE id = ?", (rule_id,))
        return map_row_to_rule(res.rows[0]) if res.rows else None

    def list_rules(self, status: RuleStatus | None = None) -> list[AlertRule]:
        """Listet alle Regeln (optional nach Status gefiltert), neueste zuerst."""
        if status is not None:
            res = self._executor.execute(
                "SELECT * FROM alert_rules WHERE status = ? ORDER BY created_at DESC",
                (status.value,),
            )
        else:
            res = self._executor.execute("SELECT * FROM alert_rules ORDER BY created_at DESC")
        return [map_row_to_rule(row) for row in res.rows]

    def delete_rule(self, rule_id: str) -> bool:
        """Löscht eine Regel inklusive gemerkter Seen-Items und Prüf-Logs."""
        results = self._executor.execute_batch(
            [
                ("DELETE FROM alert_seen_items WHERE rule_id = ?", (rule_id,)),
                ("DELETE FROM alert_check_logs WHERE rule_id = ?", (rule_id,)),
                ("DELETE FROM alert_rules WHERE id = ?", (rule_id,)),
            ]
        )
        return results[-1].affected_rows > 0

    def set_rule_status(self, rule_id: str, status: RuleStatus, updated_at: str) -> None:
        """Aktualisiert den Status (`active`, `paused`, `error`) einer Regel."""
        self._executor.execute(
            "UPDATE alert_rules SET status = ?, updated_at = ?, locked_until = '' WHERE id = ?",
            (status.value, updated_at, rule_id),
        )

    def claim_due_rules(
        self,
        now_iso: str,
        lock_until_iso: str,
        worker_id: str,
        limit: int = 25,
    ) -> list[AlertRule]:
        """Reserviert atomar alle fälligen aktiven Regeln gegen parallele Doppelausführung."""
        candidates = self._executor.execute(
            """
            SELECT id FROM alert_rules
            WHERE status = 'active'
              AND (next_check_at = '' OR next_check_at <= ?)
              AND (locked_until = '' OR locked_until <= ?)
            ORDER BY next_check_at ASC
            LIMIT ?
            """,
            (now_iso, now_iso, limit),
        )
        claimed: list[AlertRule] = []
        for row in candidates.rows:
            rule = self.claim_specific_rule(str(row["id"]), now_iso, lock_until_iso, worker_id)
            if rule is not None:
                claimed.append(rule)
        return claimed

    def claim_specific_rule(
        self,
        rule_id: str,
        now_iso: str,
        lock_until_iso: str,
        worker_id: str,
    ) -> AlertRule | None:
        """Reserviert gezielt eine einzelne Regel atomar über `locked_until`."""
        res = self._executor.execute(
            """
            UPDATE alert_rules
            SET locked_until = ?, locked_by = ?
            WHERE id = ? AND (locked_until = '' OR locked_until <= ?)
            """,
            (lock_until_iso, worker_id, rule_id, now_iso),
        )
        if res.affected_rows <= 0:
            return None
        return self.get_rule(rule_id)

    def release_rule_lock(self, rule_id: str) -> None:
        """Gibt die Worker-Reservierung nach Abschluss der Prüfung wieder frei."""
        self._executor.execute(
            "UPDATE alert_rules SET locked_until = '', locked_by = '' WHERE id = ?",
            (rule_id,),
        )

    def get_seen_fingerprints(self, rule_id: str) -> set[str]:
        """Liefert alle bereits bekannten Treffer-Fingerprints einer Regel."""
        res = self._executor.execute(
            "SELECT fingerprint FROM alert_seen_items WHERE rule_id = ?",
            (rule_id,),
        )
        return {str(row["fingerprint"]) for row in res.rows}

    def record_seen_items(
        self,
        rule_id: str,
        items: Sequence[DiscoveredItem],
        seen_at_iso: str,
    ) -> None:
        """Speichert neue Treffer-Fingerprints idempotent ab."""
        if not items:
            return
        stmts = [
            (
                """
                INSERT OR IGNORE INTO alert_seen_items
                (rule_id, fingerprint, title, url, first_seen_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (rule_id, item.fingerprint, item.title[:200], item.url[:500], seen_at_iso),
            )
            for item in items
        ]
        self._executor.execute_batch(stmts)

    def clear_seen_items(self, rule_id: str) -> int:
        """Entfernt gemerkte Treffer-Fingerprints einer Regel (Baseline-Reset)."""
        res = self._executor.execute("DELETE FROM alert_seen_items WHERE rule_id = ?", (rule_id,))
        return res.affected_rows

    def save_event(self, event: AlertEvent) -> None:
        """Persistiert ein ausgelöstes Alarm-Ereignis."""
        self._executor.execute(
            """
            INSERT INTO alert_events (
                id, rule_id, rule_title, detector_type, headline, summary,
                measured_display, source_url, items_json,
                notified_channels_json, notification_succeeded, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.id,
                event.rule_id,
                event.rule_title,
                event.detector_type.value,
                event.headline,
                event.summary,
                event.measured_display,
                event.source_url,
                serialize_items(event.items),
                json.dumps(list(event.notified_channels)),
                int(event.notification_succeeded),
                event.created_at,
            ),
        )

    def delete_event(self, event_id: str) -> bool:
        """Löscht ein einzelnes Alarm-Ereignis anhand seiner ID."""
        res = self._executor.execute("DELETE FROM alert_events WHERE id = ?", (event_id,))
        return res.affected_rows > 0

    def list_events(self, rule_id: str | None = None, limit: int = 50) -> list[AlertEvent]:
        """Lädt die neuesten Alarm-Ereignisse chronologisch absteigend."""
        if rule_id:
            res = self._executor.execute(
                "SELECT * FROM alert_events WHERE rule_id = ? ORDER BY created_at DESC LIMIT ?",
                (rule_id, limit),
            )
        else:
            res = self._executor.execute(
                "SELECT * FROM alert_events ORDER BY created_at DESC LIMIT ?",
                (limit,),
            )
        return [map_row_to_event(row) for row in res.rows]

    def get_event(self, event_id: str) -> AlertEvent | None:
        """Lädt ein einzelnes Alarm-Ereignis anhand seiner ID."""
        res = self._executor.execute("SELECT * FROM alert_events WHERE id = ?", (event_id,))
        return map_row_to_event(res.rows[0]) if res.rows else None

    def append_check_log(self, entry: CheckLogEntry) -> None:
        """Schreibt einen Prüf-Log-Eintrag und begrenzt alte Einträge pro Regel schlank."""
        self._executor.execute_batch(
            [
                (
                    """
                    INSERT INTO alert_check_logs
                    (id, rule_id, outcome, message, measured_display, duration_ms, created_at, details_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry.id,
                        entry.rule_id,
                        entry.outcome.value,
                        entry.message[:500],
                        entry.measured_display[:120],
                        entry.duration_ms,
                        entry.created_at,
                        entry.details_json[:4000],
                    ),
                ),
                (
                    """
                    DELETE FROM alert_check_logs
                    WHERE rule_id = ? AND id NOT IN (
                        SELECT id FROM alert_check_logs
                        WHERE rule_id = ?
                        ORDER BY created_at DESC
                        LIMIT 50
                    )
                    """,
                    (entry.rule_id, entry.rule_id),
                ),
            ]
        )

    def list_check_logs(self, rule_id: str | None = None, limit: int = 40) -> list[CheckLogEntry]:
        """Listet die letzten Prüf-Durchläufe auf."""
        if rule_id:
            res = self._executor.execute(
                "SELECT * FROM alert_check_logs WHERE rule_id = ? ORDER BY created_at DESC LIMIT ?",
                (rule_id, limit),
            )
        else:
            res = self._executor.execute(
                "SELECT * FROM alert_check_logs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            )
        return [map_row_to_check_log(row) for row in res.rows]

    def list_recent_check_logs_by_rule(self, per_rule_limit: int = 8) -> dict[str, list[CheckLogEntry]]:
        """Lädt bis zu `per_rule_limit` aktuelle Prüf-Logs je Regel in einer einzigen Abfrage."""
        res = self._executor.execute(
            """
            SELECT id, rule_id, outcome, message, measured_display, duration_ms, created_at, details_json
            FROM (
                SELECT id, rule_id, outcome, message, measured_display, duration_ms, created_at, details_json,
                       ROW_NUMBER() OVER (PARTITION BY rule_id ORDER BY created_at DESC) AS rn
                FROM alert_check_logs
            )
            WHERE rn <= ?
            ORDER BY created_at DESC
            """,
            (per_rule_limit,),
        )
        grouped: dict[str, list[CheckLogEntry]] = {}
        for row in res.rows:
            entry = map_row_to_check_log(row)
            grouped.setdefault(entry.rule_id, []).append(entry)
        return grouped

    def load_ui_snapshot(
        self,
        *,
        events_limit: int = 50,
        per_rule_log_limit: int = 8,
    ) -> tuple[list[AlertRule], list[AlertEvent], dict[str, list[CheckLogEntry]]]:
        """Lädt Regeln, jüngste Events und Check-Logs pro Regel in einem einzigen Batch-Roundtrip."""
        safe_events_limit = max(1, min(events_limit, 200))
        safe_log_limit = max(1, min(per_rule_log_limit, 50))
        rules_res, events_res, logs_res = self._executor.execute_batch(
            [
                ("SELECT * FROM alert_rules ORDER BY created_at DESC", ()),
                ("SELECT * FROM alert_events ORDER BY created_at DESC LIMIT ?", (safe_events_limit,)),
                (
                    """
                    SELECT id, rule_id, outcome, message, measured_display, duration_ms, created_at, details_json
                    FROM (
                        SELECT id, rule_id, outcome, message, measured_display, duration_ms, created_at, details_json,
                               ROW_NUMBER() OVER (PARTITION BY rule_id ORDER BY created_at DESC) AS rn
                        FROM alert_check_logs
                    )
                    WHERE rn <= ?
                    ORDER BY created_at DESC
                    """,
                    (safe_log_limit,),
                ),
            ]
        )
        rules = [map_row_to_rule(row) for row in rules_res.rows]
        events = [map_row_to_event(row) for row in events_res.rows]
        grouped: dict[str, list[CheckLogEntry]] = {}
        for row in logs_res.rows:
            entry = map_row_to_check_log(row)
            grouped.setdefault(entry.rule_id, []).append(entry)
        return rules, events, grouped

    def get_setting(self, key: str) -> Any | None:
        """Reads a single JSON-encoded runtime setting from `alert_settings`."""
        res = self._executor.execute(
            "SELECT value_json FROM alert_settings WHERE key = ?",
            (key,),
        )
        if not res.rows:
            return None
        raw = res.rows[0].get("value_json")
        try:
            return json.loads(str(raw))
        except (TypeError, json.JSONDecodeError) as exc:
            logger.warning("Invalid JSON for alert setting '%s': %s", key, exc)
            return None

    def get_all_settings(self) -> dict[str, Any]:
        """Reads all JSON-encoded runtime settings from `alert_settings`."""
        res = self._executor.execute("SELECT key, value_json FROM alert_settings")
        settings_map: dict[str, Any] = {}
        for row in res.rows:
            key = str(row.get("key") or "").strip()
            if not key:
                continue
            try:
                settings_map[key] = json.loads(str(row.get("value_json")))
            except (TypeError, json.JSONDecodeError) as exc:
                logger.warning("Skipping invalid JSON for alert setting '%s': %s", key, exc)
        return settings_map

    def set_setting(self, key: str, value: Any, updated_at: str | None = None) -> None:
        """Persists a single allowlisted runtime setting into `alert_settings`."""
        self.set_settings({key: value}, updated_at=updated_at)

    def set_settings(self, values: Mapping[str, Any], updated_at: str | None = None) -> None:
        """Validates keys against allowlist and upserts runtime settings in one batch."""
        if not values:
            return
        disallowed = sorted(set(values.keys()) - EDITABLE_ALERT_SETTING_KEYS)
        if disallowed:
            raise ValueError(f"Unsupported alert setting key(s): {', '.join(disallowed)}")
        ts = updated_at or datetime.now(UTC).replace(microsecond=0).isoformat()
        stmts = [
            (
                """
                INSERT INTO alert_settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), ts),
            )
            for key, value in values.items()
        ]
        self._executor.execute_batch(stmts)

    def delete_setting(self, key: str) -> bool:
        """Deletes a single runtime setting by key."""
        res = self._executor.execute("DELETE FROM alert_settings WHERE key = ?", (key,))
        return res.affected_rows > 0

    def close(self) -> None:
        self._executor.close()


def create_alert_repository(settings: AppSettings) -> SqlAlertRepository:
    """Erstellt ein `SqlAlertRepository` für die eigenständige Alert-Bot Turso-DB oder lokales SQLite."""
    if settings.has_turso_configured:
        executor: SqlExecutor = TursoExecutor(
            database_url=settings.turso_url,
            auth_token=settings.turso_auth_token,
        )
        logger.info("Alert-Bot storage initialized: Turso Cloud.")
    else:
        from pathlib import Path

        from src.alerts.sanitization import resolve_safe_path
        from src.config.settings import PROJECT_ROOT

        raw_path = str(settings.sqlite_path).strip()
        if raw_path == ":memory:":
            db_target: str | Path = ":memory:"
        else:
            candidate = Path(raw_path)
            db_target = (
                candidate.resolve()
                if candidate.is_absolute()
                else resolve_safe_path(PROJECT_ROOT, raw_path)
            )
        executor = SqliteExecutor(db_target)
        logger.info("Alert-Bot storage initialized: %s.", executor.backend_name)
    return SqlAlertRepository(executor)

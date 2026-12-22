"""Persistent storage for editable Research Orchestrator domain configuration overrides."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

from src.research.domain_config import DomainConfig
from src.research.domain_loader import (
    compute_config_overrides,
    load_default_domain_config,
    merge_domain_config,
)
from src.storage.executor import SqlExecutor

logger = logging.getLogger(__name__)
DEFAULT_CONFIG_KEY: str = "active"


class DomainConfigStore:
    """Stores compact override diffs in `app_domain_config`."""

    def __init__(self, executor: SqlExecutor) -> None:
        self._executor = executor

    def _read_raw_overrides(self) -> dict[str, object]:
        res = self._executor.execute(
            "SELECT config_json FROM app_domain_config WHERE config_key = ? LIMIT 1",
            (DEFAULT_CONFIG_KEY,),
        )
        if not res.rows:
            return {}
        raw = str(res.rows[0].get("config_json") or "{}")
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError as exc:
            logger.warning("Invalid JSON in app_domain_config: %s", exc)
            return {}

    def has_custom_overrides(self) -> bool:
        return bool(self._read_raw_overrides())

    def load_domain_config(self) -> DomainConfig:
        defaults = load_default_domain_config()
        overrides = self._read_raw_overrides()
        return merge_domain_config(defaults, overrides)

    def save_domain_config(self, config: DomainConfig) -> DomainConfig:
        defaults = load_default_domain_config()
        diff = compute_config_overrides(defaults, config)
        now_iso = datetime.now(UTC).isoformat()
        if not diff:
            self._executor.execute(
                "DELETE FROM app_domain_config WHERE config_key = ?",
                (DEFAULT_CONFIG_KEY,),
            )
            return defaults
        self._executor.execute(
            """
            INSERT INTO app_domain_config (config_key, config_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(config_key) DO UPDATE SET
                config_json = excluded.config_json,
                updated_at = excluded.updated_at
            """,
            (DEFAULT_CONFIG_KEY, json.dumps(diff, ensure_ascii=False), now_iso),
        )
        return merge_domain_config(defaults, diff)

    def reset_domain_config(self) -> DomainConfig:
        self._executor.execute(
            "DELETE FROM app_domain_config WHERE config_key = ?",
            (DEFAULT_CONFIG_KEY,),
        )
        return load_default_domain_config()

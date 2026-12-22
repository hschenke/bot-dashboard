"""YAML loading, override diff/merge, and safe template rendering for Research domain config."""

from __future__ import annotations

import functools
import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from src.config.settings import PROJECT_ROOT
from src.research.domain_config import DomainConfig

logger = logging.getLogger(__name__)

DEFAULT_RESEARCH_SETTINGS_YAML: Path = PROJECT_ROOT / "config" / "research_settings.yaml"
_PLACEHOLDER_PATTERN = re.compile(r"\{([a-z][a-z0-9_]*)\}")

_LEGACY_DEPTH_MAP: dict[str, str] = {
    "free": "free",
    "fast": "free",
    "quick": "free",
    "paid": "paid",
    "standard": "paid",
    "deep": "paid",
    "exhaustive": "paid",
}


@functools.lru_cache(maxsize=4)
def _load_default_cached(resolved_path: str, mtime_ns: int) -> DomainConfig:
    _ = mtime_ns
    target = Path(resolved_path)
    parsed = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Research settings YAML '{target}' must contain a mapping.")
    return DomainConfig.model_validate(parsed)


def load_default_domain_config(yaml_path: Path | None = None) -> DomainConfig:
    """Loads and validates `config/research_settings.yaml` with mtime-keyed caching."""
    target = (yaml_path or DEFAULT_RESEARCH_SETTINGS_YAML).resolve()
    return _load_default_cached(str(target), target.stat().st_mtime_ns)


load_default_domain_config.cache_clear = _load_default_cached.cache_clear  # type: ignore[attr-defined]


def deep_merge_dicts(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively merges override dictionaries without mutating inputs."""
    merged = dict(base)
    for key, val in overrides.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dicts(merged[key], val)
        else:
            merged[key] = val
    return merged


def _diff_nested_dicts(base: dict[str, Any], custom: dict[str, Any]) -> dict[str, Any]:
    diff: dict[str, Any] = {}
    for key, val in custom.items():
        if key not in base:
            diff[key] = val
        elif isinstance(val, dict) and isinstance(base[key], dict) and key != "report_formats":
            sub = _diff_nested_dicts(base[key], val)
            if sub:
                diff[key] = sub
        elif val != base[key]:
            diff[key] = val
    return diff


def compute_config_overrides(default_cfg: DomainConfig, custom_cfg: DomainConfig) -> dict[str, Any]:
    """Computes only fields changed relative to `config/research_settings.yaml`."""
    return _diff_nested_dicts(default_cfg.model_dump(mode="json"), custom_cfg.model_dump(mode="json"))


def _sanitize_legacy_overrides(overrides: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(overrides)
    raw_depth = str(cleaned.get("default_depth") or "").strip().lower()
    if raw_depth in _LEGACY_DEPTH_MAP:
        cleaned["default_depth"] = _LEGACY_DEPTH_MAP[raw_depth]
    raw_profiles = cleaned.get("depth_profiles")
    if isinstance(raw_profiles, dict):
        next_profiles: dict[str, Any] = {}
        for key, val in raw_profiles.items():
            target = _LEGACY_DEPTH_MAP.get(str(key).strip().lower())
            if target and isinstance(val, dict):
                next_profiles[target] = {
                    k: v for k, v in val.items() if k in {"label", "target_word_range"}
                }
        cleaned["depth_profiles"] = next_profiles
    raw_prompts = cleaned.get("prompts")
    if isinstance(raw_prompts, dict):
        valid_prompt_keys = {
            "model_research_system_prompt",
            "model_research_user_prompt",
            "master_merge_system_prompt",
            "master_merge_user_prompt",
        }
        filtered_prompts = {k: v for k, v in raw_prompts.items() if k in valid_prompt_keys}
        if filtered_prompts:
            cleaned["prompts"] = filtered_prompts
        else:
            cleaned.pop("prompts", None)
    return cleaned


def merge_domain_config(
    default_cfg: DomainConfig,
    overrides: dict[str, Any] | None,
) -> DomainConfig:
    """Safely merges DB overrides (including legacy standalone rows) onto defaults."""
    if not overrides:
        return default_cfg
    base_dict = default_cfg.model_dump(mode="json")
    sanitized = _sanitize_legacy_overrides(overrides)
    merged = deep_merge_dicts(base_dict, sanitized)
    try:
        return DomainConfig.model_validate(merged)
    except Exception as exc:
        logger.warning("Invalid stored research config override (%s); using defaults.", exc)
        return default_cfg


def dump_domain_config_yaml(config: DomainConfig) -> str:
    """Serializes `DomainConfig` to readable UTF-8 YAML."""
    return yaml.safe_dump(
        config.model_dump(mode="json"),
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
        width=110,
    )


def render_prompt_template(template: str, variables: Mapping[str, str | int | float]) -> str:
    """Replaces `{placeholder}` tokens safely without Python `.format()` injection risks."""
    return _PLACEHOLDER_PATTERN.sub(
        lambda m: str(variables[m.group(1)]) if m.group(1) in variables else m.group(0),
        template,
    ).strip()

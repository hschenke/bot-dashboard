"""Declarative app & task profile schemas, presets, and registration merge helpers."""

from __future__ import annotations

import datetime
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ai_brain.enums import (
    ExecutionMode,
    ModelPreference,
    PaidSearchMode,
    ScrapeMode,
    SourceScope,
    TaskModality,
    ToolCategory,
    ToolSelectionMode,
)

_TASK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
ALLOWED_THINKING_OVERRIDES: frozenset[str] = frozenset({"", "minimal", "low", "medium", "high", "xhigh"})
ALLOWED_MAPS_MODES: frozenset[str] = frozenset({"off", "auto", "always"})

SOURCE_SCOPE_RULES: dict[SourceScope, dict[str, Any]] = {
    SourceScope.GENERAL: {
        "allowed_categories": (ToolCategory.WEB_SEARCH, ToolCategory.AI_GROUNDING),
        "preferred_tools": ("gemini_google_search", "serper_search", "tavily_search", "yahoo_search", "searxng_public"),
        "extra_allowed_tools": ("wikipedia_api",),
        "maps_mode": "off",
    },
    SourceScope.LOCAL: {
        "allowed_categories": (ToolCategory.WEB_SEARCH, ToolCategory.AI_GROUNDING),
        "preferred_tools": ("gemini_google_maps", "gemini_google_search", "serper_search", "tavily_search", "yahoo_search"),
        "extra_allowed_tools": (),
        "maps_mode": "always",
    },
    SourceScope.NEWS: {
        "allowed_categories": (ToolCategory.NEWS_SEARCH, ToolCategory.WEB_SEARCH, ToolCategory.AI_GROUNDING),
        "preferred_tools": ("google_news_rss", "gemini_google_search", "serper_search", "yahoo_search", "tagesschau_rss"),
        "extra_allowed_tools": (),
        "maps_mode": "off",
    },
    SourceScope.TECH: {
        "allowed_categories": (ToolCategory.WEB_SEARCH, ToolCategory.COMMUNITY_SEARCH, ToolCategory.AI_GROUNDING),
        "preferred_tools": ("gemini_google_search", "tavily_search", "hackernews_algolia", "stackexchange_api", "reddit_search"),
        "extra_allowed_tools": (),
        "maps_mode": "off",
    },
    SourceScope.ACADEMIC: {
        "allowed_categories": (ToolCategory.ACADEMIC_SEARCH, ToolCategory.WEB_SEARCH, ToolCategory.AI_GROUNDING),
        "preferred_tools": ("wikipedia_api", "openalex_api", "arxiv_api", "gemini_google_search", "tavily_search"),
        "extra_allowed_tools": (),
        "maps_mode": "off",
    },
}


def _clean_thinking(val: object) -> str:
    clean = str(val or "").strip().lower()
    if clean not in ALLOWED_THINKING_OVERRIDES:
        raise ValueError(f"Unsupported thinking_level '{clean}'.")
    return clean


class SearchPolicySpec(BaseModel):
    """Per-task search & scraping policy."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = False
    allowed_categories: list[ToolCategory] = Field(default_factory=list)
    excluded_categories: list[ToolCategory] = Field(default_factory=list)
    preferred_tools: list[str] = Field(default_factory=list)
    excluded_tools: list[str] = Field(default_factory=list)
    extra_allowed_tools: list[str] = Field(default_factory=list)
    selection_mode: ToolSelectionMode = ToolSelectionMode.PRIORITY
    max_search_tools: int = Field(default=0, ge=0, le=12)
    allow_trailing_tools: bool = False
    maps_mode: str = "off"
    paid_search: PaidSearchMode = PaidSearchMode.OFF
    early_stop_min_hits: int = Field(default=0, ge=0, le=20)
    scrape_mode: ScrapeMode = ScrapeMode.OFF
    max_pages_to_scrape: int = Field(default=0, ge=0, le=8)
    paid_max_search_tools: int | None = Field(default=None, ge=0, le=12)
    paid_early_stop_min_hits: int | None = Field(default=None, ge=0, le=20)
    paid_scrape_mode: ScrapeMode | None = None
    paid_max_pages_to_scrape: int | None = Field(default=None, ge=0, le=8)
    default_source_scope: SourceScope | None = None

    @field_validator("maps_mode", mode="before")
    @classmethod
    def _validate_maps_mode(cls, val: object) -> str:
        clean = str(val or "off").strip().lower()
        return clean if clean in ALLOWED_MAPS_MODES else "off"

    def resolve_for_tier(self, *, allow_paid: bool) -> SearchPolicySpec:
        """Applies Paid-tier search and scrape overrides when executing in Paid mode."""
        if not allow_paid:
            return self
        updates: dict[str, Any] = {}
        if self.paid_max_search_tools is not None:
            updates["max_search_tools"] = self.paid_max_search_tools
        if self.paid_early_stop_min_hits is not None:
            updates["early_stop_min_hits"] = self.paid_early_stop_min_hits
        if self.paid_scrape_mode is not None:
            updates["scrape_mode"] = self.paid_scrape_mode
        if self.paid_max_pages_to_scrape is not None:
            updates["max_pages_to_scrape"] = self.paid_max_pages_to_scrape
        return self.model_copy(update=updates) if updates else self


class TaskProfileSpec(BaseModel):
    """Declarative execution profile for a single bot task."""

    model_config = ConfigDict(frozen=True)

    task_id: str = Field(min_length=1, max_length=48)
    label: str = Field(default="", max_length=60)
    description: str = Field(default="", max_length=240)
    modality: TaskModality = TaskModality.TEXT
    structured: bool = False
    model_preference: ModelPreference = ModelPreference.BALANCED
    free_execution_mode: ExecutionMode = ExecutionMode.SINGLE
    paid_execution_mode: ExecutionMode = ExecutionMode.SINGLE
    thinking_level: str = ""
    paid_thinking_level: str = ""
    fanout_count: int = Field(default=3, ge=1, le=6)
    native_grounding_bonus: bool = False
    search: SearchPolicySpec = Field(default_factory=SearchPolicySpec)

    @field_validator("task_id", mode="before")
    @classmethod
    def _validate_task_id(cls, val: object) -> str:
        clean = str(val or "").strip().lower()
        if not _TASK_ID_RE.match(clean):
            raise ValueError(f"Invalid task_id '{clean}'.")
        return clean

    @field_validator("thinking_level", "paid_thinking_level", mode="before")
    @classmethod
    def _validate_thinking(cls, val: object) -> str:
        return _clean_thinking(val)

    @property
    def is_structured(self) -> bool:
        return self.structured or self.modality == TaskModality.STRUCTURED

    @property
    def display_label(self) -> str:
        return self.label.strip() or self.task_id


class TaskOverrideSpec(BaseModel):
    """Dashboard admin overrides applied on top of a registered task profile."""

    model_config = ConfigDict(frozen=True)

    paid_execution_mode: ExecutionMode | None = None
    max_search_tools: int | None = Field(default=None, ge=0, le=12)
    excluded_tools: list[str] | None = None
    thinking_level: str | None = None
    paid_search: PaidSearchMode | None = None
    scrape_mode: ScrapeMode | None = None
    updated_at: str = Field(default="", max_length=64)

    @field_validator("thinking_level", mode="before")
    @classmethod
    def _validate_thinking_opt(cls, val: object) -> str | None:
        if val is None:
            return None
        clean = _clean_thinking(val)
        return clean or None

    def is_empty(self) -> bool:
        return (
            self.paid_execution_mode is None
            and self.max_search_tools is None
            and self.excluded_tools is None
            and self.thinking_level is None
            and self.paid_search is None
            and self.scrape_mode is None
        )


class AppProfileSpec(BaseModel):
    """Declarative app registration with tasks, version info, and dashboard overrides."""

    model_config = ConfigDict(frozen=True)

    app_id: str = Field(min_length=1, max_length=48)
    display_name: str = Field(default="", max_length=60)
    icon: str = Field(default="🤖", max_length=8)
    description: str = Field(default="", max_length=240)
    app_version: str = Field(default="", max_length=32)
    installed_brain_version: str = Field(default="", max_length=32)
    is_builtin: bool = False
    tasks: list[TaskProfileSpec] = Field(default_factory=list, max_length=24)
    overrides: dict[str, TaskOverrideSpec] = Field(default_factory=dict)
    updated_at: str = Field(default="", max_length=64)
    last_seen_at: str = Field(default="", max_length=64)

    @model_validator(mode="after")
    def _check_unique_tasks(self) -> AppProfileSpec:
        seen: set[str] = set()
        for t in self.tasks:
            if t.task_id in seen:
                raise ValueError(f"Duplicate task_id '{t.task_id}' in app profile '{self.app_id}'.")
            seen.add(t.task_id)
        return self

    def get_task(self, task_id: str) -> TaskProfileSpec | None:
        clean = (task_id or "").strip().lower()
        return next((t for t in self.tasks if t.task_id == clean), None)

    def effective_task(self, task_id: str) -> TaskProfileSpec | None:
        base = self.get_task(task_id)
        if base is None:
            return None
        ovr = self.overrides.get(base.task_id)
        if ovr is None or ovr.is_empty():
            return base
        search_upd: dict[str, Any] = {}
        if ovr.max_search_tools is not None:
            search_upd["max_search_tools"] = ovr.max_search_tools
        if ovr.excluded_tools is not None:
            search_upd["excluded_tools"] = list(ovr.excluded_tools)
        if ovr.paid_search is not None:
            search_upd["paid_search"] = ovr.paid_search
        if ovr.scrape_mode is not None:
            search_upd["scrape_mode"] = ovr.scrape_mode
        task_upd: dict[str, Any] = {}
        if search_upd:
            task_upd["search"] = base.search.model_copy(update=search_upd)
        if ovr.paid_execution_mode is not None:
            task_upd["paid_execution_mode"] = ovr.paid_execution_mode
        if ovr.thinking_level is not None:
            task_upd["thinking_level"] = ovr.thinking_level
            task_upd["paid_thinking_level"] = ovr.thinking_level
        return base.model_copy(update=task_upd)


_PRESET_DEFAULTS: dict[str, dict[str, Any]] = {
    "text_fast": {"modality": TaskModality.TEXT, "model_preference": ModelPreference.FAST_CHEAP},
    "text_quality": {"modality": TaskModality.TEXT, "model_preference": ModelPreference.QUALITY},
    "structured_fast": {"modality": TaskModality.STRUCTURED, "structured": True, "model_preference": ModelPreference.FAST_CHEAP},
    "structured_quality": {"modality": TaskModality.STRUCTURED, "structured": True, "model_preference": ModelPreference.QUALITY},
    "web_search": {
        "modality": TaskModality.TEXT,
        "model_preference": ModelPreference.BALANCED,
        "search": SearchPolicySpec(
            enabled=True, max_search_tools=2, selection_mode=ToolSelectionMode.PRIORITY,
            allow_trailing_tools=False, maps_mode="auto", default_source_scope=SourceScope.GENERAL,
        ),
    },
    "grounded_ask": {
        "modality": TaskModality.TEXT,
        "model_preference": ModelPreference.BALANCED,
        "search": SearchPolicySpec(
            enabled=True, max_search_tools=3, selection_mode=ToolSelectionMode.PRIORITY,
            allow_trailing_tools=False, maps_mode="auto", scrape_mode=ScrapeMode.ON_DEMAND,
            max_pages_to_scrape=2, default_source_scope=SourceScope.GENERAL,
        ),
    },
    "video_analysis": {"modality": TaskModality.VIDEO, "structured": True, "model_preference": ModelPreference.BALANCED},
    "audio_analysis": {"modality": TaskModality.AUDIO, "structured": True, "model_preference": ModelPreference.BALANCED},
    "image_analysis": {"modality": TaskModality.IMAGE, "structured": True, "model_preference": ModelPreference.BALANCED},
}


def build_task_preset(preset: str, *, task_id: str, **overrides: Any) -> TaskProfileSpec:
    """Builds a TaskProfileSpec from a named archetype preset plus optional field overrides."""
    clean = (preset or "").strip().lower()
    if clean not in _PRESET_DEFAULTS:
        raise ValueError(f"Unknown task preset '{preset}'.")
    base = dict(_PRESET_DEFAULTS[clean])
    if "search" in overrides and isinstance(overrides["search"], dict):
        base_search = base.get("search") or SearchPolicySpec()
        overrides["search"] = base_search.model_copy(update=overrides["search"])
    return TaskProfileSpec(task_id=task_id, **{**base, **overrides})


def _profile_signature(profile: AppProfileSpec) -> dict[str, Any]:
    return profile.model_dump(mode="json", exclude={"overrides", "updated_at", "last_seen_at"})


def merge_app_profile_registration(
    existing: AppProfileSpec | None,
    incoming: AppProfileSpec,
    *,
    brain_version: str,
    now_iso: str,
) -> tuple[AppProfileSpec, bool]:
    """Merges an app's self-registered profile while preserving dashboard admin overrides."""
    valid_tasks = {t.task_id for t in incoming.tasks}
    kept_overrides = (
        {tid: ovr for tid, ovr in existing.overrides.items() if tid in valid_tasks and not ovr.is_empty()}
        if existing is not None
        else {}
    )
    candidate = incoming.model_copy(
        update={
            "installed_brain_version": brain_version,
            "overrides": kept_overrides,
            "last_seen_at": now_iso,
            "updated_at": existing.updated_at if existing is not None else now_iso,
        }
    )
    changed = existing is None or _profile_signature(existing) != _profile_signature(candidate)
    if changed:
        candidate = candidate.model_copy(update={"updated_at": now_iso})
    return candidate, changed


def should_skip_profile_write(
    existing: AppProfileSpec | None,
    changed: bool,
    *,
    now_iso: str,
    min_refresh_seconds: int = 3600,
) -> bool:
    """Avoids redundant DB writes when an unchanged app reconnects within the refresh window."""
    if changed or existing is None or not existing.last_seen_at:
        return False
    try:
        prev_dt = datetime.datetime.fromisoformat(existing.last_seen_at.replace("Z", "+00:00"))
        now_dt = datetime.datetime.fromisoformat(now_iso.replace("Z", "+00:00"))
    except ValueError:
        return False
    if prev_dt.tzinfo is None:
        prev_dt = prev_dt.replace(tzinfo=datetime.UTC)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=datetime.UTC)
    return (now_dt - prev_dt).total_seconds() < min_refresh_seconds

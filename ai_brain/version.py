"""AI-Brain version metadata, comparison helpers, and update status badges."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict

BRAIN_VERSION: str = "0.52.1"
LATEST_VERSION_META_KEY: str = "latest_brain_version_v1"
_VERSION_PART_RE = re.compile(r"^v?(\d+(?:\.\d+)*)")


def parse_semver_tuple(raw: str) -> tuple[int, ...]:
    """Extracts up to 3 numeric version components from a semver string."""
    clean = (raw or "").strip()
    if not clean:
        return ()
    match = _VERSION_PART_RE.match(clean)
    if not match:
        return ()
    parts = [int(seg) for seg in match.group(1).split(".")[:3]]
    return tuple(parts)


def is_version_newer(candidate: str, current: str) -> bool:
    """Returns True if candidate represents a strictly newer version than current."""
    cand = parse_semver_tuple(candidate)
    if not cand:
        return False
    curr = parse_semver_tuple(current)
    if not curr:
        return True
    width = max(len(cand), len(curr))
    cand_padded = cand + (0,) * (width - len(cand))
    curr_padded = curr + (0,) * (width - len(curr))
    return cand_padded > curr_padded


def get_installed_version() -> str:
    """Returns the locally installed AI-Brain package version."""
    return BRAIN_VERSION


class BrainVersionStatus(BaseModel):
    """Comparison between the locally installed AI-Brain and the latest known version."""

    model_config = ConfigDict(frozen=True)

    installed_version: str
    latest_version: str = ""
    is_up_to_date: bool = True
    status: str = "Unknown"
    summary: str = ""


def build_version_status(installed: str, latest: str = "") -> BrainVersionStatus:
    """Builds a normalized version status comparing installed vs. latest known version."""
    clean_installed = (installed or "").strip() or BRAIN_VERSION
    clean_latest = (latest or "").strip()
    if not parse_semver_tuple(clean_latest):
        return BrainVersionStatus(
            installed_version=clean_installed,
            latest_version="",
            is_up_to_date=True,
            status="Unknown",
            summary=f"AI-Brain v{clean_installed} (latest version unknown)",
        )
    if is_version_newer(clean_latest, clean_installed):
        return BrainVersionStatus(
            installed_version=clean_installed,
            latest_version=clean_latest,
            is_up_to_date=False,
            status="Update available",
            summary=f"AI-Brain v{clean_installed} (latest: v{clean_latest})",
        )
    return BrainVersionStatus(
        installed_version=clean_installed,
        latest_version=clean_latest,
        is_up_to_date=True,
        status="Up to date",
        summary=f"AI-Brain v{clean_installed} (Up to date)",
    )


def format_version_caption(status: BrainVersionStatus) -> str:
    """Formats a concise English version caption for bot sidebars and cards."""
    if status.status == "Update available" and status.latest_version:
        return f"AI-Brain `v{status.installed_version}` · Update available (`v{status.latest_version}`)"
    if status.status == "Up to date":
        return f"AI-Brain `v{status.installed_version}` · Up to date"
    return f"AI-Brain `v{status.installed_version}`"


def build_stale_version_warning(status: BrainVersionStatus) -> str | None:
    """Returns an actionable reboot hint when the app runs an outdated AI-Brain version."""
    if status.status != "Update available":
        return None
    latest_tag = f"v{status.latest_version}" if status.latest_version else "latest"
    return (
        f"Outdated AI-Brain (`v{status.installed_version}` instead of `{latest_tag}`). "
        "Please run **Manage app -> Reboot app** in Streamlit Cloud."
    )

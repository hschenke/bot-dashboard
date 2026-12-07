"""Tests für Dashboard-Icon-Asset und Branding-Hilfsfunktionen."""

from __future__ import annotations

import base64
from pathlib import Path

from PIL import Image
from src.ui.branding import (
    DASHBOARD_ICON_PATH,
    DEFAULT_FALLBACK_ICON,
    get_page_icon,
    load_icon_base64,
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_dashboard_icon_asset_exists_and_is_valid_png() -> None:
    """Das generierte Dashboard-Icon existiert als 256x256 PNG-Asset."""
    assert DASHBOARD_ICON_PATH.is_file()
    raw = DASHBOARD_ICON_PATH.read_bytes()
    assert raw.startswith(_PNG_SIGNATURE)

    with Image.open(DASHBOARD_ICON_PATH) as img:
        assert img.size == (256, 256)
        assert img.mode == "RGBA"


def test_get_page_icon_returns_asset_path_or_fallback(tmp_path: Path) -> None:
    """`get_page_icon` liefert den Asset-Pfad bzw. das Emoji-Fallback."""
    assert get_page_icon() == str(DASHBOARD_ICON_PATH)
    assert get_page_icon(tmp_path / "missing.png") == DEFAULT_FALLBACK_ICON


def test_load_icon_base64_decodes_cleanly_or_returns_none(tmp_path: Path) -> None:
    """`load_icon_base64` dekodiert ein vorhandenes PNG oder liefert `None`."""
    encoded = load_icon_base64()
    assert encoded is not None and len(encoded) > 100
    decoded = base64.b64decode(encoded, validate=True)
    assert decoded.startswith(_PNG_SIGNATURE)

    assert load_icon_base64(tmp_path / "missing.png") is None

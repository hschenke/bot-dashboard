"""Tests for strict RSS feed token matching and empty-result behavior."""

from __future__ import annotations

import pytest
from ai_brain.enums import ToolCategory
from ai_brain.models import ToolSpec
from ai_brain.tools import extractors
from ai_brain.tools.extractors import execute_custom_rss_feed

_RSS_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
<item><title>Wetter in Berlin bleibt mild</title>
<link>https://example.org/wetter-berlin</link>
<description>Temperaturen steigen am Wochenende.</description></item>
<item><title>Vietnamesische Restaurants in Mahlsdorf im Ueberblick</title>
<link>https://example.org/viet-mahlsdorf</link>
<description>Mehrere vietnamesische Restaurants in Berlin-Mahlsdorf.</description></item>
<item><title>KI Update bei Tagesschau</title>
<link>https://example.org/ki-update</link>
<description>Neue Entwicklungen bei KI Modellen.</description></item>
</channel></rss>
"""


def _rss_tool() -> ToolSpec:
    return ToolSpec(
        id="tagesschau_rss",
        name="Tagesschau RSS",
        category=ToolCategory.NEWS_SEARCH,
        executor_type="custom_rss_feed",
        endpoint_url="https://example.org/feed.xml",
    )


def test_rss_feed_requires_two_tokens_for_multiword_query(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        extractors,
        "safe_http_request",
        lambda *a, **k: (200, "https://example.org/feed.xml", "application/rss+xml", _RSS_XML),
    )
    hits = execute_custom_rss_feed(_rss_tool(), "Vietnamesische Restaurants Berlin-Mahlsdorf")
    assert [h.url for h in hits] == ["https://example.org/viet-mahlsdorf"]


def test_rss_feed_allows_single_word_and_two_char_word_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        extractors,
        "safe_http_request",
        lambda *a, **k: (200, "https://example.org/feed.xml", "application/rss+xml", _RSS_XML),
    )
    hits = execute_custom_rss_feed(_rss_tool(), "KI")
    assert [h.url for h in hits] == ["https://example.org/ki-update"]


def test_rss_feed_returns_empty_instead_of_unrelated_latest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        extractors,
        "safe_http_request",
        lambda *a, **k: (200, "https://example.org/feed.xml", "application/rss+xml", _RSS_XML),
    )
    assert execute_custom_rss_feed(_rss_tool(), "Surfstraende Portugal Algarve") == []
    assert execute_custom_rss_feed(_rss_tool(), "der die das") == []

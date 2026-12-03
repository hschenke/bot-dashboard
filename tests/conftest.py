"""Test-Isolation: verhindert, dass lokale `.streamlit/secrets.toml`-Werte Tests beeinflussen."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_local_streamlit_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ersetzt `st.secrets` und lokales TOML-Laden pro Test durch leere Defaults."""
    import streamlit as st

    monkeypatch.setattr(st, "secrets", {})
    monkeypatch.setattr("src.config.settings._load_local_secrets_mapping", dict)
    for key in (
        "GEMINI_API_KEY",
        "GEMINI_FREE_API_KEY",
        "GEMINI_PAID_API_KEY",
        "AI_BRAIN_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

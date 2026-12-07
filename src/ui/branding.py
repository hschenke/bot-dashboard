"""Branding-Helfer für Browser-Favicon und Sidebar-Header des Holli Dashboards."""

from __future__ import annotations

import base64
import html
from functools import lru_cache
from pathlib import Path

import streamlit as st

DEFAULT_FALLBACK_ICON: str = "🎛️"
DASHBOARD_ICON_PATH: Path = (
    Path(__file__).resolve().parents[2] / "assets" / "dashboard_icon.png"
)


def get_page_icon(icon_path: Path = DASHBOARD_ICON_PATH) -> str:
    """Liefert den Icon-Dateipfad für `st.set_page_config` oder ein Emoji-Fallback."""
    return str(icon_path) if icon_path.is_file() else DEFAULT_FALLBACK_ICON


@lru_cache(maxsize=4)
def load_icon_base64(icon_path: Path = DASHBOARD_ICON_PATH) -> str | None:
    """Lädt das PNG-Icon einmalig und liefert es Base64-kodiert (oder `None`)."""
    if not icon_path.is_file():
        return None
    return base64.b64encode(icon_path.read_bytes()).decode("ascii")


def render_sidebar_brand(
    version: str,
    icon_path: Path = DASHBOARD_ICON_PATH,
) -> None:
    """Rendert das Holli-Dashboard-Branding inkl. Icon und Version in der Sidebar."""
    icon_b64 = load_icon_base64(icon_path)
    if icon_b64 is None:
        st.title(f"{DEFAULT_FALLBACK_ICON} Holli Dashboard")
        st.caption(f"v{version} • Control Center")
        return

    safe_version = html.escape(version)
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:12px;margin:0.15rem 0 0.9rem 0;">
            <img src="data:image/png;base64,{icon_b64}" alt="Holli Dashboard"
                 width="38" height="38"
                 style="border-radius:9px;flex-shrink:0;
                        box-shadow:0 2px 10px rgba(56,189,248,0.22);" />
            <div style="min-width:0;">
                <div style="font-size:1.45rem;font-weight:700;color:#F8FAFC;
                            line-height:1.15;letter-spacing:-0.01em;">
                    Holli Dashboard
                </div>
                <div style="font-size:0.82rem;color:rgba(248,250,252,0.65);
                            margin-top:2px;">
                    v{safe_version} • Control Center
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

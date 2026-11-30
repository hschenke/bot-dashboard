"""Statisches Theme-CSS für eine moderne Desktop- & Smartphone-Darstellung."""

from __future__ import annotations

import streamlit as st

_STATIC_CSS = """
<style>
.block-container {
    padding-top: 3.2rem;
    padding-bottom: 2rem;
    max-width: 980px;
}
div[data-testid="stMetric"] {
    background: rgba(30, 41, 59, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 12px;
    padding: 8px 14px;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] { font-size: 1.45rem !important; }

/* Kompakte KPI-Kacheln (AI-Brain) */
.st-key-ai_kpi_row div[data-testid="stMetric"] {
    padding: 5px 10px !important;
    border-radius: 9px !important;
    min-height: 0 !important;
}
.st-key-ai_kpi_row div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {
    font-size: 0.74rem !important;
    line-height: 1.15 !important;
    white-space: nowrap !important;
}
.st-key-ai_kpi_row div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    font-size: 1.08rem !important;
    line-height: 1.2 !important;
}

/* Dashboard Top-Action-Buttons (Check All & Wake All) */
.st-key-overview_action_row div[data-testid="stButton"] > button {
    min-height: 40px !important;
    height: 40px !important;
    font-size: 0.90rem !important;
    padding: 0.35rem 0.65rem !important;
}

/* Mobile-first App-Karte: großer 2-zeiliger Launch-Button + angedockter Expander */
[class*="st-key-overview_app_card_"] {
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    border-radius: 14px !important;
    background: rgba(15, 23, 42, 0.58) !important;
    overflow: hidden !important;
    margin-bottom: 0.75rem !important;
    padding: 0 !important;
    gap: 0 !important;
}
[class*="st-key-overview_app_card_"] > div[data-testid="stVerticalBlock"] {
    gap: 0 !important;
}
[class*="st-key-overview_app_card_"] div[data-testid="stElementContainer"] {
    margin-bottom: 0 !important;
}
.app-launch-btn {
    display: flex !important;
    flex-direction: column;
    gap: 0.5rem;
    width: 100%;
    padding: 0.95rem 1.1rem;
    text-decoration: none !important;
    color: #f8fafc !important;
    box-sizing: border-box;
    border-left: 4px solid #64748b;
    background: rgba(30, 41, 59, 0.52);
    transition: background 0.16s ease, transform 0.12s ease;
    cursor: pointer;
}
.app-launch-btn:hover {
    background: rgba(51, 65, 85, 0.68);
}
.app-launch-btn:active {
    background: rgba(51, 65, 85, 0.85);
}
.app-launch-btn--online { border-left-color: #22c55e; }
.app-launch-btn--asleep { border-left-color: #f59e0b; }
.app-launch-btn--degraded { border-left-color: #eab308; }
.app-launch-btn--offline { border-left-color: #ef4444; }
.app-launch-btn--disabled { cursor: default; opacity: 0.8; }
.app-launch-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem;
    flex-wrap: wrap;
}
.app-launch-title {
    font-size: 1.14rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.25;
}
.app-launch-right {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    flex-shrink: 0;
}
.app-launch-status {
    font-size: 0.86rem;
    font-weight: 600;
    padding: 0.16rem 0.62rem;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.28);
    color: #f1f5f9;
    white-space: nowrap;
}
.app-launch-ext {
    font-size: 1.05rem;
    color: #94a3b8;
    line-height: 1;
}
.app-launch-facts {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
}
.app-fact-pill {
    font-size: 0.80rem;
    line-height: 1.25;
    padding: 0.18rem 0.56rem;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.64);
    border: 1px solid rgba(148, 163, 184, 0.20);
    color: #cbd5e1;
    white-space: nowrap;
}

/* Angedockter Expander unter dem App-Launch-Button */
[class*="st-key-overview_app_card_"] div[data-testid="stExpander"] {
    border: none !important;
    border-top: 1px solid rgba(148, 163, 184, 0.16) !important;
    border-radius: 0 !important;
    background: rgba(15, 23, 42, 0.34) !important;
}
[class*="st-key-overview_app_card_"] div[data-testid="stExpander"] details {
    border: none !important;
    border-radius: 0 !important;
}
[class*="st-key-overview_app_card_"] div[data-testid="stExpander"] summary {
    padding: 0.52rem 1.05rem !important;
    font-size: 0.86rem !important;
    color: #94a3b8 !important;
}
[class*="st-key-overview_app_card_"] div[data-testid="stExpander"] details[open] > div {
    padding: 0.4rem 1.05rem 1rem 1.05rem !important;
}

/* Einheitliche Button-, Link- & Selectbox-Höhe für saubere horizontale Linien */
div[data-testid="stButton"] > button,
div[data-testid="stLinkButton"] > a {
    min-height: 42px !important;
    height: 42px !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    font-size: 0.92rem !important;
    font-weight: 500 !important;
    padding: 0.45rem 0.6rem !important;
    border-radius: 8px !important;
    box-sizing: border-box !important;
    width: 100% !important;
    text-decoration: none !important;
    white-space: nowrap !important;
}
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    min-height: 42px !important;
}

/* Kompakte Feedback-Banner ohne vertikales Aufblähen */
div[data-testid="stAlert"] { margin-bottom: 0.4rem !important; }
div[data-testid="stAlert"] > div {
    padding: 0.55rem 0.9rem !important;
    border-radius: 10px !important;
    min-height: 42px !important;
}
div[data-testid="stAlert"] p { margin: 0 !important; font-size: 0.92rem !important; line-height: 1.35 !important; }
div[data-testid="stSpinner"] { margin: 0.25rem 0 !important; }

/* Kompakte Border-Cards */
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 12px; }
div[data-testid="stVerticalBlockBorderWrapper"] > div { padding: 0.9rem 1.1rem !important; }
div[data-testid="stVerticalBlockBorderWrapper"] ul { margin: 0.35rem 0 !important; padding-left: 1.15rem !important; }
div[data-testid="stVerticalBlockBorderWrapper"] li { margin: 0.2rem 0 !important; line-height: 1.45 !important; font-size: 0.92rem !important; }

/* Sidebar Navigation */
section[data-testid="stSidebar"] hr {
    margin: 0.85rem 0 !important;
    border-color: rgba(148, 163, 184, 0.24) !important;
}
section[data-testid="stSidebar"] :is([class*="st-key-nav_page_"], [class*="st-key-nav_logout_btn"]) div[data-testid="stButton"] > button {
    min-height: 48px !important;
    height: 48px !important;
    padding: 10px 16px !important;
    margin-bottom: 4px !important;
    border-radius: 10px !important;
    justify-content: flex-start !important;
    align-items: center !important;
    text-align: left !important;
    font-size: 1.02rem !important;
    font-weight: 500 !important;
    transition: all 0.15s ease-in-out !important;
}
section[data-testid="stSidebar"] :is([class*="st-key-nav_page_"], [class*="st-key-nav_logout_btn"]) div[data-testid="stButton"] > button > div,
section[data-testid="stSidebar"] :is([class*="st-key-nav_page_"], [class*="st-key-nav_logout_btn"]) div[data-testid="stButton"] > button > div > div {
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    width: 100% !important;
    gap: 12px !important;
}
section[data-testid="stSidebar"] :is([class*="st-key-nav_page_"], [class*="st-key-nav_logout_btn"]) div[data-testid="stButton"] > button :is([data-testid="stIconEmoji"], [data-testid="stIconMaterial"]) {
    width: 24px !important;
    min-width: 24px !important;
    height: 24px !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    font-size: 1.15rem !important;
    line-height: 1 !important;
    flex-shrink: 0 !important;
    margin: 0 !important;
}
section[data-testid="stSidebar"] :is([class*="st-key-nav_page_"], [class*="st-key-nav_logout_btn"]) div[data-testid="stButton"] > button p {
    font-size: 1.02rem !important;
    font-weight: 500 !important;
    line-height: 1.35 !important;
    margin: 0 !important;
}
section[data-testid="stSidebar"] :is([class*="st-key-nav_page_"], [class*="st-key-nav_logout_btn"]) div[data-testid="stButton"] > button[kind="secondary"] {
    background: rgba(255, 255, 255, 0.04) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
}
section[data-testid="stSidebar"] :is([class*="st-key-nav_page_"], [class*="st-key-nav_logout_btn"]) div[data-testid="stButton"] > button[kind="secondary"]:hover {
    background: rgba(255, 255, 255, 0.09) !important;
    border-color: rgba(255, 255, 255, 0.2) !important;
}
section[data-testid="stSidebar"] [class*="st-key-nav_page_"] div[data-testid="stButton"] > button[kind="primary"] {
    background: rgba(59, 130, 246, 0.25) !important;
    border: 1px solid #3b82f6 !important;
    box-shadow: 0 0 10px rgba(59, 130, 246, 0.25) !important;
    color: #ffffff !important;
}

@media (max-width: 768px) {
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 1.5rem;
        padding-left: 0.75rem !important;
        padding-right: 0.75rem !important;
    }
    /* AI-Brain KPIs sowie Check All / Wake All bleiben mobil nebeneinander */
    .st-key-ai_kpi_row div[data-testid="stHorizontalBlock"],
    .st-key-overview_action_row div[data-testid="stHorizontalBlock"] {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        gap: 0.45rem !important;
    }
    .st-key-ai_kpi_row :is([data-testid="stColumn"], [data-testid="column"]),
    .st-key-overview_action_row :is([data-testid="stColumn"], [data-testid="column"]) {
        width: auto !important;
        min-width: 0 !important;
        max-width: none !important;
        flex: 1 1 0 !important;
        flex-basis: 0 !important;
    }
    .st-key-ai_kpi_row div[data-testid="stMetric"] {
        padding: 4px 6px !important;
        border-radius: 8px !important;
    }
    .st-key-ai_kpi_row div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
        min-height: 0 !important;
    }
    .st-key-ai_kpi_row div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {
        font-size: 0.66rem !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
    }
    .st-key-ai_kpi_row div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-size: 0.94rem !important;
    }
    .st-key-overview_action_row div[data-testid="stButton"] > button {
        min-height: 40px !important;
        height: 40px !important;
        font-size: 0.86rem !important;
        padding: 0.25rem 0.45rem !important;
    }
    .app-launch-btn {
        padding: 0.85rem 0.92rem;
    }
    .app-launch-title {
        font-size: 1.05rem;
    }
    .app-launch-status {
        font-size: 0.80rem;
    }
    .app-fact-pill {
        font-size: 0.75rem;
        padding: 0.16rem 0.48rem;
    }
    section[data-testid="stSidebar"] :is([class*="st-key-nav_page_"], [class*="st-key-nav_logout_btn"]) div[data-testid="stButton"] > button {
        min-height: 52px !important;
        height: 52px !important;
        padding: 12px 16px !important;
        margin-bottom: 8px !important;
    }
}

/* Horizontal scrollbare Markdown-Tabellen (z. B. DB-Inspektor) */
div[data-testid="stTable"],
div[data-testid="stTable"] > div { overflow-x: auto !important; max-width: 100% !important; }

/* Unsichtbare Auth-Storage-Bridge ohne Layout-Abstand */
div[data-testid="stElementContainer"]:has(.bot-dash-auth-bridge) {
    display: none !important; margin: 0 !important; padding: 0 !important; height: 0 !important;
}
div[data-testid="stElementContainer"]:has(:is(.ai-task-backdrop, #ai-brain-instant-backdrop)) {
    height: 0 !important; margin: 0 !important; padding: 0 !important;
}

/* Task-Overlay: blockierter Hintergrund + lesbare Fortschritts-Box im Vordergrund */
.ai-task-backdrop,
#ai-brain-instant-backdrop.active {
    position: fixed; inset: 0; width: 100vw; height: 100vh;
    background-color: rgba(15, 23, 42, 0.74);
    backdrop-filter: blur(5px); -webkit-backdrop-filter: blur(5px);
    pointer-events: all; cursor: wait;
}
.ai-task-backdrop { z-index: 999990; }
#ai-brain-instant-backdrop { display: none; z-index: 999985; align-items: center; justify-content: center; }
#ai-brain-instant-backdrop.active { display: flex; }
body:has(.st-key-ai_task_overlay) #ai-brain-instant-backdrop .ai-instant-card { display: none; }
.ai-instant-card {
    width: min(500px, 90vw); background: rgba(15, 23, 42, 0.96); color: #e2e8f0;
    border: 1px solid rgba(56, 189, 248, 0.45); border-radius: 14px; padding: 1.1rem 1.35rem;
    box-shadow: 0 24px 64px rgba(0, 0, 0, 0.7);
}
.st-key-ai_task_overlay {
    position: fixed !important; top: 50% !important; left: 50% !important;
    transform: translate(-50%, -50%) !important; width: min(560px, 92vw) !important; z-index: 1000001 !important;
    background: rgba(15, 23, 42, 0.96) !important; border: 1px solid rgba(56, 189, 248, 0.45) !important;
    border-radius: 14px !important; padding: 1.15rem 1.35rem !important;
    box-shadow: 0 24px 64px rgba(0, 0, 0, 0.7) !important; pointer-events: all !important;
}
</style>
"""


def inject_global_styles() -> None:
    """Injiziert ausschließlich statisches Layout-CSS (niemals Benutzereingaben)."""
    st.markdown(_STATIC_CSS, unsafe_allow_html=True)

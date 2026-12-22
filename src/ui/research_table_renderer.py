"""Interactive sortable HTML table renderer for Research Orchestrator reports."""

from __future__ import annotations

import html
import re
import urllib.parse
from typing import Any

import pandas as pd
import streamlit as st

from src.research.sanitization import sanitize_display_url
from src.research.table_extractor import auto_generate_top_x_table
from src.ui.research_table_glossary import decorate_cell_with_tooltips
from src.ui.research_table_parser import (
    parse_markdown_table_raw,
    split_markdown_by_tables,
    visible_cell_text,
)

_EXCLUDED_COLUMNS = ("quelle", "quellen", "ref", "referenz")
_SECONDARY_COLUMNS = ("wind", "details", "beschreibung", "kommentar")
_INLINE_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_PLAIN_PRICE_RE = re.compile(r"^~?\s*\d+(?:[.,]\d+)?(?:\s*[–-]\s*\d+(?:[.,]\d+)?)?$")
_MISSING_MARKERS = frozenset({"", "-", "—", "k. a.", "k.a.", "n/a", "unbekannt"})


def _sort_dataframe(df: pd.DataFrame, sort_col: str, sort_dir: str) -> pd.DataFrame:
    if sort_col not in df.columns:
        return df
    ascending = sort_dir.lower() == "asc"
    series = df[sort_col]
    if pd.api.types.is_numeric_dtype(series):
        return df.sort_values(by=sort_col, ascending=ascending, na_position="last")
    visible = series.map(visible_cell_text)
    cleaned = visible.where(~visible.str.strip().str.lower().isin(_MISSING_MARKERS))
    numeric_s = pd.to_numeric(
        cleaned.astype(str).str.extract(r"([\d\.,]+)")[0].str.replace(",", "."),
        errors="coerce",
    )
    df_copy = df.copy()
    if numeric_s.notna().sum() >= max(1, int(len(df) * 0.4)):
        df_copy["_sort_key"] = numeric_s
    else:
        df_copy["_sort_key"] = visible.str.lower().where(
            ~visible.str.strip().str.lower().isin(_MISSING_MARKERS)
        )
    return df_copy.sort_values(by="_sort_key", ascending=ascending, na_position="last").drop(
        columns=["_sort_key"]
    )


def _render_inline_links_html(text: str) -> str:
    parts: list[str] = []
    cursor = 0
    for match in _INLINE_LINK_RE.finditer(text):
        before = text[cursor : match.start()]
        if before:
            parts.append(decorate_cell_with_tooltips(html.escape(before)))
        label = html.escape(match.group(1).strip())
        safe_url = sanitize_display_url(match.group(2).strip())
        if safe_url == "#":
            parts.append(label)
        else:
            parts.append(
                f'<a href="{html.escape(safe_url)}" target="_blank" rel="noopener noreferrer">{label}</a>'
            )
        cursor = match.end()
    tail = text[cursor:]
    if tail:
        parts.append(decorate_cell_with_tooltips(html.escape(tail)))
    return "".join(parts)


def _format_cell_value(val: Any, col: str, is_url: bool) -> str:
    val_str = "" if pd.isna(val) else str(val).strip()
    col_lower = col.lower()
    if _INLINE_LINK_RE.search(val_str):
        return _render_inline_links_html(val_str)
    if (is_url or val_str.startswith(("http://", "https://"))) and val_str.startswith(("http://", "https://")):
        safe_url = sanitize_display_url(val_str)
        if safe_url != "#":
            return f'<a href="{html.escape(safe_url)}" target="_blank" rel="noopener noreferrer">🔗 Link</a>'
    if isinstance(val, (int, float)):
        if "€" in col or "preis" in col_lower:
            return f"{float(val):.2f} €" if not float(val).is_integer() else f"{int(val)} €"
        if "%" in col:
            return f"{float(val):.1f} %"
        if isinstance(val, int) and col_lower == "rang":
            return f"<b>{val}</b>"
        return f"{val}"
    if ("€" in col or "preis" in col_lower) and _PLAIN_PRICE_RE.match(val_str):
        return f"{html.escape(val_str)} €"
    return decorate_cell_with_tooltips(html.escape(val_str))


def _build_html_table(
    df: pd.DataFrame,
    url_columns: set[str],
    sort_col: str | None,
    sort_dir: str,
    job_id: str | None,
) -> str:
    th_elements: list[str] = []
    for col in df.columns:
        is_cur = sort_col == col
        next_d = "desc" if (is_cur and sort_dir == "asc") else "asc"
        arrow = ("▲" if sort_dir == "asc" else "▼") if is_cur else "↕"
        qp = {
            **dict(st.query_params),
            "page": "research",
            "research_tab": "reports",
            "tbl_sort": col,
            "tbl_dir": next_d,
        }
        if job_id:
            qp["job_id"] = job_id
        th_elements.append(
            f'<th><a href="?{urllib.parse.urlencode(qp)}" target="_self">'
            f'{html.escape(col)} <span class="surf-sort-arrow">{arrow}</span></a></th>'
        )
    tr_elements = [
        "<tr>" + "".join(f"<td>{_format_cell_value(row[c], c, c in url_columns)}</td>" for c in df.columns) + "</tr>"
        for _, row in df.iterrows()
    ]
    return (
        f'<div class="surf-tbl-wrap"><table class="surf-tbl">'
        f'<thead><tr>{"".join(th_elements)}</tr></thead>'
        f'<tbody>{"".join(tr_elements)}</tbody></table></div>'
    )


def _filter_compact_columns(df: pd.DataFrame) -> pd.DataFrame:
    clean_cols = [c for c in df.columns if c.lower() not in _EXCLUDED_COLUMNS]
    if clean_cols:
        df = df[clean_cols]
    core = [c for c in df.columns if c.lower() not in _SECONDARY_COLUMNS]
    return df[core] if len(df.columns) > 6 and len(core) >= 4 else df


def render_markdown_with_interactive_tables(
    content_markdown: str,
    job_id: str | None = None,
) -> None:
    """Renders Markdown with responsive sortable HTML tables and clickable links."""
    blocks = split_markdown_by_tables(content_markdown)
    if not any(b_type == "table" for b_type, _ in blocks):
        fallback = auto_generate_top_x_table(content_markdown)
        if not fallback:
            st.markdown(content_markdown)
            return
        hdr = "\n\n## 🏆 Top-Übersicht & Vergleich\n\n" + fallback + "\n\n"
        pos = content_markdown.find("## ")
        content_markdown = (
            content_markdown[:pos] + hdr + content_markdown[pos:] if pos != -1 else content_markdown + hdr
        )
        blocks = split_markdown_by_tables(content_markdown)

    for b_type, content in blocks:
        if b_type == "text" and str(content).strip():
            st.markdown(content)
        elif b_type == "table":
            result = parse_markdown_table_raw(content)
            if result is None:
                st.markdown("\n".join(content))
                continue
            df, url_columns = result
            df = _filter_compact_columns(df)
            s_col = st.query_params.get("tbl_sort")
            s_dir = str(st.query_params.get("tbl_dir", "asc") or "asc").lower()
            if s_col and s_col in df.columns:
                df = _sort_dataframe(df, s_col, s_dir)
            st.markdown(
                _build_html_table(df, url_columns, s_col, s_dir, job_id),
                unsafe_allow_html=True,
            )
            st.caption("Click a column header to sort.")
            with st.expander("Raw Markdown Table", expanded=False):
                st.markdown("\n".join(content))

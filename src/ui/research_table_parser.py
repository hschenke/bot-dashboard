"""Markdown table parser and normalizer for Research Orchestrator reports."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

_SEPARATOR_CELL_PATTERN = re.compile(r"^:?-+:?$")
_MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
_PURE_MARKDOWN_LINK_PATTERN = re.compile(r"^\s*\[([^\]]+)\]\((https?://[^\s)]+)\)\s*$")
_PLAIN_URL_PATTERN = re.compile(r"^https?://[^\s]+$")
_NUMERIC_STRIP_PATTERN = re.compile(
    r"\s*(?:m|km|€|\$|%|pts|punkte|sterne|★|min|h|std)$",
    re.IGNORECASE,
)
_LINK_COLUMN_HINTS = ("link", "url", "web", "maps", "website", "webseite")


def is_markdown_table_row(line: str) -> bool:
    s = line.strip()
    return bool(s.startswith("|") and s.endswith("|") and "|" in s[1:-1])


def is_markdown_separator_row(line: str) -> bool:
    s = line.strip()
    if not (s.startswith("|") and s.endswith("|")):
        return False
    cells = [c.strip() for c in s[1:-1].split("|")]
    return len(cells) >= 1 and all(bool(_SEPARATOR_CELL_PATTERN.match(c)) for c in cells if c)


def strip_markdown_emphasis(text: str) -> str:
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    cleaned = re.sub(r"\*([^*]+)\*", r"\1", cleaned)
    return cleaned.replace("`", "").strip()


def visible_cell_text(cell: str) -> str:
    plain = _MARKDOWN_LINK_PATTERN.sub(r"\1", str(cell or ""))
    return strip_markdown_emphasis(plain)


def _is_dedicated_link_column(col_name: str) -> bool:
    low = col_name.strip().lower()
    return any(hint in low for hint in _LINK_COLUMN_HINTS)


def deduplicate_headers(raw_headers: list[str]) -> list[str]:
    headers = [re.sub(r"\*\*([^*]+)\*\*", r"\1", h).strip() for h in raw_headers]
    seen: dict[str, int] = {}
    out: list[str] = []
    for h in headers:
        name = h or "Column"
        if name in seen:
            seen[name] += 1
            out.append(f"{name} ({seen[name]})")
        else:
            seen[name] = 1
            out.append(name)
    return out


def try_convert_numeric_series(series: pd.Series) -> pd.Series | None:
    if series.astype(str).str.contains(r"https?://", regex=True).any():
        return None
    try:
        return pd.to_numeric(series, errors="raise")
    except (ValueError, TypeError):
        pass
    cleaned = series.astype(str).str.strip().str.replace(",", ".", regex=False)
    cleaned = cleaned.str.replace(_NUMERIC_STRIP_PATTERN, "", regex=True).str.strip()
    try:
        return pd.to_numeric(cleaned, errors="raise")
    except (ValueError, TypeError):
        return None


def parse_markdown_table_raw(lines: list[str]) -> tuple[pd.DataFrame, set[str]] | None:
    if len(lines) < 3 or not is_markdown_separator_row(lines[1]):
        return None
    raw_headers = [c.strip() for c in lines[0].strip()[1:-1].split("|")]
    clean_headers = deduplicate_headers(raw_headers)
    if not clean_headers or all(not h for h in clean_headers):
        return None

    rows: list[list[str]] = []
    url_columns: set[str] = set()
    for line in lines[2:]:
        if not is_markdown_table_row(line):
            continue
        cells = [c.strip() for c in line.strip()[1:-1].split("|")]
        if len(cells) < len(clean_headers):
            cells += [""] * (len(clean_headers) - len(cells))
        elif len(cells) > len(clean_headers):
            cells = cells[: len(clean_headers)]

        cleaned_row: list[str] = []
        for idx, cell in enumerate(cells):
            col_name = clean_headers[idx]
            pure_match = _PURE_MARKDOWN_LINK_PATTERN.match(cell)
            if pure_match:
                label, url = pure_match.group(1).strip(), pure_match.group(2).strip()
                if _is_dedicated_link_column(col_name):
                    url_columns.add(col_name)
                cleaned_row.append(f"[{strip_markdown_emphasis(label)}]({url})")
            elif _PLAIN_URL_PATTERN.match(cell):
                url_columns.add(col_name)
                cleaned_row.append(cell)
            else:
                cleaned_row.append(strip_markdown_emphasis(cell))
        rows.append(cleaned_row)

    if not rows:
        return None
    df = pd.DataFrame(rows, columns=clean_headers)
    for col in df.columns:
        if col not in url_columns:
            converted = try_convert_numeric_series(df[col])
            if converted is not None:
                df[col] = converted
    return df, url_columns


def split_markdown_by_tables(markdown_text: str) -> list[tuple[str, Any]]:
    lines = markdown_text.splitlines()
    blocks: list[tuple[str, Any]] = []
    current_text: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if is_markdown_table_row(line) and i + 1 < len(lines) and is_markdown_separator_row(lines[i + 1]):
            if current_text:
                blocks.append(("text", "\n".join(current_text)))
                current_text = []
            table_lines = [line, lines[i + 1]]
            i += 2
            while i < len(lines) and is_markdown_table_row(lines[i]):
                table_lines.append(lines[i])
                i += 1
            blocks.append(("table", table_lines))
            continue
        current_text.append(line)
        i += 1
    if current_text:
        blocks.append(("text", "\n".join(current_text)))
    return blocks

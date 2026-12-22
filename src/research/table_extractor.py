"""Automatic Top-X Markdown comparison table extractor for ranking reports."""

from __future__ import annotations

import re

_BULLET_ITEM_PATTERN = re.compile(r"^\s*(?:[\*\-]|\d+[\.\)])\s+\*\*([^*]+?)\*\*[:\s–\-]*\s*(.+)$")
_LINK_STRIP_PATTERN = re.compile(r"\(?\s*\[[^\]]+\]\(https?://[^\s)]+\)\s*\)?")
_TOP_X_HEADING_KEYWORDS = (
    "top", "auswahl", "ranking", "vergleich", "beste", "liste",
    "spots", "strände", "tools", "modelle", "kandidaten",
)


def _detect_topic_domain(text: str) -> str:
    lower = text.lower()
    if any(k in lower for k in ("wellen", "strand", "strände", "surf", "kueste", "küste", "meer")):
        return "surf"
    if any(k in lower for k in ("tool", "software", "ki", "app", "framework", "bibliothek", "plattform")):
        return "tool"
    return "general"


def _extract_item_row(name_raw: str, details_raw: str, domain: str) -> list[str]:
    m_name = re.match(r"^([^(]+?)\s*\(([^)]+)\)$", name_raw)
    name = m_name.group(1).strip() if m_name else name_raw.strip()
    category = m_name.group(2).strip() if m_name else "-"
    clean = _LINK_STRIP_PATTERN.sub("", details_raw).strip(" ().")
    if domain == "tool":
        metric = "-"
        m_num = re.search(r"(\$\d+[\w/]*|\d+[\w/]*\s*€|\d+[\.,]?\d*\s*(?:m|km|%|pts|stars))", clean)
        if m_num:
            metric = m_num.group(1)
        elif any(w in clean.lower() for w in ("kostenlos", "free", "freemium", "open source")):
            metric = "Freemium" if "freemium" in clean.lower() else "Kostenlos"
        return [name, category, metric, clean.split(",")[0][:40].strip()]
    first_clause = clean.split(",")[0][:35].strip()
    rest = clean[len(first_clause) :].strip(" ,;.-")[:35] or "-"
    return [name, category, first_clause or "-", rest]


def auto_generate_top_x_table(text: str) -> str | None:
    """Converts bulleted ranking items into a compact sortable Markdown table."""
    sections = re.split(r"\n(?=##\s+)", text)
    matches: list[tuple[str, str]] = []
    for sec in sections:
        header = sec.strip().splitlines()[0] if sec.strip() else ""
        if header.startswith("## 🛡️") or header.startswith("## Quellen"):
            continue
        sec_matches = [m for line in sec.splitlines() if (m := _BULLET_ITEM_PATTERN.match(line))]
        if len(sec_matches) >= 2 and any(kw in header.lower() for kw in _TOP_X_HEADING_KEYWORDS):
            matches = [(m.group(1).rstrip(":").strip(), m.group(2).strip()) for m in sec_matches]
            break
    if not matches:
        for sec in sections:
            header = sec.strip().splitlines()[0] if sec.strip() else ""
            if header.startswith("## 🛡️") or header.startswith("## Quellen"):
                continue
            sec_matches = [m for line in sec.splitlines() if (m := _BULLET_ITEM_PATTERN.match(line))]
            if len(sec_matches) >= 2:
                matches = [(m.group(1).rstrip(":").strip(), m.group(2).strip()) for m in sec_matches]
                break
    if len(matches) < 2:
        return None
    domain = _detect_topic_domain(text)
    if domain == "tool":
        headers = ["Rang", "Tool / Modell", "Kategorie", "Preismodell / Score", "Hauptmerkmal & Stärke"]
    else:
        headers = ["Rang", "Name / Eintrag", "Ort / Kategorie", "Kernmerkmal / Metrik", "Eignung / Besonderheit"]
    separator = [" :--- " for _ in headers]
    rows = ["| " + " | ".join(headers) + " |", "|" + "|".join(separator) + "|"]
    for idx, (name, details) in enumerate(matches, start=1):
        rows.append("| " + " | ".join([str(idx), *_extract_item_row(name, details, domain)]) + " |")
    return "\n".join(rows)

"""Glossary tooltips for specialized terms inside Research report tables."""

from __future__ import annotations

import html
import re

TERM_DEFINITIONS: dict[str, str] = {
    "beachbreak": "Wellen brechen über einer Sandbank. Veränderlich durch Gezeiten und Strömungen.",
    "a-frame": "Symmetrische Welle in Dachform, die nach links und rechts bricht.",
    "reefbreak": "Welle bricht über festem Fels- oder Korallenriff (steil, kraftvoll).",
    "pointbreak": "Welle bricht entlang einer Landspitze für besonders lange Ritte.",
    "windwelle": "Durch lokalen Wind erzeugte Kabbelwelle.",
    "swell": "Geordnete Dünung aus dem offenen Meer.",
}


def decorate_cell_with_tooltips(cell_text: str) -> str:
    if not cell_text or "surf-tip-icon" in cell_text:
        return cell_text
    for term_key in sorted(TERM_DEFINITIONS.keys(), key=len, reverse=True):
        pattern = re.compile(rf"\b{re.escape(term_key)}(?:s|n)?\b", re.IGNORECASE)
        match = pattern.search(cell_text)
        if match:
            safe_def = html.escape(TERM_DEFINITIONS[term_key])
            badge = (
                f'<span class="surf-tip-icon" tabindex="0" role="button" '
                f'aria-label="Info" title="{safe_def}">'
                f'?<span class="surf-tip-pop">{safe_def}</span></span>'
            )
            return cell_text[: match.end()] + " " + badge + cell_text[match.end() :]
    return cell_text

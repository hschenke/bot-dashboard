"""Gemeinsames Task-Overlay: grauer Blur-Backdrop im Hintergrund & Live-Status im Vordergrund."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable
from typing import TypeVar

import streamlit as st

_T = TypeVar("_T")

INSTANT_OVERLAY_HTML = """
<script>
(function () {
  if (window.__aiBrainOverlayBound) return;
  window.__aiBrainOverlayBound = true;
  var BTN_SEL = '[class*="st-key-ai_top_btn_"] button, [class*="st-key-overview_top_btn_"] button';

  function ensureBackdrop() {
    var bd = document.getElementById("ai-brain-global-backdrop");
    if (!bd) {
      bd = document.createElement("div");
      bd.id = "ai-brain-global-backdrop";
      bd.setAttribute("aria-hidden", "true");
      bd.innerHTML =
        '<div class="ai-instant-card">' +
        '<strong>⚙️ Running task…</strong>' +
        '<div id="ai-instant-sub" style="font-size:0.9rem;color:#94a3b8;margin-top:0.35rem;">Please wait — locking background.</div>' +
        '</div>';
      document.body.appendChild(bd);
    }
    return bd;
  }

  function releaseBackdrop() {
    var cur = document.getElementById("ai-brain-global-backdrop");
    if (cur) {
      cur.classList.remove("active");
      cur.classList.remove("priming");
    }
    document.documentElement.classList.remove("ai-task-locking");
    if (window.__aiBrainWatch) {
      clearInterval(window.__aiBrainWatch);
      window.__aiBrainWatch = null;
    }
    if (window.__aiBrainPrimeTimer) {
      clearTimeout(window.__aiBrainPrimeTimer);
      window.__aiBrainPrimeTimer = null;
    }
    window.__aiBrainPointerOnly = false;
  }

  function showBackdrop(btn, isPointerDown) {
    var bd = ensureBackdrop();
    var sub = document.getElementById("ai-instant-sub");
    if (sub) sub.textContent = (btn.innerText || "Task").trim() + " running — live status follows…";
    bd.classList.add("active");
    if (isPointerDown) {
      bd.classList.add("priming");
      window.__aiBrainPointerOnly = true;
      if (window.__aiBrainPrimeTimer) clearTimeout(window.__aiBrainPrimeTimer);
      return;
    }
    bd.classList.remove("priming");
    document.documentElement.classList.add("ai-task-locking");
    window.__aiBrainPointerOnly = false;
    if (window.__aiBrainPrimeTimer) {
      clearTimeout(window.__aiBrainPrimeTimer);
      window.__aiBrainPrimeTimer = null;
    }
    if (window.__aiBrainWatch) clearInterval(window.__aiBrainWatch);
    var seenBusy = false;
    var waitTicks = 0;
    var idleTicks = 0;
    var startedAt = Date.now();
    window.__aiBrainWatch = setInterval(function () {
      var cur = document.getElementById("ai-brain-global-backdrop");
      if (!cur || !cur.classList.contains("active")) { releaseBackdrop(); return; }
      if (document.querySelector('[data-testid="stException"]')) {
        releaseBackdrop();
        return;
      }
      var hasOverlay = !!document.querySelector('.st-key-ai_task_overlay');
      var isRunning = !!document.querySelector('[data-testid="stStatusWidgetRunningIcon"], [data-test-script-state="running"]');
      var hasStale = !!document.querySelector('[data-testid="stMainBlockContainer"] [data-stale="true"]');
      if (!hasOverlay && (Date.now() - startedAt) > 180000) {
        releaseBackdrop();
        return;
      }
      var busy = hasOverlay || isRunning || hasStale;
      if (busy) {
        seenBusy = true;
        idleTicks = 0;
        return;
      }
      if (seenBusy) {
        if (++idleTicks >= 4) releaseBackdrop();
      } else if (++waitTicks >= 35 || (Date.now() - startedAt) > 15000) {
        releaseBackdrop();
      }
    }, 100);
  }

  document.addEventListener("pointerdown", function (ev) {
    if (ev.button && ev.button !== 0) return;
    var btn = ev.target && ev.target.closest ? ev.target.closest(BTN_SEL) : null;
    if (!btn || btn.disabled) return;
    showBackdrop(btn, true);
  }, true);

  function cancelPrimingIfUnclicked() {
    if (!window.__aiBrainPointerOnly) return;
    if (window.__aiBrainPrimeTimer) clearTimeout(window.__aiBrainPrimeTimer);
    window.__aiBrainPrimeTimer = setTimeout(function () {
      if (window.__aiBrainPointerOnly) releaseBackdrop();
    }, 180);
  }
  document.addEventListener("pointerup", cancelPrimingIfUnclicked, true);
  document.addEventListener("pointercancel", cancelPrimingIfUnclicked, true);

  document.addEventListener("click", function (ev) {
    var btn = ev.target && ev.target.closest ? ev.target.closest(BTN_SEL) : null;
    if (!btn || btn.disabled) return;
    showBackdrop(btn, false);
  }, true);
})();
</script>
"""


def render_instant_overlay_bridge() -> None:
    """Rendert den sofortigen JS-Klick-Blocker beim Klick auf Top-Action-Buttons."""
    with contextlib.suppress(TypeError):
        st.html(INSTANT_OVERLAY_HTML, unsafe_allow_javascript=True)


def render_tab_url_sync_bridge(param_name: str, values: list[str]) -> None:
    """Synchronisiert Klicks auf zustandslose `st.tabs` clientseitig mit der URL (0 Rerun, F5-fest)."""
    if not param_name or not values:
        return
    cfg_json = json.dumps({"param": param_name, "values": list(values)})
    script = f"""
<script>
(function () {{
  window.__botDashTabSync = {cfg_json};
  if (window.__botDashTabSyncBound) return;
  window.__botDashTabSyncBound = true;
  document.addEventListener("click", function (ev) {{
    var cfg = window.__botDashTabSync;
    if (!cfg || !cfg.param || !Array.isArray(cfg.values)) return;
    var tab = ev.target && ev.target.closest ? ev.target.closest('div[data-testid="stTabs"] [role="tab"]') : null;
    if (!tab) return;
    var list = tab.closest('[role="tablist"]');
    if (!list) return;
    var tabsRoot = list.closest('div[data-testid="stTabs"]');
    if (!tabsRoot || (tabsRoot.parentElement && tabsRoot.parentElement.closest('div[data-testid="stTabs"]'))) return;
    var tabs = Array.prototype.slice.call(list.querySelectorAll('[role="tab"]'));
    var idx = tabs.indexOf(tab);
    if (idx < 0 || idx >= cfg.values.length) return;
    try {{
      var u = new URL(window.location.href);
      if (idx === 0) {{
        u.searchParams.delete(cfg.param);
      }} else {{
        u.searchParams.set(cfg.param, cfg.values[idx]);
      }}
      u.searchParams.delete("ai_brain_tabs");
      u.searchParams.delete("db_view_tabs");
      u.searchParams.delete("alerts_view_tabs");
      u.searchParams.delete("research_view_tabs");
      var nextSearch = u.search || "";
      window.history.replaceState(null, "", u.pathname + nextSearch + (u.hash || ""));
      if (window.parent && window.parent !== window) {{
        window.parent.postMessage({{ stCommVersion: 1, type: "SET_QUERY_PARAM", queryParams: nextSearch }}, "*");
      }}
    }} catch (_) {{}}
  }}, true);
}})();
</script>
"""
    with contextlib.suppress(TypeError):
        st.html(script, unsafe_allow_javascript=True)



def run_with_task_overlay(
    title: str,
    initial_text: str,
    work_fn: Callable[[Callable[[float, str], None]], _T],
) -> _T:
    """Sperrt den Hintergrund per Blur-Backdrop und gibt ihn bei Ende oder Fehler garantiert wieder frei."""
    backdrop_slot = st.empty()
    overlay_slot = st.empty()
    try:
        backdrop_slot.markdown('<div class="ai-task-backdrop" aria-hidden="true"></div>', unsafe_allow_html=True)
        with overlay_slot.container(key="ai_task_overlay"):
            st.markdown(f"#### {title}")
            status_slot = st.empty()
            progress_bar = st.progress(0.05, text=initial_text)
            status_slot.info(initial_text)

            def _on_progress(fraction: float, message: str) -> None:
                progress_bar.progress(max(0.0, min(1.0, float(fraction))), text=message)
                status_slot.info(message)

            with st.spinner(initial_text):
                return work_fn(_on_progress)
    finally:
        overlay_slot.empty()
        backdrop_slot.empty()

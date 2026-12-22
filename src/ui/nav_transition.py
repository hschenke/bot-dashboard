"""Instant text-first navigation shell and accessible semantic loading skeletons."""

from __future__ import annotations

import contextlib
import html
import json
from dataclasses import dataclass

import streamlit as st


@dataclass(frozen=True)
class PageShellMeta:
    """Static heading metadata rendered instantly on sidebar navigation clicks."""

    title: str
    subtitle: str
    variant: str
    is_h1: bool = False


PAGE_SHELL_META: dict[str, PageShellMeta] = {
    "dashboard": PageShellMeta(
        title="Holli Dashboard",
        subtitle="Checking apps, workers, and cloud databases...",
        variant="cards",
        is_h1=True,
    ),
    "alerts": PageShellMeta(
        title="\U0001f514 Alerts",
        subtitle="Monitor weather, prices, web searches, and page changes.",
        variant="alerts",
    ),
    "research": PageShellMeta(
        title="\U0001f52c Research",
        subtitle="3-model parallel research orchestrator with shared search and Chief-Editor merge.",
        variant="tabs",
    ),
    "db": PageShellMeta(
        title="\U0001f5c4\ufe0f Turso DB",
        subtitle="Live status, tables, storage limits, and recent records for all Turso cloud DBs.",
        variant="table",
    ),
    "ai": PageShellMeta(
        title="\U0001f9e0 AI-Brain",
        subtitle="Loading models, tools, sequences, vault status, and usage...",
        variant="tabs",
    ),
}

_SKELETON_VARIANTS: dict[str, str] = {
    "cards": (
        '<div class="bot-sk-btn-row"><div class="bot-sk-btn"></div><div class="bot-sk-btn"></div></div>'
        '<div class="bot-sk-line bot-sk-line--short"></div>'
        '<div class="bot-sk-card"></div><div class="bot-sk-card"></div><div class="bot-sk-card"></div>'
    ),
    "alerts": (
        '<div class="bot-sk-tab-row">'
        '<div class="bot-sk-tab bot-sk-tab--active"></div>'
        '<div class="bot-sk-tab"></div><div class="bot-sk-tab"></div></div>'
        '<div class="bot-sk-kpi-row">'
        '<div class="bot-sk-kpi"></div><div class="bot-sk-kpi"></div>'
        '<div class="bot-sk-kpi"></div><div class="bot-sk-kpi"></div></div>'
        '<div class="bot-sk-bar"></div><div class="bot-sk-bar"></div><div class="bot-sk-bar"></div>'
    ),
    "tabs": (
        '<div class="bot-sk-btn"></div>'
        '<div class="bot-sk-tab-row">'
        '<div class="bot-sk-tab bot-sk-tab--active"></div>'
        '<div class="bot-sk-tab"></div><div class="bot-sk-tab"></div><div class="bot-sk-tab"></div></div>'
        '<div class="bot-sk-panel">'
        '<div class="bot-sk-line"></div><div class="bot-sk-line bot-sk-line--mid"></div>'
        '<div class="bot-sk-line bot-sk-line--short"></div></div>'
        '<div class="bot-sk-card"></div>'
    ),
    "table": (
        '<div class="bot-sk-btn"></div>'
        '<div class="bot-sk-line bot-sk-line--short"></div>'
        '<div class="bot-sk-table-head"></div>'
        '<div class="bot-sk-bar"></div><div class="bot-sk-bar"></div><div class="bot-sk-bar"></div>'
    ),
}


def render_page_skeleton_html(variant: str) -> str:
    """Returns accessible skeleton markup with zero dynamic user input."""
    body = _SKELETON_VARIANTS.get(variant, _SKELETON_VARIANTS["tabs"])
    return (
        '<p class="bot-sk-status" role="status"></p>'
        f'<section class="bot-sk-wrap" aria-busy="true" inert aria-hidden="true">{body}</section>'
    )


def render_page_marker(page_key: str) -> None:
    """Emits a hidden page-identity marker used to dismiss the instant transition shell."""
    safe_key = html.escape(page_key, quote=True)
    with contextlib.suppress(TypeError):
        st.html(f'<span class="bot-page-marker" data-page="{safe_key}" hidden></span>')


def _build_shell_script(active_page: str) -> str:
    meta_payload = {
        key: {
            "title": meta.title,
            "subtitle": meta.subtitle,
            "variant": meta.variant,
            "isH1": meta.is_h1,
        }
        for key, meta in PAGE_SHELL_META.items()
    }
    sk_payload = dict(_SKELETON_VARIANTS)
    cfg_json = json.dumps({"meta": meta_payload, "skeletons": sk_payload})
    active_json = json.dumps(active_page)
    return f"""
<script>
(function () {{
  window.__botNavActivePage = {active_json};
  window.__botNavCfg = {cfg_json};
  if (window.__botNavBridgeBound) {{
    if (typeof window.__botNavSyncReady === "function") window.__botNavSyncReady();
    return;
  }}
  window.__botNavBridgeBound = true;
  var state = {{ target: null, startedAt: 0, timer: null, observer: null, lastStatus: "" }};

  function getShell() {{
    var el = document.getElementById("bot-nav-transition-shell");
    if (el) return el;
    el = document.createElement("div");
    el.id = "bot-nav-transition-shell";
    el.setAttribute("hidden", "");
    el.innerHTML =
      '<div class="bot-nav-shell-inner">' +
      '<p class="bot-sk-status" id="bot-nav-shell-status" role="status"></p>' +
      '<div class="bot-nav-shell-heading" id="bot-nav-shell-title"></div>' +
      '<div class="bot-nav-shell-subtitle" id="bot-nav-shell-sub"></div>' +
      '<section class="bot-sk-wrap" id="bot-nav-shell-sk" aria-busy="true" inert aria-hidden="true"></section>' +
      '</div>';
    document.body.appendChild(el);
    return el;
  }}

  function positionShell(el) {{
    var main = document.querySelector('[data-testid="stMain"], section.main');
    if (main) {{
      var r = main.getBoundingClientRect();
      el.style.left = Math.max(0, r.left) + "px";
      el.style.width = Math.max(240, r.width) + "px";
    }} else {{
      el.style.left = "0px";
      el.style.width = "100vw";
    }}
  }}

  function clearPendingButtons() {{
    var marked = document.querySelectorAll(".bot-nav-pending-active, .bot-nav-pending-prev");
    for (var i = 0; i < marked.length; i++) {{
      marked[i].classList.remove("bot-nav-pending-active", "bot-nav-pending-prev");
    }}
  }}

  function announce(msg) {{
    var statusEl = document.getElementById("bot-nav-shell-status");
    if (!statusEl) return;
    setTimeout(function () {{
      if (state.target === null) return;
      var next = msg === state.lastStatus ? msg + "\\u00A0" : msg;
      state.lastStatus = next;
      statusEl.textContent = next;
    }}, 80);
  }}

  function hideShell(keepStreaming) {{
    var el = document.getElementById("bot-nav-transition-shell");
    if (el) el.setAttribute("hidden", "");
    var statusEl = document.getElementById("bot-nav-shell-status");
    if (statusEl) statusEl.textContent = "";
    document.documentElement.classList.remove("bot-nav-switching");
    if (!keepStreaming) document.documentElement.classList.remove("bot-nav-streaming");
    clearPendingButtons();
    state.target = null;
    if (state.timer) {{ clearInterval(state.timer); state.timer = null; }}
    if (state.observer) {{ state.observer.disconnect(); state.observer = null; }}
    maybeCloseMobileSidebar();
  }}

  function isTargetReady(pageKey) {{
    var nodes = document.querySelectorAll('[data-testid="stMainBlockContainer"] .bot-page-marker');
    for (var i = 0; i < nodes.length; i++) {{
      var n = nodes[i];
      if (n.getAttribute("data-page") === pageKey && !n.closest('[data-stale="true"]')) return true;
    }}
    return false;
  }}

  function isScriptRunning() {{
    return !!document.querySelector('[data-testid="stStatusWidgetRunningIcon"], [data-test-script-state="running"]');
  }}

  function checkCompletion() {{
    if (!state.target) {{
      if (!isScriptRunning()) document.documentElement.classList.remove("bot-nav-streaming");
      return;
    }}
    if (document.querySelector('[data-testid="stException"]') || (Date.now() - state.startedAt) > 12000) {{
      hideShell(false);
      return;
    }}
    if (isTargetReady(state.target)) {{
      hideShell(isScriptRunning());
      if (isScriptRunning()) {{
        var streamWatch = setInterval(function () {{
          if (!isScriptRunning() || document.querySelector('[data-testid="stException"]')) {{
            document.documentElement.classList.remove("bot-nav-streaming");
            clearInterval(streamWatch);
          }}
        }}, 120);
      }}
    }}
  }}

  window.__botNavSyncReady = checkCompletion;

  function maybeCloseMobileSidebar() {{
    if (window.innerWidth > 768) return;
    var sb = document.querySelector('section[data-testid="stSidebar"]');
    if (!sb || sb.getAttribute("aria-expanded") === "false") return;
    var btn = document.querySelector(
      '[data-testid="stSidebarCollapseButton"] button, ' +
      '[data-testid="stSidebarHeader"] button, ' +
      'section[data-testid="stSidebar"] button[aria-label*="Collapse"], ' +
      'section[data-testid="stSidebar"] button[aria-label*="Close"]'
    );
    if (btn && btn.getBoundingClientRect().width > 0) {{
      setTimeout(function () {{ try {{ btn.click(); }} catch (_) {{}} }}, 40);
    }}
  }}

  function extractPageKey(wrap) {{
    if (!wrap || !wrap.className) return null;
    var m = String(wrap.className).match(/st-key-nav_page_([a-z0-9_]+)/);
    return m ? m[1] : null;
  }}

  document.addEventListener("click", function (ev) {{
    var btn = ev.target && ev.target.closest ? ev.target.closest('section[data-testid="stSidebar"] [class*="st-key-nav_page_"] button') : null;
    if (!btn || btn.disabled) return;
    var wrap = btn.closest('[class*="st-key-nav_page_"]');
    var key = extractPageKey(wrap);
    var cfg = window.__botNavCfg;
    if (!key || !cfg || !cfg.meta || !cfg.meta[key]) return;
    if (btn.getAttribute("kind") === "primary" && window.__botNavActivePage === key) return;

    clearPendingButtons();
    var prevActive = document.querySelector('section[data-testid="stSidebar"] [class*="st-key-nav_page_"] button[kind="primary"]');
    if (prevActive && prevActive !== btn) prevActive.classList.add("bot-nav-pending-prev");
    btn.classList.add("bot-nav-pending-active");

    var meta = cfg.meta[key];
    var shell = getShell();
    positionShell(shell);
    var titleEl = document.getElementById("bot-nav-shell-title");
    var subEl = document.getElementById("bot-nav-shell-sub");
    var skEl = document.getElementById("bot-nav-shell-sk");
    if (titleEl) {{
      titleEl.textContent = meta.title;
      titleEl.className = meta.isH1 ? "bot-nav-shell-heading bot-nav-shell-heading--h1" : "bot-nav-shell-heading";
    }}
    if (subEl) subEl.textContent = meta.subtitle || "";
    if (skEl) skEl.innerHTML = (cfg.skeletons && cfg.skeletons[meta.variant]) || "";

    state.target = key;
    state.startedAt = Date.now();
    document.documentElement.classList.add("bot-nav-switching", "bot-nav-streaming");
    shell.removeAttribute("hidden");
    announce("Loading " + meta.title);
    maybeCloseMobileSidebar();

    if (state.observer) state.observer.disconnect();
    state.observer = new MutationObserver(checkCompletion);
    var root = document.querySelector('[data-testid="stMainBlockContainer"]') || document.body;
    state.observer.observe(root, {{ childList: true, subtree: true, attributes: true, attributeFilter: ["data-stale"] }});
    if (state.timer) clearInterval(state.timer);
    state.timer = setInterval(function () {{
      if (state.target) positionShell(shell);
      checkCompletion();
    }}, 80);
  }}, true);

  window.addEventListener("resize", function () {{
    if (state.target) positionShell(getShell());
  }});
}})();
</script>
"""


def render_nav_transition_bridge(active_page: str) -> None:
    """Mounts the idempotent client-side instant page-shell bridge."""
    with contextlib.suppress(TypeError):
        st.html(_build_shell_script(active_page), unsafe_allow_javascript=True)

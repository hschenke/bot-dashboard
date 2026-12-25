"""Client-side Components v2 JavaScript for instant page-shell transitions."""

from __future__ import annotations

NAV_BRIDGE_HTML = '<div class="bot-dash-nav-bridge" aria-hidden="true"></div>'
NAV_BRIDGE_CSS = ".bot-dash-nav-bridge { display: none !important; height: 0 !important; }"

NAV_BRIDGE_JS = """
export default function(component) {
  const { data, parentElement } = component;

  try {
    const c = parentElement?.closest?.('[data-testid="stElementContainer"]');
    if (c) {
      c.style.display = "none";
      c.style.margin = "0";
      c.style.padding = "0";
      c.style.height = "0";
    }
  } catch (_) {}

  const payload = data && typeof data === "object" ? data : {};
  window.__botNavActivePage = String(payload.activePage || "");
  window.__botNavCfg = {
    meta: payload.meta || {},
    skeletons: payload.skeletons || {},
  };

  function getShell() {
    let el = document.getElementById("bot-nav-transition-shell");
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
      "</div>";
    document.body.appendChild(el);
    return el;
  }

  getShell();

  if (window.__botNavBridgeBound) {
    if (typeof window.__botNavSyncReady === "function") window.__botNavSyncReady();
    return;
  }
  window.__botNavBridgeBound = true;

  const state = { target: null, startedAt: 0, timer: null, observer: null, lastStatus: "" };
  const tabLock = { top: 0, active: false, lockedAt: 0, main: null, block: null };

  function releaseTabScrollLock() {
    if (tabLock.block) {
      try { tabLock.block.style.minHeight = ""; } catch (_) {}
    }
    tabLock.top = 0;
    tabLock.active = false;
    tabLock.lockedAt = 0;
    tabLock.main = null;
    tabLock.block = null;
  }

  function bindTabScrollListener(main) {
    if (!main || main.__botTabScrollBound) return;
    main.__botTabScrollBound = true;
    main.addEventListener("scroll", () => {
      if (!tabLock.active || !tabLock.main || tabLock.main !== main) return;
      if ((Date.now() - tabLock.lockedAt) < 180) return;
      const cur = Math.max(0, Math.round(main.scrollTop));
      if (cur <= 2) {
        releaseTabScrollLock();
      } else if (cur < tabLock.top) {
        tabLock.top = cur;
        if (tabLock.block) {
          tabLock.block.style.minHeight = `${Math.ceil(cur + main.clientHeight)}px`;
        }
      }
    }, { passive: true });
  }

  function captureTabScroll() {
    const main = document.querySelector('[data-testid="stMain"], section.main');
    const block = document.querySelector('[data-testid="stMainBlockContainer"], .block-container');
    if (!main || !block) return;
    bindTabScrollListener(main);
    const s = Math.max(0, Math.round(main.scrollTop));
    if (s <= 0) {
      releaseTabScrollLock();
      return;
    }
    block.style.minHeight = `${Math.ceil(s + main.clientHeight)}px`;
    tabLock.top = s;
    tabLock.active = true;
    tabLock.lockedAt = Date.now();
    tabLock.main = main;
    tabLock.block = block;
  }

  function positionShell(el) {
    const main = document.querySelector('[data-testid="stMain"], section.main');
    if (main) {
      const r = main.getBoundingClientRect();
      el.style.left = `${Math.max(0, r.left)}px`;
      el.style.width = `${Math.max(240, r.width)}px`;
    } else {
      el.style.left = "0px";
      el.style.width = "100vw";
    }
    const block = document.querySelector('[data-testid="stMainBlockContainer"], .block-container');
    const inner = el.querySelector(".bot-nav-shell-inner");
    if (block && inner) {
      const cs = window.getComputedStyle(block);
      inner.style.paddingTop = cs.paddingTop;
      inner.style.paddingLeft = cs.paddingLeft;
      inner.style.paddingRight = cs.paddingRight;
      inner.style.maxWidth = cs.maxWidth;
    }
  }

  function clearPendingButtons() {
    const marked = document.querySelectorAll(".bot-nav-pending-active, .bot-nav-pending-prev");
    for (let i = 0; i < marked.length; i += 1) {
      marked[i].classList.remove("bot-nav-pending-active", "bot-nav-pending-prev");
    }
  }

  function announce(msg) {
    const statusEl = document.getElementById("bot-nav-shell-status");
    if (!statusEl) return;
    setTimeout(() => {
      if (state.target === null) return;
      const next = msg === state.lastStatus ? `${msg}\\u00A0` : msg;
      state.lastStatus = next;
      statusEl.textContent = next;
    }, 80);
  }

  function maybeCloseMobileSidebar() {
    if (window.innerWidth > 768) return;
    const btn = document.querySelector(
      'button[aria-label="Collapse sidebar"][aria-expanded="true"], ' +
      'section[data-testid="stSidebar"] button[aria-label*="Collapse"], ' +
      '[data-testid="stSidebarCollapseButton"] button'
    );
    if (btn && btn.getBoundingClientRect().width > 0) {
      setTimeout(() => { try { btn.click(); } catch (_) {} }, 50);
    }
  }

  function hideShell(keepStreaming) {
    const el = document.getElementById("bot-nav-transition-shell");
    if (el) el.setAttribute("hidden", "");
    const statusEl = document.getElementById("bot-nav-shell-status");
    if (statusEl) statusEl.textContent = "";
    document.documentElement.classList.remove("bot-nav-switching");
    if (!keepStreaming) document.documentElement.classList.remove("bot-nav-streaming");
    clearPendingButtons();
    state.target = null;
    if (state.timer) { clearInterval(state.timer); state.timer = null; }
    if (state.observer) { state.observer.disconnect(); state.observer = null; }
    maybeCloseMobileSidebar();
  }

  function isTargetReady(pageKey) {
    const nodes = document.querySelectorAll('[data-testid="stMainBlockContainer"] .bot-page-marker');
    for (let i = 0; i < nodes.length; i += 1) {
      const n = nodes[i];
      if (n.getAttribute("data-page") === pageKey && !n.closest('[data-stale="true"]')) return true;
    }
    return false;
  }

  function isScriptRunning() {
    return !!document.querySelector('[data-testid="stStatusWidgetRunningIcon"], [data-test-script-state="running"]');
  }

  function checkCompletion() {
    if (!state.target) {
      if (!isScriptRunning()) document.documentElement.classList.remove("bot-nav-streaming");
      return;
    }
    if (document.querySelector('[data-testid="stException"]') || (Date.now() - state.startedAt) > 12000) {
      hideShell(false);
      return;
    }
    if (isTargetReady(state.target)) {
      hideShell(isScriptRunning());
      if (isScriptRunning()) {
        const streamWatch = setInterval(() => {
          if (!isScriptRunning() || document.querySelector('[data-testid="stException"]')) {
            document.documentElement.classList.remove("bot-nav-streaming");
            clearInterval(streamWatch);
          }
        }, 120);
      }
    }
  }

  window.__botNavSyncReady = checkCompletion;

  function extractPageKey(wrap) {
    if (!wrap || !wrap.className) return null;
    const m = String(wrap.className).match(/st-key-nav_page_([a-z0-9_]+)/);
    return m ? m[1] : null;
  }

  document.addEventListener("pointerdown", (ev) => {
    const target = ev.target;
    const tab = target && target.closest
      ? target.closest('div[data-testid="stTabs"] [role="tab"]')
      : null;
    if (tab) captureTabScroll();
  }, true);

  document.addEventListener("click", (ev) => {
    const target = ev.target;
    const tab = target && target.closest
      ? target.closest('div[data-testid="stTabs"] [role="tab"]')
      : null;
    if (tab) {
      if (!tabLock.active) {
        captureTabScroll();
      } else {
        tabLock.lockedAt = Date.now();
      }
      if (tabLock.active && tabLock.main) {
        const targetTop = tabLock.top;
        const targetMain = tabLock.main;
        requestAnimationFrame(() => {
          if (tabLock.active && tabLock.main === targetMain) {
            targetMain.scrollTop = targetTop;
            requestAnimationFrame(() => {
              if (tabLock.active && tabLock.main === targetMain) {
                targetMain.scrollTop = targetTop;
              }
            });
          }
        });
      }
      return;
    }

    const btn = target && target.closest
      ? target.closest('section[data-testid="stSidebar"] [class*="st-key-nav_page_"] button')
      : null;
    if (!btn || btn.disabled) return;
    const wrap = btn.closest('[class*="st-key-nav_page_"]');
    const key = extractPageKey(wrap);
    const cfg = window.__botNavCfg;
    if (!key || !cfg || !cfg.meta || !cfg.meta[key]) return;
    if (btn.getAttribute("kind") === "primary" && window.__botNavActivePage === key) return;

    releaseTabScrollLock();
    const mainEl = document.querySelector('[data-testid="stMain"], section.main');
    if (mainEl && mainEl.scrollTop > 0) mainEl.scrollTop = 0;
    clearPendingButtons();
    const prevActive = document.querySelector(
      'section[data-testid="stSidebar"] [class*="st-key-nav_page_"] button[kind="primary"]'
    );
    if (prevActive && prevActive !== btn) prevActive.classList.add("bot-nav-pending-prev");
    btn.classList.add("bot-nav-pending-active");

    const meta = cfg.meta[key];
    const shell = getShell();
    positionShell(shell);
    const titleEl = document.getElementById("bot-nav-shell-title");
    const subEl = document.getElementById("bot-nav-shell-sub");
    const skEl = document.getElementById("bot-nav-shell-sk");
    if (titleEl) {
      titleEl.textContent = meta.title || "";
      titleEl.className = meta.isH1
        ? "bot-nav-shell-heading bot-nav-shell-heading--h1"
        : "bot-nav-shell-heading";
    }
    if (subEl) {
      const noSubPages = { alerts: true, research: true, db: true };
      subEl.textContent = noSubPages[key] ? "" : (meta.subtitle || "");
    }
    if (skEl) skEl.innerHTML = (cfg.skeletons && cfg.skeletons[meta.variant]) || "";

    state.target = key;
    state.startedAt = Date.now();
    document.documentElement.classList.add("bot-nav-switching", "bot-nav-streaming");
    shell.removeAttribute("hidden");
    announce(`Loading ${meta.title || key}`);
    maybeCloseMobileSidebar();

    if (state.observer) state.observer.disconnect();
    state.observer = new MutationObserver(checkCompletion);
    const root = document.querySelector('[data-testid="stMainBlockContainer"]') || document.body;
    state.observer.observe(root, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["data-stale"],
    });
    if (state.timer) clearInterval(state.timer);
    state.timer = setInterval(() => {
      if (state.target) positionShell(shell);
      checkCompletion();
    }, 80);
  }, true);

  window.addEventListener("resize", () => {
    if (state.target) positionShell(getShell());
    if (tabLock.active && tabLock.main && tabLock.main.scrollTop <= 2) {
      releaseTabScrollLock();
    }
  });
}
"""

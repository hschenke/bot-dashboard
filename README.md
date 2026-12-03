# 🎛️ Holli Dashboard & 🧠 AI & Websearch Brain

Zentrale Monitoring-, Datenbank-, Worker- und **AI & Websearch Brain**-Kommandozentrale für alle **auf Streamlit Community Cloud gehosteten Applikationen**.
Apps werden automatisch über das öffentliche `share.streamlit.io`-Profil erkannt (das Dashboard selbst wird automatisch ausgeschlossen); alle Geheimnisse und optionalen DB-Anbindungen werden sicher über **Secrets** (`st.secrets` / `.streamlit/secrets.toml`) bzw. Umgebungsvariablen gesteuert.

Zusätzlich stellt dieses Repository mit [`ai_brain`](ai_brain/__init__.py) ein **eigenständiges, kollisionsfreies Python-Framework** bereit, das in beliebige Apps eingebunden werden kann.

---

## ✨ Kernfunktionen & Ansichten

- **📡 Dashboard (Mobile-First App-Übersicht & Worker-Monitor)**:
  - **Direkte Top-Actions (`⚡ Check All` & `☀️ Wake All`)**: Kompakte Steuerung direkt oben (inkl. Fail-Safe Task-Overlay bis alle schlafenden Apps wach sind).
  - **Große 2-zeilige App-Buttons (Mobile-First)**: Jede erkannte App als vollbreiter Klick-Button mit Status-Facts (`Online`/`Sleeping`/`Degraded`/`Offline`, `Awake`, Latenz, Worker- & DB-Status) — ein Tipp öffnet die App direkt im neuen Tab.
  - **Angedockte Detail-Expander (`⚙️ Details & Aktionen`)**: Zeigt automatisch erkannte Non-CI-Workflows (inkl. Auswahl-Dropdown bei mehreren Workflows), URLs, Status-Aufschlüsselung, `📋 Action Log`, `🔄 App prüfen`, `▶️ Worker starten` und `☀️ App aufwecken`.
- **🗄️ Generischer Datenbank-Inspektor (`Turso Cloud` & `SQLite`)**:
  - Bindet App-Datenbanken generisch über `<APP_SLUG>_TURSO_URL` / `<APP_SLUG>_TURSO_KEY` an und liest Tabellen, Zeilenzahlen, jüngste Aktivitäten und Fehler dynamisch über `sqlite_master` aus.
- **🧠 AI-Brain (Zentrales AI & Websearch Brain)**:
  - **Einheitlicher Ablauf (`🚀 Sync & Optimize`)**: Kombiniert Discover, Benchmark & Optimize, Unblock Tools, Prune Failing und anschließend automatisch einen **Basic Check aller Kernfunktionen** (`search`, `fetch_page`, `generate_text`, `generate_structured`, `ask`) — standardmäßig Free ($0) und bei Paid-Auswahl inkl. Paid-Best-P/L-Konstrukten.
  - **5 strukturierte Tabs (`Sequencing | AI | Tools | Vault | Logs`)**: Free- & Paid-Tier API-Keys sowie **1 gemeinsamer kompakter Flotten-Key (`AI_BRAIN_KEY`)** für alle Apps werden zentral & Write-Only im **Vault** verwaltet; der Tab **📜 Logs** protokolliert jeden Zugriff (Wann, Wer, Wo, Aktion, Free/Paid, Token-/USD-Verbrauch, Latenz & Erfolg; 90-Tage-Auto-Bereinigung).
  - **Strikte 0%-Kosten-Priorität & Free-/Paid-Key-Trennung**: Standardanfragen (`allow_paid=False`) nutzen ausschließlich den Free-Tier-Key; der Paid-Tier-Key und Paid-Only-Modelle werden erst bei explizitem `allow_paid=True` nach bestem Preis-Leistungs-Verhältnis aktiv.

---

## 🔌 1-Secret Plug-&-Play Einbindung von `ai_brain`

In jeder angeschlossenen App genügt **1 Eintrag** in `requirements*.txt` (zieht automatisch immer die aktuelle `main`-Version ohne Streamlit-Ballast) sowie **derselbe kompakte Flotten-Key (`AI_BRAIN_KEY`)** aus dem Dashboard-Tab **🔐 Vault**:

```bash
pip install "git+https://github.com/hschenke/bot-dashboard.git@main"
```

```python
import ai_brain
from ai_brain import AppBrainPolicy, BrainTier

# Liest AI_BRAIN_KEY automatisch aus ENV, st.secrets & .streamlit/secrets.toml (0 Kollision mit App-DB).
if ai_brain.is_configured():
    with ai_brain.connect() as brain:
        policy = brain.get_app_policy()
        brain.set_app_policy(AppBrainPolicy(llm_tier=BrainTier.STANDARD, search_tier=BrainTier.FAST, allow_paid=False))

        hits = brain.search("Aktuelle Entwicklungen KI", tier="auto")
        answer = brain.ask("Tiefgehende Marktanalyse", tier="auto")
        deep_paid = brain.ask("Tiefenanalyse mit Paid-Modellen", tier="deep", allow_paid=True)
        meta, used_model = brain.analyze_video_structured("clip.mp4", "Analysiere Titel & Tags", MySchema, tier="auto")
```

---

## 📁 Projektstruktur

```text
bot-dashboard/
├── .github/workflows/
│   ├── ci.yaml                        # Automatisches Linting (Ruff + Bandit) & Tests (Pytest)
│   └── scheduled_healthcheck.yaml     # Dynamischer Cron-Healthcheck & Wakeup für alle Apps
├── .streamlit/
│   ├── config.toml                    # Dark-Theme & sichere Server-Defaults
│   └── secrets.toml.example           # Vorlage für Streamlit Cloud Secrets
├── config/
│   └── settings.yaml                  # Generische Standardkonfiguration
├── ai_brain/                          # Eigenständiges AI & Websearch Brain Framework
├── src/
│   ├── ai/brain_bridge.py             # Anbindung von AppSettings an ai_brain
│   ├── checks/                        # Streamlit-Discovery, URL-, GitHub- & generische DB-Probes
│   ├── config/                        # Konstanten & AppSettings
│   ├── domain/                        # Unveränderliche Datenmodelle, Enums & Exceptions
│   ├── security/                      # SSRF-Guard, Validierung, HMAC-Auth & Rate-Limiter
│   ├── storage/                       # SqlExecutor (SQLite & Turso) + Dashboard-Repository
│   ├── ui/                            # Mobile-First Streamlit-Views (Dashboard, DB, AI-Brain)
│   └── worker/                        # CLI-Entrypoint für Hintergrund-Checks
├── tests/                             # Unit-, Security-, Brain- & Streamlit-AppTest-Suite
├── streamlit_app.py                   # Root-Entrypoint für Streamlit Cloud
└── requirements.txt                   # Abhängigkeiten
```

---

## 🚀 Lokaler Start & Qualitätscheck

```bash
uv sync --extra dev
uv run --extra dev ruff check .
uv run --extra dev pytest -v
uv run streamlit run streamlit_app.py
```

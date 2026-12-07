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
  - **Hybride Free+Paid Verschmelzung in 3 Modi**: Kein separater Paid-Modus mehr — sobald Paid-API-Keys hinterlegt und aktiv sind, arbeiten Free- und Paid-Modelle nahtlos zusammen (inkl. paralleler Dual-Execution + Smart-Merge & Verlustfrei-Fallback):
    - `Fast`: Schnellstes Free + schnellstes/günstigstes Paid → Smart-Merge (Fallback: Free).
    - `Standard`: Bestes Free + bestes P/L Paid → Smart-Merge (Multi-Source-Suche & Scrape).
    - `Deep`: Günstigstes starkes Paid + bestes Frontier Paid → Smart-Merge (Fallback: 2x Top-Free).
  - **Multimodale Analyse (Video, Audio & Image)**: Einheitliche `ai_brain.media`-Pipeline (Video via Files API; Audio/Image `<= 20 MiB` inline als Base64, `> 20 MiB` via Files API) — `Fast` als schneller Single-Call (Free → Paid-Fallback), `Standard`/`Deep` als Dual-Analyse + Text/JSON-Merge; Generierungs-Schnittstelle vorbereitet.
  - **6 strukturierte Tabs (`Sequencing | AI | Tools | Verbrauch | Vault | Logs`)**: Der Tab **💰 Verbrauch** zeigt tägliche/monatliche Paid-Kosten nach App, Provider/Modell & Aktion inkl. globaler Paid-Pause und monatlichem USD-Budgetlimit; **🔐 Vault** verwaltet Keys & `AI_BRAIN_KEY`; **📜 Logs** protokolliert Zugriffe inkl. Hybrid/Paid-Telemetrie (90 Tage Retention).
  - **Tools bleiben Free-First & Drop-In-kompatibel**: Websuche/Scraping laufen einmalig Free-First je Anfrage; `free_only=True` erzwingt $0 pro Aufruf, während Legacy-`allow_paid` ohne Breaking Change ignoriert wird.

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
        brain.set_app_policy(AppBrainPolicy(llm_tier=BrainTier.STANDARD, search_tier=BrainTier.FAST))

        # Suchen & Fragen (automatisch Hybrid Free+Paid Dual-Merge wenn Paid-Keys aktiv sind)
        hits = brain.search("Aktuelle Entwicklungen KI", tier="fast")
        answer = brain.ask("Tiefgehende Marktanalyse", tier="standard")
        deep = brain.ask("Komplexe Strategieanalyse", tier="deep")

        # Text & Struktur (oder explizit kostenfrei mit free_only=True)
        summary = brain.generate_text("Fasse zusammen...", tier="fast", free_only=True)
        parsed, model = brain.generate_structured("Extrahiere Fakten...", MySchema, tier="standard")

        # Multimodale Analyse (Video, Audio, Bild — Pfad oder Bytes)
        video_meta, _ = brain.analyze_video_structured("clip.mp4", "Analysiere Titel & Tags", MySchema, tier="standard")
        audio_res = brain.analyze_audio_structured("voice.mp3", "Transkribiere & bewerte", MySchema, tier="fast")
        image_res = brain.analyze_image_structured(Path("chart.png"), "Lies Werte aus", MySchema, tier="standard")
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

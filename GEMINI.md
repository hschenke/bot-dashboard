# Projekt-Spezifika: `bot-dashboard`

*(Globale Clean-Code-, Security-, Lint/Test-, Streamlit- und Git-Regeln gelten über `~/.gemini/config/GEMINI.md`.)*

- **Schichten:** `src/domain` (Datenmodelle, Enums, Pydantic-Schemata), `src/config` (`AppSettings`), `src/security` (SSRF-Guard, Input-Whitelist, HMAC-Auth, Brute-Force-Schutz), `src/storage` (`SqlExecutor` + `SqlDashboardRepository` für SQLite WAL & Turso Hrana v2, inkl. Tabellennamen-Whitelist), `src/checks` (`SafeUrlProbe` inkl. `/_stcore/health`, `GitHubWorkflowProbe`, `BotDatabaseInspector`, `FleetCheckCoordinator`), `src/ai` (`DashboardAIGateway` via `google-genai` Interactions API `>= 2.30.1` mit Structured Output & Heuristik-Fallback), `src/worker` (`scheduled_healthcheck.yaml`), `src/ui` (`overview_view`, `db_view`, `ai_view` inkl. AI-Brain & Vault).
- **UI-Benennung:** Für Status-Badges, Worker-Zustände und technische Labels konsequent kurze englische Begriffe nutzen (`Online`, `Offline`, `Sleeping`, `Degraded`, `Queued`, `Running`, `Success`, `Failed`, `Cancelled`, `Awake` – z. B. immer `Queued`, niemals `"Warteschlange"`).
- **Versionierung:** `src/__version__.py` (SemVer `v0.X.Y`).

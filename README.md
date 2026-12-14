# Prompt Debugging & LLM Observability (Arize Phoenix, Langfuse, LangSmith)

Local tooling setup and payload research across **Arize Phoenix**, **Langfuse (Docker Compose)**, and **LangSmith**.

## Files
- [docker-compose.yml](docker-compose.yml) — Official Langfuse self-hosted stack (`langfuse-web`, `langfuse-worker`, `postgres`, `clickhouse`, `redis`, `minio`).
- [.env](.env) — Configured local secrets, endpoints, and API keys (git-ignored).
- [.env.example](.env.example) — Safe template of required environment variables.
- [requirements.txt](requirements.txt) — Python dependencies (`arize-phoenix`, `arize-phoenix-otel`, `langfuse`, `langsmith`, `python-dotenv`, `httpx`).
- [start_phoenix.py](start_phoenix.py) — Starts Arize Phoenix locally with `.env` loaded.
- [verify_setup.py](verify_setup.py) — Health, auth, and optional smoke-trace verification across all three tools.
- [day2_payload_inspector.py](day2_payload_inspector.py) — Captures real default trace payloads across all three SDKs using a deterministic local mock OpenAI server.
- [day2/comparison_matrix.md](day2/comparison_matrix.md) — Draft "What each tool shows vs. hides" comparison matrix and field mapping.
- [day2/captured_payloads.json](day2/captured_payloads.json) — Captured default JSON/OTLP payload samples from all three SDKs.

## Day 1 — Tooling & Environment Setup

### 1. Arize Phoenix (Local UI: http://localhost:6006)
Start Phoenix using the project helper (loads `.env` so `PHOENIX_WORKING_DIR` stays in `./.phoenix`):
```powershell
.\.venv\Scripts\python.exe start_phoenix.py
```

### 2. Langfuse (Local UI: http://localhost:3100)
Make sure **Docker Desktop** is running, then start the stack:
```powershell
docker compose up -d
```
Wait for `langfuse-web` to finish database migrations and log `Ready`, then open **http://localhost:3100** and sign in with the seeded credentials from `.env` (`LANGFUSE_INIT_USER_EMAIL` / `LANGFUSE_INIT_USER_PASSWORD`), or create a new account.

### 3. LangSmith (Cloud UI: https://smith.langchain.com)
1. Create a free developer account at https://smith.langchain.com.
2. Go to **Settings > API Keys** and create a Personal Access Token (`lsv2_pt_...`).
3. Replace `LANGSMITH_API_KEY` in `.env` with your generated key.

### 4. Verify All Connections
```powershell
.\.venv\Scripts\python.exe verify_setup.py --send-traces
```
Use `--strict` to require LangSmith cloud authentication to pass as well:
```powershell
.\.venv\Scripts\python.exe verify_setup.py --send-traces --strict
```

## Day 2 — Core Research & Feature Mapping

Run the local payload inspector (requires no external LLM API keys) to regenerate [day2/captured_payloads.json](day2/captured_payloads.json):
```powershell
.\.venv\Scripts\python.exe day2_payload_inspector.py
```
Pass `--live` to also forward the captured traces to any reachable live Phoenix, Langfuse, or LangSmith instance.

See [day2/comparison_matrix.md](day2/comparison_matrix.md) for the drafted **"What each tool shows vs. hides"** matrix covering prompt variables, model hyperparameters, tool schemas/calls, token usage, and span-level latency.

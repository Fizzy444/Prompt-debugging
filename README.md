# Day 1 — LLM Observability & Prompt Debugging Setup

Local tooling setup for **Arize Phoenix**, **Langfuse (Docker Compose)**, and **LangSmith**.

## Files
- [docker-compose.yml](docker-compose.yml) — Official Langfuse self-hosted stack (`langfuse-web`, `langfuse-worker`, `postgres`, `clickhouse`, `redis`, `minio`).
- [.env](.env) — Configured local secrets, endpoints, and API keys (git-ignored).
- [.env.example](.env.example) — Safe template of required environment variables.
- [requirements.txt](requirements.txt) — Python dependencies (`arize-phoenix`, `arize-phoenix-otel`, `langfuse`, `langsmith`, `python-dotenv`, `httpx`).
- [start_phoenix.py](start_phoenix.py) — Starts Arize Phoenix locally with `.env` loaded.
- [verify_setup.py](verify_setup.py) — Health, auth, and optional smoke-trace verification across all three tools.

## 1. Arize Phoenix (Local UI: http://localhost:6006)
Start Phoenix using the project helper (loads `.env` so `PHOENIX_WORKING_DIR` stays in `./.phoenix`):
```powershell
.\.venv\Scripts\python.exe start_phoenix.py
```

## 2. Langfuse (Local UI: http://localhost:3100)
Make sure **Docker Desktop** is running, then start the stack:
```powershell
docker compose up -d
```
Wait for `langfuse-web` to finish database migrations and log `Ready`, then open **http://localhost:3100** and sign in with the seeded credentials from `.env` (`LANGFUSE_INIT_USER_EMAIL` / `LANGFUSE_INIT_USER_PASSWORD`), or create a new account.

## 3. LangSmith (Cloud UI: https://smith.langchain.com)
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

## Day 2 — Core Research & Feature Mapping (Gemini Live Trace)
Ensure `GEMINI_API_KEY` is set in [.env](file:///D:/Prompt%20debugging/.env) (and local Phoenix / Langfuse are running), then send live Gemini traces across all three tools:
```powershell
.\.venv\Scripts\python.exe day2_live_trace.py --tool all
```
See [day2/comparison_matrix.md](day2/comparison_matrix.md) for the **"What each tool shows vs. hides"** matrix.

## Day 3 — 5-Step Gemini Agent
Run the 5-step agent (`step_1_input_prompt_formatting` -> `step_2_context_retrieval` -> `step_3_tool_selection_llm` -> `step_4_tool_execution` -> `step_5_final_synthesis_llm`) emitting nested OpenInference spans to Arize Phoenix (`http://localhost:6006`):
```powershell
.\.venv\Scripts\python.exe agent.py --query "Where is order ORD-1042 and when will it arrive?"
```

## Day 4 — Simulate & Debug a Failure Mode
Run before-and-after traces (`--bug ambiguous-tool` or `--bug low-max-tokens` vs. fixed) and print the isolated root-cause span waterfall:
```powershell
.\.venv\Scripts\python.exe day4_debug_failure.py --bug ambiguous-tool
```
See [day4/failure_analysis.md](day4/failure_analysis.md) for the root-cause isolation guide.

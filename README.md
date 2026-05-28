# Deep Agent Analyst

Multi-agent data analysis system. Streamlit chat UI → LangGraph deepagents planner → specialist sub-agents (document, tabular, report writer) → E2B sandbox for Python. OpenAI or Gemini for inference, user picks per conversation. Per-conversation file scope, invite-only auth, Langfuse Cloud observability.

## Stack

Python 3.11, Streamlit, LangGraph + deepagents, LangChain (OpenAI + Gemini), SQLAlchemy 2 + Alembic, Postgres + pgvector, bcrypt, pypdf, python-docx, pandas, E2B Code Interpreter, Langfuse.

## Run locally

### Prerequisites

- **Python 3.11+** (the project tests on 3.13)
- **[uv](https://docs.astral.sh/uv/)** for venv + dependency management — `brew install uv` or [other install methods](https://docs.astral.sh/uv/getting-started/installation/)
- **Docker** with the `compose` plugin (Docker Desktop on macOS / Windows, or the `docker-compose-plugin` on Linux)
- At least one LLM provider API key:
  - **`OPENAI_API_KEY`** for OpenAI models + OpenAI embeddings, or
  - **`GOOGLE_API_KEY`** for Gemini models + Gemini embeddings
  - (Set both for mixed deployments)
- **`E2B_API_KEY`** ([sign up](https://e2b.dev)) — required to actually execute Python in the sandbox
- **Langfuse Cloud** project keys (`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`) — optional for local-only testing, but the codebase expects them set; use any non-empty placeholder if you don't have a project yet

### First-time setup

```bash
# 1. Configure environment
cp .env.example .env
# Edit .env and fill in at least one LLM provider key + E2B_API_KEY + LANGFUSE_* + SESSION_SECRET.

# 2. Start Postgres (with pgvector)
docker compose up -d postgres
# The compose file maps Postgres to host port 5433 to avoid clashing with other
# local Postgres instances. .env.example's DATABASE_URL already targets localhost:5433.

# Wait until it's healthy (usually a few seconds):
until docker compose exec postgres pg_isready -U deepagent >/dev/null 2>&1; do sleep 1; done

# 3. Python environment
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# 4. Apply database migrations
alembic upgrade head

# 5. Create your user (invite-only — there is no public signup)
python scripts/add_user.py --email you@team.com --password 'choose-something' --name 'Your Name'
```

### Run the app

```bash
source .venv/bin/activate                  # if not already active
streamlit run src/deep_agent/ui/app.py
```

Streamlit prints a local URL — usually <http://localhost:8501>. Open it, sign in with the email/password you created in step 5, and click **➕ New chat** in the sidebar.

> If you want behind-HTTPS cookies on a deployed instance, set `SESSION_COOKIE_SECURE=true` in `.env`. Leave it `false` for local plain-HTTP runs.

### Stop and restart

```bash
# Streamlit: Ctrl+C in the terminal running it

# Postgres: keep data, just stop the container
docker compose stop postgres

# Postgres: full restart (data preserved by the pgdata volume)
docker compose up -d postgres

# Wipe Postgres data (destroys all conversations, files, chunks)
docker compose down -v
```

### Troubleshooting

| Problem | Likely cause | Fix |
|---|---|---|
| `connection refused port 5433` | Postgres container isn't up | `docker compose up -d postgres` and wait for `pg_isready` |
| `at least one of OPENAI_API_KEY or GOOGLE_API_KEY must be set` | Both provider keys blank in `.env` | Fill at least one |
| `ImportError: deepagents` / `langgraph_checkpoint_postgres` | venv not activated, or deps stale | `source .venv/bin/activate && uv pip install -e ".[dev]"` |
| Streamlit can't find `app.py` | Running from wrong directory | `cd` to the repo root before `streamlit run …` |
| Port 5433 also in use | Another service is on 5433 | Edit the `5433:5432` line in `docker-compose.yml` (and the matching port in `.env`'s `DATABASE_URL`) |
| `alembic` errors about missing `deep_agent.db.models` | Package not installed editable | `uv pip install -e ".[dev]"` |
| Sandbox calls fail with E2B errors | Missing or invalid `E2B_API_KEY` | Set it in `.env`; restart Streamlit |

## Smoke test (manual)

1. Open the app, sign in.
2. Click **New chat**.
3. Pick a model (e.g. `openai:gpt-4o-mini`).
4. Upload `tests/fixtures/sales.csv`.
5. Ask: "What's the total revenue by region?"
6. Verify: an assistant message appears with a number per region; the **Tools / sub-agents** expander shows a `tabular_analyst` dispatch and a `run_python` call; a chart PNG renders if requested.
7. Open Langfuse Cloud — confirm a trace appears under your project with tags `user_id`, `conversation_id`, `turn_id`.

## Tests

- Unit: `pytest tests/unit -v` (no Postgres or API keys needed).
- Integration: `pytest tests/integration -v` (needs Postgres up; tests that talk to OpenAI auto-skip without a real `OPENAI_API_KEY`).
- Coverage: `pytest --cov=src/deep_agent --cov-report=term-missing`.

## Adding a skill

1. Create `skills/<name>.md` with frontmatter (`name`, `description`, `when_to_use`) and a body.
2. Restart the app (the in-process registry caches on first load).
3. Verify it appears in `list_skills()`.

## Adding a sub-agent (registered)

Append a dict to `_CORE` in `src/deep_agent/agents/registry.py`:

```python
{
  "name": "<role>",
  "description": "<one-liner>",
  "prompt": "<system prompt>",
  "tools": ["read_file", "list_skills", "load_skill", ...],
}
```

Restart. The planner sees it automatically.

## What's not in v1

See `docs/superpowers/specs/2026-05-14-deep-agent-analyst-design.md` Section 9.

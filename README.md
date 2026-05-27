# Deep Agent Analyst

Multi-agent data analysis system. Streamlit chat UI → LangGraph deepagents planner → specialist sub-agents (document, tabular, report writer) → E2B sandbox for Python. OpenAI or Gemini for inference, user picks per conversation. Per-conversation file scope, invite-only auth, Langfuse Cloud observability.

## Stack

Python 3.11, Streamlit, LangGraph + deepagents, LangChain (OpenAI + Gemini), SQLAlchemy 2 + Alembic, Postgres + pgvector, bcrypt, pypdf, python-docx, pandas, E2B Code Interpreter, Langfuse.

## Bootstrap

```bash
# 1. Configure
cp .env.example .env  # then fill OPENAI_API_KEY (or GOOGLE_API_KEY), E2B_API_KEY, LANGFUSE_*, etc.

# 2. Database + Python env (using uv)
docker compose up -d postgres
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
alembic upgrade head

# 3. Create a user (invite-only)
python scripts/add_user.py --email you@team.com --password 'choose-something' --name 'Your Name'

# 4. Run
streamlit run src/deep_agent/ui/app.py
```

> The compose file maps Postgres to host port **5433** to avoid common conflicts with other local Postgres instances. The `.env.example` `DATABASE_URL` already targets `localhost:5433`.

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

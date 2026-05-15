# Deep Agent Analyst

Multi-agent data analysis with Streamlit, LangGraph deepagents, E2B sandbox, OpenAI/Gemini.

## Bootstrap

1. `cp .env.example .env` and fill in keys.
2. `docker compose up -d postgres`
3. `uv venv && source .venv/bin/activate && uv pip install -e ".[dev]"`
4. `alembic upgrade head`
5. `python scripts/add_user.py --email you@example.com --password '...' --name 'Your Name'`
6. `streamlit run src/deep_agent/ui/app.py`

## Tests

`pytest tests/unit` — fast, no services.
`pytest tests/integration` — needs running Postgres.

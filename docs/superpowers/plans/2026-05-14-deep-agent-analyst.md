# Deep Agent Analyst Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Streamlit-fronted multi-agent data analysis system using LangGraph's `deepagents`, OpenAI/Gemini for inference, E2B for sandboxed Python execution, Postgres + pgvector for persistence, and Langfuse Cloud for observability.

**Architecture:** Single Streamlit process imports an `AgentService` module that builds a deepagents graph per turn. Postgres stores app data and LangGraph checkpoints; uploaded files live on local disk per-conversation. An on-demand markdown skills library is exposed to every agent via `list_skills` / `load_skill` tools. Dynamic spawning is gated by tool-allowlist, no-recursion, and per-turn budget guardrails.

**Tech Stack:** Python 3.11+, Streamlit, LangGraph + deepagents, LangChain (OpenAI + Gemini chat models), SQLAlchemy 2.x, Alembic, pgvector, psycopg, bcrypt, streamlit-authenticator, pypdf, python-docx, pandas, openpyxl, E2B SDK, Langfuse SDK.

---

## File Structure

```
deep_agent/
├── .env.example
├── .gitignore
├── README.md
├── pyproject.toml
├── docker-compose.yml
├── alembic.ini
├── migrations/
│   ├── env.py
│   └── versions/
├── skills/                           # On-disk skill library
│   ├── pandas-analysis.md
│   ├── chart-design.md
│   ├── pdf-extraction.md
│   ├── rag-search.md
│   └── report-structure.md
├── scripts/
│   └── add_user.py                   # invite-only signup CLI
├── src/deep_agent/
│   ├── __init__.py
│   ├── config.py                     # env var loader
│   ├── db/
│   │   ├── __init__.py
│   │   ├── models.py                 # SQLAlchemy ORM
│   │   ├── session.py                # engine + session factory
│   │   └── crud.py                   # query helpers
│   ├── auth/
│   │   ├── __init__.py
│   │   └── users.py                  # bcrypt + user create/verify
│   ├── storage/
│   │   ├── __init__.py
│   │   └── files.py                  # local file paths + writes
│   ├── parsers/
│   │   ├── __init__.py
│   │   ├── tabular.py                # CSV/Excel/JSON schema hint
│   │   ├── pdf.py                    # PDF -> text + pages
│   │   ├── docx.py                   # Word -> text
│   │   └── dispatch.py               # mime -> parser
│   ├── embeddings/
│   │   ├── __init__.py
│   │   ├── chunker.py                # text -> chunks
│   │   └── client.py                 # OpenAI embeddings
│   ├── sandbox/
│   │   ├── __init__.py
│   │   ├── base.py                   # SandboxProtocol
│   │   ├── fake.py                   # FakeE2BSandbox (subprocess)
│   │   └── e2b.py                    # real E2B client
│   ├── skills/
│   │   ├── __init__.py
│   │   └── registry.py               # list_skills, load_skill
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── files.py                  # read_file, write_file, list_files
│   │   ├── search.py                 # search_chunks
│   │   ├── run_python.py             # run_python (E2B)
│   │   ├── skills_tools.py           # list_skills, load_skill (LC tools)
│   │   └── spawn.py                  # spawn_specialist + guardrails
│   ├── llm/
│   │   ├── __init__.py
│   │   └── factory.py                # model_choice -> chat model
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── prompts.py                # planner + sub-agent prompts
│   │   ├── registry.py               # core sub-agent registry
│   │   └── graph.py                  # deepagents graph builder
│   ├── observability/
│   │   ├── __init__.py
│   │   ├── langfuse.py               # callback handler
│   │   └── logs.py                   # structured stdout JSON logger
│   ├── service/
│   │   ├── __init__.py
│   │   ├── agent_service.py          # attach_file, run_turn
│   │   └── metrics.py                # turn_metrics persistence
│   └── ui/
│       ├── __init__.py
│       ├── app.py                    # Streamlit entry
│       ├── auth.py                   # login form
│       ├── sidebar.py
│       └── chat.py
└── tests/
    ├── conftest.py
    ├── fixtures/
    │   ├── sales.csv
    │   ├── sample.pdf
    │   └── sample.docx
    ├── unit/
    │   ├── test_config.py
    │   ├── test_db_models.py
    │   ├── test_auth.py
    │   ├── test_parsers.py
    │   ├── test_chunker.py
    │   ├── test_skills_registry.py
    │   ├── test_llm_factory.py
    │   ├── test_tools_files.py
    │   ├── test_tools_search.py
    │   ├── test_tools_run_python.py
    │   ├── test_tools_skills.py
    │   ├── test_spawn_guardrails.py
    │   └── test_agents_registry.py
    └── integration/
        ├── test_upload_flow.py
        ├── test_csv_turn.py
        ├── test_pdf_turn.py
        ├── test_spawn_flow.py
        └── test_checkpoint_resume.py
```

**Decomposition rationale:**
- One responsibility per file. `parsers/` splits PDF vs. Word vs. tabular — these change for different reasons.
- `sandbox/` exposes a `SandboxProtocol` so `run_python` doesn't know whether it's hitting real E2B or `FakeE2BSandbox`. Tests inject the fake.
- `tools/` are LangChain tool wrappers — they're thin and call into the modules above. Keeps deepagents wiring orthogonal to business logic.
- `service/agent_service.py` is the single seam Streamlit talks to. UI stays replaceable.

---

## Task 1: Project scaffold

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `.env.example`
- Create: `README.md`
- Create: `src/deep_agent/__init__.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "deep-agent"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "streamlit>=1.36",
    "streamlit-authenticator>=0.3",
    "langgraph>=0.2.50",
    "deepagents>=0.0.5",
    "langchain>=0.3",
    "langchain-openai>=0.2",
    "langchain-google-genai>=2.0",
    "langchain-core>=0.3",
    "sqlalchemy>=2.0",
    "alembic>=1.13",
    "psycopg[binary]>=3.2",
    "pgvector>=0.3",
    "bcrypt>=4.2",
    "pypdf>=5.0",
    "python-docx>=1.1",
    "pandas>=2.2",
    "openpyxl>=3.1",
    "e2b-code-interpreter>=1.0",
    "langfuse>=2.50",
    "pydantic>=2.8",
    "pydantic-settings>=2.4",
    "python-dotenv>=1.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.3",
    "pytest-asyncio>=0.24",
    "pytest-cov>=5.0",
    "ruff>=0.6",
    "mypy>=1.11",
]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

- [ ] **Step 2: Create `.gitignore`**

```
__pycache__/
*.pyc
.venv/
.env
.pytest_cache/
.mypy_cache/
.ruff_cache/
htmlcov/
.coverage
files_data/
*.egg-info/
dist/
build/
```

- [ ] **Step 3: Create `.env.example`**

```
# LLMs
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=...

# Sandbox
E2B_API_KEY=...

# Observability (Langfuse Cloud)
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com

# Database
DATABASE_URL=postgresql+psycopg://deepagent:deepagent@localhost:5432/deepagent

# Storage
FILES_DIR=./files_data

# Auth / session
SESSION_SECRET=change-me
SESSION_COOKIE_NAME=deep_agent_session
SESSION_COOKIE_EXPIRY_DAYS=7

# Defaults
DEFAULT_MODEL=openai:gpt-4o-mini
MAX_SPAWNS_PER_TURN=5
E2B_EXEC_TIMEOUT_SECONDS=60
TURN_TIMEOUT_SECONDS=300
```

- [ ] **Step 4: Create `README.md` skeleton**

```markdown
# Deep Agent Analyst

Multi-agent data analysis with Streamlit, LangGraph deepagents, E2B sandbox, OpenAI/Gemini.

## Bootstrap

1. `cp .env.example .env` and fill in keys.
2. `docker compose up -d postgres`
3. `pip install -e ".[dev]"`
4. `alembic upgrade head`
5. `python scripts/add_user.py --email you@example.com --password '...' --name 'Your Name'`
6. `streamlit run src/deep_agent/ui/app.py`

## Tests

`pytest tests/unit` — fast, no services.
`pytest tests/integration` — needs running Postgres.
```

- [ ] **Step 5: Create empty `__init__.py` files**

```bash
touch src/deep_agent/__init__.py tests/__init__.py
mkdir -p tests/unit tests/integration tests/fixtures
touch tests/unit/__init__.py tests/integration/__init__.py
```

- [ ] **Step 6: Verify install works with `uv`**

Run:
```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```
Expected: venv created at `.venv/`, clean install, no errors. All subsequent commands in this plan assume `.venv` is activated.

- [ ] **Step 7: Commit**

```bash
git init
git add .
git commit -m "chore: project scaffold"
```

---

## Task 2: Config module

**Files:**
- Create: `src/deep_agent/config.py`
- Test: `tests/unit/test_config.py`

- [ ] **Step 1: Write failing test**

```python
# tests/unit/test_config.py
import os
import pytest
from pydantic import ValidationError
from deep_agent.config import Settings

def _base_env(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@h:5432/d")
    monkeypatch.setenv("E2B_API_KEY", "e2b-test")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    monkeypatch.setenv("FILES_DIR", "/tmp/files")
    monkeypatch.setenv("SESSION_SECRET", "secret")

def test_settings_loads_from_env(monkeypatch):
    _base_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    s = Settings()
    assert s.database_url == "postgresql+psycopg://u:p@h:5432/d"
    assert s.openai_api_key == "sk-test"
    # Defaults
    assert s.max_spawns_per_turn == 5
    assert s.e2b_exec_timeout_seconds == 60
    assert s.max_file_mb == 25
    assert s.max_pdf_pages == 500
    assert s.max_tabular_rows == 1_000_000
    assert s.max_files_per_conv == 20

def test_settings_rejects_missing_required(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)

def test_at_least_one_provider_key_required(monkeypatch):
    # Neither OPENAI_API_KEY nor GOOGLE_API_KEY set → reject.
    _base_env(monkeypatch)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)

def test_gemini_only_deploy_allowed(monkeypatch):
    _base_env(monkeypatch)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "g-test")
    s = Settings(_env_file=None)
    assert s.openai_api_key == ""
    assert s.google_api_key == "g-test"
```

- [ ] **Step 2: Run test — expect fail**

Run: `pytest tests/unit/test_config.py -v`
Expected: ImportError (module doesn't exist).

- [ ] **Step 3: Implement**

```python
# src/deep_agent/config.py
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str
    # Provider keys: at least one of openai_api_key / google_api_key must be set
    # (validated below). Both default to empty so a single-provider deploy works.
    openai_api_key: str = ""
    google_api_key: str = ""
    e2b_api_key: str
    langfuse_public_key: str
    langfuse_secret_key: str
    langfuse_host: str = "https://cloud.langfuse.com"
    files_dir: str
    session_secret: str
    session_cookie_name: str = "deep_agent_session"
    session_cookie_expiry_days: int = 7

    default_model: str = "openai:gpt-4o-mini"
    max_spawns_per_turn: int = 5
    e2b_exec_timeout_seconds: int = 60
    turn_timeout_seconds: int = 300

    # Upload caps (spec §4)
    max_file_mb: int = 25
    max_pdf_pages: int = 500
    max_tabular_rows: int = 1_000_000
    max_files_per_conv: int = 20

    @model_validator(mode="after")
    def _at_least_one_provider(self) -> "Settings":
        if not self.openai_api_key and not self.google_api_key:
            raise ValueError(
                "at least one of OPENAI_API_KEY or GOOGLE_API_KEY must be set"
            )
        return self


_settings: Settings | None = None

def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
```

- [ ] **Step 4: Run tests — expect pass**

Run: `pytest tests/unit/test_config.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/deep_agent/config.py tests/unit/test_config.py
git commit -m "feat(config): typed settings loaded from env"
```

---

## Task 3: Docker compose with Postgres + pgvector

**Files:**
- Create: `docker-compose.yml`

- [ ] **Step 1: Create compose file**

```yaml
services:
  postgres:
    image: pgvector/pgvector:pg16
    environment:
      POSTGRES_USER: deepagent
      POSTGRES_PASSWORD: deepagent
      POSTGRES_DB: deepagent
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U deepagent"]
      interval: 5s
      timeout: 3s
      retries: 10

volumes:
  pgdata:
```

- [ ] **Step 2: Start and verify**

Run: `docker compose up -d postgres`
Run: `docker compose exec postgres pg_isready -U deepagent`
Expected: `accepting connections`

Run: `docker compose exec postgres psql -U deepagent -c 'CREATE EXTENSION IF NOT EXISTS vector;'`
Expected: `CREATE EXTENSION`

- [ ] **Step 3: Commit**

```bash
git add docker-compose.yml
git commit -m "chore: postgres + pgvector via docker compose"
```

---

## Task 4: Alembic setup

**Files:**
- Create: `alembic.ini`
- Create: `migrations/env.py`
- Create: `migrations/script.py.mako`

- [ ] **Step 1: Init alembic**

Run: `alembic init migrations`
This generates `alembic.ini`, `migrations/env.py`, `migrations/script.py.mako`, and `migrations/versions/`.

- [ ] **Step 2: Wire alembic to settings**

Edit `migrations/env.py` — replace the top of the file:

```python
from logging.config import fileConfig
from sqlalchemy import engine_from_config, pool
from alembic import context
from deep_agent.config import get_settings
from deep_agent.db.models import Base

config = context.config
config.set_main_option("sqlalchemy.url", get_settings().database_url)

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata
```

Keep the rest of the file as alembic generated it.

- [ ] **Step 3: Verify alembic can run**

Run: `alembic current`
Expected: empty output, no error (will error after Task 5 if Base/models not present — for now just confirm alembic.ini parses).

- [ ] **Step 4: Commit**

```bash
git add alembic.ini migrations/
git commit -m "chore: alembic scaffold"
```

---

## Task 5: SQLAlchemy models

**Files:**
- Create: `src/deep_agent/db/__init__.py`
- Create: `src/deep_agent/db/models.py`
- Test: `tests/unit/test_db_models.py`

- [ ] **Step 1: Write failing test**

```python
# tests/unit/test_db_models.py
from deep_agent.db.models import (
    Base, User, Conversation, Message, File, DocumentChunk, TurnMetric
)

def test_all_models_registered():
    table_names = set(Base.metadata.tables.keys())
    assert table_names == {
        "users", "conversations", "messages",
        "files", "document_chunks", "turn_metrics",
    }

def test_message_has_trace_json_column():
    cols = {c.name for c in Message.__table__.columns}
    assert "trace_json" in cols
    assert "conversation_id" in cols

def test_document_chunks_has_provider_aware_vector_columns():
    cols = {c.name for c in DocumentChunk.__table__.columns}
    assert "embedding_provider" in cols
    assert "embedding_oai" in cols
    assert "embedding_gem" in cols
    # Legacy single 'embedding' column must NOT exist (spec §5 forbids it).
    assert "embedding" not in cols

def test_conversation_has_embedding_provider_and_title_edited_at():
    cols = {c.name for c in Conversation.__table__.columns}
    assert "embedding_provider" in cols
    assert "title_edited_at" in cols
```

- [ ] **Step 2: Run — expect fail**

Run: `pytest tests/unit/test_db_models.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement models**

```python
# src/deep_agent/db/__init__.py
from deep_agent.db.models import Base  # noqa: F401
```

```python
# src/deep_agent/db/models.py
from __future__ import annotations
import uuid
from datetime import datetime
from sqlalchemy import (
    Column, String, Text, Integer, BigInteger, ForeignKey,
    DateTime, Numeric, CheckConstraint, func
)
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import DeclarativeBase, relationship, Mapped, mapped_column
from pgvector.sqlalchemy import Vector


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String, nullable=False)
    display_name: Mapped[str | None] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    conversations = relationship("Conversation", back_populates="user", cascade="all, delete-orphan")


class Conversation(Base):
    __tablename__ = "conversations"
    __table_args__ = (
        CheckConstraint(
            "embedding_provider IN ('openai', 'gemini')",
            name="conversations_embedding_provider_check",
        ),
    )
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    title: Mapped[str | None] = mapped_column(String)
    title_edited_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    model_choice: Mapped[str] = mapped_column(String, nullable=False)
    embedding_provider: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    archived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    user = relationship("User", back_populates="conversations")
    messages = relationship("Message", back_populates="conversation", cascade="all, delete-orphan")
    files = relationship("File", back_populates="conversation", cascade="all, delete-orphan")


class Message(Base):
    __tablename__ = "messages"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True)
    role: Mapped[str] = mapped_column(String, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    trace_json: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    conversation = relationship("Conversation", back_populates="messages")


class File(Base):
    __tablename__ = "files"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True)
    filename: Mapped[str] = mapped_column(String, nullable=False)
    mime: Mapped[str | None] = mapped_column(String)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    storage_path: Mapped[str] = mapped_column(String, nullable=False)
    schema_hint: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    conversation = relationship("Conversation", back_populates="files")
    chunks = relationship("DocumentChunk", back_populates="file", cascade="all, delete-orphan")


class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    __table_args__ = (
        CheckConstraint(
            # Exactly one populated, and the populated column matches the provider.
            "(embedding_provider = 'openai' AND embedding_oai IS NOT NULL AND embedding_gem IS NULL) "
            "OR (embedding_provider = 'gemini' AND embedding_gem IS NOT NULL AND embedding_oai IS NULL)",
            name="document_chunks_embedding_provider_match",
        ),
    )
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    file_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("files.id", ondelete="CASCADE"), nullable=False, index=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_provider: Mapped[str] = mapped_column(String, nullable=False)
    embedding_oai: Mapped[list[float] | None] = mapped_column(Vector(1536))
    embedding_gem: Mapped[list[float] | None] = mapped_column(Vector(768))
    page: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    file = relationship("File", back_populates="chunks")


class TurnMetric(Base):
    __tablename__ = "turn_metrics"
    turn_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True)
    model_choice: Mapped[str] = mapped_column(String, nullable=False)
    tokens_in: Mapped[int | None] = mapped_column(Integer)
    tokens_out: Mapped[int | None] = mapped_column(Integer)
    e2b_seconds: Mapped[float | None] = mapped_column(Numeric)
    spawn_count: Mapped[int] = mapped_column(Integer, default=0)
    sub_agent_dispatches: Mapped[int] = mapped_column(Integer, default=0)
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    error_class: Mapped[str | None] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
```

- [ ] **Step 4: Run — expect pass**

Run: `pytest tests/unit/test_db_models.py -v`
Expected: 4 passed.

- [ ] **Step 5: Generate initial migration**

Run: `alembic revision --autogenerate -m "initial schema"`
Expected: a file in `migrations/versions/` describing all tables.

Edit the generated migration's `upgrade()` to (a) add the pgvector extension first, and (b) append the two partial ivfflat indexes that `--autogenerate` cannot infer:

```python
def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    # ... rest of autogenerated ops ...
    op.execute(
        "CREATE INDEX document_chunks_embedding_oai_ivfflat "
        "ON document_chunks USING ivfflat (embedding_oai vector_cosine_ops) "
        "WITH (lists = 100) "
        "WHERE embedding_oai IS NOT NULL"
    )
    op.execute(
        "CREATE INDEX document_chunks_embedding_gem_ivfflat "
        "ON document_chunks USING ivfflat (embedding_gem vector_cosine_ops) "
        "WITH (lists = 100) "
        "WHERE embedding_gem IS NOT NULL"
    )

def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS document_chunks_embedding_gem_ivfflat")
    op.execute("DROP INDEX IF EXISTS document_chunks_embedding_oai_ivfflat")
    # ... rest of autogenerated downgrade ops ...
```

Also verify the autogenerated migration includes both CHECK constraints (`conversations_embedding_provider_check`, `document_chunks_embedding_provider_match`). If alembic missed either, add `op.create_check_constraint(...)` calls manually.

- [ ] **Step 6: Apply migration and verify**

Run: `alembic upgrade head`
Run: `docker compose exec postgres psql -U deepagent -c '\dt'`
Expected: all 6 tables plus `alembic_version`.

- [ ] **Step 7: Commit**

```bash
git add src/deep_agent/db/ migrations/versions/ tests/unit/test_db_models.py
git commit -m "feat(db): SQLAlchemy models + initial migration"
```

---

## Task 6: DB session factory

**Files:**
- Create: `src/deep_agent/db/session.py`

- [ ] **Step 1: Implement**

```python
# src/deep_agent/db/session.py
from contextlib import contextmanager
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from deep_agent.config import get_settings

_engine = None
_SessionLocal = None

def _init():
    global _engine, _SessionLocal
    if _engine is None:
        _engine = create_engine(get_settings().database_url, pool_pre_ping=True)
        _SessionLocal = sessionmaker(_engine, autocommit=False, autoflush=False, expire_on_commit=False)

def get_engine():
    _init()
    return _engine

@contextmanager
def db_session() -> Session:
    _init()
    s = _SessionLocal()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()
```

- [ ] **Step 2: Smoke test it**

Run:
```bash
python -c "from deep_agent.db.session import db_session; \
from sqlalchemy import text; \
with db_session() as s: print(s.execute(text('SELECT 1')).scalar())"
```
Expected: `1`

- [ ] **Step 3: Commit**

```bash
git add src/deep_agent/db/session.py
git commit -m "feat(db): session factory"
```

---

## Task 7: Auth — bcrypt user create/verify

**Files:**
- Create: `src/deep_agent/auth/__init__.py`
- Create: `src/deep_agent/auth/users.py`
- Test: `tests/unit/test_auth.py`

- [ ] **Step 1: Write failing test**

Tests need a DB. Use a transactional fixture in `tests/conftest.py`.

```python
# tests/conftest.py
import pytest
from sqlalchemy.orm import Session
from deep_agent.db.session import get_engine
from deep_agent.db.models import Base

@pytest.fixture(scope="session")
def _engine():
    engine = get_engine()
    Base.metadata.create_all(engine)
    return engine

@pytest.fixture
def db(_engine) -> Session:
    """Per-test session inside a rolled-back transaction."""
    conn = _engine.connect()
    txn = conn.begin()
    from sqlalchemy.orm import Session as _Session
    session = _Session(bind=conn)
    try:
        yield session
    finally:
        session.close()
        txn.rollback()
        conn.close()
```

```python
# tests/unit/test_auth.py
import pytest
from deep_agent.auth.users import create_user, verify_user, UserExistsError

def test_create_and_verify(db):
    user = create_user(db, email="a@b.com", password="secret123", display_name="A")
    assert user.email == "a@b.com"
    assert user.password_hash != "secret123"
    assert verify_user(db, "a@b.com", "secret123") is not None
    assert verify_user(db, "a@b.com", "wrong") is None

def test_create_duplicate_raises(db):
    create_user(db, email="a@b.com", password="x", display_name=None)
    with pytest.raises(UserExistsError):
        create_user(db, email="a@b.com", password="y", display_name=None)
```

- [ ] **Step 2: Run — expect fail**

Run: `pytest tests/unit/test_auth.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement**

```python
# src/deep_agent/auth/__init__.py
```

```python
# src/deep_agent/auth/users.py
import bcrypt
from sqlalchemy.orm import Session
from sqlalchemy import select
from deep_agent.db.models import User


class UserExistsError(Exception):
    pass


def _hash(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def _verify(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), hashed.encode())
    except ValueError:
        return False


def create_user(db: Session, *, email: str, password: str, display_name: str | None) -> User:
    existing = db.execute(select(User).where(User.email == email)).scalar_one_or_none()
    if existing is not None:
        raise UserExistsError(email)
    user = User(email=email, password_hash=_hash(password), display_name=display_name)
    db.add(user)
    db.flush()
    return user


def verify_user(db: Session, email: str, password: str) -> User | None:
    user = db.execute(select(User).where(User.email == email)).scalar_one_or_none()
    if user is None:
        return None
    return user if _verify(password, user.password_hash) else None
```

- [ ] **Step 4: Run — expect pass**

Run: `pytest tests/unit/test_auth.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add src/deep_agent/auth/ tests/unit/test_auth.py tests/conftest.py
git commit -m "feat(auth): bcrypt user create/verify"
```

---

## Task 8: `add_user.py` CLI

**Files:**
- Create: `scripts/add_user.py`

- [ ] **Step 1: Implement**

```python
# scripts/add_user.py
import argparse
import sys
from deep_agent.db.session import db_session
from deep_agent.auth.users import create_user, UserExistsError


def main() -> int:
    p = argparse.ArgumentParser(description="Create a user (invite-only signup).")
    p.add_argument("--email", required=True)
    p.add_argument("--password", required=True)
    p.add_argument("--name", default=None)
    args = p.parse_args()

    with db_session() as db:
        try:
            user = create_user(db, email=args.email, password=args.password, display_name=args.name)
            print(f"Created user {user.email} ({user.id})")
            return 0
        except UserExistsError:
            print(f"User {args.email} already exists.", file=sys.stderr)
            return 1


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Smoke test against running DB**

Run: `python scripts/add_user.py --email test@example.com --password testpw123 --name "Test"`
Expected: `Created user test@example.com (<uuid>)`

Run again: same command.
Expected: `User test@example.com already exists.` exit 1.

- [ ] **Step 3: Commit**

```bash
git add scripts/add_user.py
git commit -m "feat(auth): add_user CLI for invite-only signup"
```

---

## Task 9: File storage helpers

**Files:**
- Create: `src/deep_agent/storage/__init__.py`
- Create: `src/deep_agent/storage/files.py`
- Test: `tests/unit/test_storage.py`

- [ ] **Step 1: Write failing test**

```python
# tests/unit/test_storage.py
import uuid
import pytest
from pathlib import Path
from deep_agent.storage.files import (
    save_file, file_path, sidecar_path,
    enforce_upload_size, enforce_per_conversation_count,
    UploadTooLargeError, TooManyFilesError,
)

def _reset_settings():
    import deep_agent.config as cfg; cfg._settings = None

def test_save_file_writes_to_conversation_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("FILES_DIR", str(tmp_path))
    _reset_settings()
    conv_id = uuid.uuid4()
    file_id = uuid.uuid4()
    path = save_file(conv_id, file_id, "sales.csv", b"a,b\n1,2\n")
    assert Path(path).exists()
    assert Path(path).read_bytes() == b"a,b\n1,2\n"
    assert str(conv_id) in path
    assert str(file_id) in path

def test_sidecar_path_replaces_extension(tmp_path):
    p = sidecar_path("/x/abc__doc.pdf", ".txt")
    assert p == "/x/abc__doc.txt"

def test_enforce_upload_size_rejects_over_cap(monkeypatch):
    monkeypatch.setenv("MAX_FILE_MB", "1")
    _reset_settings()
    with pytest.raises(UploadTooLargeError):
        enforce_upload_size(2 * 1024 * 1024)  # 2 MB > 1 MB cap

def test_enforce_upload_size_accepts_under_cap(monkeypatch):
    monkeypatch.setenv("MAX_FILE_MB", "1")
    _reset_settings()
    enforce_upload_size(500 * 1024)  # 500 KB; should not raise

def test_enforce_per_conversation_count_rejects_at_cap(monkeypatch):
    monkeypatch.setenv("MAX_FILES_PER_CONV", "3")
    _reset_settings()
    with pytest.raises(TooManyFilesError):
        enforce_per_conversation_count(current_count=3)

def test_enforce_per_conversation_count_accepts_under_cap(monkeypatch):
    monkeypatch.setenv("MAX_FILES_PER_CONV", "3")
    _reset_settings()
    enforce_per_conversation_count(current_count=2)  # should not raise
```

- [ ] **Step 2: Run — expect fail**

Run: `pytest tests/unit/test_storage.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement**

```python
# src/deep_agent/storage/__init__.py
```

```python
# src/deep_agent/storage/files.py
import os
import uuid
from pathlib import Path
from deep_agent.config import get_settings


class UploadTooLargeError(ValueError):
    """File exceeds MAX_FILE_MB."""


class TooManyFilesError(ValueError):
    """Conversation already has MAX_FILES_PER_CONV files."""


def _root() -> Path:
    p = Path(get_settings().files_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


def file_path(conversation_id: uuid.UUID, file_id: uuid.UUID, filename: str) -> str:
    safe = filename.replace("/", "_")
    return str(_root() / str(conversation_id) / f"{file_id}__{safe}")


def save_file(conversation_id: uuid.UUID, file_id: uuid.UUID, filename: str, data: bytes) -> str:
    path = Path(file_path(conversation_id, file_id, filename))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)


def sidecar_path(storage_path: str, new_ext: str) -> str:
    base, _ = os.path.splitext(storage_path)
    if not new_ext.startswith("."):
        new_ext = "." + new_ext
    return base + new_ext


def list_conversation_files(conversation_id: uuid.UUID) -> list[str]:
    d = _root() / str(conversation_id)
    if not d.exists():
        return []
    return [str(p) for p in sorted(d.iterdir()) if p.is_file() and not p.name.endswith((".txt", ".meta.json"))]


def enforce_upload_size(size_bytes: int) -> None:
    """Raise UploadTooLargeError if size exceeds the configured MAX_FILE_MB."""
    cap_bytes = get_settings().max_file_mb * 1024 * 1024
    if size_bytes > cap_bytes:
        raise UploadTooLargeError(
            f"file size {size_bytes} bytes exceeds cap {cap_bytes} "
            f"({get_settings().max_file_mb} MB)"
        )


def enforce_per_conversation_count(*, current_count: int) -> None:
    """Raise TooManyFilesError if the conversation is already at MAX_FILES_PER_CONV."""
    cap = get_settings().max_files_per_conv
    if current_count >= cap:
        raise TooManyFilesError(
            f"conversation already has {current_count} files; cap is {cap}"
        )
```

- [ ] **Step 4: Run — expect pass**

Run: `pytest tests/unit/test_storage.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add src/deep_agent/storage/ tests/unit/test_storage.py
git commit -m "feat(storage): per-conversation file paths, writes, and upload caps"
```

---

## Task 10: Tabular parser (schema hint)

**Files:**
- Create: `src/deep_agent/parsers/__init__.py`
- Create: `src/deep_agent/parsers/tabular.py`
- Create: `tests/fixtures/sales.csv`
- Test: `tests/unit/test_parsers.py`

- [ ] **Step 1: Create fixture**

`tests/fixtures/sales.csv`:
```
month,region,revenue
2026-01,EAST,1000
2026-01,WEST,1200
2026-02,EAST,1100
2026-02,WEST,1300
```

- [ ] **Step 2: Write failing test**

```python
# tests/unit/test_parsers.py
from pathlib import Path
from deep_agent.parsers.tabular import parse_tabular_schema

FIX = Path(__file__).parent.parent / "fixtures"

def test_csv_schema():
    hint = parse_tabular_schema(str(FIX / "sales.csv"))
    assert hint["row_count"] == 4
    assert set(hint["columns"].keys()) == {"month", "region", "revenue"}
    assert hint["columns"]["revenue"] in ("int64", "Int64", "float64")
```

- [ ] **Step 3: Run — expect fail**

Run: `pytest tests/unit/test_parsers.py -v`
Expected: ImportError.

- [ ] **Step 4: Implement**

```python
# src/deep_agent/parsers/__init__.py
```

```python
# src/deep_agent/parsers/tabular.py
import json
from pathlib import Path
import pandas as pd


def parse_tabular_schema(path: str) -> dict:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(p, nrows=10_000)
    elif ext == ".tsv":
        df = pd.read_csv(p, sep="\t", nrows=10_000)
    elif ext in {".xlsx", ".xls"}:
        df = pd.read_excel(p, nrows=10_000)
    elif ext == ".json":
        df = pd.read_json(p)
    else:
        raise ValueError(f"Unsupported tabular extension: {ext}")

    return {
        "row_count": int(len(df)),
        "columns": {c: str(df[c].dtype) for c in df.columns},
        "sample": df.head(3).to_dict(orient="records"),
    }


def write_schema_sidecar(storage_path: str, hint: dict) -> str:
    from deep_agent.storage.files import sidecar_path
    sp = sidecar_path(storage_path, ".meta.json")
    Path(sp).write_text(json.dumps(hint, default=str))
    return sp
```

- [ ] **Step 5: Run — expect pass**

Run: `pytest tests/unit/test_parsers.py -v`
Expected: 1 passed.

- [ ] **Step 6: Commit**

```bash
git add src/deep_agent/parsers/ tests/unit/test_parsers.py tests/fixtures/sales.csv
git commit -m "feat(parsers): tabular schema hint"
```

---

## Task 11: PDF + Word text extraction

**Files:**
- Create: `src/deep_agent/parsers/pdf.py`
- Create: `src/deep_agent/parsers/docx.py`
- Create: `tests/fixtures/sample.pdf`, `tests/fixtures/sample.docx`
- Modify: `tests/unit/test_parsers.py`

- [ ] **Step 1: Generate fixtures**

Run a one-time helper to create minimal fixtures (you can keep this as a Make target or just run once):

```bash
python - <<'PY'
from pypdf import PdfWriter
from pypdf.generic import RectangleObject
import io, os
os.makedirs("tests/fixtures", exist_ok=True)

# Build a minimal one-page PDF with text via reportlab if available, else a placeholder.
try:
    from reportlab.pdfgen import canvas
    c = canvas.Canvas("tests/fixtures/sample.pdf")
    c.drawString(72, 720, "Hello deep agent.")
    c.showPage()
    c.drawString(72, 720, "Second page.")
    c.save()
except ImportError:
    # fallback: write a single blank page; the extractor must still return ""
    w = PdfWriter()
    w.add_blank_page(width=612, height=792)
    with open("tests/fixtures/sample.pdf", "wb") as f:
        w.write(f)

from docx import Document
d = Document()
d.add_paragraph("Hello deep agent.")
d.add_paragraph("Second paragraph.")
d.save("tests/fixtures/sample.docx")
PY
```

If `reportlab` is missing, install it as a dev-only dep first: `uv pip install reportlab` (it's not a runtime dep).

- [ ] **Step 2: Write failing tests**

Append to `tests/unit/test_parsers.py`:

```python
from deep_agent.parsers.pdf import extract_pdf
from deep_agent.parsers.docx import extract_docx

def test_pdf_extracts_text_and_pages():
    result = extract_pdf(str(FIX / "sample.pdf"))
    assert result["page_count"] >= 1
    assert isinstance(result["text"], str)
    assert isinstance(result["pages"], list)

def test_docx_extracts_text():
    text = extract_docx(str(FIX / "sample.docx"))
    assert "Hello deep agent" in text
```

- [ ] **Step 3: Run — expect fail**

Run: `pytest tests/unit/test_parsers.py -v`
Expected: ImportError on the new functions.

- [ ] **Step 4: Implement**

```python
# src/deep_agent/parsers/pdf.py
from pypdf import PdfReader


def extract_pdf(path: str) -> dict:
    reader = PdfReader(path)
    pages: list[str] = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return {
        "page_count": len(pages),
        "pages": pages,
        "text": "\n\n".join(pages),
    }
```

```python
# src/deep_agent/parsers/docx.py
from docx import Document


def extract_docx(path: str) -> str:
    d = Document(path)
    return "\n".join(p.text for p in d.paragraphs)
```

- [ ] **Step 5: Run — expect pass**

Run: `pytest tests/unit/test_parsers.py -v`
Expected: 3 passed.

- [ ] **Step 6: Commit**

```bash
git add src/deep_agent/parsers/pdf.py src/deep_agent/parsers/docx.py \
        tests/unit/test_parsers.py tests/fixtures/sample.pdf tests/fixtures/sample.docx
git commit -m "feat(parsers): PDF and Word extraction"
```

---

## Task 12: Parser dispatch + sidecar writer

**Files:**
- Create: `src/deep_agent/parsers/dispatch.py`
- Modify: `tests/unit/test_parsers.py`

- [ ] **Step 1: Write failing test**

Append:

```python
import pytest
from deep_agent.parsers.dispatch import parse_upload, PdfTooManyPagesError, TabularTooManyRowsError

def _reset_settings():
    import deep_agent.config as cfg; cfg._settings = None

def test_dispatch_csv(tmp_path):
    src = tmp_path / "data.csv"
    src.write_text("a,b\n1,2\n3,4\n")
    result = parse_upload(str(src), filename="data.csv", mime="text/csv")
    assert result["kind"] == "tabular"
    assert result["schema"]["row_count"] == 2

def test_dispatch_unknown():
    with pytest.raises(ValueError):
        parse_upload("/tmp/x.xyz", filename="x.xyz", mime="application/octet-stream")

def test_dispatch_csv_rejects_over_row_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("MAX_TABULAR_ROWS", "2")
    _reset_settings()
    src = tmp_path / "big.csv"
    src.write_text("a,b\n1,2\n3,4\n5,6\n")  # 3 data rows > cap of 2
    with pytest.raises(TabularTooManyRowsError):
        parse_upload(str(src), filename="big.csv", mime="text/csv")

# PDF page-cap rejection is exercised in integration tests where a real PDF
# with > MAX_PDF_PAGES is fixture-cheap. Unit-level coverage via mock:
def test_dispatch_pdf_rejects_over_page_cap(tmp_path, monkeypatch):
    from unittest.mock import patch
    monkeypatch.setenv("MAX_PDF_PAGES", "1")
    _reset_settings()
    src = tmp_path / "x.pdf"
    src.write_bytes(b"%PDF-1.4\n%%EOF\n")  # bytes don't matter; we patch extract_pdf
    fake = {"page_count": 5, "pages": ["a"] * 5, "text": "a"}
    with patch("deep_agent.parsers.dispatch.extract_pdf", return_value=fake):
        with pytest.raises(PdfTooManyPagesError):
            parse_upload(str(src), filename="x.pdf", mime="application/pdf")
```

- [ ] **Step 2: Implement**

```python
# src/deep_agent/parsers/dispatch.py
from pathlib import Path
from deep_agent.config import get_settings
from deep_agent.parsers.tabular import parse_tabular_schema, write_schema_sidecar
from deep_agent.parsers.pdf import extract_pdf
from deep_agent.parsers.docx import extract_docx
from deep_agent.storage.files import sidecar_path

TABULAR_EXTS = {".csv", ".tsv", ".xlsx", ".xls", ".json"}
PDF_EXTS = {".pdf"}
DOCX_EXTS = {".docx"}
TEXT_EXTS = {".txt", ".md"}


class PdfTooManyPagesError(ValueError):
    """PDF exceeds MAX_PDF_PAGES."""


class TabularTooManyRowsError(ValueError):
    """Tabular file exceeds MAX_TABULAR_ROWS."""


def parse_upload(storage_path: str, *, filename: str, mime: str | None) -> dict:
    """Parse an uploaded file. Enforces post-parse upload caps (spec §4):
    PDFs over MAX_PDF_PAGES or tabular files over MAX_TABULAR_ROWS are rejected
    with a dedicated exception that the caller surfaces inline.
    """
    s = get_settings()
    ext = Path(filename).suffix.lower()
    if ext in TABULAR_EXTS:
        hint = parse_tabular_schema(storage_path)
        if hint.get("row_count", 0) > s.max_tabular_rows:
            raise TabularTooManyRowsError(
                f"{filename} has {hint['row_count']} rows; cap is {s.max_tabular_rows}"
            )
        sidecar = write_schema_sidecar(storage_path, hint)
        return {"kind": "tabular", "schema": hint, "sidecar_path": sidecar}
    if ext in PDF_EXTS:
        data = extract_pdf(storage_path)
        if data["page_count"] > s.max_pdf_pages:
            raise PdfTooManyPagesError(
                f"{filename} has {data['page_count']} pages; cap is {s.max_pdf_pages}"
            )
        txt_path = sidecar_path(storage_path, ".txt")
        Path(txt_path).write_text(data["text"])
        return {"kind": "document", "text": data["text"], "pages": data["pages"], "sidecar_path": txt_path}
    if ext in DOCX_EXTS:
        text = extract_docx(storage_path)
        txt_path = sidecar_path(storage_path, ".txt")
        Path(txt_path).write_text(text)
        return {"kind": "document", "text": text, "pages": [text], "sidecar_path": txt_path}
    if ext in TEXT_EXTS:
        text = Path(storage_path).read_text(errors="replace")
        return {"kind": "document", "text": text, "pages": [text], "sidecar_path": storage_path}
    raise ValueError(f"Unsupported file extension: {ext}")
```

- [ ] **Step 3: Run — expect pass**

Run: `pytest tests/unit/test_parsers.py -v`
Expected: 7 passed.

- [ ] **Step 4: Commit**

```bash
git add src/deep_agent/parsers/dispatch.py tests/unit/test_parsers.py
git commit -m "feat(parsers): dispatch + sidecar writer + page/row caps"
```

---

## Task 13: Text chunker

**Files:**
- Create: `src/deep_agent/embeddings/__init__.py`
- Create: `src/deep_agent/embeddings/chunker.py`
- Test: `tests/unit/test_chunker.py`

- [ ] **Step 1: Write failing test**

```python
# tests/unit/test_chunker.py
from deep_agent.embeddings.chunker import chunk_pages

def test_chunk_pages_simple():
    pages = ["one two three " * 100, "four five six " * 100]
    chunks = list(chunk_pages(pages, chunk_chars=200, overlap_chars=20))
    assert len(chunks) >= 4
    assert all("text" in c and "page" in c and "index" in c for c in chunks)
    assert chunks[0]["page"] == 0
    assert all(len(c["text"]) <= 220 for c in chunks)

def test_chunk_pages_empty():
    assert list(chunk_pages([], 200, 20)) == []
    assert list(chunk_pages(["", ""], 200, 20)) == []
```

- [ ] **Step 2: Implement**

```python
# src/deep_agent/embeddings/__init__.py
```

```python
# src/deep_agent/embeddings/chunker.py
from typing import Iterable


def chunk_pages(pages: Iterable[str], chunk_chars: int = 1500, overlap_chars: int = 150):
    idx = 0
    for page_no, page_text in enumerate(pages):
        if not page_text:
            continue
        step = max(1, chunk_chars - overlap_chars)
        start = 0
        while start < len(page_text):
            end = min(len(page_text), start + chunk_chars)
            yield {
                "index": idx,
                "page": page_no,
                "text": page_text[start:end],
            }
            idx += 1
            if end == len(page_text):
                break
            start += step
```

- [ ] **Step 3: Run — expect pass**

Run: `pytest tests/unit/test_chunker.py -v`
Expected: 2 passed.

- [ ] **Step 4: Commit**

```bash
git add src/deep_agent/embeddings/ tests/unit/test_chunker.py
git commit -m "feat(embeddings): page-aware chunker"
```

---

## Task 14: Embeddings client (per-provider) + chunk persistence

**Files:**
- Create: `src/deep_agent/embeddings/client.py`
- Create: `src/deep_agent/db/crud.py`
- Test: `tests/unit/test_embeddings_client.py`

The embeddings module dispatches by `provider` ('openai' | 'gemini'). OpenAI uses `text-embedding-3-small` (1536). Gemini uses `text-embedding-004` (768). Callers MUST pass the conversation's locked `embedding_provider`.

- [ ] **Step 1: Write failing tests (mocked, both providers)**

```python
# tests/unit/test_embeddings_client.py
import pytest
from unittest.mock import patch, MagicMock
from deep_agent.embeddings.client import embed_texts, EMBED_DIMS

def test_dim_table():
    assert EMBED_DIMS == {"openai": 1536, "gemini": 768}

def test_embed_texts_openai():
    fake = MagicMock()
    fake.embeddings.create.return_value = MagicMock(
        data=[MagicMock(embedding=[0.1] * 1536), MagicMock(embedding=[0.2] * 1536)]
    )
    with patch("deep_agent.embeddings.client._oai_client", fake):
        out = embed_texts(provider="openai", texts=["a", "b"])
    assert len(out) == 2 and len(out[0]) == 1536
    fake.embeddings.create.assert_called_once()

def test_embed_texts_gemini():
    fake_resp = {"embedding": [[0.3] * 768, [0.4] * 768]}
    fake_embed = MagicMock(return_value=fake_resp)
    with patch("deep_agent.embeddings.client._gemini_embed_batch", fake_embed):
        out = embed_texts(provider="gemini", texts=["a", "b"])
    assert len(out) == 2 and len(out[0]) == 768
    fake_embed.assert_called_once_with(["a", "b"])

def test_unknown_provider_rejected():
    with pytest.raises(ValueError):
        embed_texts(provider="cohere", texts=["x"])
```

Tests for the cross-provider lock helpers go in `tests/integration/test_provider_lock.py` — they require a real Postgres because pgvector and sqlite don't compose cleanly:

```python
# tests/integration/test_provider_lock.py
import uuid
import pytest
from deep_agent.auth.users import create_user
from deep_agent.db.session import db_session
from deep_agent.db.models import Conversation, File, DocumentChunk
from deep_agent.db.crud import (
    has_document_chunks, update_conversation_model_choice, CrossProviderLocked,
)


def _seed_conv(provider: str = "openai") -> uuid.UUID:
    with db_session() as db:
        u = create_user(db, email=f"u-{uuid.uuid4()}@x.com", password="x", display_name=None)
        c = Conversation(user_id=u.id, model_choice=f"{provider}:m", embedding_provider=provider)
        db.add(c); db.flush()
        return c.id


def test_within_provider_switch_allowed():
    cid = _seed_conv(provider="openai")
    with db_session() as db:
        update_conversation_model_choice(db, conversation_id=cid, new_model_choice="openai:gpt-4o")
        conv = db.get(Conversation, cid)
        assert conv.model_choice == "openai:gpt-4o"
        assert conv.embedding_provider == "openai"


def test_cross_provider_blocked_when_chunks_exist():
    cid = _seed_conv(provider="openai")
    with db_session() as db:
        f = File(conversation_id=cid, filename="x.pdf", mime="application/pdf",
                 size_bytes=1, storage_path="/x")
        db.add(f); db.flush()
        db.add(DocumentChunk(file_id=f.id, chunk_index=0, text="t",
                             embedding_provider="openai", embedding_oai=[0.0] * 1536))
        db.flush()
        assert has_document_chunks(db, conversation_id=cid)
        with pytest.raises(CrossProviderLocked):
            update_conversation_model_choice(db, conversation_id=cid, new_model_choice="gemini:1.5-pro")


def test_cross_provider_allowed_when_no_chunks():
    cid = _seed_conv(provider="openai")
    with db_session() as db:
        assert not has_document_chunks(db, conversation_id=cid)
        update_conversation_model_choice(db, conversation_id=cid, new_model_choice="gemini:1.5-pro")
        conv = db.get(Conversation, cid)
        assert conv.model_choice == "gemini:1.5-pro"
        assert conv.embedding_provider == "gemini"  # relocked
```

- [ ] **Step 2: Implement**

```python
# src/deep_agent/embeddings/client.py
from __future__ import annotations
from typing import Literal
from openai import OpenAI
import google.generativeai as genai
from deep_agent.config import get_settings

Provider = Literal["openai", "gemini"]

EMBED_DIMS: dict[str, int] = {"openai": 1536, "gemini": 768}

_OAI_MODEL = "text-embedding-3-small"
_GEM_MODEL = "models/text-embedding-004"

_oai_client: OpenAI | None = None
_gemini_configured: bool = False


def _get_oai() -> OpenAI:
    global _oai_client
    if _oai_client is None:
        _oai_client = OpenAI(api_key=get_settings().openai_api_key)
    return _oai_client


def _ensure_gemini() -> None:
    global _gemini_configured
    if not _gemini_configured:
        genai.configure(api_key=get_settings().google_api_key)
        _gemini_configured = True


def _gemini_embed_batch(texts: list[str]) -> dict:
    # Wrapper so tests can patch a single function. google.generativeai's
    # batch_embed_contents returns {'embedding': [[float, ...], ...]}.
    _ensure_gemini()
    return genai.embed_content(model=_GEM_MODEL, content=texts, task_type="retrieval_document")


def embed_texts(*, provider: Provider, texts: list[str]) -> list[list[float]]:
    if provider not in EMBED_DIMS:
        raise ValueError(f"unknown embedding provider: {provider!r}")
    if not texts:
        return []
    if provider == "openai":
        resp = _get_oai().embeddings.create(model=_OAI_MODEL, input=texts)
        return [d.embedding for d in resp.data]
    # gemini
    resp = _gemini_embed_batch(texts)
    return list(resp["embedding"])
```

```python
# src/deep_agent/db/crud.py
import uuid
from sqlalchemy.orm import Session
from sqlalchemy import select
from deep_agent.db.models import DocumentChunk, File, Conversation, Message


def insert_chunks(
    db: Session,
    *,
    file_id: uuid.UUID,
    provider: str,
    chunks: list[dict],
    embeddings: list[list[float]],
) -> int:
    assert len(chunks) == len(embeddings)
    if provider not in ("openai", "gemini"):
        raise ValueError(f"unknown embedding provider: {provider!r}")
    for chunk, emb in zip(chunks, embeddings):
        db.add(DocumentChunk(
            file_id=file_id,
            chunk_index=chunk["index"],
            text=chunk["text"],
            embedding_provider=provider,
            embedding_oai=emb if provider == "openai" else None,
            embedding_gem=emb if provider == "gemini" else None,
            page=chunk["page"],
        ))
    db.flush()
    return len(chunks)


def has_document_chunks(db: Session, *, conversation_id: uuid.UUID) -> bool:
    """True iff this conversation has at least one embedded chunk.

    Used to enforce the cross-provider lock: once chunks exist, the
    conversation's embedding_provider is sticky.
    """
    stmt = (
        select(DocumentChunk.id)
        .join(File, DocumentChunk.file_id == File.id)
        .where(File.conversation_id == conversation_id)
        .limit(1)
    )
    return db.execute(stmt).first() is not None


class CrossProviderLocked(ValueError):
    """Raised when a model_choice change would cross providers and chunks exist."""


def update_conversation_model_choice(
    db: Session, *, conversation_id: uuid.UUID, new_model_choice: str
) -> None:
    """Persist a model_choice change, enforcing the embedding_provider lock.

    Within-provider switches always allowed. Cross-provider switches are blocked
    while any document_chunks rows exist for the conversation (spec §5).
    """
    conv = db.get(Conversation, conversation_id)
    if conv is None:
        raise ValueError(f"conversation not found: {conversation_id}")
    if conv.model_choice == new_model_choice:
        return  # no-op

    new_provider = new_model_choice.split(":", 1)[0]
    if new_provider != conv.embedding_provider:
        if has_document_chunks(db, conversation_id=conversation_id):
            raise CrossProviderLocked(
                f"cannot switch from {conv.embedding_provider!r} to {new_provider!r}: "
                f"conversation has embedded document chunks. Delete all attached files first."
            )
        # No chunks — cross-provider switch is allowed; relock the provider.
        conv.embedding_provider = new_provider
    conv.model_choice = new_model_choice
    db.flush()


def search_chunks_by_embedding(
    db: Session,
    *,
    conversation_id: uuid.UUID,
    provider: str,
    query_embedding: list[float],
    k: int = 5,
) -> list[DocumentChunk]:
    # Pick the column matching the conversation's locked provider.
    if provider == "openai":
        emb_col = DocumentChunk.embedding_oai
    elif provider == "gemini":
        emb_col = DocumentChunk.embedding_gem
    else:
        raise ValueError(f"unknown embedding provider: {provider!r}")
    stmt = (
        select(DocumentChunk)
        .join(File, DocumentChunk.file_id == File.id)
        .where(File.conversation_id == conversation_id)
        .where(DocumentChunk.embedding_provider == provider)
        .order_by(emb_col.cosine_distance(query_embedding))
        .limit(k)
    )
    return list(db.execute(stmt).scalars())
```

- [ ] **Step 3: Run — expect pass**

Run: `pytest tests/unit/test_embeddings_client.py -v`
Expected: 3 passed.

Run: `pytest tests/integration/test_provider_lock.py -v`
Expected: 3 passed (requires running Postgres).

- [ ] **Step 4: Commit**

```bash
git add src/deep_agent/embeddings/client.py src/deep_agent/db/crud.py \
        tests/unit/test_embeddings_client.py tests/integration/test_provider_lock.py
git commit -m "feat(embeddings): per-provider client, provider-aware persistence, cross-provider lock"
```

---

## Task 15: Skills registry + initial library

**Files:**
- Create: `src/deep_agent/skills/__init__.py`
- Create: `src/deep_agent/skills/registry.py`
- Create: `skills/pandas-analysis.md`
- Create: `skills/chart-design.md`
- Create: `skills/pdf-extraction.md`
- Create: `skills/rag-search.md`
- Create: `skills/report-structure.md`
- Test: `tests/unit/test_skills_registry.py`

- [ ] **Step 1: Write skill files**

`skills/pandas-analysis.md`:
```markdown
---
name: pandas-analysis
description: Use when answering quantitative questions over CSV/Excel/JSON via the run_python tool.
when_to_use: Tabular file is loaded; user asks for aggregates, joins, trends, group-bys, or charts.
---

# Pandas Analysis

- Always read the file with the explicit path under /data/.
- Inspect dtypes and head() before computing anything; cast types if needed.
- Use df.groupby([...])[col].agg(...) for grouped aggregates. Prefer named aggregations.
- For time series, parse date columns with pd.to_datetime once at load and set as index when comparing periods.
- Never print the full dataframe; return only the result the user asked for (a number, a small table, a chart).
- Save charts to /out/ as PNG using fig.savefig(path, bbox_inches="tight", dpi=120). Return the path.
```

`skills/chart-design.md`:
```markdown
---
name: chart-design
description: Use when producing any chart (matplotlib or plotly) as part of an analysis.
when_to_use: A turn will end with a visualization rather than (or in addition to) a number.
---

# Chart Design

- One chart per question. If you need two views, make two charts.
- Title states the question being answered, not the columns plotted.
- Axes: short label + units. Format large numbers (1.2k, 3.4M).
- Legends only if there are >1 series. Place inside the axes when there's room.
- Sort categorical axes by value when ranking matters; alphabetically only when the user is scanning.
- Save: fig.savefig("/out/chart_<slug>.png", bbox_inches="tight", dpi=120).
```

`skills/pdf-extraction.md`:
```markdown
---
name: pdf-extraction
description: Use when reading a PDF whose extracted text is noisy, fragmented, or table-heavy.
when_to_use: Document analyst hits a PDF and the first extraction looks garbled or empty.
---

# PDF Extraction

- Check page_count and the first 200 chars of page 0 before assuming text is good.
- If a page is empty but the file size is large, it's likely a scanned image — say so explicitly and stop; OCR is not in scope for v1.
- For tables in PDFs, prefer asking the user to upload the table as CSV when possible; pdf-extracted tables are unreliable.
- Cite by page number ("p. 3") when answering questions, so the user can verify.
```

`skills/rag-search.md`:
```markdown
---
name: rag-search
description: Use when deciding between reading a whole document vs. searching chunks.
when_to_use: Document analyst is about to answer a question over a long document.
---

# RAG Search

- For documents <10 pages: read_file gives the whole text. Cheaper and more accurate than search.
- For documents ≥10 pages: search_chunks(query=...) and read the top-k results.
- Always pass the user's question (rephrased if needed) as the query, not keywords.
- Cite the chunk's page number in your answer. Multiple chunks: cite each.
- If no chunk has score better than a low threshold, say "I couldn't find that in the document" rather than guessing.
```

`skills/report-structure.md`:
```markdown
---
name: report-structure
description: Use when assembling a final markdown report that combines multiple sub-agent findings.
when_to_use: Report writer is composing the user-facing answer at end of turn.
---

# Report Structure

- Headline: one sentence that directly answers the user's question.
- Evidence: short bullets with the supporting numbers/quotes. Cite source (filename + page or row range).
- Caveats: anything the user should know about data quality, sample size, or assumptions you made.
- Next: at most 2 follow-up questions the user might want to ask next. Optional.
- No filler ("In this report we will..."). No closing pleasantries.
```

- [ ] **Step 2: Write failing test**

```python
# tests/unit/test_skills_registry.py
import pytest
from deep_agent.skills.registry import list_skills, load_skill, SkillNotFoundError

def test_list_skills_returns_all_five():
    names = {s["name"] for s in list_skills()}
    assert names == {"pandas-analysis", "chart-design", "pdf-extraction", "rag-search", "report-structure"}

def test_each_skill_has_description():
    for s in list_skills():
        assert s["description"]
        assert s["when_to_use"]

def test_load_skill_returns_body():
    body = load_skill("pandas-analysis")
    assert "# Pandas Analysis" in body
    assert "---" not in body.split("\n")[0]  # frontmatter stripped

def test_load_unknown_raises():
    with pytest.raises(SkillNotFoundError):
        load_skill("not-a-skill")
```

- [ ] **Step 3: Implement registry**

```python
# src/deep_agent/skills/__init__.py
```

```python
# src/deep_agent/skills/registry.py
from __future__ import annotations
import os
import re
from pathlib import Path
from functools import lru_cache


class SkillNotFoundError(Exception):
    pass


_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)


def _skills_dir() -> Path:
    env = os.getenv("SKILLS_DIR")
    if env:
        return Path(env)
    # default: repo-relative
    return Path(__file__).resolve().parents[3] / "skills"


def _parse(text: str) -> tuple[dict, str]:
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    meta_block = m.group(1)
    body = text[m.end():]
    meta: dict[str, str] = {}
    for line in meta_block.splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            meta[k.strip()] = v.strip()
    return meta, body


@lru_cache(maxsize=1)
def _load_all() -> dict[str, dict]:
    out: dict[str, dict] = {}
    d = _skills_dir()
    if not d.exists():
        return out
    for path in sorted(d.glob("*.md")):
        text = path.read_text()
        meta, body = _parse(text)
        name = meta.get("name") or path.stem
        out[name] = {
            "name": name,
            "description": meta.get("description", ""),
            "when_to_use": meta.get("when_to_use", ""),
            "body": body,
        }
    return out


def list_skills() -> list[dict]:
    return [
        {"name": s["name"], "description": s["description"], "when_to_use": s["when_to_use"]}
        for s in _load_all().values()
    ]


def load_skill(name: str) -> str:
    skills = _load_all()
    if name not in skills:
        raise SkillNotFoundError(name)
    return skills[name]["body"]


def reload_skills() -> None:
    _load_all.cache_clear()
```

- [ ] **Step 4: Run — expect pass**

Run: `pytest tests/unit/test_skills_registry.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/deep_agent/skills/ skills/ tests/unit/test_skills_registry.py
git commit -m "feat(skills): on-disk skill library + registry"
```

---

## Task 16: File tools — `read_file`, `list_files`, `write_file`

**Files:**
- Create: `src/deep_agent/tools/__init__.py`
- Create: `src/deep_agent/tools/files.py`
- Test: `tests/unit/test_tools_files.py`

These tools operate inside a per-turn **virtual filesystem** rooted at `/files/` (read-only, mapped to the conversation's uploads) and `/scratch/` (read-write, for `report_writer`).

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_tools_files.py
import pytest
from deep_agent.tools.files import VirtualFS, FileTooLargeError, OutsideRootError

def test_read_file_returns_text(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("hello")
    vfs = VirtualFS(files_root=tmp_path, scratch_root=tmp_path / "scratch")
    assert vfs.read_file("/files/a.txt") == "hello"

def test_read_file_rejects_outside(tmp_path):
    vfs = VirtualFS(files_root=tmp_path, scratch_root=tmp_path / "scratch")
    with pytest.raises(OutsideRootError):
        vfs.read_file("/etc/passwd")

def test_list_files(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "b.csv").write_text("y")
    vfs = VirtualFS(files_root=tmp_path, scratch_root=tmp_path / "scratch")
    listing = vfs.list_files("/files/")
    assert sorted(listing) == ["/files/a.txt", "/files/b.csv"]

def test_write_file_only_in_scratch(tmp_path):
    vfs = VirtualFS(files_root=tmp_path, scratch_root=tmp_path / "scratch")
    vfs.write_file("/scratch/out.md", "report")
    assert (tmp_path / "scratch" / "out.md").read_text() == "report"
    with pytest.raises(OutsideRootError):
        vfs.write_file("/files/x.txt", "nope")

def test_read_file_rejects_too_large(tmp_path):
    big = tmp_path / "big.txt"
    big.write_bytes(b"x" * (2_000_001))
    vfs = VirtualFS(files_root=tmp_path, scratch_root=tmp_path / "scratch", max_read_bytes=2_000_000)
    with pytest.raises(FileTooLargeError):
        vfs.read_file("/files/big.txt")
```

- [ ] **Step 2: Implement**

```python
# src/deep_agent/tools/__init__.py
```

```python
# src/deep_agent/tools/files.py
from pathlib import Path


class OutsideRootError(Exception):
    pass


class FileTooLargeError(Exception):
    pass


class VirtualFS:
    def __init__(self, *, files_root: Path, scratch_root: Path, max_read_bytes: int = 5_000_000):
        self.files_root = Path(files_root).resolve()
        self.scratch_root = Path(scratch_root).resolve()
        self.scratch_root.mkdir(parents=True, exist_ok=True)
        self.max_read_bytes = max_read_bytes

    def _resolve(self, vpath: str, *, write: bool) -> Path:
        if vpath.startswith("/files/"):
            real = (self.files_root / vpath[len("/files/"):]).resolve()
            root = self.files_root
            if write:
                raise OutsideRootError("write not allowed under /files/")
        elif vpath.startswith("/scratch/"):
            real = (self.scratch_root / vpath[len("/scratch/"):]).resolve()
            root = self.scratch_root
        else:
            raise OutsideRootError(vpath)
        try:
            real.relative_to(root)
        except ValueError as e:
            raise OutsideRootError(vpath) from e
        return real

    def read_file(self, vpath: str) -> str:
        p = self._resolve(vpath, write=False)
        if not p.exists():
            raise FileNotFoundError(vpath)
        size = p.stat().st_size
        if size > self.max_read_bytes:
            raise FileTooLargeError(f"{vpath}: {size} > {self.max_read_bytes}")
        return p.read_text(errors="replace")

    def list_files(self, vpath: str = "/files/") -> list[str]:
        p = self._resolve(vpath, write=False)
        if not p.exists():
            return []
        prefix = vpath if vpath.endswith("/") else vpath + "/"
        return [f"{prefix}{c.name}" for c in sorted(p.iterdir()) if c.is_file()]

    def write_file(self, vpath: str, content: str) -> str:
        p = self._resolve(vpath, write=True)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return vpath
```

- [ ] **Step 3: Run — expect pass**

Run: `pytest tests/unit/test_tools_files.py -v`
Expected: 5 passed.

- [ ] **Step 4: Commit**

```bash
git add src/deep_agent/tools/ tests/unit/test_tools_files.py
git commit -m "feat(tools): virtual filesystem for read/list/write"
```

---

## Task 17: `search_chunks` tool

**Files:**
- Create: `src/deep_agent/tools/search.py`
- Test: `tests/unit/test_tools_search.py`

- [ ] **Step 1: Write failing test**

`search_chunks` looks up the conversation's locked `embedding_provider`, embeds the query with the matching provider, and queries the matching vector column. The graph builder injects `conversation_id` (see Task 26); the tool resolves the provider per call so there's no stale provider if the conversation row is mutated mid-turn (shouldn't happen, but cheap to be defensive).

```python
# tests/unit/test_tools_search.py
import uuid
from unittest.mock import patch
from deep_agent.tools.search import search_chunks

def test_search_chunks_uses_conversation_provider_openai():
    conv_id = uuid.uuid4()
    fake_chunks = [
        type("X", (), {"text": "first hit", "page": 2, "file_id": uuid.uuid4()})(),
        type("X", (), {"text": "second hit", "page": 5, "file_id": uuid.uuid4()})(),
    ]
    with patch("deep_agent.tools.search._get_provider", return_value="openai") as gp, \
         patch("deep_agent.tools.search.embed_texts", return_value=[[0.0] * 1536]) as emb, \
         patch("deep_agent.tools.search.search_chunks_by_embedding", return_value=fake_chunks) as srch, \
         patch("deep_agent.tools.search.db_session") as ds:
        ds.return_value.__enter__.return_value = object()
        out = search_chunks(conversation_id=conv_id, query="what is X?", k=2)
    gp.assert_called_once_with(conv_id)
    emb.assert_called_once_with(provider="openai", texts=["what is X?"])
    srch.assert_called_once()
    kwargs = srch.call_args.kwargs
    assert kwargs["provider"] == "openai"
    assert out == [
        {"text": "first hit", "page": 2, "file_id": str(fake_chunks[0].file_id)},
        {"text": "second hit", "page": 5, "file_id": str(fake_chunks[1].file_id)},
    ]

def test_search_chunks_uses_conversation_provider_gemini():
    conv_id = uuid.uuid4()
    with patch("deep_agent.tools.search._get_provider", return_value="gemini"), \
         patch("deep_agent.tools.search.embed_texts", return_value=[[0.0] * 768]) as emb, \
         patch("deep_agent.tools.search.search_chunks_by_embedding", return_value=[]), \
         patch("deep_agent.tools.search.db_session") as ds:
        ds.return_value.__enter__.return_value = object()
        search_chunks(conversation_id=conv_id, query="q", k=2)
    emb.assert_called_once_with(provider="gemini", texts=["q"])
```

- [ ] **Step 2: Implement**

```python
# src/deep_agent/tools/search.py
import uuid
from deep_agent.db.session import db_session
from deep_agent.db.crud import search_chunks_by_embedding
from deep_agent.db.models import Conversation
from deep_agent.embeddings.client import embed_texts


def _get_provider(conversation_id: uuid.UUID) -> str:
    with db_session() as db:
        conv = db.get(Conversation, conversation_id)
        if conv is None:
            raise ValueError(f"conversation not found: {conversation_id}")
        return conv.embedding_provider


def search_chunks(*, conversation_id: uuid.UUID, query: str, k: int = 5) -> list[dict]:
    provider = _get_provider(conversation_id)
    embedding = embed_texts(provider=provider, texts=[query])[0]
    with db_session() as db:
        rows = search_chunks_by_embedding(
            db,
            conversation_id=conversation_id,
            provider=provider,
            query_embedding=embedding,
            k=k,
        )
        return [{"text": r.text, "page": r.page, "file_id": str(r.file_id)} for r in rows]
```

- [ ] **Step 3: Run — expect pass**

Run: `pytest tests/unit/test_tools_search.py -v`
Expected: 2 passed.

- [ ] **Step 4: Commit**

```bash
git add src/deep_agent/tools/search.py tests/unit/test_tools_search.py
git commit -m "feat(tools): search_chunks via pgvector cosine"
```

---

## Task 18: Sandbox protocol + Fake E2B

**Files:**
- Create: `src/deep_agent/sandbox/__init__.py`
- Create: `src/deep_agent/sandbox/base.py`
- Create: `src/deep_agent/sandbox/fake.py`
- Test: `tests/unit/test_sandbox_fake.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_sandbox_fake.py
from pathlib import Path
from deep_agent.sandbox.fake import FakeE2BSandbox

def test_run_python_returns_stdout(tmp_path):
    sb = FakeE2BSandbox(work_dir=tmp_path)
    res = sb.run_python("print(2+2)")
    assert res["exit_code"] == 0
    assert "4" in res["stdout"]
    assert res["stderr"] == ""
    sb.close()

def test_run_python_captures_error(tmp_path):
    sb = FakeE2BSandbox(work_dir=tmp_path)
    res = sb.run_python("raise ValueError('boom')")
    assert res["exit_code"] != 0
    assert "ValueError" in res["stderr"]
    sb.close()

def test_upload_and_read(tmp_path):
    src = tmp_path / "in.csv"
    src.write_text("a,b\n1,2\n")
    sb = FakeE2BSandbox(work_dir=tmp_path / "sb")
    sb.upload(str(src), "/data/in.csv")
    res = sb.run_python("import pandas as pd; print(pd.read_csv('/data/in.csv').shape)")
    assert res["exit_code"] == 0
    assert "(1, 2)" in res["stdout"]
    sb.close()

def test_outputs_collected(tmp_path):
    sb = FakeE2BSandbox(work_dir=tmp_path / "sb")
    sb.run_python("from pathlib import Path; Path('/out').mkdir(exist_ok=True); Path('/out/x.txt').write_text('hi')")
    outs = sb.collect_outputs()
    assert any(o["name"] == "x.txt" for o in outs)
    sb.close()
```

- [ ] **Step 2: Implement protocol + fake**

```python
# src/deep_agent/sandbox/__init__.py
```

```python
# src/deep_agent/sandbox/base.py
from typing import Protocol


class SandboxProtocol(Protocol):
    def run_python(self, code: str, timeout: int | None = None) -> dict: ...
    def upload(self, local_path: str, sandbox_path: str) -> None: ...
    def collect_outputs(self) -> list[dict]: ...
    def close(self) -> None: ...
```

```python
# src/deep_agent/sandbox/fake.py
import shutil
import subprocess
import sys
from pathlib import Path


class FakeE2BSandbox:
    """Subprocess-backed sandbox for tests. Maps /data and /out to dirs under work_dir."""

    def __init__(self, work_dir: Path):
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir = self.work_dir / "data"
        self.out_dir = self.work_dir / "out"
        self.data_dir.mkdir(exist_ok=True)
        self.out_dir.mkdir(exist_ok=True)

    def _rewrite(self, code: str) -> str:
        return (
            f"import sys, pathlib\n"
            f"DATA = pathlib.Path('{self.data_dir}')\n"
            f"OUT = pathlib.Path('{self.out_dir}')\n"
            "import os\n"
            "def _shim(open_path):\n"
            "    if isinstance(open_path, str):\n"
            "        if open_path.startswith('/data/'): return str(DATA) + open_path[len('/data'):]\n"
            "        if open_path.startswith('/out/'):  return str(OUT)  + open_path[len('/out'):]\n"
            "        if open_path == '/data':           return str(DATA)\n"
            "        if open_path == '/out':            return str(OUT)\n"
            "    return open_path\n"
            "import builtins\n"
            "_orig_open = builtins.open\n"
            "builtins.open = lambda f,*a,**k: _orig_open(_shim(f), *a, **k)\n"
            "import pathlib as _pl\n"
            "_orig_path = _pl.Path\n"
            "class _P(_orig_path._flavour.cls if hasattr(_orig_path,'_flavour') else _orig_path):\n"
            "    pass\n"
            # simple Path() shim — for the fake we just translate common prefixes.
            "def _path_shim(*args, **kwargs):\n"
            "    if args and isinstance(args[0], str):\n"
            "        args = (_shim(args[0]),) + args[1:]\n"
            "    return _orig_path(*args, **kwargs)\n"
            "_pl.Path = _path_shim\n"
            "\n" + code
        )

    def run_python(self, code: str, timeout: int | None = 60) -> dict:
        wrapped = self._rewrite(code)
        try:
            r = subprocess.run(
                [sys.executable, "-c", wrapped],
                capture_output=True, text=True, timeout=timeout, cwd=self.work_dir,
            )
            return {"exit_code": r.returncode, "stdout": r.stdout, "stderr": r.stderr, "timed_out": False}
        except subprocess.TimeoutExpired as e:
            return {"exit_code": -1, "stdout": e.stdout or "", "stderr": "timeout", "timed_out": True}

    def upload(self, local_path: str, sandbox_path: str) -> None:
        if not sandbox_path.startswith("/data/"):
            raise ValueError("uploads must target /data/")
        target = self.data_dir / sandbox_path[len("/data/"):]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(local_path, target)

    def collect_outputs(self) -> list[dict]:
        outs: list[dict] = []
        for p in sorted(self.out_dir.rglob("*")):
            if p.is_file():
                outs.append({"name": p.name, "path": str(p), "size": p.stat().st_size})
        return outs

    def close(self) -> None:
        # Tests assert nothing else; in real life we'd unlink work_dir.
        pass
```

- [ ] **Step 3: Run — expect pass**

Run: `pytest tests/unit/test_sandbox_fake.py -v`
Expected: 4 passed.

- [ ] **Step 4: Commit**

```bash
git add src/deep_agent/sandbox/ tests/unit/test_sandbox_fake.py
git commit -m "feat(sandbox): protocol + subprocess-backed fake for tests"
```

---

## Task 19: Real E2B sandbox client

**Files:**
- Create: `src/deep_agent/sandbox/e2b.py`

- [ ] **Step 1: Implement (no unit test — integration only)**

```python
# src/deep_agent/sandbox/e2b.py
from __future__ import annotations
from pathlib import Path
from e2b_code_interpreter import Sandbox
from deep_agent.config import get_settings


class E2BSandbox:
    """Adapter over e2b_code_interpreter.Sandbox matching SandboxProtocol."""

    def __init__(self):
        self._sb = Sandbox(api_key=get_settings().e2b_api_key)
        # ensure /data and /out exist
        self._sb.commands.run("mkdir -p /data /out")

    def run_python(self, code: str, timeout: int | None = 60) -> dict:
        exec_ = self._sb.run_code(code, timeout=timeout or 60)
        # e2b returns logs.stdout/stderr as lists of strings + error optional
        stdout = "".join(exec_.logs.stdout)
        stderr = "".join(exec_.logs.stderr)
        if exec_.error is not None:
            stderr += f"\n{exec_.error.name}: {exec_.error.value}\n{exec_.error.traceback}"
            exit_code = 1
        else:
            exit_code = 0
        return {"exit_code": exit_code, "stdout": stdout, "stderr": stderr, "timed_out": False}

    def upload(self, local_path: str, sandbox_path: str) -> None:
        if not sandbox_path.startswith("/data/"):
            raise ValueError("uploads must target /data/")
        with open(local_path, "rb") as f:
            self._sb.files.write(sandbox_path, f.read())

    def collect_outputs(self) -> list[dict]:
        out: list[dict] = []
        try:
            for entry in self._sb.files.list("/out"):
                if entry.type == "file":
                    out.append({"name": entry.name, "path": f"/out/{entry.name}", "size": entry.size or 0})
        except Exception:
            pass
        return out

    def read_output(self, sandbox_path: str) -> bytes:
        return self._sb.files.read(sandbox_path, format="bytes")

    def close(self) -> None:
        try:
            self._sb.kill()
        except Exception:
            pass
```

> **Note:** The exact E2B SDK call shapes may shift; if `run_code` signature differs in the installed version, adjust per `e2b-code-interpreter` README. Verify with `python -c "from e2b_code_interpreter import Sandbox; help(Sandbox.run_code)"` after install.

- [ ] **Step 2: Commit**

```bash
git add src/deep_agent/sandbox/e2b.py
git commit -m "feat(sandbox): real E2B adapter"
```

---

## Task 20: `run_python` tool (lazy sandbox per turn)

**Files:**
- Create: `src/deep_agent/tools/run_python.py`
- Test: `tests/unit/test_tools_run_python.py`

The `run_python` tool is bound at turn-construction time to a `SandboxFactory` callable. The factory is **lazy** — the sandbox is created on first call only.

- [ ] **Step 1: Write failing test**

```python
# tests/unit/test_tools_run_python.py
from pathlib import Path
from deep_agent.tools.run_python import build_run_python, LazySandboxHandle
from deep_agent.sandbox.fake import FakeE2BSandbox

def test_run_python_creates_sandbox_lazily(tmp_path):
    created = []
    def factory():
        sb = FakeE2BSandbox(tmp_path)
        created.append(sb)
        return sb

    handle = LazySandboxHandle(factory)
    tool = build_run_python(handle)
    assert created == []

    out = tool("print(1+1)")
    assert created and len(created) == 1
    assert "2" in out["stdout"]

    out2 = tool("print(2+2)")
    assert len(created) == 1  # reused

    handle.close()
```

- [ ] **Step 2: Implement**

```python
# src/deep_agent/tools/run_python.py
from typing import Callable
from deep_agent.sandbox.base import SandboxProtocol


class LazySandboxHandle:
    def __init__(self, factory: Callable[[], SandboxProtocol]):
        self._factory = factory
        self._sb: SandboxProtocol | None = None

    def get(self) -> SandboxProtocol:
        if self._sb is None:
            self._sb = self._factory()
        return self._sb

    def close(self) -> None:
        if self._sb is not None:
            self._sb.close()
            self._sb = None


def build_run_python(handle: LazySandboxHandle, default_timeout: int = 60):
    def run_python(code: str, timeout: int | None = None) -> dict:
        sb = handle.get()
        return sb.run_python(code, timeout=timeout or default_timeout)
    return run_python
```

- [ ] **Step 3: Run — expect pass**

Run: `pytest tests/unit/test_tools_run_python.py -v`
Expected: 1 passed.

- [ ] **Step 4: Commit**

```bash
git add src/deep_agent/tools/run_python.py tests/unit/test_tools_run_python.py
git commit -m "feat(tools): lazy run_python tool bound to sandbox handle"
```

---

## Task 21: Skill tools (`list_skills`, `load_skill`)

**Files:**
- Create: `src/deep_agent/tools/skills_tools.py`
- Test: `tests/unit/test_tools_skills.py`

- [ ] **Step 1: Write failing test**

```python
# tests/unit/test_tools_skills.py
from deep_agent.tools.skills_tools import list_skills_tool, load_skill_tool

def test_list_skills_tool_returns_summaries():
    out = list_skills_tool()
    names = {s["name"] for s in out}
    assert "pandas-analysis" in names

def test_load_skill_tool_returns_body():
    body = load_skill_tool("pandas-analysis")
    assert "Pandas Analysis" in body

def test_load_unknown_returns_error_envelope():
    out = load_skill_tool("not-a-skill")
    assert isinstance(out, dict) and out.get("error")
```

- [ ] **Step 2: Implement**

```python
# src/deep_agent/tools/skills_tools.py
from deep_agent.skills.registry import list_skills, load_skill, SkillNotFoundError


def list_skills_tool() -> list[dict]:
    """Return name/description/when_to_use for every skill. Cheap, safe to call any time."""
    return list_skills()


def load_skill_tool(name: str) -> str | dict:
    """Return the markdown body for a skill, or an error envelope if not found."""
    try:
        return load_skill(name)
    except SkillNotFoundError:
        return {"error": "skill_not_found", "name": name, "available": [s["name"] for s in list_skills()]}
```

- [ ] **Step 3: Run — expect pass**

Run: `pytest tests/unit/test_tools_skills.py -v`
Expected: 3 passed.

- [ ] **Step 4: Commit**

```bash
git add src/deep_agent/tools/skills_tools.py tests/unit/test_tools_skills.py
git commit -m "feat(tools): list_skills + load_skill tools"
```

---

## Task 22: `spawn_specialist` tool + guardrails

**Files:**
- Create: `src/deep_agent/tools/spawn.py`
- Test: `tests/unit/test_spawn_guardrails.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_spawn_guardrails.py
from deep_agent.tools.spawn import SpawnController, ToolAllowlistError, SpawnBudgetError

GLOBAL_TOOLS = {"read_file": object(), "list_files": object(), "load_skill": object()}

def test_unknown_tool_rejected():
    c = SpawnController(global_tools=GLOBAL_TOOLS, max_spawns=5)
    out = c.request(role_name="x", system_prompt="p", allowed_tools=["read_file", "not_a_tool"])
    assert isinstance(out, dict) and out.get("error") == "tool_allowlist_violation"

def test_recursive_spawn_rejected_in_payload():
    c = SpawnController(global_tools=GLOBAL_TOOLS, max_spawns=5)
    out = c.request(role_name="x", system_prompt="p", allowed_tools=["spawn_specialist"])
    assert isinstance(out, dict) and out.get("error") == "tool_allowlist_violation"

def test_budget_enforced():
    c = SpawnController(global_tools=GLOBAL_TOOLS, max_spawns=2)
    c.record_spawn()
    c.record_spawn()
    out = c.request(role_name="x", system_prompt="p", allowed_tools=["read_file"])
    assert isinstance(out, dict) and out.get("error") == "spawn_budget_exhausted"

def test_happy_path_returns_validated_request():
    c = SpawnController(global_tools=GLOBAL_TOOLS, max_spawns=5)
    out = c.request(role_name="translator", system_prompt="translate to es", allowed_tools=["read_file"])
    assert out["role_name"] == "translator"
    assert out["allowed_tools"] == ["read_file"]
    assert "spawn_id" in out
    # The descriptor is the validated request; actual react-agent execution
    # happens in the spawn_specialist tool wrapper (see Task 26).
```

- [ ] **Step 2: Implement**

```python
# src/deep_agent/tools/spawn.py
import uuid


class ToolAllowlistError(Exception):
    pass


class SpawnBudgetError(Exception):
    pass


class SpawnController:
    """Validates dynamic-spawn requests and tracks per-turn budget.

    Pure logic: no LLM calls, no execution. Returns a validated request descriptor
    (role_name, system_prompt, allowed_tools, spawn_id) that the spawn_specialist
    tool wrapper in agents.graph (Task 26) consumes to build and run a one-shot
    react agent inline.
    """

    FORBIDDEN_TOOLS = {"spawn_specialist"}

    def __init__(self, *, global_tools: dict, max_spawns: int):
        self.global_tools = global_tools
        self.max_spawns = max_spawns
        self.count = 0
        self.history: list[dict] = []

    def request(self, *, role_name: str, system_prompt: str, allowed_tools: list[str]) -> dict:
        if self.count >= self.max_spawns:
            return {"error": "spawn_budget_exhausted", "max": self.max_spawns}
        bad = [t for t in allowed_tools if t in self.FORBIDDEN_TOOLS or t not in self.global_tools]
        if bad:
            return {
                "error": "tool_allowlist_violation",
                "unknown_or_forbidden": bad,
                "available": sorted(self.global_tools.keys() - self.FORBIDDEN_TOOLS),
            }
        spawn_id = str(uuid.uuid4())
        desc = {
            "spawn_id": spawn_id,
            "role_name": role_name,
            "system_prompt": system_prompt,
            "allowed_tools": list(allowed_tools),
        }
        self.history.append(desc)
        return desc

    def record_spawn(self) -> None:
        self.count += 1
```

- [ ] **Step 3: Run — expect pass**

Run: `pytest tests/unit/test_spawn_guardrails.py -v`
Expected: 4 passed.

- [ ] **Step 4: Commit**

```bash
git add src/deep_agent/tools/spawn.py tests/unit/test_spawn_guardrails.py
git commit -m "feat(tools): spawn_specialist controller with guardrails"
```

---

## Task 23: LLM factory

**Files:**
- Create: `src/deep_agent/llm/__init__.py`
- Create: `src/deep_agent/llm/factory.py`
- Test: `tests/unit/test_llm_factory.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_llm_factory.py
import pytest
from deep_agent.llm.factory import resolve_model

def test_resolve_openai():
    m = resolve_model("openai:gpt-4o-mini")
    assert m.__class__.__name__ == "ChatOpenAI"

def test_resolve_gemini():
    m = resolve_model("gemini:gemini-1.5-pro")
    assert m.__class__.__name__ == "ChatGoogleGenerativeAI"

def test_unsupported_provider_raises():
    with pytest.raises(ValueError):
        resolve_model("anthropic:claude-x")
```

- [ ] **Step 2: Implement**

```python
# src/deep_agent/llm/__init__.py
```

```python
# src/deep_agent/llm/factory.py
from deep_agent.config import get_settings


def resolve_model(model_choice: str):
    """model_choice format: 'provider:model_name', e.g. 'openai:gpt-4o' or 'gemini:gemini-1.5-pro'."""
    if ":" not in model_choice:
        raise ValueError(f"Invalid model_choice (need 'provider:name'): {model_choice}")
    provider, name = model_choice.split(":", 1)
    s = get_settings()
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=name, api_key=s.openai_api_key, temperature=0)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=name, google_api_key=s.google_api_key, temperature=0)
    raise ValueError(f"Unsupported provider: {provider}")
```

- [ ] **Step 3: Run — expect pass**

Run: `pytest tests/unit/test_llm_factory.py -v`
Expected: 3 passed.

- [ ] **Step 4: Commit**

```bash
git add src/deep_agent/llm/ tests/unit/test_llm_factory.py
git commit -m "feat(llm): provider factory (openai|gemini)"
```

---

## Task 24: Agent prompts

**Files:**
- Create: `src/deep_agent/agents/__init__.py`
- Create: `src/deep_agent/agents/prompts.py`

- [ ] **Step 1: Implement**

```python
# src/deep_agent/agents/__init__.py
```

```python
# src/deep_agent/agents/prompts.py
PLANNER_PROMPT = """\
You are the planner of a data-analysis team. You orchestrate sub-agents and answer the user's question.

You have access to:
- A virtual filesystem: read uploaded files at /files/<name>, write reports to /scratch/<name>.
- A skills library: call list_skills() to see what's available, load_skill(name) to read the body.
- Sub-agents: dispatch tasks via the `task` tool (deepagents native). Registered roles: document_analyst, tabular_analyst, report_writer.
- spawn_specialist(role_name, system_prompt, allowed_tools): create an ad-hoc specialist when no registered role fits.

Rules:
1. Always begin by listing files (/files/) and skimming list_skills() so you know what's available.
2. Pick the smallest set of sub-agent dispatches that answers the question. Avoid duplicating work.
3. When you spawn a specialist, choose only tools the specialist truly needs. Spawning costs budget (max {max_spawns}/turn).
4. Do not run code yourself. Hand tabular work to tabular_analyst, document work to document_analyst.
5. End with a clear, concise answer that cites filenames and (for documents) page numbers.
"""

DOCUMENT_ANALYST_PROMPT = """\
You answer questions over documents (PDF, Word, text). You have read_file, list_files, search_chunks, list_skills, load_skill.

Strategy:
- For short documents (<10 pages or small size), read_file and answer directly.
- For longer documents, use search_chunks(query=<the user's question>) and read the top results.
- Always cite the filename and page number(s) when you give an answer.
- Before tackling a non-trivial PDF, consider load_skill("pdf-extraction") and load_skill("rag-search").
"""

TABULAR_ANALYST_PROMPT = """\
You answer questions over tabular files (CSV/Excel/JSON). You have read_file, list_files, run_python (in a sandbox), list_skills, load_skill.

Strategy:
- Files are at /data/<name> in the sandbox; the orchestrator has already uploaded them.
- Before writing code for the first time in a turn, load_skill("pandas-analysis"). If the answer needs a chart, also load_skill("chart-design").
- Inspect dtypes/head() before computing. Don't trust column types.
- Save charts to /out/ as PNG. Return the file path; the orchestrator collects it.
- Keep print() output focused on the answer, not full dataframes.
"""

REPORT_WRITER_PROMPT = """\
You assemble the final markdown answer for the user. You have read_file, write_file, list_skills, load_skill.

Strategy:
- Read sub-agent findings from /scratch/.
- Before composing, load_skill("report-structure").
- Output to /scratch/report.md and return its content as the final answer.
"""
```

- [ ] **Step 2: Commit**

```bash
git add src/deep_agent/agents/__init__.py src/deep_agent/agents/prompts.py
git commit -m "feat(agents): prompts for planner + core sub-agents"
```

---

## Task 25: Agent registry

**Files:**
- Create: `src/deep_agent/agents/registry.py`
- Test: `tests/unit/test_agents_registry.py`

- [ ] **Step 1: Write failing test**

```python
# tests/unit/test_agents_registry.py
from deep_agent.agents.registry import core_subagents

def test_core_registry_has_three():
    agents = core_subagents()
    names = {a["name"] for a in agents}
    assert names == {"document_analyst", "tabular_analyst", "report_writer"}

def test_each_agent_has_tools_and_prompt():
    for a in core_subagents():
        assert a["prompt"]
        assert isinstance(a["tools"], list)
        assert "list_skills" in a["tools"] and "load_skill" in a["tools"]
```

- [ ] **Step 2: Implement**

```python
# src/deep_agent/agents/registry.py
from deep_agent.agents.prompts import (
    DOCUMENT_ANALYST_PROMPT, TABULAR_ANALYST_PROMPT, REPORT_WRITER_PROMPT,
)

_CORE = [
    {
        "name": "document_analyst",
        "description": "Read and reason over PDFs, Word docs, and text files.",
        "prompt": DOCUMENT_ANALYST_PROMPT,
        "tools": ["read_file", "list_files", "search_chunks", "list_skills", "load_skill"],
    },
    {
        "name": "tabular_analyst",
        "description": "Run pandas code on CSV/Excel/JSON in a sandbox.",
        "prompt": TABULAR_ANALYST_PROMPT,
        "tools": ["read_file", "list_files", "run_python", "list_skills", "load_skill"],
    },
    {
        "name": "report_writer",
        "description": "Compose the final markdown answer.",
        "prompt": REPORT_WRITER_PROMPT,
        "tools": ["read_file", "write_file", "list_skills", "load_skill"],
    },
]


def core_subagents() -> list[dict]:
    return [dict(a) for a in _CORE]
```

- [ ] **Step 3: Run — expect pass**

Run: `pytest tests/unit/test_agents_registry.py -v`
Expected: 2 passed.

- [ ] **Step 4: Commit**

```bash
git add src/deep_agent/agents/registry.py tests/unit/test_agents_registry.py
git commit -m "feat(agents): core sub-agent registry"
```

---

## Task 26: Deepagents graph builder

**Files:**
- Create: `src/deep_agent/agents/graph.py`

This is the assembly point. It builds a `deepagents` agent for one turn, given:
- the LLM,
- a `VirtualFS` for read/write tools,
- a `LazySandboxHandle` for `run_python`,
- a `SpawnController` for `spawn_specialist`,
- a `conversation_id` for `search_chunks`.

It returns a configured agent ready to invoke.

- [ ] **Step 1: Implement**

```python
# src/deep_agent/agents/graph.py
from __future__ import annotations
import uuid
from typing import Any
from langchain_core.tools import StructuredTool
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from deepagents import create_deep_agent

from deep_agent.agents.registry import core_subagents
from deep_agent.agents.prompts import PLANNER_PROMPT
from deep_agent.tools.files import VirtualFS
from deep_agent.tools.run_python import LazySandboxHandle, build_run_python
from deep_agent.tools.search import search_chunks
from deep_agent.tools.skills_tools import list_skills_tool, load_skill_tool
from deep_agent.tools.spawn import SpawnController


def _wrap_tools(vfs: VirtualFS, conversation_id: uuid.UUID, run_python_fn) -> dict[str, StructuredTool]:
    tools: dict[str, StructuredTool] = {}

    tools["read_file"] = StructuredTool.from_function(
        name="read_file",
        description="Read a file at /files/<name> (uploads) or /scratch/<name> (writable).",
        func=lambda path: vfs.read_file(path),
    )
    tools["list_files"] = StructuredTool.from_function(
        name="list_files",
        description="List files at /files/ (uploads) or /scratch/.",
        func=lambda path="/files/": vfs.list_files(path),
    )
    tools["write_file"] = StructuredTool.from_function(
        name="write_file",
        description="Write a text file under /scratch/<name>.",
        func=lambda path, content: vfs.write_file(path, content),
    )
    tools["search_chunks"] = StructuredTool.from_function(
        name="search_chunks",
        description="Semantic search across uploaded document chunks for this conversation. Returns top-k results.",
        func=lambda query, k=5: search_chunks(conversation_id=conversation_id, query=query, k=k),
    )
    tools["run_python"] = StructuredTool.from_function(
        name="run_python",
        description="Run Python code in a sandbox. Files are at /data/. Save outputs to /out/. Returns {exit_code,stdout,stderr}.",
        func=run_python_fn,
    )
    tools["list_skills"] = StructuredTool.from_function(
        name="list_skills",
        description="List available skills (name, description, when_to_use).",
        func=lambda: list_skills_tool(),
    )
    tools["load_skill"] = StructuredTool.from_function(
        name="load_skill",
        description="Load a skill's markdown body by name.",
        func=lambda name: load_skill_tool(name),
    )
    return tools


def build_agent(
    *,
    llm,
    vfs: VirtualFS,
    sandbox_handle: LazySandboxHandle,
    conversation_id: uuid.UUID,
    max_spawns: int,
) -> tuple[Any, SpawnController]:
    run_python_fn = build_run_python(sandbox_handle)
    base_tools = _wrap_tools(vfs, conversation_id, run_python_fn)

    spawn_ctrl = SpawnController(global_tools=base_tools, max_spawns=max_spawns)

    def spawn_specialist(role_name: str, system_prompt: str, allowed_tools: list[str]) -> dict:
        # Validate against allowlist + budget before doing any expensive work.
        descriptor = spawn_ctrl.request(
            role_name=role_name, system_prompt=system_prompt, allowed_tools=allowed_tools,
        )
        if "error" in descriptor:
            return descriptor
        spawn_ctrl.record_spawn()

        # Build a one-shot react agent with the requested prompt + the allowlisted
        # subset of the global tool registry. The agent runs to completion within
        # this tool call and is discarded.
        tools_for_spawn = [base_tools[name] for name in descriptor["allowed_tools"]]
        spawn_agent = create_react_agent(
            llm,
            tools=tools_for_spawn,
            prompt=descriptor["system_prompt"],
        )
        # The system_prompt is expected to carry the concrete task (the planner
        # has already templated it). We invoke the agent with a minimal kickoff
        # message so it produces a response.
        result_state = spawn_agent.invoke(
            {"messages": [HumanMessage(content="Proceed with the task described in your instructions.")]},
        )
        final_message = result_state["messages"][-1]
        answer = getattr(final_message, "content", "") or ""

        return {
            "spawn_id": descriptor["spawn_id"],
            "role_name": descriptor["role_name"],
            "allowed_tools": descriptor["allowed_tools"],
            "answer": answer,
        }

    base_tools["spawn_specialist"] = StructuredTool.from_function(
        name="spawn_specialist",
        description=(
            "Create and run a one-shot ad-hoc specialist sub-agent. "
            "Args: role_name (string), system_prompt (string — must contain the full task description), "
            "allowed_tools (list of tool names drawn from the global registry; cannot include 'spawn_specialist'). "
            "Returns {spawn_id, role_name, allowed_tools, answer} on success, or {error, ...} on guardrail violation. "
            "The spawned agent runs inline and is discarded; do not call it twice for the same task."
        ),
        func=spawn_specialist,
    )

    subagents = []
    for a in core_subagents():
        subagents.append({
            "name": a["name"],
            "description": a["description"],
            "prompt": a["prompt"],
            "tools": [base_tools[t] for t in a["tools"]],
        })

    planner_tools = [base_tools[name] for name in (
        "read_file", "list_files", "write_file",
        "list_skills", "load_skill", "spawn_specialist",
    )]

    agent = create_deep_agent(
        tools=planner_tools,
        instructions=PLANNER_PROMPT.format(max_spawns=max_spawns),
        subagents=subagents,
        model=llm,
    )
    return agent, spawn_ctrl
```

> **Note on dynamic sub-agents:** `deepagents` 0.0.5 has no runtime-spawn API, so `spawn_specialist` bypasses deepagents' sub-agent dispatch entirely. It builds a one-shot `langgraph.prebuilt.create_react_agent` inline with the requested system prompt and allowlisted tools, runs it to completion using the same LLM as the planner, and returns the final assistant text as the tool result. The inner agent's tool calls and LLM spans appear nested under the `spawn_specialist` tool call in the Langfuse trace. See spec §3 "Implementation note" for the rationale.

- [ ] **Step 2: Smoke-import**

Run: `python -c "from deep_agent.agents.graph import build_agent; print('ok')"`
Expected: `ok`

- [ ] **Step 3: Commit**

```bash
git add src/deep_agent/agents/graph.py
git commit -m "feat(agents): deepagents graph builder + spawn wiring"
```

---

## Task 27: AgentService — `attach_file`

**Files:**
- Create: `src/deep_agent/service/__init__.py`
- Create: `src/deep_agent/service/agent_service.py`
- Test: `tests/integration/test_upload_flow.py`

- [ ] **Step 1: Write failing integration test**

```python
# tests/integration/test_upload_flow.py
import uuid
from pathlib import Path
from deep_agent.auth.users import create_user
from deep_agent.db.session import db_session
from deep_agent.db.models import Conversation, File
from deep_agent.service.agent_service import AgentService

FIX = Path(__file__).parent.parent / "fixtures"

def test_attach_csv_creates_file_row_and_schema_hint(monkeypatch, tmp_path):
    monkeypatch.setenv("FILES_DIR", str(tmp_path))
    from deep_agent.config import get_settings
    # reset cached settings (best-effort)
    import deep_agent.config as cfg
    cfg._settings = None

    with db_session() as db:
        user = create_user(db, email=f"u-{uuid.uuid4()}@x.com", password="x", display_name=None)
        conv = Conversation(
            user_id=user.id, model_choice="openai:gpt-4o-mini",
            embedding_provider="openai", title="t",
        )
        db.add(conv); db.flush()
        conv_id = conv.id
        user_id = user.id

    svc = AgentService()
    with open(FIX / "sales.csv", "rb") as f:
        file_id = svc.attach_file(conversation_id=conv_id, filename="sales.csv", data=f.read(), mime="text/csv")

    with db_session() as db:
        row = db.get(File, file_id)
        assert row is not None
        assert row.filename == "sales.csv"
        assert row.schema_hint["row_count"] == 4
        assert Path(row.storage_path).exists()
```

- [ ] **Step 2: Implement**

```python
# src/deep_agent/service/__init__.py
```

```python
# src/deep_agent/service/agent_service.py
from __future__ import annotations
import uuid
from pathlib import Path
from sqlalchemy import select, func
from deep_agent.db.session import db_session
from deep_agent.db.models import File, Conversation
from deep_agent.storage.files import (
    save_file, enforce_upload_size, enforce_per_conversation_count,
)
from deep_agent.parsers.dispatch import parse_upload
from deep_agent.embeddings.chunker import chunk_pages
from deep_agent.embeddings.client import embed_texts
from deep_agent.db.crud import insert_chunks


class AgentService:
    def attach_file(
        self, *, conversation_id: uuid.UUID, filename: str, data: bytes, mime: str | None,
    ) -> uuid.UUID:
        # Pre-write enforcement: file size + per-conversation file count caps
        # (spec §4 step 2). Reject before anything hits disk or DB.
        enforce_upload_size(len(data))

        with db_session() as db:
            conv = db.get(Conversation, conversation_id)
            if conv is None:
                raise ValueError(f"conversation not found: {conversation_id}")
            provider = conv.embedding_provider
            current_count = db.execute(
                select(func.count(File.id)).where(File.conversation_id == conversation_id)
            ).scalar_one()
            enforce_per_conversation_count(current_count=current_count)

        file_id = uuid.uuid4()
        storage_path = save_file(conversation_id, file_id, filename, data)

        # Post-parse enforcement happens inside parse_upload (PDF pages,
        # tabular rows). If parsing or a cap raises, roll back the file on
        # disk so we don't leak orphaned uploads.
        try:
            parsed = parse_upload(storage_path, filename=filename, mime=mime)
        except ValueError:
            Path(storage_path).unlink(missing_ok=True)
            raise

        with db_session() as db:
            row = File(
                id=file_id,
                conversation_id=conversation_id,
                filename=filename,
                mime=mime,
                size_bytes=len(data),
                storage_path=storage_path,
                schema_hint=parsed.get("schema"),
            )
            db.add(row)
            db.flush()

            if parsed["kind"] == "document":
                chunks = list(chunk_pages(parsed["pages"]))
                if chunks:
                    embeddings = embed_texts(
                        provider=provider,
                        texts=[c["text"] for c in chunks],
                    )
                    insert_chunks(
                        db,
                        file_id=file_id,
                        provider=provider,
                        chunks=chunks,
                        embeddings=embeddings,
                    )
        return file_id
```

- [ ] **Step 3: Run — expect pass**

Run: `pytest tests/integration/test_upload_flow.py -v`
Expected: 1 passed (needs running Postgres + valid `OPENAI_API_KEY` for embedding on doc paths; this test uses CSV so it doesn't hit OpenAI).

- [ ] **Step 4: Commit**

```bash
git add src/deep_agent/service/ tests/integration/test_upload_flow.py
git commit -m "feat(service): AgentService.attach_file with parse + embed"
```

---

## Task 28: PostgresSaver + `run_turn` (sync, no streaming) with title auto-generation

After a successful first assistant turn, `run_turn` opportunistically generates
a 6-word title via a cheap LLM call (spec §5). Failures are swallowed and
retried on subsequent turns while `title IS NULL AND title_edited_at IS NULL`.

**Files:**
- Modify: `src/deep_agent/service/agent_service.py`
- Test: `tests/integration/test_csv_turn.py`

- [ ] **Step 1: Write failing integration test (uses FakeE2BSandbox via DI)**

```python
# tests/integration/test_csv_turn.py
import uuid
import pytest
from pathlib import Path
from deep_agent.auth.users import create_user
from deep_agent.db.session import db_session
from deep_agent.db.models import Conversation, Message
from deep_agent.service.agent_service import AgentService
from deep_agent.sandbox.fake import FakeE2BSandbox

FIX = Path(__file__).parent.parent / "fixtures"

@pytest.mark.skipif("not __import__('os').environ.get('OPENAI_API_KEY')", reason="needs OPENAI_API_KEY")
def test_csv_turn_records_assistant_message(tmp_path):
    with db_session() as db:
        u = create_user(db, email=f"u-{uuid.uuid4()}@x.com", password="x", display_name=None)
        conv = Conversation(
            user_id=u.id, model_choice="openai:gpt-4o-mini",
            embedding_provider="openai", title="t",
        )
        db.add(conv); db.flush()
        conv_id = conv.id

    svc = AgentService(sandbox_factory=lambda: FakeE2BSandbox(tmp_path / "sb"))
    svc.attach_file(conversation_id=conv_id, filename="sales.csv",
                    data=(FIX / "sales.csv").read_bytes(), mime="text/csv")

    result = svc.run_turn(conversation_id=conv_id, user_message="What's the total revenue?",
                          model_choice="openai:gpt-4o-mini")

    assert result["assistant"]
    with db_session() as db:
        msgs = db.query(Message).filter_by(conversation_id=conv_id).order_by(Message.created_at).all()
        assert msgs[-1].role == "assistant"
```

- [ ] **Step 2: Implement**

```python
# add to src/deep_agent/service/agent_service.py
import time
import uuid
from pathlib import Path
from typing import Callable
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import Connection
from deep_agent.config import get_settings
from deep_agent.db.session import db_session
from deep_agent.db.models import Message, File, Conversation
from deep_agent.storage.files import file_path
from deep_agent.tools.files import VirtualFS
from deep_agent.tools.run_python import LazySandboxHandle
from deep_agent.sandbox.base import SandboxProtocol
from deep_agent.llm.factory import resolve_model
from deep_agent.agents.graph import build_agent


def _default_sandbox_factory() -> SandboxProtocol:
    from deep_agent.sandbox.e2b import E2BSandbox
    return E2BSandbox()


class AgentService:
    def __init__(self, *, sandbox_factory: Callable[[], SandboxProtocol] | None = None):
        self._sandbox_factory = sandbox_factory or _default_sandbox_factory
        self._checkpointer: PostgresSaver | None = None
        self._checkpoint_conn: Connection | None = None

    def _get_checkpointer(self) -> PostgresSaver:
        if self._checkpointer is None:
            self._checkpoint_conn = Connection.connect(get_settings().database_url.replace("+psycopg", ""), autocommit=True)
            self._checkpointer = PostgresSaver(self._checkpoint_conn)
            self._checkpointer.setup()
        return self._checkpointer

    # ... attach_file from Task 27 ...

    def _prepare_workspace(self, conversation_id: uuid.UUID) -> tuple[VirtualFS, list[tuple[str, str]]]:
        """Returns (vfs, [(local_path, sandbox_path), ...]) of files to upload on first run_python."""
        files_dir = Path(get_settings().files_dir) / str(conversation_id)
        files_dir.mkdir(parents=True, exist_ok=True)
        scratch = Path(get_settings().files_dir) / str(conversation_id) / "_scratch"
        vfs = VirtualFS(files_root=files_dir, scratch_root=scratch)

        uploads: list[tuple[str, str]] = []
        with db_session() as db:
            files = db.query(File).filter_by(conversation_id=conversation_id).all()
            for f in files:
                uploads.append((f.storage_path, f"/data/{f.filename}"))
        return vfs, uploads

    def run_turn(self, *, conversation_id: uuid.UUID, user_message: str, model_choice: str) -> dict:
        start = time.time()
        s = get_settings()

        # Persist + validate model_choice. Raises CrossProviderLocked if this
        # turn would cross providers and the conversation already has chunks.
        from deep_agent.db.crud import update_conversation_model_choice
        with db_session() as db:
            update_conversation_model_choice(
                db, conversation_id=conversation_id, new_model_choice=model_choice,
            )

        vfs, uploads = self._prepare_workspace(conversation_id)

        def factory() -> SandboxProtocol:
            sb = self._sandbox_factory()
            for local, sbpath in uploads:
                sb.upload(local, sbpath)
            return sb

        handle = LazySandboxHandle(factory)
        llm = resolve_model(model_choice)
        agent, spawn_ctrl = build_agent(
            llm=llm, vfs=vfs, sandbox_handle=handle,
            conversation_id=conversation_id, max_spawns=s.max_spawns_per_turn,
        )

        checkpointer = self._get_checkpointer()
        config = {"configurable": {"thread_id": str(conversation_id)}}

        with db_session() as db:
            db.add(Message(conversation_id=conversation_id, role="user", content=user_message))

        try:
            result = agent.invoke(
                {"messages": [{"role": "user", "content": user_message}]},
                config={**config, "checkpointer": checkpointer, "recursion_limit": 50},
            )
        finally:
            handle.close()

        assistant = result["messages"][-1].content if result.get("messages") else ""
        trace = {"spawn_history": spawn_ctrl.history, "spawn_count": spawn_ctrl.count}

        with db_session() as db:
            db.add(Message(
                conversation_id=conversation_id, role="assistant",
                content=assistant, trace_json=trace,
            ))

        # Opportunistic title auto-generation (spec §5). Never fails the turn.
        self._maybe_generate_title(
            conversation_id=conversation_id,
            llm=llm,
            user_message=user_message,
            assistant_message=assistant,
        )

        return {"assistant": assistant, "trace": trace, "duration_ms": int((time.time() - start) * 1000)}

    def _maybe_generate_title(
        self, *, conversation_id: uuid.UUID, llm, user_message: str, assistant_message: str,
    ) -> None:
        """Generate a 6-word title for the conversation if missing and not user-edited.

        Idempotent and best-effort:
        - Skips if title IS NOT NULL or title_edited_at IS NOT NULL.
        - Swallows LLM errors (rate limit, timeout, garbage output); next turn retries.
        - Trims to 60 chars and strips wrapping quotes / trailing punctuation.
        """
        from langchain_core.messages import HumanMessage
        from deep_agent.observability.logs import emit

        with db_session() as db:
            conv = db.get(Conversation, conversation_id)
            if conv is None:
                return
            if conv.title is not None or conv.title_edited_at is not None:
                return

        prompt = (
            "Summarize this exchange in <=6 words. No quotes. No trailing punctuation.\n\n"
            f"USER: {user_message[:500]}\n\n"
            f"ASSISTANT: {assistant_message[:500]}"
        )
        try:
            resp = llm.invoke([HumanMessage(content=prompt)])
            raw = getattr(resp, "content", "") or ""
        except Exception as e:  # noqa: BLE001 — best-effort path
            emit("title.generation_failed", conversation_id=str(conversation_id), error=str(e))
            return

        cleaned = raw.strip().strip('"\'').rstrip(".!?,;: ").strip()[:60]
        if not cleaned:
            return

        with db_session() as db:
            conv = db.get(Conversation, conversation_id)
            # Re-check inside the transaction: the user might have set a title
            # between the earlier read and now.
            if conv is None or conv.title is not None or conv.title_edited_at is not None:
                return
            conv.title = cleaned
            db.flush()
```

- [ ] **Step 3: Run — expect pass (skipped without API key)**

Run: `pytest tests/integration/test_csv_turn.py -v`
Expected: skip (no OPENAI_API_KEY in CI) or pass (locally with key).

- [ ] **Step 4: Commit**

```bash
git add src/deep_agent/service/agent_service.py tests/integration/test_csv_turn.py
git commit -m "feat(service): run_turn with PostgresSaver + sandbox DI"
```

---

## Task 29: Streaming events

**Files:**
- Modify: `src/deep_agent/service/agent_service.py`

- [ ] **Step 1: Add `astream_turn`**

Append to `AgentService`:

```python
async def astream_turn(self, *, conversation_id: uuid.UUID, user_message: str, model_choice: str):
    """Async-generator: yields events for the UI.

    Events:
      {"type": "token", "text": "..."}                  # assistant token
      {"type": "tool_start", "name": "...", "args": {}}
      {"type": "tool_end",   "name": "...", "output": ...}
      {"type": "final",      "content": "...", "trace": {...}}
    """
    s = get_settings()
    vfs, uploads = self._prepare_workspace(conversation_id)

    def factory():
        sb = self._sandbox_factory()
        for local, sbpath in uploads:
            sb.upload(local, sbpath)
        return sb

    handle = LazySandboxHandle(factory)
    llm = resolve_model(model_choice)
    agent, spawn_ctrl = build_agent(
        llm=llm, vfs=vfs, sandbox_handle=handle,
        conversation_id=conversation_id, max_spawns=s.max_spawns_per_turn,
    )

    checkpointer = self._get_checkpointer()
    config = {"configurable": {"thread_id": str(conversation_id)}, "checkpointer": checkpointer, "recursion_limit": 50}

    with db_session() as db:
        db.add(Message(conversation_id=conversation_id, role="user", content=user_message))

    final_text = ""
    try:
        async for event in agent.astream_events(
            {"messages": [{"role": "user", "content": user_message}]},
            config=config, version="v2",
        ):
            kind = event.get("event")
            if kind == "on_chat_model_stream":
                chunk = event["data"].get("chunk")
                if chunk and getattr(chunk, "content", None):
                    final_text += chunk.content
                    yield {"type": "token", "text": chunk.content}
            elif kind == "on_tool_start":
                yield {"type": "tool_start", "name": event.get("name"), "args": event.get("data", {}).get("input")}
            elif kind == "on_tool_end":
                yield {"type": "tool_end", "name": event.get("name"), "output": event.get("data", {}).get("output")}
    finally:
        handle.close()

    trace = {"spawn_history": spawn_ctrl.history, "spawn_count": spawn_ctrl.count}
    with db_session() as db:
        db.add(Message(conversation_id=conversation_id, role="assistant", content=final_text, trace_json=trace))
    yield {"type": "final", "content": final_text, "trace": trace}
```

- [ ] **Step 2: Commit**

```bash
git add src/deep_agent/service/agent_service.py
git commit -m "feat(service): astream_turn for token + tool event stream"
```

---

## Task 30: Turn metrics persistence (with error_class enum)

**Files:**
- Create: `src/deep_agent/service/metrics.py`
- Modify: `src/deep_agent/service/agent_service.py`
- Test: `tests/unit/test_metrics.py`

The `error_class` column is stored as text in the DB but validated by a Python
`Enum` at write time (spec §6 taxonomy). This keeps the type narrow without
incurring a Postgres ENUM migration.

- [ ] **Step 1: Write failing test**

```python
# tests/unit/test_metrics.py
import pytest
from deep_agent.service.metrics import ErrorClass, _validate_error_class

def test_error_class_enum_values():
    expected = {
        "llm_rate_limit", "llm_timeout", "llm_other",
        "e2b_timeout", "e2b_exec_error",
        "parse_error", "spawn_budget_exhausted", "unknown",
    }
    assert {e.value for e in ErrorClass} == expected

def test_validate_accepts_enum_and_string():
    assert _validate_error_class(None) is None
    assert _validate_error_class(ErrorClass.LLM_TIMEOUT) == "llm_timeout"
    assert _validate_error_class("e2b_timeout") == "e2b_timeout"

def test_validate_rejects_unknown_string():
    with pytest.raises(ValueError):
        _validate_error_class("not_a_class")
```

- [ ] **Step 2: Implement metrics helper**

```python
# src/deep_agent/service/metrics.py
from __future__ import annotations
import uuid
from enum import Enum
from deep_agent.db.session import db_session
from deep_agent.db.models import TurnMetric


class ErrorClass(str, Enum):
    """Pinned taxonomy for turn_metrics.error_class (spec §6)."""
    LLM_RATE_LIMIT = "llm_rate_limit"
    LLM_TIMEOUT = "llm_timeout"
    LLM_OTHER = "llm_other"
    E2B_TIMEOUT = "e2b_timeout"
    E2B_EXEC_ERROR = "e2b_exec_error"
    PARSE_ERROR = "parse_error"
    SPAWN_BUDGET_EXHAUSTED = "spawn_budget_exhausted"
    UNKNOWN = "unknown"


def _validate_error_class(value: ErrorClass | str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, ErrorClass):
        return value.value
    # Will raise ValueError if `value` isn't a valid enum member.
    return ErrorClass(value).value


def record_turn(
    *, conversation_id: uuid.UUID, model_choice: str, duration_ms: int,
    spawn_count: int, sub_agent_dispatches: int,
    tokens_in: int | None = None, tokens_out: int | None = None,
    e2b_seconds: float | None = None,
    error_class: ErrorClass | str | None = None,
) -> uuid.UUID:
    turn_id = uuid.uuid4()
    ec_text = _validate_error_class(error_class)
    with db_session() as db:
        db.add(TurnMetric(
            turn_id=turn_id, conversation_id=conversation_id,
            model_choice=model_choice, duration_ms=duration_ms,
            spawn_count=spawn_count, sub_agent_dispatches=sub_agent_dispatches,
            tokens_in=tokens_in, tokens_out=tokens_out,
            e2b_seconds=e2b_seconds, error_class=ec_text,
        ))
    return turn_id
```

- [ ] **Step 3: Run — expect pass**

Run: `pytest tests/unit/test_metrics.py -v`
Expected: 3 passed.

- [ ] **Step 4: Wire into `run_turn` and `astream_turn`**

Replace the success-only metric write with a try/except that classifies the
error before re-raising. Pattern for both methods:

```python
from deep_agent.service.metrics import record_turn, ErrorClass

start = time.time()
err: ErrorClass | None = None
try:
    # ... existing body that builds the agent and invokes/streams it ...
except TimeoutError as e:
    err = ErrorClass.LLM_TIMEOUT if "llm" in str(e).lower() else ErrorClass.E2B_TIMEOUT
    raise
except Exception:
    err = ErrorClass.UNKNOWN
    raise
finally:
    record_turn(
        conversation_id=conversation_id, model_choice=model_choice,
        duration_ms=int((time.time() - start) * 1000),
        spawn_count=spawn_ctrl.count if 'spawn_ctrl' in locals() else 0,
        sub_agent_dispatches=trace.get("sub_agent_dispatches", 0) if 'trace' in locals() else 0,
        error_class=err,
    )
```

Specific exception types from langchain/openai/google/e2b should be mapped to
the appropriate enum member as they're encountered during implementation. The
catch-all `Exception → UNKNOWN` is the safety net; a spike in `unknown` rows is
the signal to extend the taxonomy.

- [ ] **Step 5: Commit**

```bash
git add src/deep_agent/service/metrics.py src/deep_agent/service/agent_service.py \
        tests/unit/test_metrics.py
git commit -m "feat(service): turn_metrics with pinned error_class enum"
```

---

## Task 31: Langfuse callback handler

**Files:**
- Create: `src/deep_agent/observability/__init__.py`
- Create: `src/deep_agent/observability/langfuse.py`
- Modify: `src/deep_agent/service/agent_service.py`

- [ ] **Step 1: Implement handler factory**

```python
# src/deep_agent/observability/__init__.py
```

```python
# src/deep_agent/observability/langfuse.py
from __future__ import annotations
import uuid
from langfuse.callback import CallbackHandler
from deep_agent.config import get_settings


def langfuse_handler(*, user_id: uuid.UUID | None, conversation_id: uuid.UUID, turn_id: uuid.UUID, model_choice: str) -> CallbackHandler | None:
    s = get_settings()
    if not s.langfuse_public_key or not s.langfuse_secret_key:
        return None
    return CallbackHandler(
        public_key=s.langfuse_public_key,
        secret_key=s.langfuse_secret_key,
        host=s.langfuse_host,
        user_id=str(user_id) if user_id else None,
        session_id=str(conversation_id),
        trace_name=f"turn-{turn_id}",
        metadata={
            "conversation_id": str(conversation_id),
            "turn_id": str(turn_id),
            "model_choice": model_choice,
        },
    )
```

- [ ] **Step 2: Wire into `run_turn` / `astream_turn`**

Before `agent.invoke(...)` / `agent.astream_events(...)`, generate `turn_id` and add the callback:

```python
turn_id = uuid.uuid4()
cb = langfuse_handler(user_id=None, conversation_id=conversation_id, turn_id=turn_id, model_choice=model_choice)
config_with_cb = {**config, "callbacks": [cb] if cb else []}
```

Pass `config_with_cb` instead of `config`. Pass `turn_id` to `record_turn`.

- [ ] **Step 3: Commit**

```bash
git add src/deep_agent/observability/ src/deep_agent/service/agent_service.py
git commit -m "feat(observability): Langfuse callback per turn"
```

---

## Task 32: Structured logs

**Files:**
- Create: `src/deep_agent/observability/logs.py`

- [ ] **Step 1: Implement**

```python
# src/deep_agent/observability/logs.py
import json
import sys
import time
import uuid
from contextlib import contextmanager


def emit(event: str, **fields) -> None:
    payload = {"ts": time.time(), "event": event, **fields}
    # JSON-serialize, coercing UUIDs and other oddities
    print(json.dumps(payload, default=str), file=sys.stdout, flush=True)


@contextmanager
def timed(event: str, **fields):
    start = time.time()
    emit(f"{event}.start", **fields)
    try:
        yield
        emit(f"{event}.end", duration_ms=int((time.time() - start) * 1000), **fields)
    except Exception as e:
        emit(f"{event}.error", duration_ms=int((time.time() - start) * 1000), error=str(e), **fields)
        raise
```

Call `emit("turn.start", conversation_id=...)` and `emit("turn.end", ...)` from `run_turn`/`astream_turn`. Call from `spawn_specialist` wrapper too.

- [ ] **Step 2: Commit**

```bash
git add src/deep_agent/observability/logs.py
git commit -m "feat(observability): structured JSON logs"
```

---

## Task 33: Streamlit auth/login with signed-cookie persistence

Spec §6 says: bcrypt verify → sign a session token containing `user_id` + expiry → store in `st.session_state` AND in a signed cookie so reloads don't log the user out. We use HMAC-SHA256 over the `SESSION_SECRET` (no new dep) for token signing and `streamlit-cookies-controller` for cookie I/O.

**Files:**
- Create: `src/deep_agent/auth/session.py` (token sign/verify)
- Create: `src/deep_agent/ui/__init__.py`
- Create: `src/deep_agent/ui/auth.py` (login gate + cookie wiring)
- Test: `tests/unit/test_auth_session.py`

- [ ] **Step 1: Write failing test for token helpers**

```python
# tests/unit/test_auth_session.py
import time
import pytest
from deep_agent.auth.session import make_token, verify_token

def test_round_trip(monkeypatch):
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    # reset cached settings
    import deep_agent.config as cfg; cfg._settings = None
    tok = make_token(user_id="00000000-0000-0000-0000-000000000001", expires_in_seconds=60)
    assert verify_token(tok) == "00000000-0000-0000-0000-000000000001"

def test_tampered_token_rejected(monkeypatch):
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    import deep_agent.config as cfg; cfg._settings = None
    tok = make_token(user_id="u", expires_in_seconds=60)
    body, sig = tok.split(".", 1)
    bad = body + "X." + sig
    assert verify_token(bad) is None

def test_expired_token_rejected(monkeypatch):
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    import deep_agent.config as cfg; cfg._settings = None
    tok = make_token(user_id="u", expires_in_seconds=-1)
    assert verify_token(tok) is None
```

- [ ] **Step 2: Implement token helpers**

```python
# src/deep_agent/auth/session.py
from __future__ import annotations
import base64
import hashlib
import hmac
import json
import time
from deep_agent.config import get_settings


def _b64encode(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _b64decode(s: str) -> bytes:
    padded = s + "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(padded.encode())


def make_token(*, user_id: str, expires_in_seconds: int | None = None) -> str:
    s = get_settings()
    ttl = expires_in_seconds if expires_in_seconds is not None else s.session_cookie_expiry_days * 24 * 3600
    payload = {"user_id": user_id, "exp": int(time.time()) + ttl}
    body = _b64encode(json.dumps(payload, separators=(",", ":")).encode())
    sig = hmac.new(s.session_secret.encode(), body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def verify_token(token: str) -> str | None:
    """Return the user_id if the token is valid (signed correctly + not expired), else None."""
    s = get_settings()
    try:
        body, sig = token.split(".", 1)
    except ValueError:
        return None
    expected = hmac.new(s.session_secret.encode(), body.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        payload = json.loads(_b64decode(body))
    except (ValueError, json.JSONDecodeError):
        return None
    if int(payload.get("exp", 0)) < int(time.time()):
        return None
    return payload.get("user_id")
```

- [ ] **Step 3: Run — expect pass**

Run: `pytest tests/unit/test_auth_session.py -v`
Expected: 3 passed.

- [ ] **Step 4: Implement login gate with cookie persistence**

```python
# src/deep_agent/ui/__init__.py
```

```python
# src/deep_agent/ui/auth.py
from __future__ import annotations
import uuid
import streamlit as st
from streamlit_cookies_controller import CookieController
from deep_agent.config import get_settings
from deep_agent.db.session import db_session
from deep_agent.db.models import User
from deep_agent.auth.users import verify_user
from deep_agent.auth.session import make_token, verify_token


def _cookies() -> CookieController:
    # CookieController must be instantiated per-render; it reads from headers.
    return CookieController()


def _load_user_from_cookie() -> dict | None:
    cookie_name = get_settings().session_cookie_name
    token = _cookies().get(cookie_name)
    if not token:
        return None
    user_id = verify_token(token)
    if user_id is None:
        return None
    with db_session() as db:
        user = db.get(User, uuid.UUID(user_id))
        if user is None:
            return None
        return {"id": str(user.id), "email": user.email, "name": user.display_name or user.email}


def _set_cookie(user_id: str) -> None:
    s = get_settings()
    token = make_token(user_id=user_id)
    _cookies().set(
        s.session_cookie_name,
        token,
        max_age=s.session_cookie_expiry_days * 24 * 3600,
        same_site="strict",
        secure=False,  # set to True behind HTTPS
    )


def _clear_cookie() -> None:
    _cookies().remove(get_settings().session_cookie_name)


def sign_out() -> None:
    """Call from sidebar 'Sign out' button."""
    _clear_cookie()
    st.session_state.clear()
    st.rerun()


def require_login() -> dict:
    """Renders login form if not authenticated. Returns {'id', 'email', 'name'} on success.

    Source of truth on each render:
      1. st.session_state['user'] (in-memory, fast path)
      2. Signed cookie (survives reloads)
      3. Login form
    """
    if "user" in st.session_state and st.session_state["user"]:
        return st.session_state["user"]

    cookie_user = _load_user_from_cookie()
    if cookie_user is not None:
        st.session_state["user"] = cookie_user
        return cookie_user

    st.title("Deep Agent — Sign in")
    with st.form("login"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        with db_session() as db:
            user = verify_user(db, email.strip(), password)
            if user is None:
                st.error("Invalid email or password.")
                st.stop()
            user_dict = {
                "id": str(user.id), "email": user.email, "name": user.display_name or user.email,
            }
            st.session_state["user"] = user_dict
            _set_cookie(user_dict["id"])
            st.rerun()
    st.stop()
```

> The sidebar's "Sign out" button (Task 34) should call `sign_out()` instead of `st.session_state.clear(); st.rerun()`. Update Task 34 accordingly during implementation if not already pulled in.

- [ ] **Step 5: Commit**

```bash
git add src/deep_agent/auth/session.py src/deep_agent/ui/__init__.py \
        src/deep_agent/ui/auth.py tests/unit/test_auth_session.py
git commit -m "feat(ui,auth): login gate with HMAC-signed session cookie"
```

---

## Task 34: Sidebar — conversation list, model picker, new chat

**Files:**
- Create: `src/deep_agent/ui/sidebar.py`

- [ ] **Step 1: Implement**

```python
# src/deep_agent/ui/sidebar.py
import uuid
import streamlit as st
from sqlalchemy import select, desc
from deep_agent.db.session import db_session
from deep_agent.db.models import Conversation
from deep_agent.db.crud import has_document_chunks
from deep_agent.ui.auth import sign_out

MODELS = [
    "openai:gpt-4o",
    "openai:gpt-4o-mini",
    "gemini:gemini-1.5-pro",
    "gemini:gemini-1.5-flash",
]


def _models_for_conv(conv: Conversation | None) -> list[str]:
    """Filter MODELS by the active conversation's cross-provider lock state.

    No active conv → all models. Active conv with chunks → only models matching
    its embedding_provider. Active conv without chunks → all models (spec §5
    allows cross-provider switch in that state).
    """
    if conv is None:
        return MODELS
    with db_session() as db:
        if not has_document_chunks(db, conversation_id=conv.id):
            return MODELS
    return [m for m in MODELS if m.startswith(f"{conv.embedding_provider}:")]


def render_sidebar(user: dict) -> uuid.UUID | None:
    """Returns the selected conversation_id (creates new on first render)."""
    st.sidebar.markdown(f"**{user['name']}**")
    if st.sidebar.button("Sign out"):
        sign_out()  # clears session_state AND signed cookie, then reruns

    if "active_conv" not in st.session_state:
        st.session_state["active_conv"] = None

    if st.sidebar.button("➕ New chat", use_container_width=True):
        model = st.session_state.get("model_choice", MODELS[1])
        # embedding_provider is locked at create from model_choice; see spec §5.
        embedding_provider = model.split(":", 1)[0]  # 'openai' | 'gemini'
        with db_session() as db:
            conv = Conversation(
                user_id=uuid.UUID(user["id"]),
                title=None,  # auto-generated after first assistant turn (spec §5)
                model_choice=model,
                embedding_provider=embedding_provider,
            )
            db.add(conv); db.flush()
            st.session_state["active_conv"] = str(conv.id)
        st.rerun()

    st.sidebar.divider()

    # Resolve active conv to determine available models under the lock.
    active_uuid = uuid.UUID(st.session_state["active_conv"]) if st.session_state.get("active_conv") else None
    active_conv: Conversation | None = None
    if active_uuid is not None:
        with db_session() as db:
            active_conv = db.get(Conversation, active_uuid)
    available = _models_for_conv(active_conv)

    # Default the picker to the conv's persisted model_choice, falling back to
    # session state, falling back to a sane default. Clamp to `available`.
    default = (
        (active_conv.model_choice if active_conv else None)
        or st.session_state.get("model_choice")
        or MODELS[1]
    )
    if default not in available:
        default = available[0]
    model_choice = st.sidebar.selectbox("Model", available, index=available.index(default))
    if active_conv and len(available) < len(MODELS):
        st.sidebar.caption("🔒 Provider locked: this conversation has embedded documents.")
    st.session_state["model_choice"] = model_choice

    st.sidebar.divider()
    st.sidebar.markdown("**Conversations**")
    with db_session() as db:
        rows = db.execute(
            select(Conversation)
            .where(Conversation.user_id == uuid.UUID(user["id"]), Conversation.archived_at.is_(None))
            .order_by(desc(Conversation.updated_at))
            .limit(50)
        ).scalars().all()

        for c in rows:
            if st.sidebar.button(c.title or "(untitled)", key=f"conv-{c.id}", use_container_width=True):
                st.session_state["active_conv"] = str(c.id)
                st.rerun()

    active = st.session_state.get("active_conv")
    return uuid.UUID(active) if active else None
```

- [ ] **Step 2: Commit**

```bash
git add src/deep_agent/ui/sidebar.py
git commit -m "feat(ui): sidebar with conversations + model picker"
```

---

## Task 35: Chat UI — render history, accept input, stream events, render charts

**Files:**
- Create: `src/deep_agent/ui/chat.py`

- [ ] **Step 1: Implement**

```python
# src/deep_agent/ui/chat.py
import asyncio
import uuid
from pathlib import Path
import streamlit as st
from sqlalchemy import select
from deep_agent.db.session import db_session
from deep_agent.db.models import Message, File, Conversation
from deep_agent.service.agent_service import AgentService
from deep_agent.storage.files import save_file
from deep_agent.config import get_settings

_svc: AgentService | None = None


def _service() -> AgentService:
    global _svc
    if _svc is None:
        _svc = AgentService()
    return _svc


def _render_history(conv_id: uuid.UUID):
    with db_session() as db:
        msgs = db.execute(
            select(Message).where(Message.conversation_id == conv_id).order_by(Message.created_at)
        ).scalars().all()
    for m in msgs:
        with st.chat_message(m.role):
            st.markdown(m.content)
            if m.trace_json:
                with st.expander("Trace"):
                    st.json(m.trace_json)


def _render_uploads(conv_id: uuid.UUID):
    uploaded = st.file_uploader("Attach files", accept_multiple_files=True,
                                type=["csv", "tsv", "xlsx", "xls", "json", "pdf", "docx", "txt", "md"])
    if uploaded:
        svc = _service()
        for f in uploaded:
            with st.spinner(f"Attaching {f.name}..."):
                svc.attach_file(conversation_id=conv_id, filename=f.name, data=f.read(), mime=f.type)
        st.success(f"Attached {len(uploaded)} file(s).")


def _render_outputs_from_scratch(conv_id: uuid.UUID):
    scratch = Path(get_settings().files_dir) / str(conv_id) / "_scratch"
    if not scratch.exists():
        return
    for p in sorted(scratch.glob("*.png")):
        st.image(str(p), caption=p.name)


def render_chat(conv_id: uuid.UUID, model_choice: str):
    _render_uploads(conv_id)
    _render_history(conv_id)
    _render_outputs_from_scratch(conv_id)

    user_input = st.chat_input("Ask the analyst...")
    if not user_input:
        return

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        tool_panel = st.expander("Tools / sub-agents")
        text = ""

        async def run():
            nonlocal text
            async for event in _service().astream_turn(
                conversation_id=conv_id, user_message=user_input, model_choice=model_choice,
            ):
                if event["type"] == "token":
                    text += event["text"]
                    placeholder.markdown(text)
                elif event["type"] in ("tool_start", "tool_end"):
                    with tool_panel:
                        st.write(event)
                elif event["type"] == "final":
                    placeholder.markdown(event["content"])

        asyncio.run(run())

        # Auto-title from first user message
        with db_session() as db:
            conv = db.get(Conversation, conv_id)
            if conv and (conv.title in (None, "", "New chat")):
                conv.title = user_input[:60]

    _render_outputs_from_scratch(conv_id)
```

- [ ] **Step 2: Commit**

```bash
git add src/deep_agent/ui/chat.py
git commit -m "feat(ui): chat with streaming, uploads, trace, charts"
```

---

## Task 36: Streamlit `app.py` entry

**Files:**
- Create: `src/deep_agent/ui/app.py`

- [ ] **Step 1: Implement**

```python
# src/deep_agent/ui/app.py
import streamlit as st
from deep_agent.ui.auth import require_login
from deep_agent.ui.sidebar import render_sidebar
from deep_agent.ui.chat import render_chat


def main():
    st.set_page_config(page_title="Deep Agent Analyst", layout="wide")
    user = require_login()
    conv_id = render_sidebar(user)
    if conv_id is None:
        st.info("Click **New chat** in the sidebar to start.")
        return
    model_choice = st.session_state.get("model_choice", "openai:gpt-4o-mini")
    render_chat(conv_id, model_choice)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke test the app**

Run: `streamlit run src/deep_agent/ui/app.py`
Expected: login page loads in browser. Sign in with the user from Task 8. Sidebar appears. Create a new chat, see empty chat view.

- [ ] **Step 3: Commit**

```bash
git add src/deep_agent/ui/app.py
git commit -m "feat(ui): streamlit app entry"
```

---

## Task 37: Integration test — PDF turn

**Files:**
- Create: `tests/integration/test_pdf_turn.py`

- [ ] **Step 1: Write test**

```python
# tests/integration/test_pdf_turn.py
import uuid
import pytest
from pathlib import Path
from deep_agent.auth.users import create_user
from deep_agent.db.session import db_session
from deep_agent.db.models import Conversation
from deep_agent.service.agent_service import AgentService
from deep_agent.sandbox.fake import FakeE2BSandbox

FIX = Path(__file__).parent.parent / "fixtures"


@pytest.mark.skipif("not __import__('os').environ.get('OPENAI_API_KEY')", reason="needs OPENAI_API_KEY")
def test_pdf_turn_search_chunks(tmp_path):
    with db_session() as db:
        u = create_user(db, email=f"u-{uuid.uuid4()}@x.com", password="x", display_name=None)
        conv = Conversation(
            user_id=u.id, model_choice="openai:gpt-4o-mini",
            embedding_provider="openai", title="t",
        )
        db.add(conv); db.flush()
        conv_id = conv.id

    svc = AgentService(sandbox_factory=lambda: FakeE2BSandbox(tmp_path / "sb"))
    svc.attach_file(conversation_id=conv_id, filename="sample.pdf",
                    data=(FIX / "sample.pdf").read_bytes(), mime="application/pdf")

    out = svc.run_turn(conversation_id=conv_id,
                      user_message="What does the document say in two words?",
                      model_choice="openai:gpt-4o-mini")
    assert out["assistant"]
```

- [ ] **Step 2: Run**

Run: `pytest tests/integration/test_pdf_turn.py -v`
Expected: skip or pass.

- [ ] **Step 3: Commit**

```bash
git add tests/integration/test_pdf_turn.py
git commit -m "test(integration): PDF turn end-to-end"
```

---

## Task 38: Integration test — dynamic spawn flow

**Files:**
- Create: `tests/integration/test_spawn_flow.py`

- [ ] **Step 1: Write test**

```python
# tests/integration/test_spawn_flow.py
import uuid
import pytest
from deep_agent.auth.users import create_user
from deep_agent.db.session import db_session
from deep_agent.db.models import Conversation, Message
from deep_agent.service.agent_service import AgentService
from deep_agent.sandbox.fake import FakeE2BSandbox


@pytest.mark.skipif("not __import__('os').environ.get('OPENAI_API_KEY')", reason="needs OPENAI_API_KEY")
def test_spawn_actually_runs_and_returns_an_answer(tmp_path):
    with db_session() as db:
        u = create_user(db, email=f"u-{uuid.uuid4()}@x.com", password="x", display_name=None)
        conv = Conversation(
            user_id=u.id, model_choice="openai:gpt-4o-mini",
            embedding_provider="openai", title="t",
        )
        db.add(conv); db.flush()
        conv_id = conv.id

    svc = AgentService(sandbox_factory=lambda: FakeE2BSandbox(tmp_path / "sb"))
    out = svc.run_turn(
        conversation_id=conv_id,
        user_message=(
            "Use spawn_specialist with role_name='haiku-writer', allowed_tools=[], and a "
            "system_prompt that instructs the specialist to write a haiku about postgres. "
            "Then incorporate its 'answer' into your final response verbatim."
        ),
        model_choice="openai:gpt-4o-mini",
    )

    # The spawn was counted...
    assert out["trace"]["spawn_count"] >= 1
    spawns = out["trace"]["spawns"]
    assert len(spawns) >= 1
    # ...and the spawned react agent actually produced an answer string.
    first_spawn = spawns[0]
    assert first_spawn["role_name"] == "haiku-writer"
    assert first_spawn["allowed_tools"] == []
    assert isinstance(first_spawn["answer"], str) and len(first_spawn["answer"]) > 0

    with db_session() as db:
        last = db.query(Message).filter_by(conversation_id=conv_id, role="assistant").order_by(Message.created_at.desc()).first()
        assert last is not None
        assert last.trace_json["spawn_count"] >= 1
```

- [ ] **Step 2: Run**

Run: `pytest tests/integration/test_spawn_flow.py -v`
Expected: skip or pass.

- [ ] **Step 3: Commit**

```bash
git add tests/integration/test_spawn_flow.py
git commit -m "test(integration): spawn_specialist trace recording"
```

---

## Task 39: Integration test — checkpoint resumption

**Files:**
- Create: `tests/integration/test_checkpoint_resume.py`

- [ ] **Step 1: Write test**

```python
# tests/integration/test_checkpoint_resume.py
import uuid
import pytest
from deep_agent.auth.users import create_user
from deep_agent.db.session import db_session
from deep_agent.db.models import Conversation, Message
from deep_agent.service.agent_service import AgentService
from deep_agent.sandbox.fake import FakeE2BSandbox


@pytest.mark.skipif("not __import__('os').environ.get('OPENAI_API_KEY')", reason="needs OPENAI_API_KEY")
def test_second_turn_sees_first(tmp_path):
    with db_session() as db:
        u = create_user(db, email=f"u-{uuid.uuid4()}@x.com", password="x", display_name=None)
        conv = Conversation(
            user_id=u.id, model_choice="openai:gpt-4o-mini",
            embedding_provider="openai", title="t",
        )
        db.add(conv); db.flush()
        conv_id = conv.id

    svc = AgentService(sandbox_factory=lambda: FakeE2BSandbox(tmp_path / "sb"))
    svc.run_turn(conversation_id=conv_id, user_message="My favorite color is teal. Acknowledge.",
                 model_choice="openai:gpt-4o-mini")

    # New service instance — simulating restart
    svc2 = AgentService(sandbox_factory=lambda: FakeE2BSandbox(tmp_path / "sb2"))
    out = svc2.run_turn(conversation_id=conv_id, user_message="What is my favorite color?",
                        model_choice="openai:gpt-4o-mini")
    assert "teal" in out["assistant"].lower()
```

- [ ] **Step 2: Run**

Run: `pytest tests/integration/test_checkpoint_resume.py -v`
Expected: skip or pass.

- [ ] **Step 3: Commit**

```bash
git add tests/integration/test_checkpoint_resume.py
git commit -m "test(integration): checkpoint replay across service restart"
```

---

## Task 40: README — bootstrap + smoke test

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Write final README**

Replace the skeleton with:

```markdown
# Deep Agent Analyst

Multi-agent data analysis system. Streamlit chat UI → LangGraph deepagents planner → specialist sub-agents (document, tabular, report writer) → E2B sandbox for Python. OpenAI or Gemini for inference, user picks per conversation. Per-conversation file scope, invite-only auth, Langfuse Cloud observability.

## Stack
Python 3.11, Streamlit, LangGraph + deepagents, LangChain (OpenAI + Gemini), SQLAlchemy 2 + Alembic, Postgres + pgvector, bcrypt, pypdf, python-docx, pandas, E2B Code Interpreter, Langfuse.

## Bootstrap

```bash
# 1. Configure
cp .env.example .env  # then fill OPENAI_API_KEY, E2B_API_KEY, LANGFUSE_*, etc.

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
- Integration: `pytest tests/integration -v` (needs Postgres up; tests that talk to OpenAI auto-skip without `OPENAI_API_KEY`).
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
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: README bootstrap + smoke test"
```

---

## Self-Review

**Spec coverage:**

| Spec section | Task(s) |
|---|---|
| §1 Goal & Scope: in-scope items | All tasks |
| §2 High-Level Architecture | 1, 3, 27, 36 |
| §3 Agent Team & Planner | 24, 25, 26, 22 |
| §3.5 Skills System | 15, 21, 26 |
| §4 Data Flow — Upload | 9, 10, 11, 12, 13, 14, 27 |
| §4 Data Flow — Chat turn | 26, 28, 29, 35 |
| §4 Data Flow — E2B lazy lifecycle | 18, 19, 20, 28 |
| §5 Persistence Model | 5, 6, 7, 14, 30 |
| §6 Auth | 7, 8, 33 |
| §6 Error handling boundaries | 18 (sandbox), 22 (spawn budget), 27 (upload reject), 28 (LLM errors) |
| §6 Observability — Langfuse | 31 |
| §6 Observability — `turn_metrics` | 30 |
| §6 Observability — structured logs | 32 |
| §7 Testing strategy | 2, 5, 7, 10, 11, 12, 13, 15, 16, 17, 18, 20, 21, 22, 23, 25, 27, 37, 38, 39 |
| §8 Deployment | 1, 3, 40 |

**Placeholder scan:** No TBD / TODO / "implement appropriate" found. The one place I waved at API details is the E2B SDK signature in Task 19 — I added an explicit note pointing the engineer to `help(Sandbox.run_code)` to verify.

**Type consistency check:**
- `SandboxProtocol.run_python(code, timeout=...) -> dict` — matches `FakeE2BSandbox` (Task 18), `E2BSandbox` (Task 19), `LazySandboxHandle` (Task 20). ✓
- `VirtualFS.read_file/list_files/write_file` signatures — used identically in Task 16 tests, Task 26 wiring. ✓
- `core_subagents() -> list[dict]` with keys `name|description|prompt|tools` — defined in Task 25, consumed in Task 26. ✓
- `SpawnController.request(role_name=, system_prompt=, allowed_tools=)` — kwargs match in Task 22 tests and Task 26 wiring. ✓
- `search_chunks(conversation_id=, query=, k=)` kwargs — Task 17 + Task 26. ✓

**One known fragility I'm leaving explicit:** Task 26's `spawn_specialist` records a descriptor but cannot truly instantiate a new sub-agent at runtime under deepagents v0.0.x — sub-agents are baked at graph-build time. Task 38 tests this honest contract (trace shows the spawn happened) rather than overclaiming. This matches the design doc, which notes deepagents API may evolve.

---

## Execution Handoff

**Plan complete and saved to `docs/superpowers/plans/2026-05-14-deep-agent-analyst.md`. Two execution options:**

**1. Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration.

**2. Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints.

**Which approach?**

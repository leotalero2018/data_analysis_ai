# Deep Agent Analyst — Design

**Date:** 2026-05-14
**Status:** Draft (pending user review)
**Owner:** leonardo.talero@kiwicredito.com

---

## 1. Goal & Scope

A multi-agent data analysis system built on LangGraph's `deepagents` framework, fronted by a Streamlit chat UI. Users upload documents (PDF, Word, text) and tabular files (CSV, Excel, JSON), then converse with a planner agent that dispatches specialist sub-agents to read, analyze, and synthesize. Python execution happens in an E2B sandbox; LLM calls go to OpenAI or Gemini (user picks per conversation).

**In scope (v1):**
- Streamlit chat with streaming, conversation history, file uploads.
- DeepAgents planner + core specialists (document, tabular, report writer).
- Dynamic spawning of ad-hoc sub-agents at planner's discretion (guardrailed).
- Per-conversation file scope.
- Email/password auth, invite-only.
- Postgres persistence (app data + LangGraph checkpoints + pgvector for chunks).
- Langfuse Cloud observability.
- On-demand **skills system** for agent how-to knowledge (markdown library + `load_skill` / `list_skills` tools).

**Out of scope (v1):**
- Public signup, SSO.
- Cross-conversation file library.
- Concurrent shared-state sessions.
- External APM beyond Langfuse.
- LLM output quality regression tests.

---

## 2. High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Streamlit App (single process — Option A)                  │
│                                                             │
│  ┌──────────────────┐    ┌─────────────────────────────┐    │
│  │  Chat UI         │    │  Sidebar                    │    │
│  │  - Messages      │◄──►│  - Conversation list        │    │
│  │  - File upload   │    │  - Model picker (OAI/Gem)   │    │
│  │  - Streaming     │    │  - New chat / delete        │    │
│  └────────┬─────────┘    └─────────────────────────────┘    │
│           │                                                 │
│           ▼                                                 │
│  ┌─────────────────────────────────────────────────────┐    │
│  │  AgentService (Python module)                       │    │
│  │  - Builds DeepAgent graph per request               │    │
│  │  - Injects user-chosen LLM (OpenAI / Gemini)        │    │
│  │  - Wires sub-agent registry + tools                 │    │
│  │  - Streams events back to UI                        │    │
│  └────────┬────────────────────────────────────────────┘    │
└───────────┼─────────────────────────────────────────────────┘
            │
   ┌────────┴────────┬──────────────────┬──────────────────┐
   ▼                 ▼                  ▼                  ▼
┌────────┐    ┌──────────────┐   ┌────────────┐   ┌──────────────┐
│Postgres│    │ Local file   │   │  E2B       │   │ LLM APIs     │
│(meta + │    │ store (per-  │   │  sandbox   │   │ OpenAI /     │
│history)│    │ conv files)  │   │  (Python)  │   │ Gemini       │
└────────┘    └──────────────┘   └────────────┘   └──────────────┘
                                                          │
                                                          ▼
                                                  ┌──────────────┐
                                                  │ Langfuse     │
                                                  │ Cloud        │
                                                  │ (traces)     │
                                                  └──────────────┘
```

**Components:**

- **Streamlit App** — UI only. Renders chat, handles upload, manages session, calls `AgentService`.
- **AgentService** — thin Python module that constructs the deepagents graph with the right model, sub-agent registry, and tools, then runs it. The seam that keeps the UI replaceable.
- **Sub-agent registry** — Python dict in `agents.py` mapping role name → `{prompt, tools, model_override}`. Adding a new specialist = adding an entry. The planner uses deepagents' built-in dispatch plus a generic `spawn_specialist(role, prompt)` tool for dynamic ad-hoc agents.
- **Tool layer** — file-reader (PDF, Word, CSV, JSON), E2B code executor, document chunk/search.
- **Persistence** — Postgres for users/conversations/messages/file metadata; LangGraph's `PostgresSaver` for agent checkpoints (same DB); local filesystem (or volume mount) for uploaded raw files keyed by `conversation_id`.
- **Auth** — `streamlit-authenticator` for email/password against the `users` table. Single sign-in form.

---

## 3. Agent Team & Planner Behavior

### Core registered sub-agents (always available, in `agents.py`)

| Agent              | Purpose                                          | Tools                                                                       |
|--------------------|--------------------------------------------------|-----------------------------------------------------------------------------|
| `document_analyst` | PDF/Word/text Q&A, summarization, entity extract | `read_file`, `search_chunks`, `list_files`, `list_skills`, `load_skill`     |
| `tabular_analyst`  | CSV/Excel/JSON analysis via pandas               | `read_file`, `run_python` (E2B), `list_files`, `list_skills`, `load_skill`  |
| `report_writer`    | Synthesizes findings into clean markdown output  | `read_file`, `write_file`, `list_skills`, `load_skill`                      |

The planner also has `list_skills` / `load_skill` so it can apply orchestration-level skills before dispatching.

### Dynamic spawning

The planner has an extra tool:

```
spawn_specialist(role_name: str, system_prompt: str, allowed_tools: list[str]) -> str
```

When the planner sees a task that doesn't match a registered specialist (e.g., "translate this contract clause to Spanish legal terms"), it spawns an ad-hoc sub-agent with a tailored prompt and a chosen subset of the global tool registry. The ad-hoc agent runs in its own context, returns a result, and is discarded.

### Guardrails on dynamic spawning

1. **Tool allowlist** — `allowed_tools` must be drawn from the global registry. Invented tool names → spawn fails with a clear error.
2. **No recursive spawning** — ad-hoc sub-agents cannot themselves call `spawn_specialist`. Only the main planner can.
3. **Depth/count limit** — max **5 spawns per user turn**. After the cap, the planner gets `spawn budget exhausted` and must finish with what it has.
4. **Logging** — every spawn writes role/prompt/tools/result to the `messages.trace_json` column.

### Planner loop (deepagents native)

`plan → write todos to virtual FS → dispatch sub-agents (registered or spawned) → collect results → produce final answer`

The planner uses the user-chosen model; sub-agents inherit it unless we add per-agent overrides later.

---

## 3.5. Skills System

A lightweight, on-demand instruction library mirroring the pattern of Claude Code's skills. Each agent (planner + sub-agents, registered or dynamically spawned) can load focused how-to knowledge into its context only when relevant — keeping system prompts short and making best practices versionable in git.

### Layout

```
skills/
  pandas-analysis.md
  pdf-extraction.md
  chart-design.md
  rag-search.md
  report-structure.md
  ...
```

Each skill is a markdown file with frontmatter:

```markdown
---
name: pandas-analysis
description: Use when answering quantitative questions over a CSV/Excel/JSON file via the run_python tool.
when_to_use: Tabular data is loaded; user asks for aggregates, joins, trends, group-bys, or charts.
---

# Body
Concrete how-to content: idiomatic pandas patterns, plotting conventions,
chart-saving conventions for the E2B /out/ directory, etc.
```

### Tools exposed to agents

```
list_skills() -> list[{name: str, description: str}]
    Returns the registry — agent uses this to discover what's available.
    Cheap; safe to call at the start of any task.

load_skill(name: str) -> str
    Returns the skill's markdown body. Agent reads it and incorporates
    guidance into its next reasoning step.
```

Both tools are added to the global tool registry. Every registered sub-agent gets them by default. The `spawn_specialist` allowlist may include them (and the planner is encouraged to include them for any non-trivial spawn).

### Authoring discipline

- **Skills are how-to knowledge, not project facts.** Project facts go in agent system prompts or retrieved context.
- **One skill per focused topic.** If a skill body exceeds ~300 lines, split it.
- **Frontmatter `description` and `when_to_use` are load-bearing** — agents pick skills by reading these, so they must be specific. "Use when X" beats "general tips."
- **Skills version with the repo.** A PR that changes how we want pandas analysis done is a PR that edits `skills/pandas-analysis.md`, not an agent-code change.

### Initial library (v1, kept deliberately small)

| Skill                | When it loads                                                   |
|----------------------|-----------------------------------------------------------------|
| `pandas-analysis`    | Tabular analyst is about to write pandas code                   |
| `chart-design`       | A turn will produce a plot (matplotlib/plotly conventions)      |
| `pdf-extraction`     | Document analyst hits a PDF with non-trivial layout             |
| `rag-search`         | Document analyst needs to choose between full-read vs. chunks   |
| `report-structure`   | Report writer is assembling final markdown output               |

More skills can be added without code changes — just drop a markdown file in `skills/` and it appears in `list_skills()`.

### Guardrails

1. **Read-only filesystem.** Agents cannot `write_file` into `skills/` — the library is curated by humans via PR.
2. **No remote skill fetching in v1.** Skills are local files. Pulling from a URL or another repo is out of scope (and a supply-chain risk worth deferring).
3. **Logging.** Every `load_skill` call is recorded in `messages.trace_json` so we can see which skills the agents actually use and prune dead ones.

### Why not bake skills into system prompts directly?

We could, but:
- Prompts grow unboundedly as we add knowledge.
- Most prompts are irrelevant to most turns — context is wasted.
- Updating "how to do X" requires editing every prompt that mentioned X.
- Dynamic skills + a tiny base prompt is more token-efficient and more maintainable.

---

## 4. Data Flow

### Upload flow

1. User drops a file in the chat composer. Streamlit captures bytes.
2. `AgentService.attach_file(conversation_id, file)` writes raw bytes to `{FILES_DIR}/{conversation_id}/{file_id}__{filename}` and a row to the `files` table.
3. A lightweight parse step (synchronous on upload, **not** at chat time):
   - **PDF/Word** → extract text + page index → store as a sidecar `.txt` + chunked into `document_chunks` table with embeddings (so `search_chunks` works later).
   - **CSV/Excel/JSON** → no parsing; agent loads directly via pandas in the sandbox.
   - **Sidecar `.meta.json`** per file with type, schema hint (CSV columns + dtypes), row count.
4. UI shows the file as an attached chip on the next message.

### Chat turn flow

1. User submits message. Streamlit calls `AgentService.run_turn(conversation_id, user_message, model_choice)`.
2. AgentService:
   - Loads conversation state via LangGraph `PostgresSaver` (`thread_id = conversation_id`).
   - Resolves LLM (`ChatOpenAI` or `ChatGoogleGenerativeAI`) from `model_choice`.
   - Builds the deepagents graph with registered sub-agents + `spawn_specialist` tool.
   - Mounts attached files into the agent's virtual filesystem as read-only paths `/files/{filename}`.
   - Streams events from `graph.astream(..., stream_mode="messages")`.
3. Each streamed token / tool call / sub-agent dispatch is yielded to Streamlit:
   - Assistant tokens → main chat bubble.
   - Tool calls / sub-agent dispatch → collapsible "Thinking" panels under the bubble.
   - Charts (matplotlib/plotly figures from E2B) → `st.image` / `st.plotly_chart` inline.
4. On final response, the assistant message + full trace (sub-agent calls, tool calls, spawn events) persists to `messages` with a `trace_json` column.

### E2B sandbox lifecycle (per turn, lazy-create)

- Sandbox spins up **only on the first `run_python` call** in a turn; turns that never touch code never create a sandbox.
- Sandbox torn down at turn end.
- Attached files uploaded to sandbox at `/data/`.
- Agent's pandas code reads from `/data/`, writes outputs (charts as PNG, tables as JSON) to `/out/`. AgentService collects `/out/` and surfaces results to the UI.
- **Hard caps:** 60s per code execution, 5 minutes per turn.

### State boundaries

- **Streamlit session state** — current `conversation_id`, transient UI flags. Nothing load-bearing.
- **Postgres** — users, conversations, messages, files, document_chunks, langgraph checkpoints, turn_metrics.
- **Filesystem** — raw uploaded files + extracted text sidecars.
- **E2B sandbox** — ephemeral per turn.

---

## 5. Persistence Model

**Database:** Postgres (one DB, used by both the app and LangGraph's `PostgresSaver`).

```sql
users
  id            uuid pk
  email         text unique not null
  password_hash text not null            -- bcrypt
  display_name  text
  created_at    timestamptz default now()

conversations
  id            uuid pk
  user_id       uuid fk -> users.id
  title         text                     -- auto-generated, editable
  model_choice  text not null            -- 'openai:gpt-4o' | 'gemini:1.5-pro' | ...
  created_at    timestamptz default now()
  updated_at    timestamptz default now()
  archived_at   timestamptz null

messages
  id              uuid pk
  conversation_id uuid fk -> conversations.id
  role            text not null          -- 'user' | 'assistant' | 'system'
  content         text not null
  trace_json      jsonb                  -- sub-agent dispatches, tool calls, spawns
  created_at      timestamptz default now()

files
  id              uuid pk
  conversation_id uuid fk -> conversations.id
  filename        text not null
  mime            text
  size_bytes      bigint
  storage_path    text not null
  schema_hint     jsonb                  -- columns/dtypes/row_count for tabular
  created_at      timestamptz default now()

document_chunks
  id          uuid pk
  file_id     uuid fk -> files.id
  chunk_index int
  text        text not null
  embedding   vector(1536)               -- pgvector; OpenAI text-embedding-3-small
  page        int
  created_at  timestamptz default now()

turn_metrics
  turn_id              uuid pk
  conversation_id      uuid fk -> conversations.id
  model_choice         text not null
  tokens_in            int
  tokens_out           int
  e2b_seconds          numeric
  spawn_count          int
  sub_agent_dispatches int
  duration_ms          int
  error_class          text
  created_at           timestamptz default now()

-- LangGraph PostgresSaver auto-creates:
--   checkpoints, checkpoint_writes, checkpoint_blobs
--   thread_id = conversations.id
```

**Indexes:**
- `messages (conversation_id, created_at)`
- `files (conversation_id)`
- `document_chunks (file_id)` + `ivfflat` on `embedding` for cosine similarity
- `conversations (user_id, updated_at desc)` for sidebar list

**File storage on disk:**

```
${FILES_DIR}/
  {conversation_id}/
    {file_id}__original.pdf
    {file_id}__original.txt        # extracted text sidecar (PDFs/Word)
    {file_id}__original.meta.json  # schema hint for tabular
```

**Deletion behavior:**
- Deleting a conversation cascades: messages, files (DB rows + disk), document_chunks, LangGraph checkpoint row.
- Archive vs. delete: UI offers both. Archive sets `archived_at`; delete is hard.

**Why Postgres (not SQLite):**
- `pgvector` for `document_chunks` similarity search.
- Multi-user concurrency without DB locking pain.
- Production-ready for the team-size deploy.

---

## 6. Auth, Error Handling, Observability

### Auth (light, internal team)

- `streamlit-authenticator` with email/password against the `users` table. Bcrypt hashes.
- **Invite-only** in v1: admin runs `add_user.py` CLI to create accounts. No public registration.
- Session cookie holds `user_id`; every `AgentService` call requires it and scopes all DB queries by `user_id`. A user cannot load another user's conversation even by guessing the UUID.
- SSO (Google Workspace OAuth) is a future-friendly hook but **out of v1 scope**.

### Error handling — boundaries, not blankets

| Failure surface | Behavior |
|-----------------|----------|
| LLM API errors (rate limit, 5xx, timeout) | Caught in `AgentService.run_turn`, surfaced to user as chat-level error. Conversation state preserved; partial turn rolled back so user can retry without a phantom assistant message. |
| E2B sandbox errors (code threw, timeout, OOM) | Returned to the agent as a tool error, not the user. Agent sees traceback and decides whether to retry or report failure. Hard caps (60s/exec, 5min/turn) bound worst case. |
| File parse errors at upload | User gets immediate inline error on the upload chip; file is rejected before reaching the agent. No silent corruption. |
| Spawn budget exhaustion | Returned to planner as tool error string; planner finishes with what it has and trace records `spawn_budget_exhausted: true`. |
| DB errors | Bubble up. Streamlit shows generic error page; logged with full context. Not retried. |

**No catch-and-ignore.** Everything caught is either handled with a specific recovery or re-raised. No silent failures.

### Observability — Langfuse Cloud

- **Langfuse callback handler** attached to every LangGraph invocation. Traces capture: planner steps, sub-agent dispatches, spawn events, tool calls (including E2B code + output), token counts, and latencies per node.
- **Config via env vars:** `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`. `LANGFUSE_HOST` defaults to `https://cloud.langfuse.com`. README points users to langfuse.com to create a project and paste keys into `.env`.
- **Trace metadata:** every trace tagged with `user_id`, `conversation_id`, `turn_id`, `model_choice` — filterable in the Langfuse UI.
- **Local `turn_metrics` table stays.** It's our durable, queryable record in our own DB (independent of Langfuse uptime/retention); Langfuse is the rich UX for debugging individual turns. Both, not either-or.
- **Structured logs to stdout (JSON)** for: turn start, sub-agent dispatch, spawn event, tool call, tool result, turn end. Tagged with `user_id`, `conversation_id`, `turn_id`.

---

## 7. Testing Strategy

### Unit tests (fast, no external services)

- Tool functions in isolation: `read_file`, `search_chunks`, file parsers. Real fixtures (sample PDF, CSV, JSON) in `tests/fixtures/`.
- Sub-agent registry: registration, allowlist enforcement for `spawn_specialist`, depth/count guardrails. Mock the LLM.
- DB layer: schema migrations apply cleanly; CRUD for conversations/messages/files works; cascade delete works.
- Auth: bcrypt hash/verify; session scoping (user A cannot read user B's conversation).

### Integration tests (slower, hit local services)

- Spin up Postgres + a stub E2B (`FakeE2BSandbox` runs code in a subprocess so tests don't burn cloud minutes).
- Full turn flow: upload CSV → ask question → assert pandas code was generated, ran, returned a result → assistant message persisted with trace.
- Full turn flow: upload PDF → ask question → assert `search_chunks` was called → answer cites chunks.
- Dynamic spawn flow: prompt the planner with a task no registered agent handles → assert exactly one `spawn_specialist` call, allowlisted tools only, result captured in trace.
- Conversation resumption: send message, kill process, restart, assert LangGraph checkpoint replays correctly.

### LLM tests — pinned, not flaky

- Recorded-response approach (VCR-style cassettes or LangChain's `FakeListChatModel`) for LLM calls in CI. Real-API tests live in a separate suite that runs nightly or on-demand, not on every PR.

### E2E smoke test (manual, documented in README)

- `docker compose up`, log in, upload `tests/fixtures/sales.csv`, ask "What's the total revenue by region?", verify chart renders and trace appears in Langfuse.

### Coverage targets

- ≥80% on `AgentService`, sub-agent registry, persistence, auth.
- No coverage requirement on Streamlit UI code (rely on the manual smoke test).

### Not testing in v1

- LLM output quality (subjective, no clean assertion).
- Cross-browser Streamlit rendering.
- Load/perf (small internal team; revisit if usage grows).

---

## 8. Deployment

`docker-compose.yml` ships:
- `app` — Streamlit + AgentService (single Python process).
- `postgres` — with `pgvector` extension enabled.
- (No Langfuse service — using Langfuse Cloud.)

**Env vars (`.env`):**
```
OPENAI_API_KEY=...
GOOGLE_API_KEY=...
E2B_API_KEY=...
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_HOST=https://cloud.langfuse.com
DATABASE_URL=postgres://...
FILES_DIR=/var/app/files
SESSION_SECRET=...
```

Volume mounts: `${FILES_DIR}` for uploaded files; Postgres data volume.

---

## 9. Open Questions / Deferred

- **SSO (Google Workspace OAuth)** — deferred to v2 when team size grows.
- **Cross-conversation file library** — deferred; current per-conversation scope is intentional for v1 simplicity.
- **Per-agent model overrides** — deferred; v1 uses one model per conversation across all agents.
- **Streaming sub-agent updates to UI** — deferred; v1 waits for sub-agent completion before composing.
- **Concurrent shared-state sessions / multi-tenant scaling** — out of scope; revisit if user count grows.
- **External APM (Sentry, Datadog)** — deferred; Langfuse + structured logs cover v1 needs.
- **Remote skill fetching / shared skill repo** — deferred; v1 skills are local markdown files curated via PR.

---

## 10. Next Step

After user review of this design doc, invoke the `writing-plans` skill to produce a step-by-step implementation plan.

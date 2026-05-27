# Deep Agent Analyst — Design

**Date:** 2026-05-14 (revised 2026-05-21)
**Status:** Revised draft — pending final user review
**Owner:** leonardo.talero@kiwicredito.com

> **Revision 2026-05-21:** Resolved 13 gaps flagged during spec review. Affects §2 (concurrency), §3.5 (skill return shape, spawn budget rationale), §4 (sub-agent streaming, E2B file re-upload, upload caps), §5 (embeddings schema, title generation), §6 (retry semantics, error taxonomy, auth library, Langfuse PII), §8 (dependencies, env vars), §9 (closed items).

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
- **Auth** — custom email/password helper against the `users` table. Bcrypt hash verification, signed session token in `st.session_state` plus a signed cookie via `streamlit-cookies-controller` for persistence across reloads. ~150 LOC; no third-party auth library.

### Concurrency model

Streamlit runs a single Python process that serves multiple users and tabs. To keep correctness simple, **every turn is independently constructed**:

- `AgentService.run_turn()` is stateless across turns. Each call builds a fresh deepagents graph, opens its own E2B sandbox keyed on `turn_id`, and discards both at turn end.
- Shared state is read-only only: the settings cache (`get_settings()`), the SQLAlchemy engine, and the embeddings client. No mutable globals.
- No locking between turns of the same conversation — LangGraph's `PostgresSaver` provides the conversation thread continuity via `thread_id = conversation_id`.

Per-turn construction costs a small overhead (~50–200ms) but eliminates whole classes of cross-user bugs we'd otherwise have to design around.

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

**Implementation note.** `deepagents` 0.0.5 registers its `subagents` list at graph-build time and has no runtime-spawn API. To honor the spec's "runs in its own context, returns a result" semantics, `spawn_specialist` does NOT route through deepagents' own sub-agent dispatch. Instead, the tool function builds a one-shot `langgraph.prebuilt.create_react_agent` inline with the requested system prompt and the allowlisted subset of the global tool registry, invokes it to completion using the same LLM and Langfuse callback as the planner, and returns the final assistant message text as the tool result. The react agent and its state are discarded at the end of the tool call. From the planner's perspective the call looks like any other tool call; from a tracing perspective the inner work appears as nested spans under the `spawn_specialist` tool call in Langfuse and as an entry in `messages.trace_json`.

### Guardrails on dynamic spawning

1. **Tool allowlist** — `allowed_tools` must be drawn from the global registry. Invented tool names → spawn fails with a clear error.
2. **No recursive spawning** — ad-hoc sub-agents cannot themselves call `spawn_specialist`. Only the main planner can.
3. **Depth/count limit** — max **5 spawns per user turn** (`MAX_SPAWNS_PER_TURN`, configurable). Tunable; 5 is enough headroom for typical multi-doc syntheses without runaway costs. After the cap, the planner gets `spawn budget exhausted` and must finish with what it has.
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
    Returns the skill's markdown body with frontmatter stripped. Agent reads
    it and incorporates guidance into its next reasoning step. If the agent
    wants to reconsider which skill to load, it calls list_skills() again.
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
2. **Size pre-check** before write. If the upload exceeds `MAX_FILE_MB` (default 25), the conversation already has `MAX_FILES_PER_CONV` (default 20) files, or the type isn't supported, reject inline. Nothing is written to disk or DB.
3. `AgentService.attach_file(conversation_id, file)` writes raw bytes to `{FILES_DIR}/{conversation_id}/{file_id}__{filename}` and a row to the `files` table.
4. A lightweight parse step (synchronous on upload, **not** at chat time):
   - **PDF/Word** → extract text + page index → store as a sidecar `.txt` + chunked into `document_chunks` with embeddings (provider determined by the conversation's `embedding_provider`; see §5). PDF cap: `MAX_PDF_PAGES` (default 500). Over-cap → reject with inline error and roll back the DB row + file.
   - **CSV/Excel/JSON** → no parsing into chunks; agent loads directly via pandas in the sandbox. Row cap: `MAX_TABULAR_ROWS` (default 1,000,000). Over-cap → reject with inline error.
   - **Sidecar `.meta.json`** per file with type, schema hint (CSV columns + dtypes), row count, page count.
5. UI shows the file as an attached chip on the next message.

### Chat turn flow

1. User submits message. Streamlit calls `AgentService.run_turn(conversation_id, user_message, model_choice)`.
2. AgentService:
   - Loads conversation state via LangGraph `PostgresSaver` (`thread_id = conversation_id`).
   - Resolves LLM (`ChatOpenAI` or `ChatGoogleGenerativeAI`) from `model_choice`.
   - Builds the deepagents graph with registered sub-agents + `spawn_specialist` tool.
   - Mounts attached files into the agent's virtual filesystem as read-only paths `/files/{filename}`.
   - Streams events from `graph.astream(...)` in dual mode: `updates` for dispatch-level events from every node, plus `messages` filtered to the planner node only for token-by-token assistant output.
3. Sub-agent inner tokens are NOT streamed in v1 (see §9). Events yielded to Streamlit:
   - Planner assistant tokens → main chat bubble (token stream).
   - Sub-agent dispatch event → row in collapsible "Thinking" panel: `dispatching document_analyst…`.
   - Tool call event → row: `tool: search_chunks(query="…")`.
   - Tool result event → row: `→ 4 chunks returned`.
   - Spawn event → row: `spawn_specialist(role="legal_translator")`.
   - Sub-agent done event → row: `document_analyst done (12.4s, 3 tool calls)`.
   - Charts (matplotlib/plotly figures from E2B) → `st.image` / `st.plotly_chart` inline.
   The user always sees forward progress; they just don't see the sub-agent's word-by-word reasoning in v1.
4. On final response, the assistant message + full trace (sub-agent calls, tool calls, spawn events) persists to `messages` with a `trace_json` column.

### E2B sandbox lifecycle (per turn, lazy-create)

- Sandbox spins up **only on the first `run_python` call** in a turn; turns that never touch code never create a sandbox.
- Sandbox torn down at turn end. Per-turn isolation is intentional (see §2 concurrency).
- Attached files uploaded to sandbox at `/data/` on sandbox start. **No cross-turn caching in v1** — every code-touching turn re-uploads. With the 25 MB/file and 20 files/conv caps, worst-case re-upload is bounded at ~500 MB and adds 1–3s of overhead per code-touching turn. Acceptable for v1; revisit if it bites.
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
  id                 uuid pk
  user_id            uuid fk -> users.id
  title              text                -- null until first assistant turn; then auto-generated, editable
  title_edited_at    timestamptz null    -- set on manual edit; blocks auto-generator overwrites
  model_choice       text not null       -- 'openai:gpt-4o' | 'gemini:1.5-pro' | ...
  embedding_provider text not null       -- 'openai' | 'gemini' — locked at create from model_choice
  created_at         timestamptz default now()
  updated_at         timestamptz default now()
  archived_at        timestamptz null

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
  id                 uuid pk
  file_id            uuid fk -> files.id
  chunk_index        int
  text               text not null
  embedding_provider text not null       -- 'openai' | 'gemini'
  embedding_oai      vector(1536) null   -- OpenAI text-embedding-3-small
  embedding_gem      vector(768)  null   -- Gemini text-embedding-004
  -- CHECK: exactly one of embedding_oai / embedding_gem is non-null,
  --        and the populated column matches embedding_provider
  --        ('openai' → embedding_oai, 'gemini' → embedding_gem).
  page               int
  created_at         timestamptz default now()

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
- `document_chunks (file_id)`
- Partial `ivfflat` on `embedding_oai` (cosine), `WHERE embedding_oai IS NOT NULL`
- Partial `ivfflat` on `embedding_gem` (cosine), `WHERE embedding_gem IS NOT NULL`
- `conversations (user_id, updated_at desc)` for sidebar list

**Embedding provider locking:**

- `conversations.embedding_provider` is set at conversation create, derived from the provider half of `model_choice` (`openai:*` → `openai`, `gemini:*` → `gemini`).
- The chat `model_choice` can be edited within the same provider (e.g. `openai:gpt-4o` ↔ `openai:gpt-4o-mini`) at any time.
- Cross-provider swap (`openai:*` ↔ `gemini:*`) is **blocked while the conversation has any `document_chunks` rows**, because chunks already embedded in one provider's space can't be queried with the other. If the user deletes every file in the conversation (cascading chunks), cross-provider swap re-opens.
- An OpenAI-only deployment never needs `GOOGLE_API_KEY`; a Gemini-only deployment never needs `OPENAI_API_KEY`. Mixed deployments need both. This is documented in §8 and `.env.example`.

**Title auto-generation:**

- `conversations.title` is `null` until the first assistant turn completes successfully.
- After that turn, AgentService makes a cheap LLM call against the conversation's `model_choice` with a fixed prompt: `Summarize this exchange in <=6 words. No quotes. No trailing punctuation.` The response is trimmed and saved as `title`.
- Sidebar shows `New conversation` while `title IS NULL`.
- Users can edit the title inline in the sidebar; manual edits set `title_edited_at` (a timestamptz column) so the auto-generator never overwrites a user edit.
- If the title-generation LLM call fails (rate limit, timeout, garbage output), the title stays `null` and the sidebar keeps showing `New conversation`. The failure is logged but does not surface to the user — title generation is opportunistic, not load-bearing. After every subsequent successful assistant turn, AgentService retries iff `title IS NULL AND title_edited_at IS NULL`.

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

- Custom email/password helper against the `users` table — no third-party auth library. `streamlit-authenticator` was considered but its YAML-config model clashed with DB-backed credentials; rolling our own is ~150 LOC and avoids an alpha dependency.
- **Flow:** Streamlit form → bcrypt verify against `users.password_hash` → sign a session token containing `user_id` + expiry → store in `st.session_state` AND in a signed cookie via `streamlit-cookies-controller` so reloads don't log the user out.
- **Invite-only** in v1: admin runs `add_user.py` CLI to create accounts. No public registration.
- Every `AgentService` call requires a `user_id` and scopes all DB queries by it. A user cannot load another user's conversation even by guessing the UUID.
- No MFA, no forgot-password, no SSO in v1. SSO (Google Workspace OAuth) is a future-friendly hook but **out of v1 scope**.

### Error handling — boundaries, not blankets

| Failure surface | Behavior |
|-----------------|----------|
| LLM API errors (rate limit, 5xx, timeout) | Caught in `AgentService.run_turn`. **No assistant message row is written.** A `turn_metrics` row is written with `error_class` (see taxonomy below). The failed LangGraph checkpoint stays (helps debugging via Langfuse); the conversation thread continues with the next user message. UI surfaces the error inline so the user can re-type or rephrase. No checkpoint surgery. |
| E2B sandbox errors (code threw, timeout, OOM) | Returned to the agent as a tool error, not the user. Agent sees traceback and decides whether to retry or report failure. Hard caps (60s/exec, 5min/turn) bound worst case. |
| File parse errors at upload | User gets immediate inline error on the upload chip; file is rejected before reaching the agent. No silent corruption. |
| Spawn budget exhaustion | Returned to planner as tool error string; planner finishes with what it has and trace records `spawn_budget_exhausted: true`. |
| DB errors | Bubble up. Streamlit shows generic error page; logged with full context. Not retried. |

**No catch-and-ignore.** Everything caught is either handled with a specific recovery or re-raised. No silent failures.

**`turn_metrics.error_class` taxonomy.** Pinned enum stored as text, validated by a Python `Enum` at write time:

| Class                     | When |
|---------------------------|------|
| `llm_rate_limit`          | 429 from OpenAI/Gemini |
| `llm_timeout`             | LLM call exceeded its timeout |
| `llm_other`               | Any other 4xx/5xx from the LLM provider |
| `e2b_timeout`             | Code execution exceeded 60s or turn exceeded 5min |
| `e2b_exec_error`          | Code threw / OOM / sandbox crash |
| `parse_error`             | File parsing failed (only at upload time; runtime parse errors bubble to the agent as tool errors) |
| `spawn_budget_exhausted`  | Planner hit the per-turn spawn cap |
| `unknown`                 | Catch-all; should be rare and a signal to extend the enum |

### Observability — Langfuse Cloud

- **Langfuse callback handler** attached to every LangGraph invocation. Traces capture: planner steps, sub-agent dispatches, spawn events, tool calls (including E2B code + output), token counts, and latencies per node.
- **Config via env vars:** `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`. `LANGFUSE_HOST` defaults to `https://cloud.langfuse.com`. README points users to langfuse.com to create a project and paste keys into `.env`.
- **Trace metadata:** every trace tagged with `user_id`, `conversation_id`, `turn_id`, `model_choice` — filterable in the Langfuse UI.
- **Local `turn_metrics` table stays.** It's our durable, queryable record in our own DB (independent of Langfuse uptime/retention); Langfuse is the rich UX for debugging individual turns. Both, not either-or.
- **Structured logs to stdout (JSON)** for: turn start, sub-agent dispatch, spawn event, tool call, tool result, turn end. Tagged with `user_id`, `conversation_id`, `turn_id`.

**Data residency / PII.** Langfuse Cloud receives the full payload of every traced node: user messages, assistant tokens, chunk excerpts that appear in `search_chunks` results, and E2B code + output. **v1 is internal-team-only and does not perform redaction.** Do not upload data that is subject to GDPR Article 9 (special categories), PCI-DSS scope, or any contractual data-locality restriction. If we later need to handle such data, options are: self-host Langfuse, or add a pre-export redaction hook. Both are out of v1 scope but called out here so the constraint is visible.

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
# LLM providers — set the one(s) you intend to use.
# At least one must be set; setting both enables mixed deployment.
OPENAI_API_KEY=...                       # required for OpenAI chat + OpenAI embeddings
GOOGLE_API_KEY=...                       # required for Gemini chat + Gemini embeddings

# Infrastructure
E2B_API_KEY=...
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_HOST=https://cloud.langfuse.com
DATABASE_URL=postgres://...
FILES_DIR=/var/app/files
SESSION_SECRET=...

# Tunables (defaults shown)
MAX_SPAWNS_PER_TURN=5
E2B_EXEC_TIMEOUT_SECONDS=60
TURN_TIMEOUT_SECONDS=300
MAX_FILE_MB=25
MAX_PDF_PAGES=500
MAX_TABULAR_ROWS=1000000
MAX_FILES_PER_CONV=20
```

**Provider key requirements:**
- App startup validates that at least one of `OPENAI_API_KEY` / `GOOGLE_API_KEY` is set. If only one is set, the model picker hides the other provider's options.
- Embeddings always use the provider matching the conversation's locked `embedding_provider` (see §5). No silent cross-provider fallback.

**Dependency pinning:**
- `deepagents==0.0.5` — exact pin. The library is alpha; minor versions break silently. Bump intentionally with a smoke test.
- `langgraph>=0.2.50` — range OK; library is more mature.
- `streamlit-authenticator` is **removed** (see §6 auth).
- `streamlit-cookies-controller` added for signed cookie storage.

Volume mounts: `${FILES_DIR}` for uploaded files; Postgres data volume.

---

## 9. Open Questions / Deferred

- **SSO (Google Workspace OAuth)** — deferred to v2 when team size grows.
- **Cross-conversation file library** — deferred; current per-conversation scope is intentional for v1 simplicity.
- **Per-agent model overrides** — deferred; v1 uses one model per conversation across all agents.
- **Sub-agent inner-token streaming** — deferred; v1 streams dispatch-level events (see §4) so the user always sees progress, but a sub-agent's own LLM tokens are not surfaced word-by-word.
- **E2B cross-turn file caching** — deferred; v1 re-uploads files per code-touching turn. Bounded by upload caps (§4); revisit if it bites.
- **MFA / forgot-password flows** — deferred; admin-managed accounts only.
- **Cross-provider conversation switch with re-embedding** — deferred. v1 locks `embedding_provider` at conversation create; conversations with files cannot swap providers.
- **Langfuse self-hosting / pre-export PII redaction** — deferred; v1 uses Langfuse Cloud and assumes internal-team-safe data (see §6).
- **Concurrent shared-state sessions / multi-tenant scaling** — out of scope; revisit if user count grows.
- **External APM (Sentry, Datadog)** — deferred; Langfuse + structured logs cover v1 needs.
- **Remote skill fetching / shared skill repo** — deferred; v1 skills are local markdown files curated via PR.
- **Migrate Gemini embeddings to `google-genai`** — the v1 client uses `google.generativeai`, which Google has deprecated. Functional but emits a `FutureWarning` and risks future breakage. No timeline impact for v1; targeted for v2.
- **Wire `turn_metrics.sub_agent_dispatches` from the deepagents graph state** — the column exists and is enum-validated, but the live value is currently always 0 because the dispatch count isn't extracted from `agent` state at turn end. `spawn_count` is wired correctly; this is the deepagents-side counterpart.

---

## 10. Next Step

After user review of this design doc, invoke the `writing-plans` skill to produce a step-by-step implementation plan.

from __future__ import annotations
import time
import uuid
from pathlib import Path
from typing import Callable
from sqlalchemy import select, func

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import Connection

from deep_agent.config import get_settings
from deep_agent.db.session import db_session
from deep_agent.db.models import File, Conversation, Message
from deep_agent.storage.files import (
    save_file, enforce_upload_size, enforce_per_conversation_count,
)
from deep_agent.parsers.dispatch import parse_upload
from deep_agent.embeddings.chunker import chunk_pages
from deep_agent.embeddings.client import embed_texts
from deep_agent.db.crud import insert_chunks, update_conversation_model_choice
from deep_agent.tools.files import VirtualFS
from deep_agent.tools.run_python import LazySandboxHandle
from deep_agent.sandbox.base import SandboxProtocol
from deep_agent.llm.factory import resolve_model
from deep_agent.agents.graph import build_agent
from deep_agent.service.metrics import record_turn, ErrorClass
from deep_agent.observability.langfuse import langfuse_handler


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
            self._checkpoint_conn = Connection.connect(
                get_settings().database_url.replace("+psycopg", ""), autocommit=True
            )
            self._checkpointer = PostgresSaver(self._checkpoint_conn)
            self._checkpointer.setup()
        return self._checkpointer

    def attach_file(
        self, *, conversation_id: uuid.UUID, filename: str, data: bytes, mime: str | None,
    ) -> uuid.UUID:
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

    def _prepare_workspace(self, conversation_id: uuid.UUID) -> tuple[VirtualFS, list[tuple[str, str]]]:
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
        with db_session() as db:
            update_conversation_model_choice(
                db, conversation_id=conversation_id, new_model_choice=model_choice,
            )

        turn_id = uuid.uuid4()
        err: ErrorClass | None = None
        spawn_ctrl = None
        trace: dict = {}
        try:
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
            cb = langfuse_handler(
                user_id=None,
                conversation_id=conversation_id,
                turn_id=turn_id,
                model_choice=model_choice,
            )
            config_with_cb = {**config, "callbacks": [cb] if cb else []}

            with db_session() as db:
                db.add(Message(conversation_id=conversation_id, role="user", content=user_message))

            try:
                result = agent.invoke(
                    {"messages": [{"role": "user", "content": user_message}]},
                    config={**config_with_cb, "checkpointer": checkpointer, "recursion_limit": 50},
                )
            finally:
                handle.close()

            assistant = result["messages"][-1].content if result.get("messages") else ""
            trace = {"spawns": spawn_ctrl.history, "spawn_count": spawn_ctrl.count}

            with db_session() as db:
                db.add(Message(
                    conversation_id=conversation_id, role="assistant",
                    content=assistant, trace_json=trace,
                ))

            # Opportunistic title auto-generation. Best-effort; never fails the turn.
            self._maybe_generate_title(
                conversation_id=conversation_id,
                llm=llm,
                user_message=user_message,
                assistant_message=assistant,
            )

            return {"assistant": assistant, "trace": trace, "duration_ms": int((time.time() - start) * 1000)}

        except TimeoutError as exc:
            err = ErrorClass.LLM_TIMEOUT if "llm" in str(exc).lower() else ErrorClass.E2B_TIMEOUT
            raise
        except Exception:
            err = ErrorClass.UNKNOWN
            raise
        finally:
            record_turn(
                turn_id=turn_id,
                conversation_id=conversation_id,
                model_choice=model_choice,
                duration_ms=int((time.time() - start) * 1000),
                spawn_count=spawn_ctrl.count if spawn_ctrl is not None else 0,
                sub_agent_dispatches=trace.get("sub_agent_dispatches", 0),
                error_class=err,
            )

    async def astream_turn(self, *, conversation_id: uuid.UUID, user_message: str, model_choice: str):
        """Async-generator that yields events for the UI.

        Event shapes:
          {"type": "token", "text": "..."}                                  # planner assistant token
          {"type": "tool_start", "name": "...", "args": {...}}              # tool/sub-agent dispatch
          {"type": "tool_end",   "name": "...", "output": ...}              # tool result
          {"type": "final",      "content": "...", "trace": {...}}          # end-of-turn

        Per spec §4: stream planner tokens + dispatch-level events; do NOT
        stream sub-agent inner tokens in v1.
        """
        s = get_settings()

        with db_session() as db:
            update_conversation_model_choice(
                db, conversation_id=conversation_id, new_model_choice=model_choice,
            )

        turn_id = uuid.uuid4()
        start_stream = time.time()
        err: ErrorClass | None = None
        spawn_ctrl = None  # noqa: F841 — set below, used in finally
        trace: dict = {}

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
        config = {
            "configurable": {"thread_id": str(conversation_id)},
            "checkpointer": checkpointer,
            "recursion_limit": 50,
        }
        cb = langfuse_handler(
            user_id=None,
            conversation_id=conversation_id,
            turn_id=turn_id,
            model_choice=model_choice,
        )
        config_with_cb = {**config, "callbacks": [cb] if cb else []}

        with db_session() as db:
            db.add(Message(conversation_id=conversation_id, role="user", content=user_message))

        final_text = ""
        try:
            try:
                async for event in agent.astream_events(
                    {"messages": [{"role": "user", "content": user_message}]},
                    config=config_with_cb, version="v2",
                ):
                    kind = event.get("event")
                    if kind == "on_chat_model_stream":
                        chunk = event.get("data", {}).get("chunk")
                        if chunk and getattr(chunk, "content", None):
                            final_text += chunk.content
                            yield {"type": "token", "text": chunk.content}
                    elif kind == "on_tool_start":
                        yield {
                            "type": "tool_start",
                            "name": event.get("name"),
                            "args": event.get("data", {}).get("input"),
                        }
                    elif kind == "on_tool_end":
                        yield {
                            "type": "tool_end",
                            "name": event.get("name"),
                            "output": event.get("data", {}).get("output"),
                        }
            except TimeoutError as exc:
                err = ErrorClass.LLM_TIMEOUT if "llm" in str(exc).lower() else ErrorClass.E2B_TIMEOUT
                raise
            except Exception:
                err = ErrorClass.UNKNOWN
                raise
        finally:
            handle.close()
            record_turn(
                turn_id=turn_id,
                conversation_id=conversation_id,
                model_choice=model_choice,
                duration_ms=int((time.time() - start_stream) * 1000),
                spawn_count=spawn_ctrl.count if spawn_ctrl is not None else 0,
                sub_agent_dispatches=trace.get("sub_agent_dispatches", 0),
                error_class=err,
            )

        trace = {"spawns": spawn_ctrl.history, "spawn_count": spawn_ctrl.count}
        with db_session() as db:
            db.add(Message(
                conversation_id=conversation_id, role="assistant",
                content=final_text, trace_json=trace,
            ))

        # Best-effort title generation (same logic as run_turn).
        self._maybe_generate_title(
            conversation_id=conversation_id,
            llm=llm,
            user_message=user_message,
            assistant_message=final_text,
        )

        yield {"type": "final", "content": final_text, "trace": trace}

    def _maybe_generate_title(
        self, *, conversation_id: uuid.UUID, llm, user_message: str, assistant_message: str,
    ) -> None:
        from langchain_core.messages import HumanMessage

        # Optional structured logger — may not exist until Task 32 (observability.logs).
        try:
            from deep_agent.observability.logs import emit as _emit
        except ImportError:
            def _emit(event: str, **fields) -> None:
                pass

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
            _emit("title.generation_failed", conversation_id=str(conversation_id), error=str(e))
            return

        cleaned = raw.strip().strip('"\'').rstrip(".!?,;: ").strip()[:60]
        if not cleaned:
            return

        with db_session() as db:
            conv = db.get(Conversation, conversation_id)
            if conv is None or conv.title is not None or conv.title_edited_at is not None:
                return
            conv.title = cleaned
            db.flush()

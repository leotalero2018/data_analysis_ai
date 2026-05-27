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

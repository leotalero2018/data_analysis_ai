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
        assert conv.embedding_provider == "gemini"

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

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
    if len(chunks) != len(embeddings):
        raise ValueError(f"chunks/embeddings length mismatch: {len(chunks)} vs {len(embeddings)}")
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
    conv = db.get(Conversation, conversation_id)
    if conv is None:
        raise ValueError(f"conversation not found: {conversation_id}")
    if conv.model_choice == new_model_choice:
        return
    new_provider = new_model_choice.split(":", 1)[0]
    if new_provider != conv.embedding_provider:
        if has_document_chunks(db, conversation_id=conversation_id):
            raise CrossProviderLocked(
                f"cannot switch from {conv.embedding_provider!r} to {new_provider!r}: "
                f"conversation has embedded document chunks. Delete all attached files first."
            )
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

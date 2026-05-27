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

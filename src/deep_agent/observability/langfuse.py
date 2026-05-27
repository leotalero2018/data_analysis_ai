from __future__ import annotations
import uuid
from langfuse.langchain import CallbackHandler
from deep_agent.config import get_settings


def langfuse_handler(
    *, user_id: uuid.UUID | None, conversation_id: uuid.UUID,
    turn_id: uuid.UUID, model_choice: str,
) -> CallbackHandler | None:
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

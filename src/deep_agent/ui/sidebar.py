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

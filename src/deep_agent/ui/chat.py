import asyncio
import uuid
from pathlib import Path
import streamlit as st
from sqlalchemy import select
from deep_agent.db.session import db_session
from deep_agent.db.models import Message, Conversation
from deep_agent.service.agent_service import AgentService
from deep_agent.config import get_settings

_svc: AgentService | None = None


def _service() -> AgentService:
    global _svc
    if _svc is None:
        _svc = AgentService()
    return _svc


def _render_history(conv_id: uuid.UUID):
    with db_session() as db:
        msgs = db.execute(
            select(Message).where(Message.conversation_id == conv_id).order_by(Message.created_at)
        ).scalars().all()
    for m in msgs:
        with st.chat_message(m.role):
            st.markdown(m.content)
            if m.trace_json:
                with st.expander("Trace"):
                    st.json(m.trace_json)


def _render_uploads(conv_id: uuid.UUID):
    uploaded = st.file_uploader(
        "Attach files", accept_multiple_files=True,
        type=["csv", "tsv", "xlsx", "xls", "json", "pdf", "docx", "txt", "md"],
    )
    if uploaded:
        svc = _service()
        for f in uploaded:
            with st.spinner(f"Attaching {f.name}..."):
                try:
                    svc.attach_file(conversation_id=conv_id, filename=f.name, data=f.read(), mime=f.type)
                except ValueError as e:
                    st.error(f"{f.name}: {e}")
        st.success(f"Processed {len(uploaded)} upload(s).")


def _render_outputs_from_scratch(conv_id: uuid.UUID):
    scratch = Path(get_settings().files_dir) / str(conv_id) / "_scratch"
    if not scratch.exists():
        return
    for p in sorted(scratch.glob("*.png")):
        st.image(str(p), caption=p.name)


def render_chat(conv_id: uuid.UUID, model_choice: str):
    _render_uploads(conv_id)
    _render_history(conv_id)
    _render_outputs_from_scratch(conv_id)

    user_input = st.chat_input("Ask the analyst...")
    if not user_input:
        return

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        tool_panel = st.expander("Tools / sub-agents")
        text = ""

        async def run():
            nonlocal text
            async for event in _service().astream_turn(
                conversation_id=conv_id, user_message=user_input, model_choice=model_choice,
            ):
                if event["type"] == "token":
                    text += event["text"]
                    placeholder.markdown(text)
                elif event["type"] in ("tool_start", "tool_end"):
                    with tool_panel:
                        st.write(event)
                elif event["type"] == "final":
                    placeholder.markdown(event["content"])

        asyncio.run(run())

    _render_outputs_from_scratch(conv_id)

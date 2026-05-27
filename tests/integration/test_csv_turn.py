import os
import uuid
import pytest
from pathlib import Path
from deep_agent.auth.users import create_user
from deep_agent.db.session import db_session
from deep_agent.db.models import Conversation, Message
from deep_agent.service.agent_service import AgentService
from deep_agent.sandbox.fake import FakeE2BSandbox

FIX = Path(__file__).parent.parent / "fixtures"


@pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY") == "placeholder",
    reason="needs a real OPENAI_API_KEY",
)
def test_csv_turn_records_assistant_message(tmp_path):
    with db_session() as db:
        u = create_user(db, email=f"u-{uuid.uuid4()}@x.com", password="x", display_name=None)
        conv = Conversation(
            user_id=u.id, model_choice="openai:gpt-4o-mini",
            embedding_provider="openai", title="t",
        )
        db.add(conv); db.flush()
        conv_id = conv.id

    svc = AgentService(sandbox_factory=lambda: FakeE2BSandbox(tmp_path / "sb"))
    svc.attach_file(conversation_id=conv_id, filename="sales.csv",
                    data=(FIX / "sales.csv").read_bytes(), mime="text/csv")

    result = svc.run_turn(
        conversation_id=conv_id, user_message="What's the total revenue?",
        model_choice="openai:gpt-4o-mini",
    )

    assert result["assistant"]
    with db_session() as db:
        msgs = db.query(Message).filter_by(conversation_id=conv_id).order_by(Message.created_at).all()
        assert msgs[-1].role == "assistant"

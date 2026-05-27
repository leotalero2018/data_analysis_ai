import os
import uuid
import pytest
from deep_agent.auth.users import create_user
from deep_agent.db.session import db_session
from deep_agent.db.models import Conversation
from deep_agent.service.agent_service import AgentService
from deep_agent.sandbox.fake import FakeE2BSandbox


@pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY") == "placeholder",
    reason="needs a real OPENAI_API_KEY",
)
def test_second_turn_sees_first(tmp_path):
    with db_session() as db:
        u = create_user(db, email=f"u-{uuid.uuid4()}@x.com", password="x", display_name=None)
        conv = Conversation(
            user_id=u.id, model_choice="openai:gpt-4o-mini",
            embedding_provider="openai", title="t",
        )
        db.add(conv); db.flush()
        conv_id = conv.id

    svc = AgentService(sandbox_factory=lambda: FakeE2BSandbox(tmp_path / "sb"))
    svc.run_turn(
        conversation_id=conv_id, user_message="My favorite color is teal. Acknowledge.",
        model_choice="openai:gpt-4o-mini",
    )

    # New service instance — simulating restart.
    svc2 = AgentService(sandbox_factory=lambda: FakeE2BSandbox(tmp_path / "sb2"))
    out = svc2.run_turn(
        conversation_id=conv_id, user_message="What is my favorite color?",
        model_choice="openai:gpt-4o-mini",
    )
    assert "teal" in out["assistant"].lower()

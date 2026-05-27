import os
import uuid
import pytest
from deep_agent.auth.users import create_user
from deep_agent.db.session import db_session
from deep_agent.db.models import Conversation, Message
from deep_agent.service.agent_service import AgentService
from deep_agent.sandbox.fake import FakeE2BSandbox


@pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY") == "placeholder",
    reason="needs a real OPENAI_API_KEY",
)
def test_spawn_actually_runs_and_returns_an_answer(tmp_path):
    with db_session() as db:
        u = create_user(db, email=f"u-{uuid.uuid4()}@x.com", password="x", display_name=None)
        conv = Conversation(
            user_id=u.id, model_choice="openai:gpt-4o-mini",
            embedding_provider="openai", title="t",
        )
        db.add(conv); db.flush()
        conv_id = conv.id

    svc = AgentService(sandbox_factory=lambda: FakeE2BSandbox(tmp_path / "sb"))
    out = svc.run_turn(
        conversation_id=conv_id,
        user_message=(
            "Use spawn_specialist with role_name='haiku-writer', allowed_tools=[], and a "
            "system_prompt that instructs the specialist to write a haiku about postgres. "
            "Then incorporate its 'answer' into your final response verbatim."
        ),
        model_choice="openai:gpt-4o-mini",
    )

    assert out["trace"]["spawn_count"] >= 1
    spawns = out["trace"]["spawns"]
    assert len(spawns) >= 1
    first_spawn = spawns[0]
    assert first_spawn["role_name"] == "haiku-writer"
    assert first_spawn["allowed_tools"] == []
    assert isinstance(first_spawn["answer"], str) and len(first_spawn["answer"]) > 0

    with db_session() as db:
        last = (
            db.query(Message)
            .filter_by(conversation_id=conv_id, role="assistant")
            .order_by(Message.created_at.desc())
            .first()
        )
        assert last is not None
        assert last.trace_json["spawn_count"] >= 1

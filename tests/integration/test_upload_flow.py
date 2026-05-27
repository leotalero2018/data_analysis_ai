import uuid
from pathlib import Path
from deep_agent.auth.users import create_user
from deep_agent.db.session import db_session
from deep_agent.db.models import Conversation, File
from deep_agent.service.agent_service import AgentService

FIX = Path(__file__).parent.parent / "fixtures"


def test_attach_csv_creates_file_row_and_schema_hint(monkeypatch, tmp_path):
    monkeypatch.setenv("FILES_DIR", str(tmp_path))
    import deep_agent.config as cfg
    cfg._settings = None

    with db_session() as db:
        user = create_user(db, email=f"u-{uuid.uuid4()}@x.com", password="x", display_name=None)
        conv = Conversation(
            user_id=user.id, model_choice="openai:gpt-4o-mini",
            embedding_provider="openai", title="t",
        )
        db.add(conv); db.flush()
        conv_id = conv.id

    svc = AgentService()
    with open(FIX / "sales.csv", "rb") as f:
        file_id = svc.attach_file(conversation_id=conv_id, filename="sales.csv", data=f.read(), mime="text/csv")

    with db_session() as db:
        row = db.get(File, file_id)
        assert row is not None
        assert row.filename == "sales.csv"
        assert row.schema_hint["row_count"] == 4
        assert Path(row.storage_path).exists()

import pytest
from pydantic import ValidationError
from deep_agent.config import Settings


def test_settings_loads_from_env(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@h:5432/d")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("E2B_API_KEY", "e2b-test")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    monkeypatch.setenv("FILES_DIR", "/tmp/files")
    monkeypatch.setenv("SESSION_SECRET", "secret")

    s = Settings(_env_file=None)

    assert s.database_url == "postgresql+psycopg://u:p@h:5432/d"
    assert s.openai_api_key == "sk-test"
    assert s.max_spawns_per_turn == 5  # default
    assert s.e2b_exec_timeout_seconds == 60  # default


def test_settings_rejects_missing_required(monkeypatch):
    # Clear required vars so the loader can't find them
    for var in ("DATABASE_URL", "OPENAI_API_KEY", "E2B_API_KEY",
                "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
                "FILES_DIR", "SESSION_SECRET"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)

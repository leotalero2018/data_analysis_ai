import os
import pytest
from pydantic import ValidationError
from deep_agent.config import Settings


def _base_env(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@h:5432/d")
    monkeypatch.setenv("E2B_API_KEY", "e2b-test")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    monkeypatch.setenv("FILES_DIR", "/tmp/files")
    monkeypatch.setenv("SESSION_SECRET", "secret")


def test_settings_loads_from_env(monkeypatch):
    _base_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    s = Settings()
    assert s.database_url == "postgresql+psycopg://u:p@h:5432/d"
    assert s.openai_api_key == "sk-test"
    # Defaults
    assert s.max_spawns_per_turn == 5
    assert s.e2b_exec_timeout_seconds == 60
    assert s.max_file_mb == 25
    assert s.max_pdf_pages == 500
    assert s.max_tabular_rows == 1_000_000
    assert s.max_files_per_conv == 20


def test_settings_rejects_missing_required(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_at_least_one_provider_key_required(monkeypatch):
    _base_env(monkeypatch)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_gemini_only_deploy_allowed(monkeypatch):
    _base_env(monkeypatch)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "g-test")
    s = Settings(_env_file=None)
    assert s.openai_api_key == ""
    assert s.google_api_key == "g-test"


def test_session_cookie_secure_defaults_false(monkeypatch):
    _base_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    s = Settings()
    assert s.session_cookie_secure is False


def test_session_cookie_secure_reads_env(monkeypatch):
    _base_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("SESSION_COOKIE_SECURE", "true")
    s = Settings()
    assert s.session_cookie_secure is True

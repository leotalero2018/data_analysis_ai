import time
import pytest
from deep_agent.auth.session import make_token, verify_token


def test_round_trip(monkeypatch):
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    import deep_agent.config as cfg
    cfg._settings = None
    tok = make_token(user_id="00000000-0000-0000-0000-000000000001", expires_in_seconds=60)
    assert verify_token(tok) == "00000000-0000-0000-0000-000000000001"


def test_tampered_token_rejected(monkeypatch):
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    import deep_agent.config as cfg
    cfg._settings = None
    tok = make_token(user_id="u", expires_in_seconds=60)
    body, sig = tok.split(".", 1)
    bad = body + "X." + sig
    assert verify_token(bad) is None


def test_expired_token_rejected(monkeypatch):
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    import deep_agent.config as cfg
    cfg._settings = None
    tok = make_token(user_id="u", expires_in_seconds=-1)
    assert verify_token(tok) is None

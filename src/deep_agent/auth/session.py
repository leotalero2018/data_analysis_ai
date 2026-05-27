from __future__ import annotations
import base64
import hashlib
import hmac
import json
import time
from deep_agent.config import get_settings


def _b64encode(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _b64decode(s: str) -> bytes:
    padded = s + "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(padded.encode())


def make_token(*, user_id: str, expires_in_seconds: int | None = None) -> str:
    s = get_settings()
    ttl = expires_in_seconds if expires_in_seconds is not None else s.session_cookie_expiry_days * 24 * 3600
    payload = {"user_id": user_id, "exp": int(time.time()) + ttl}
    body = _b64encode(json.dumps(payload, separators=(",", ":")).encode())
    sig = hmac.new(s.session_secret.encode(), body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def verify_token(token: str) -> str | None:
    """Return the user_id if the token is valid (signed correctly + not expired), else None."""
    s = get_settings()
    try:
        body, sig = token.split(".", 1)
    except ValueError:
        return None
    expected = hmac.new(s.session_secret.encode(), body.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        payload = json.loads(_b64decode(body))
    except (ValueError, json.JSONDecodeError):
        return None
    if int(payload.get("exp", 0)) < int(time.time()):
        return None
    return payload.get("user_id")

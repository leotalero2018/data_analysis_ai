from __future__ import annotations
import uuid
import streamlit as st
from streamlit_cookies_controller import CookieController
from deep_agent.config import get_settings
from deep_agent.db.session import db_session
from deep_agent.db.models import User
from deep_agent.auth.users import verify_user
from deep_agent.auth.session import make_token, verify_token


def _cookies() -> CookieController:
    return CookieController()


def _load_user_from_cookie() -> dict | None:
    cookie_name = get_settings().session_cookie_name
    token = _cookies().get(cookie_name)
    if not token:
        return None
    user_id = verify_token(token)
    if user_id is None:
        return None
    with db_session() as db:
        user = db.get(User, uuid.UUID(user_id))
        if user is None:
            return None
        return {"id": str(user.id), "email": user.email, "name": user.display_name or user.email}


def _set_cookie(user_id: str) -> None:
    s = get_settings()
    token = make_token(user_id=user_id)
    _cookies().set(
        s.session_cookie_name,
        token,
        max_age=s.session_cookie_expiry_days * 24 * 3600,
        same_site="strict",
        secure=False,  # set to True behind HTTPS
    )


def _clear_cookie() -> None:
    _cookies().remove(get_settings().session_cookie_name)


def sign_out() -> None:
    """Call from sidebar 'Sign out' button."""
    _clear_cookie()
    st.session_state.clear()
    st.rerun()


def require_login() -> dict:
    """Renders login form if not authenticated. Returns {'id', 'email', 'name'} on success."""
    if "user" in st.session_state and st.session_state["user"]:
        return st.session_state["user"]

    cookie_user = _load_user_from_cookie()
    if cookie_user is not None:
        st.session_state["user"] = cookie_user
        return cookie_user

    st.title("Deep Agent — Sign in")
    with st.form("login"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        with db_session() as db:
            user = verify_user(db, email.strip(), password)
            if user is None:
                st.error("Invalid email or password.")
                st.stop()
            user_dict = {
                "id": str(user.id), "email": user.email, "name": user.display_name or user.email,
            }
            st.session_state["user"] = user_dict
            _set_cookie(user_dict["id"])
            st.rerun()
    st.stop()

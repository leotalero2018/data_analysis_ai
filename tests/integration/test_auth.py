import pytest
from deep_agent.auth.users import create_user, verify_user, UserExistsError


def test_create_and_verify(db):
    user = create_user(db, email="a@b.com", password="secret123", display_name="A")
    assert user.email == "a@b.com"
    assert user.password_hash != "secret123"
    assert verify_user(db, "a@b.com", "secret123") is not None
    assert verify_user(db, "a@b.com", "wrong") is None


def test_create_duplicate_raises(db):
    create_user(db, email="a@b.com", password="x", display_name=None)
    with pytest.raises(UserExistsError):
        create_user(db, email="a@b.com", password="y", display_name=None)

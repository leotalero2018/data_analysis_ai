import bcrypt
from sqlalchemy.orm import Session
from sqlalchemy import select
from deep_agent.db.models import User


class UserExistsError(Exception):
    pass


def _hash(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def _verify(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), hashed.encode())
    except ValueError:
        return False


def create_user(db: Session, *, email: str, password: str, display_name: str | None) -> User:
    existing = db.execute(select(User).where(User.email == email)).scalar_one_or_none()
    if existing is not None:
        raise UserExistsError(email)
    user = User(email=email, password_hash=_hash(password), display_name=display_name)
    db.add(user)
    db.flush()
    return user


def verify_user(db: Session, email: str, password: str) -> User | None:
    user = db.execute(select(User).where(User.email == email)).scalar_one_or_none()
    if user is None:
        return None
    return user if _verify(password, user.password_hash) else None

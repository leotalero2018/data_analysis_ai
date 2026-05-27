# src/deep_agent/db/session.py
from contextlib import contextmanager
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from deep_agent.config import get_settings


_engine = None
_SessionLocal = None


def _init():
    global _engine, _SessionLocal
    if _engine is None:
        _engine = create_engine(get_settings().database_url, pool_pre_ping=True)
        _SessionLocal = sessionmaker(_engine, autocommit=False, autoflush=False, expire_on_commit=False)


def get_engine():
    _init()
    return _engine


@contextmanager
def db_session() -> Session:
    _init()
    s = _SessionLocal()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()

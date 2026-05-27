import pytest
from sqlalchemy.orm import Session, Session as _Session
from deep_agent.db.session import get_engine
from deep_agent.db.models import Base  # noqa: F401  (ensures models registered before any create_all calls test code might invoke)


@pytest.fixture(scope="session")
def _engine():
    engine = get_engine()
    # Note: schema is already managed by alembic migrations in this project;
    # we don't call create_all here. Tests that need tables must run against
    # a Postgres instance that has been migrated.
    return engine


@pytest.fixture
def db(_engine) -> Session:
    """Per-test session inside a rolled-back transaction."""
    conn = _engine.connect()
    txn = conn.begin()
    session = _Session(bind=conn)
    try:
        yield session
    finally:
        session.close()
        txn.rollback()
        conn.close()

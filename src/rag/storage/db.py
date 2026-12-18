from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from rag.config import Settings, get_settings


def build_engine(database_url: str | Settings | None = None, *, echo: bool = False) -> Engine:
    if database_url is None:
        database_url = get_settings()
    url = database_url if isinstance(database_url, str) else database_url.database_url
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=10, echo=echo)


def build_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()

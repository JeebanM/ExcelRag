"""Idempotent PostgreSQL schema creation helper."""

from app.database.models import Base
from app.database.session import get_engine


def init_db() -> None:
    """Create all database tables and indexes if they do not exist."""
    engine = get_engine()
    Base.metadata.create_all(bind=engine)

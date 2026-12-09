"""Idempotent PostgreSQL schema creation and lightweight column/index migration helper."""

from sqlalchemy import text

from app.database.models import Base
from app.database.session import get_engine


def init_db() -> None:
    """Create all database tables/indexes and apply idempotent schema updates."""
    engine = get_engine()
    Base.metadata.create_all(bind=engine)

    if engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            conn.execute(
                text(
                    "ALTER TABLE document_chunks "
                    "ADD COLUMN IF NOT EXISTS metric VARCHAR(64) NOT NULL DEFAULT 'profit'"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_document_chunks_active_record_date "
                    "ON document_chunks (is_active, record_date)"
                )
            )
            conn.execute(
                text(
                    "ALTER TABLE daily_profits "
                    "DROP CONSTRAINT IF EXISTS ck_daily_profits_year_2026"
                )
            )

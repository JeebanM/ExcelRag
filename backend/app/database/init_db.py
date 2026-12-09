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
            statements = (
                "ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS metric VARCHAR(64) NOT NULL DEFAULT 'profit'",
                "CREATE INDEX IF NOT EXISTS ix_document_chunks_active_record_date ON document_chunks (is_active, record_date)",
                "ALTER TABLE daily_profits DROP CONSTRAINT IF EXISTS ck_daily_profits_year_2026",
                "ALTER TABLE daily_profits ADD COLUMN IF NOT EXISTS mime_type VARCHAR(128)",
                "ALTER TABLE daily_profits ADD COLUMN IF NOT EXISTS md5_checksum VARCHAR(64)",
                "ALTER TABLE daily_profits ADD COLUMN IF NOT EXISTS sha256_checksum VARCHAR(64)",
                "ALTER TABLE daily_profits ADD COLUMN IF NOT EXISTS drive_revision_id VARCHAR(128)",
                "ALTER TABLE daily_profits ADD COLUMN IF NOT EXISTS ingestion_status VARCHAR(32) NOT NULL DEFAULT 'indexed'",
                "ALTER TABLE daily_profits ADD COLUMN IF NOT EXISTS is_active BOOLEAN NOT NULL DEFAULT TRUE",
                "ALTER TABLE daily_profits ADD COLUMN IF NOT EXISTS deleted_at TIMESTAMPTZ",
                "ALTER TABLE sync_runs ADD COLUMN IF NOT EXISTS sync_mode VARCHAR(32) NOT NULL DEFAULT 'full_listing'",
                "ALTER TABLE sync_runs ADD COLUMN IF NOT EXISTS changes_page_token VARCHAR(255)",
                "ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS file_checksum VARCHAR(64)",
                "ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS drive_revision_id VARCHAR(128)",
                "ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS column_names_json JSON",
                "CREATE INDEX IF NOT EXISTS ix_document_chunks_source_active ON document_chunks (source_file_id, is_active)",
            )
            for sql in statements:
                conn.execute(text(sql))

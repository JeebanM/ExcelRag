-- Idempotent migration for date-aware metadata filtering on document_chunks
-- and multi-year support on daily_profits.
-- Existing columns/indexes verified prior to migration:
--   - daily_profits.date + ix_daily_profits_date (UNIQUE) already exist.
--   - document_chunks.record_date + ix_document_chunks_record_date already exist.

ALTER TABLE document_chunks
    ADD COLUMN IF NOT EXISTS metric VARCHAR(64) NOT NULL DEFAULT 'profit';

CREATE INDEX IF NOT EXISTS ix_document_chunks_active_record_date
    ON document_chunks (is_active, record_date);

ALTER TABLE daily_profits
    DROP CONSTRAINT IF EXISTS ck_daily_profits_year_2026;

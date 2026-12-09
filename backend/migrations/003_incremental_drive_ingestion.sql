-- Migration 003: Incremental Drive ingestion metadata on document_chunks.
-- Reversible UP and DOWN SQL statements.

-- === UP ===
ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS file_checksum VARCHAR(64);
ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS drive_revision_id VARCHAR(128);
ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS column_names_json JSON;

CREATE INDEX IF NOT EXISTS ix_document_chunks_source_active
    ON document_chunks (source_file_id, is_active);

-- === DOWN (Reversible rollback) ===
-- DROP INDEX IF EXISTS ix_document_chunks_source_active;
-- ALTER TABLE document_chunks DROP COLUMN IF EXISTS column_names_json;
-- ALTER TABLE document_chunks DROP COLUMN IF EXISTS drive_revision_id;
-- ALTER TABLE document_chunks DROP COLUMN IF EXISTS file_checksum;

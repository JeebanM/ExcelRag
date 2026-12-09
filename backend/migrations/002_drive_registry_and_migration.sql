-- Migration 002: Google Drive primary file registry, ingestion audit logs, and metadata columns.
-- Includes reversible UP and DOWN sections.

-- === UP ===
CREATE TABLE IF NOT EXISTS drive_files (
    id SERIAL PRIMARY KEY,
    drive_file_id VARCHAR(255) NOT NULL UNIQUE,
    folder_id VARCHAR(255),
    file_name VARCHAR(255) NOT NULL,
    mime_type VARCHAR(128),
    md5_checksum VARCHAR(64),
    sha256_checksum VARCHAR(64),
    drive_modified_time TIMESTAMPTZ,
    drive_revision_id VARCHAR(128),
    file_size INTEGER,
    ingestion_status VARCHAR(32) NOT NULL DEFAULT 'pending',
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    local_source_path VARCHAR(512),
    local_deleted BOOLEAN NOT NULL DEFAULT FALSE,
    verified_at TIMESTAMPTZ,
    last_error TEXT,
    last_synced_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    deleted_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_drive_files_md5_checksum ON drive_files (md5_checksum);
CREATE INDEX IF NOT EXISTS ix_drive_files_status_active ON drive_files (ingestion_status, is_active);

CREATE TABLE IF NOT EXISTS file_ingestion_logs (
    id SERIAL PRIMARY KEY,
    sync_run_id INTEGER,
    drive_file_id VARCHAR(255) NOT NULL,
    file_name VARCHAR(255) NOT NULL,
    action VARCHAR(32) NOT NULL,
    status VARCHAR(32) NOT NULL,
    checksum_md5 VARCHAR(64),
    drive_revision_id VARCHAR(128),
    detail TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_file_ingestion_logs_drive_file_id ON file_ingestion_logs (drive_file_id);
CREATE INDEX IF NOT EXISTS ix_file_ingestion_logs_created_at ON file_ingestion_logs (created_at);

ALTER TABLE daily_profits ADD COLUMN IF NOT EXISTS mime_type VARCHAR(128);
ALTER TABLE daily_profits ADD COLUMN IF NOT EXISTS md5_checksum VARCHAR(64);
ALTER TABLE daily_profits ADD COLUMN IF NOT EXISTS sha256_checksum VARCHAR(64);
ALTER TABLE daily_profits ADD COLUMN IF NOT EXISTS drive_revision_id VARCHAR(128);
ALTER TABLE daily_profits ADD COLUMN IF NOT EXISTS ingestion_status VARCHAR(32) NOT NULL DEFAULT 'indexed';
ALTER TABLE daily_profits ADD COLUMN IF NOT EXISTS is_active BOOLEAN NOT NULL DEFAULT TRUE;
ALTER TABLE daily_profits ADD COLUMN IF NOT EXISTS deleted_at TIMESTAMPTZ;

ALTER TABLE sync_runs ADD COLUMN IF NOT EXISTS sync_mode VARCHAR(32) NOT NULL DEFAULT 'full_listing';
ALTER TABLE sync_runs ADD COLUMN IF NOT EXISTS changes_page_token VARCHAR(255);

-- === DOWN (Reversible rollback) ===
-- ALTER TABLE sync_runs DROP COLUMN IF EXISTS changes_page_token;
-- ALTER TABLE sync_runs DROP COLUMN IF EXISTS sync_mode;
-- ALTER TABLE daily_profits DROP COLUMN IF EXISTS deleted_at;
-- ALTER TABLE daily_profits DROP COLUMN IF EXISTS is_active;
-- ALTER TABLE daily_profits DROP COLUMN IF EXISTS ingestion_status;
-- ALTER TABLE daily_profits DROP COLUMN IF EXISTS drive_revision_id;
-- ALTER TABLE daily_profits DROP COLUMN IF EXISTS sha256_checksum;
-- ALTER TABLE daily_profits DROP COLUMN IF EXISTS md5_checksum;
-- ALTER TABLE daily_profits DROP COLUMN IF EXISTS mime_type;
-- DROP TABLE IF EXISTS file_ingestion_logs;
-- DROP TABLE IF EXISTS drive_files;

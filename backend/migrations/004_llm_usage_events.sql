-- Migration 004: Granular per-operation LLM usage events table.
-- Reversible UP and DOWN SQL statements.

-- === UP ===
CREATE TABLE IF NOT EXISTS llm_usage_events (
    id SERIAL PRIMARY KEY,
    request_id VARCHAR(64) NOT NULL,
    query_id INTEGER,
    operation_type VARCHAR(32) NOT NULL,
    execution_mode VARCHAR(32) NOT NULL,
    model_name VARCHAR(128) NOT NULL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    total_tokens INTEGER,
    cached_content_tokens INTEGER,
    thought_tokens INTEGER,
    usage_available BOOLEAN NOT NULL DEFAULT TRUE,
    cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    success BOOLEAN NOT NULL DEFAULT TRUE,
    error_code VARCHAR(64),
    tier_mode VARCHAR(16) NOT NULL DEFAULT 'free',
    estimated_cost_usd NUMERIC(12, 6),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_llm_usage_events_request_id ON llm_usage_events (request_id);
CREATE INDEX IF NOT EXISTS ix_llm_usage_events_query_id ON llm_usage_events (query_id);
CREATE INDEX IF NOT EXISTS ix_llm_usage_events_operation_type ON llm_usage_events (operation_type);
CREATE INDEX IF NOT EXISTS ix_llm_usage_events_model_name ON llm_usage_events (model_name);
CREATE INDEX IF NOT EXISTS ix_llm_usage_events_created_at ON llm_usage_events (created_at);

-- === DOWN (Reversible rollback) ===
-- DROP TABLE IF EXISTS llm_usage_events;

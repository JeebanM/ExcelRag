"""API tests for temporal_filtering settings, /test-reranking debug metadata, and /test-query."""

from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from app.database.init_db import init_db
from app.database.models import (
    ChunkIndexState,
    DailyProfit,
    DocumentChunk,
    PipelineConfigRecord,
    PipelineTrace,
    QueryAnalytic,
)
from app.database.session import db_transaction
from app.ingestion.sync_service import sync_local_directory
from app.main import app
from app.pipeline.config_service import clear_config_cache
from app.rag.query_optimizer import get_query_cache


@pytest.fixture(autouse=True)
def clean_state():
    init_db()
    clear_config_cache()
    get_query_cache().clear()
    with db_transaction() as session:
        session.query(PipelineTrace).delete()
        session.query(QueryAnalytic).delete()
        session.query(DocumentChunk).delete()
        session.query(ChunkIndexState).delete()
        session.query(PipelineConfigRecord).delete()
        session.query(DailyProfit).delete()
    sync_local_directory()
    yield
    clear_config_cache()
    get_query_cache().clear()
    with db_transaction() as session:
        session.query(PipelineTrace).delete()
        session.query(QueryAnalytic).delete()
        session.query(DocumentChunk).delete()
        session.query(ChunkIndexState).delete()
        session.query(PipelineConfigRecord).delete()
        session.query(DailyProfit).delete()


def test_temporal_settings_save_test_reranking_and_test_query():
    with TestClient(app) as client:
        # Verify default temporal_filtering & score_threshold=0.3 on fresh config
        cfg_res = client.get("/api/pipeline/config")
        assert cfg_res.status_code == 200
        cfg = cfg_res.json()["config"]
        assert cfg["temporal_filtering"]["enabled"] is True
        assert cfg["temporal_filtering"]["first_week_days"] == 7
        assert cfg["temporal_filtering"]["default_year_behavior"] == "latest_data_year"
        assert cfg["temporal_filtering"]["max_files_cap"] == 366
        assert cfg["reranking"]["score_threshold"] == 0.3

        # Save Configuration flow preserves & updates temporal_filtering
        cfg["temporal_filtering"]["first_week_days"] = 5
        save_res = client.put("/api/pipeline/config", json={"config": cfg})
        assert save_res.status_code == 200
        assert save_res.json()["config"]["temporal_filtering"]["first_week_days"] == 5

        # Reset back to 7 for standard week test
        cfg["temporal_filtering"]["first_week_days"] = 7
        client.put("/api/pipeline/config", json={"config": cfg})

        # Test Reranking returns parsed range + SQL filter + skips exact match + all 7 files in range
        rr_res = client.post(
            "/api/pipeline/test-reranking",
            json={"query": "first week January profit"},
        )
        assert rr_res.status_code == 200
        rr = rr_res.json()
        assert rr["skipped"] is True
        assert rr["skip_reason"] == "exact_date_range_matched"
        assert rr["date_start"] == "2026-01-01"
        assert rr["date_end"] == "2026-01-07"
        assert "BETWEEN '2026-01-01' AND '2026-01-07'" in rr["sql_filter_applied"]
        assert rr["out_of_range_count"] == 0
        assert rr["output_count"] == 7
        assert [c["file_name"] for c in rr["candidates"]] == [
            f"profit_2026-01-0{d}.xlsx" for d in range(1, 8)
        ]

        # Test Query Debug endpoint returns parsed intent, files matched, and computed aggregate
        tq_res = client.post(
            "/api/pipeline/test-query",
            json={"query": "first week January profit"},
        )
        assert tq_res.status_code == 200
        tq = tq_res.json()
        assert tq["parsed_temporal"]["date_start"] == "2026-01-01"
        assert tq["parsed_temporal"]["date_end"] == "2026-01-07"
        assert tq["computed_aggregate"]["operation"] == "SUM"
        assert tq["computed_aggregate"]["result_value"] == 28.0
        assert len(tq["files_matched"]) == 7
        assert all(f["in_date_range"] is True for f in tq["files_matched"])

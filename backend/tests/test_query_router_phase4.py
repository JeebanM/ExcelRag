"""Phase 4 tests: Intelligent query router, earliest/latest SQL dates, RAG route, and data_version cache invalidation."""

from __future__ import annotations

from datetime import date, datetime, timezone
from io import BytesIO
from unittest.mock import patch

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from app.api.query import get_current_date
from app.database.init_db import init_db
from app.database.models import (
    AppSetting,
    ChunkIndexState,
    DailyProfit,
    DocumentChunk,
    DriveFile,
    FileIngestionLog,
    PipelineConfigRecord,
    PipelineTrace,
    QueryAnalytic,
    SyncRun,
)
from app.database.repository import bump_data_version
from app.database.session import db_transaction
from app.ingestion.sync_service import sync_local_directory
from app.llm.circuit_breaker import get_circuit_breaker_registry
from app.llm.query_parser import TokenUsageMetrics
from app.main import app
from app.pipeline.config_service import clear_config_cache
from app.rag.query_optimizer import get_query_cache


@pytest.fixture(autouse=True)
def reset_state():
    init_db()
    get_circuit_breaker_registry().clear()
    clear_config_cache()
    get_query_cache().clear()
    with db_transaction() as session:
        session.query(PipelineTrace).delete()
        session.query(QueryAnalytic).delete()
        session.query(FileIngestionLog).delete()
        session.query(DriveFile).delete()
        session.query(DocumentChunk).delete()
        session.query(ChunkIndexState).delete()
        session.query(PipelineConfigRecord).delete()
        session.query(DailyProfit).delete()
        session.query(SyncRun).delete()
        session.query(AppSetting).delete()
    sync_local_directory()
    yield
    app.dependency_overrides.clear()
    get_circuit_breaker_registry().clear()
    clear_config_cache()
    get_query_cache().clear()
    with db_transaction() as session:
        session.query(PipelineTrace).delete()
        session.query(QueryAnalytic).delete()
        session.query(FileIngestionLog).delete()
        session.query(DriveFile).delete()
        session.query(DocumentChunk).delete()
        session.query(ChunkIndexState).delete()
        session.query(PipelineConfigRecord).delete()
        session.query(DailyProfit).delete()
        session.query(SyncRun).delete()
        session.query(AppSetting).delete()


def test_deterministic_sql_routes_earliest_latest_and_cache_invalidates_on_data_version_bump():
    app.dependency_overrides[get_current_date] = lambda: date(2026, 12, 9)

    with patch("app.calculation.answer_phrasing.get_effective_gemini_api_key", return_value=""):
        with TestClient(app) as client:
            # 1. Earliest date -> SQL only, 0 Gemini calls
            r_early = client.post("/api/query", json={"query": "What is the earliest date?"})
            assert r_early.status_code == 200
            d_early = r_early.json()
            assert d_early["execution_mode"] == "deterministic_sql"
            assert d_early["gemini_called"] is False
            assert "2026-01-01" in d_early["answer"]

            # 2. Latest date -> SQL only, 0 Gemini calls
            r_late = client.post("/api/query", json={"query": "What is the latest date?"})
            assert r_late.status_code == 200
            assert r_late.json()["execution_mode"] == "deterministic_sql"
            assert "2026-12-31" in r_late.json()["answer"]

            # 3. Numeric aggregation -> deterministic_sql, then repeat hits cache!
            r_agg = client.post(
                "/api/query",
                json={"query": "first week January profit", "enable_llm_phrasing": False},
            )
            assert r_agg.status_code == 200
            d_agg = r_agg.json()
            assert d_agg["execution_mode"] == "deterministic_sql"
            assert d_agg["cache_hit"] is False
            assert d_agg["calculation"]["result_value"] == 28.0
            v_before = d_agg["data_version"]

            r_cached = client.post(
                "/api/query",
                json={"query": "first week January profit", "enable_llm_phrasing": False},
            )
            assert r_cached.status_code == 200
            assert r_cached.json()["execution_mode"] == "cache"
            assert r_cached.json()["cache_hit"] is True
            assert r_cached.json()["gemini_called"] is False

            # 4. Bump data_version (simulating Drive sync change) -> cache entry MUST miss!
            with db_transaction() as session:
                v_after = bump_data_version(session)
            assert v_after > v_before

            r_after = client.post(
                "/api/query",
                json={"query": "first week January profit", "enable_llm_phrasing": False},
            )
            assert r_after.status_code == 200
            assert r_after.json()["cache_hit"] is False
            assert r_after.json()["execution_mode"] == "deterministic_sql"
            assert r_after.json()["data_version"] == v_after


def test_rag_gemini_route_handles_semantic_summary_queries_and_clarification():
    app.dependency_overrides[get_current_date] = lambda: date(2026, 12, 9)

    class SemanticStubAdapter:
        def parse_structured(self, *, model, system_instruction, user_query, json_schema, generation_config=None):
            return '{"answer":"January first week profits rose steadily from Rs. 1 to Rs. 7 across 7 daily workbooks."}', TokenUsageMetrics(
                model_name=model,
                input_tokens=150,
                output_tokens=24,
                total_tokens=174,
                is_estimated=False,
                llm_latency_ms=40,
            )

    with (
        patch("app.api.query.get_effective_gemini_api_key", return_value="test-key"),
        patch("app.api.query.get_cached_genai_adapter", return_value=SemanticStubAdapter()),
    ):
        with TestClient(app) as client:
            r_sem = client.post(
                "/api/query",
                json={"query": "Summarize business insights from first week of January"},
            )
            assert r_sem.status_code == 200
            d_sem = r_sem.json()
            assert d_sem["execution_mode"] == "rag_gemini"
            assert d_sem["gemini_called"] is True
            assert "Rs. 1 to Rs. 7" in d_sem["answer"]
            assert d_sem["tokens"]["total_tokens"] == 174
            assert len(d_sem["sources"]) == 7

            # Ambiguous query -> clarification route (0 Gemini calls!)
            r_clar = client.post("/api/query", json={"query": "profit on the 5th"})
            assert r_clar.status_code == 200
            d_clar = r_clar.json()
            assert d_clar["execution_mode"] == "clarification"
            assert d_clar["status"] == "clarification_needed"
            assert d_clar["gemini_called"] is False

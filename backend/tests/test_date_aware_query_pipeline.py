"""End-to-end tests for date-aware /api/query aggregation, missing days, phrasing, and regression."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.api.query import get_current_date
from app.calculation.answer_phrasing import phrase_financial_answer
from app.calculation.calculator import calculate_financial_metric
from app.config.settings import Settings
from app.database.init_db import init_db
from app.database.models import (
    ChunkIndexState,
    DailyProfit,
    DocumentChunk,
    PipelineConfigRecord,
    PipelineTrace,
    QueryAnalytic,
)
from app.database.session import db_transaction, get_session_factory
from app.ingestion.sync_service import sync_local_directory
from app.llm.circuit_breaker import get_circuit_breaker_registry
from app.llm.query_parser import TokenUsageMetrics, clear_adapter_cache
from app.main import app
from app.pipeline.config_service import clear_config_cache
from app.rag.query_optimizer import get_query_cache
from app.retrieval.date_retriever import retrieve_records_by_date_range


@pytest.fixture(autouse=True)
def reset_db_and_caches():
    init_db()
    get_circuit_breaker_registry().clear()
    clear_config_cache()
    clear_adapter_cache()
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
    app.dependency_overrides.clear()
    get_circuit_breaker_registry().clear()
    clear_config_cache()
    clear_adapter_cache()
    get_query_cache().clear()
    with db_transaction() as session:
        session.query(PipelineTrace).delete()
        session.query(QueryAnalytic).delete()
        session.query(DocumentChunk).delete()
        session.query(ChunkIndexState).delete()
        session.query(PipelineConfigRecord).delete()
        session.query(DailyProfit).delete()


def test_first_week_january_aggregation_and_skip_rerank_end_to_end():
    app.dependency_overrides[get_current_date] = lambda: date(2026, 12, 9)

    with patch("app.calculation.answer_phrasing.get_effective_gemini_api_key", return_value=""):
        with TestClient(app) as client:
            resp = client.post(
                "/api/query",
                json={"query": "first week January profit"},
            )
            assert resp.status_code == 200
            data = resp.json()

            assert data["status"] == "completed"
            assert data["temporal_parse"]["date_start"] == "2026-01-01"
            assert data["temporal_parse"]["date_end"] == "2026-01-07"
            assert data["temporal_parse"]["operation"] == "sum"
            assert "BETWEEN '2026-01-01' AND '2026-01-07'" in data["sql_filter_applied"]

            # Exact manual sum of 1+2+3+4+5+6+7 = 28
            assert data["calculation"]["result_value"] == 28.0
            assert data["calculation"]["formatted_result"] == "Rs. 28"
            assert data["calculation"]["record_count"] == 7
            assert [s["date"] for s in data["sources"]] == [
                f"2026-01-0{d}" for d in range(1, 8)
            ]
            assert "2026-01-01" in data["answer"]
            assert "2026-01-07" in data["answer"]

            # Verify trace skipped reranking because exact date range matched
            traces = client.get("/api/pipeline/traces").json()
            assert len(traces) >= 1
            rerank_stage = next(
                st for st in traces[0]["stages"] if st["stage"] == "Reranking"
            )
            assert rerank_stage["status"] == "skipped"
            assert rerank_stage["metrics"]["skip_reason"] == "exact_date_range_matched"


def test_missing_jan_3_flagged_explicitly_in_answer():
    with db_transaction() as session:
        session.query(DailyProfit).filter(DailyProfit.date == date(2026, 1, 3)).delete()
        session.query(DocumentChunk).delete()
        session.query(ChunkIndexState).delete()

    app.dependency_overrides[get_current_date] = lambda: date(2026, 12, 9)
    with patch("app.calculation.answer_phrasing.get_effective_gemini_api_key", return_value=""):
        with TestClient(app) as client:
            resp = client.post(
                "/api/query",
                json={"query": "first week January profit"},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["calculation"]["result_value"] == 25.0
            assert data["calculation"]["is_range_complete"] is False
            assert data["calculation"]["missing_dates"] == ["2026-01-03"]
            assert "no file for jan 3" in data["answer"].lower()
            assert "incomplete date range" in data["answer"].lower()


def test_optional_llm_phrasing_never_alters_computed_math():
    with get_session_factory()() as session:
        ret = retrieve_records_by_date_range(
            session,
            start_date=date(2026, 1, 1),
            end_date=date(2026, 1, 7),
            aggregation_type="SUM",
        )
    calc = calculate_financial_metric(ret)

    class BadMathAdapter:
        def parse_structured(self, **kwargs):
            # Hallucinates wrong total Rs. 999 -> must be rejected in favor of deterministic text
            return '{"answer":"Total profit is Rs. 999"}', TokenUsageMetrics(
                model_name="gemini-3.8-flash",
                input_tokens=10,
                output_tokens=10,
                total_tokens=20,
            )

    class GoodPhrasingAdapter:
        def parse_structured(self, **kwargs):
            return (
                '{"answer":"Total profit for Jan 1 to Jan 7 is Rs. 28 across 2026-01-01..2026-01-07."}',
                TokenUsageMetrics(
                    model_name="gemini-3.8-flash",
                    input_tokens=20,
                    output_tokens=15,
                    total_tokens=35,
                ),
            )

    cfg = Settings(gemini_model="gemini-3.8-flash", gemini_api_key="test-key")
    with patch("app.calculation.answer_phrasing.get_cached_genai_adapter", return_value=BadMathAdapter()):
        ans_bad, used_bad, _ = phrase_financial_answer(
            "first week January profit", calc, settings=cfg
        )
    assert used_bad is False
    assert "Rs. 28" in ans_bad

    with patch("app.calculation.answer_phrasing.get_cached_genai_adapter", return_value=GoodPhrasingAdapter()):
        ans_good, used_good, usage = phrase_financial_answer(
            "first week January profit", calc, settings=cfg
        )
    assert used_good is True
    assert "Rs. 28" in ans_good
    assert usage is not None and usage.total_tokens == 35

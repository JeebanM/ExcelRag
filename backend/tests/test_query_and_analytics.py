"""End-to-end API tests for /api/query orchestration and /api/analytics telemetry."""

from __future__ import annotations

from datetime import date
import json
import logging

import pytest
from fastapi.testclient import TestClient

from app.api.query import get_llm_adapter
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
from app.llm.circuit_breaker import get_circuit_breaker_registry
from app.llm.query_parser import (
    GeminiServiceUnavailableError,
    GeminiTimeoutError,
    TokenUsageMetrics,
)
from app.main import app
from app.pipeline.config_service import clear_config_cache
from app.rag.query_optimizer import get_query_cache


class MappingStubAdapter:
    """Deterministic stub adapter returning structured JSON for test prompts."""

    def __init__(self, responses: dict[str, tuple[str, bool]]) -> None:
        self.responses = responses

    def parse_structured(
        self,
        *,
        model: str,
        system_instruction: str,
        user_query: str,
        json_schema: dict[str, object],
    ) -> tuple[str, TokenUsageMetrics]:
        raw_json, is_estimated = self.responses[user_query]
        return raw_json, TokenUsageMetrics(
            model_name=model,
            input_tokens=90,
            output_tokens=30,
            total_tokens=120,
            thought_tokens=0,
            is_estimated=is_estimated,
            llm_latency_ms=45,
        )


@pytest.fixture(autouse=True)
def clean_and_seed_365():
    init_db()
    get_circuit_breaker_registry().clear()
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
    app.dependency_overrides.clear()
    get_circuit_breaker_registry().clear()
    clear_config_cache()
    get_query_cache().clear()
    with db_transaction() as session:
        session.query(PipelineTrace).delete()
        session.query(QueryAnalytic).delete()
        session.query(DocumentChunk).delete()
        session.query(ChunkIndexState).delete()
        session.query(PipelineConfigRecord).delete()
        session.query(DailyProfit).delete()


def test_full_query_pipeline_and_token_analytics():
    stub = MappingStubAdapter(
        {
            "Give me the total profit for the first week of January.": (
                '{"intent":"financial_query","aggregation_type":"SUM",'
                '"start_date":"2026-01-01","end_date":"2026-01-07","year":2026,"clarification_needed":false}',
                False,
            ),
            "What is the total profit for the entire year?": (
                '{"intent":"financial_query","aggregation_type":"SUM",'
                '"start_date":"2026-01-01","end_date":"2026-12-31","year":2026,"clarification_needed":false}',
                False,
            ),
            "Give me recent profit": (
                '{"intent":"clarification_needed","aggregation_type":null,'
                '"start_date":null,"end_date":null,"year":2026,'
                '"clarification_needed":true,"clarification_question":"Please specify a date range in 2026."}',
                False,
            ),
            "2024 total profit": (
                '{"intent":"financial_query","aggregation_type":"SUM",'
                '"start_date":"2024-01-01","end_date":"2024-12-31","year":2024,"clarification_needed":false}',
                True,
            ),
        }
    )
    app.dependency_overrides[get_llm_adapter] = lambda: stub

    with TestClient(app) as client:
        r1 = client.post(
            "/api/query",
            json={"query": "Give me the total profit for the first week of January."},
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["status"] == "completed"
        assert d1["calculation"]["result_value"] == 28.0
        assert d1["calculation"]["formatted_result"] == "Rs. 28"
        assert d1["calculation"]["is_range_complete"] is True
        assert len(d1["sources"]) == 7
        assert d1["tokens"]["input_tokens"] == 90
        assert d1["tokens"]["output_tokens"] == 30
        assert d1["tokens"]["total_tokens"] == 120
        assert d1["tokens"]["is_estimated"] is False
        perf1 = d1["performance_metrics"]
        assert perf1["gemini_parse_ms"] >= 0.0
        assert perf1["postgres_retrieval_ms"] > 0.0
        assert perf1["python_calculation_ms"] >= 0.0
        assert perf1["analytics_logging_ms"] >= 0.0
        assert perf1["total_api_ms"] >= (
            perf1["gemini_parse_ms"]
            + perf1["postgres_retrieval_ms"]
            + perf1["python_calculation_ms"]
            + perf1["analytics_logging_ms"]
            - 0.1
        )

        r2 = client.post(
            "/api/query",
            json={"query": "What is the total profit for the entire year?"},
        )
        assert r2.status_code == 200
        assert r2.json()["calculation"]["result_value"] == 66795.0
        assert len(r2.json()["sources"]) == 365

        r3 = client.post("/api/query", json={"query": "Give me recent profit"})
        assert r3.status_code == 200
        assert r3.json()["status"] == "clarification_needed"
        assert r3.json()["calculation"] is None
        assert r3.json()["performance_metrics"]["postgres_retrieval_ms"] == 0.0
        assert r3.json()["performance_metrics"]["python_calculation_ms"] == 0.0

        r4 = client.post("/api/query", json={"query": "2024 total profit"})
        assert r4.status_code == 422

        analytics = client.get("/api/analytics").json()
        agg = analytics["aggregate"]
        assert agg["total_queries"] == 4
        assert agg["successful_queries"] == 2
        assert agg["total_tokens"] == 360
        assert agg["actual_usage_queries"] == 3
        assert agg["estimated_usage_queries"] == 1
        assert agg["total_records_retrieved"] == 372

        filtered = client.get("/api/analytics?status=completed&search=first%20week").json()
        assert len(filtered["history"]) == 1
        assert filtered["history"][0]["result_value"] == 28.0


def test_query_returns_warning_on_incomplete_indexed_range():
    # Remove one day (2026-01-03) from DB to verify incomplete-range warning end-to-end.
    with db_transaction() as session:
        session.query(DailyProfit).filter(DailyProfit.date == date(2026, 1, 3)).delete()

    stub = MappingStubAdapter(
        {
            "First week of January": (
                '{"intent":"financial_query","aggregation_type":"SUM",'
                '"start_date":"2026-01-01","end_date":"2026-01-07","year":2026,"clarification_needed":false}',
                False,
            )
        }
    )
    app.dependency_overrides[get_llm_adapter] = lambda: stub

    with TestClient(app) as client:
        resp = client.post("/api/query", json={"query": "First week of January"})
        assert resp.status_code == 200
        data = resp.json()
        # 1+2+4+5+6+7 = 25 (2026-01-03 missing, never silently treated as 0)
        assert data["calculation"]["result_value"] == 25.0
        assert data["calculation"]["is_range_complete"] is False
        assert data["calculation"]["missing_dates"] == ["2026-01-03"]
        assert len(data["calculation"]["warnings"]) >= 1
        assert "incomplete date range" in data["answer"].lower()


def test_structured_pipeline_logs_and_timeout_error_handling(caplog):
    class RaisingAdapter:
        def __init__(self, exc: Exception) -> None:
            self.exc = exc

        def parse_structured(self, **kwargs):
            raise self.exc

    stub = MappingStubAdapter(
        {
            "First week of January": (
                '{"intent":"financial_query","aggregation_type":"SUM",'
                '"start_date":"2026-01-01","end_date":"2026-01-07","year":2026,"clarification_needed":false}',
                False,
            )
        }
    )
    app.dependency_overrides[get_llm_adapter] = lambda: stub

    with caplog.at_level(logging.INFO, logger="excelrag.pipeline"):
        with TestClient(app) as client:
            ok_resp = client.post("/api/query", json={"query": "First week of January"})
            assert ok_resp.status_code == 200

    stages = []
    for rec in caplog.records:
        if rec.name == "excelrag.pipeline":
            parsed_log = json.loads(rec.message)
            stages.append(parsed_log["stage"])

    assert stages == [
        "query_received",
        "gemini_parse",
        "postgres_retrieval",
        "python_calculation",
        "analytics_logging",
        "pipeline_complete",
    ]

    from unittest.mock import patch

    app.dependency_overrides[get_llm_adapter] = lambda: RaisingAdapter(
        GeminiTimeoutError("Gemini query parsing timed out after 15.0s.")
    )
    with patch("app.llm.query_parser.time.sleep"):
        with TestClient(app) as client:
            t_resp = client.post("/api/query", json={"query": "First week of January"})
            assert t_resp.status_code == 504

    app.dependency_overrides[get_llm_adapter] = lambda: RaisingAdapter(
        GeminiServiceUnavailableError("Gemini service is temporarily unavailable: 503")
    )
    with patch("app.llm.query_parser.time.sleep"):
        with TestClient(app) as client:
            s_resp = client.post("/api/query", json={"query": "First week of January"})
            assert s_resp.status_code == 503
            assert "temporarily unavailable" in s_resp.json()["detail"].lower()


def test_retries_do_not_create_duplicate_analytics_or_db_records():
    from unittest.mock import patch

    class RetryThenSucceedAdapter:
        def __init__(self) -> None:
            self.attempts = 0

        def parse_structured(self, *, model: str, **kwargs):
            self.attempts += 1
            if self.attempts <= 2:
                raise GeminiServiceUnavailableError("503 high demand", error_code="503")
            return (
                '{"intent":"financial_query","aggregation_type":"SUM",'
                '"start_date":"2026-01-01","end_date":"2026-01-07","year":2026,"clarification_needed":false}',
                TokenUsageMetrics(
                    model_name=model,
                    input_tokens=85,
                    output_tokens=25,
                    total_tokens=110,
                    is_estimated=False,
                    llm_latency_ms=35,
                ),
            )

    adapter = RetryThenSucceedAdapter()
    app.dependency_overrides[get_llm_adapter] = lambda: adapter

    with patch("app.llm.query_parser.time.sleep"):
        with TestClient(app) as client:
            resp = client.post(
                "/api/query",
                json={"query": "First week of January"},
            )
            assert resp.status_code == 200
            assert resp.json()["calculation"]["result_value"] == 28.0
            assert adapter.attempts == 3

            analytics = client.get("/api/analytics").json()
            assert analytics["aggregate"]["total_queries"] == 1
            assert len(analytics["history"]) == 1
            assert analytics["history"][0]["status"] == "completed"

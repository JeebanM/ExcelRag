"""Phase 6 tests: GET /api/llm/usage dashboard aggregates, breakdowns, filters, and cost notes."""

from __future__ import annotations

from datetime import date, datetime, timezone

from fastapi.testclient import TestClient
import pytest

from app.analytics.tracker import record_llm_usage_event
from app.database.init_db import init_db
from app.database.models import LLMUsageEvent, PipelineConfigRecord, QueryAnalytic
from app.database.session import db_transaction
from app.llm.query_parser import TokenUsageMetrics
from app.main import app
from app.pipeline.config_service import clear_config_cache


@pytest.fixture(autouse=True)
def clean_llm_usage_phase6():
    init_db()
    clear_config_cache()
    with db_transaction() as session:
        session.query(LLMUsageEvent).delete()
        session.query(PipelineConfigRecord).delete()
        session.query(QueryAnalytic).delete()
    yield
    clear_config_cache()
    with db_transaction() as session:
        session.query(LLMUsageEvent).delete()
        session.query(PipelineConfigRecord).delete()
        session.query(QueryAnalytic).delete()


def test_llm_usage_endpoint_empty_and_populated_filters():
    client = TestClient(app)

    empty = client.get("/api/llm/usage")
    assert empty.status_code == 200
    empty_json = empty.json()
    assert empty_json["total_gemini_requests"] == 0
    assert empty_json["cache_hits"] == 0
    assert empty_json["billing_tier"] == "free"
    assert empty_json["estimated_cost_usd"] == 0.0
    assert "free tier" in empty_json["cost_note"].lower()

    today_utc = datetime.now(timezone.utc).date()
    with db_transaction() as session:
        record_llm_usage_event(
            session,
            request_id="req-qu-1",
            operation_type="query_understanding",
            execution_mode="deterministic_sql",
            model_name="gemini-2.5-flash",
            usage=TokenUsageMetrics(
                model_name="gemini-2.5-flash",
                input_tokens=100,
                output_tokens=20,
                total_tokens=120,
                cached_content_tokens=40,
                usage_available=True,
                is_estimated=False,
                llm_latency_ms=35,
            ),
            query_id=101,
            latency_ms=35,
            success=True,
            tier_mode="free",
        )
        record_llm_usage_event(
            session,
            request_id="req-emb-1",
            operation_type="embedding_generation",
            execution_mode="rag_gemini",
            model_name="gemini-embedding-001",
            usage=TokenUsageMetrics(
                model_name="gemini-embedding-001",
                input_tokens=50,
                output_tokens=0,
                total_tokens=50,
                usage_available=True,
                is_estimated=False,
                llm_latency_ms=15,
            ),
            query_id=102,
            latency_ms=15,
            success=True,
            tier_mode="free",
        )
        record_llm_usage_event(
            session,
            request_id="req-rerank-429",
            operation_type="reranking",
            execution_mode="rag_gemini",
            model_name="gemini-2.5-flash-lite",
            usage=None,
            query_id=102,
            latency_ms=80,
            success=False,
            error_code="429",
            tier_mode="free",
        )
        record_llm_usage_event(
            session,
            request_id="req-ans-503",
            operation_type="answer_generation",
            execution_mode="rag_gemini",
            model_name="gemini-2.5-flash",
            usage=None,
            query_id=103,
            latency_ms=90,
            success=False,
            error_code="503",
            tier_mode="free",
        )
        record_llm_usage_event(
            session,
            request_id="req-cache-1",
            operation_type="answer_generation",
            execution_mode="cache",
            model_name="gemini-2.5-flash",
            usage=None,
            cache_hit=True,
            latency_ms=3,
            success=True,
            tier_mode="free",
        )

    res = client.get("/api/llm/usage")
    assert res.status_code == 200
    data = res.json()
    assert data["total_input_tokens"] == 150
    assert data["total_output_tokens"] == 20
    assert data["total_tokens"] == 170
    assert data["total_cached_tokens"] == 40
    assert data["total_gemini_requests"] == 4
    assert data["cache_hits"] == 1
    assert data["cache_hit_rate_pct"] == 20.0
    assert data["usage_available_requests"] == 2
    assert data["usage_unavailable_requests"] == 2
    assert data["failed_requests"] == 2
    assert data["error_429_count"] == 1
    assert data["error_503_count"] == 1
    assert data["avg_tokens_per_query"] == 85.0
    assert data["daily_tokens_used"] == 170
    assert data["monthly_tokens_used"] == 170

    models = {m["model_name"]: m for m in data["by_model"]}
    assert models["gemini-2.5-flash"]["requests"] == 2
    assert models["gemini-2.5-flash"]["failed_requests"] == 1
    assert models["gemini-embedding-001"]["total_tokens"] == 50

    ops = {o["operation_type"]: o for o in data["by_operation"]}
    assert set(ops.keys()) == {
        "query_understanding",
        "embedding_generation",
        "reranking",
        "answer_generation",
    }
    assert len(data["daily_trends"]) == 1
    assert data["daily_trends"][0]["date"] == today_utc.isoformat()
    assert data["daily_trends"][0]["cache_hits"] == 1

    # Filter checks
    only_failed = client.get("/api/llm/usage?status=failed").json()
    assert only_failed["total_gemini_requests"] == 2
    assert only_failed["error_429_count"] == 1
    assert only_failed["error_503_count"] == 1

    only_embed = client.get("/api/llm/usage?operation_type=embedding_generation").json()
    assert only_embed["total_gemini_requests"] == 1
    assert only_embed["total_tokens"] == 50

    only_model = client.get("/api/llm/usage?model=gemini-2.5-flash-lite").json()
    assert only_model["total_gemini_requests"] == 1
    assert only_model["error_429_count"] == 1

    future = client.get("/api/llm/usage?start_date=2099-01-01").json()
    assert future["total_gemini_requests"] == 0
    assert len(future["recent_events"]) == 0

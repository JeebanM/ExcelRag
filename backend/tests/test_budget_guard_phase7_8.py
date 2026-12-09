"""Phase 7 & 8 tests: 70/85/95/100% token budget protection, concurrency cap, and RAG optimizations."""

from __future__ import annotations

from datetime import date
import threading
import time

from fastapi.testclient import TestClient
import pytest

from app.analytics.tracker import record_llm_usage_event
from app.api.query import get_current_date
from app.database.init_db import init_db
from app.database.models import (
    ChunkIndexState,
    DailyProfit,
    DocumentChunk,
    LLMUsageEvent,
    PipelineConfigRecord,
    PipelineTrace,
    QueryAnalytic,
)
from app.database.session import db_transaction
from app.ingestion.sync_service import sync_local_directory
from app.llm.budget_guard import (
    acquire_gemini_slot,
    apply_budget_protection_to_pipeline,
    evaluate_budget_status,
    evaluate_context_cache_eligibility,
)
from app.llm.circuit_breaker import get_circuit_breaker_registry
from app.llm.query_parser import GeminiServiceUnavailableError, TokenUsageMetrics
from app.main import app
from app.pipeline.config_schema import PipelineConfig, TokenBudgetConfig
from app.pipeline.config_service import clear_config_cache
from app.rag.query_optimizer import get_query_cache
from app.rag.reranker import RerankOutcome
from app.rag.retriever import RagRetrievalOutcome, RetrievedChunkCandidate


@pytest.fixture(autouse=True)
def clean_db_phase7_8():
    init_db()
    get_circuit_breaker_registry().clear()
    clear_config_cache()
    get_query_cache().clear()
    with db_transaction() as session:
        session.query(LLMUsageEvent).delete()
        session.query(PipelineTrace).delete()
        session.query(QueryAnalytic).delete()
        session.query(DocumentChunk).delete()
        session.query(ChunkIndexState).delete()
        session.query(PipelineConfigRecord).delete()
        session.query(DailyProfit).delete()
    sync_local_directory()
    yield
    app.dependency_overrides.clear()
    clear_config_cache()
    with db_transaction() as session:
        session.query(LLMUsageEvent).delete()
        session.query(PipelineTrace).delete()
        session.query(QueryAnalytic).delete()
        session.query(DocumentChunk).delete()
        session.query(ChunkIndexState).delete()
        session.query(PipelineConfigRecord).delete()
        session.query(DailyProfit).delete()


def _seed_tokens(total_tokens: int) -> None:
    with db_transaction() as session:
        record_llm_usage_event(
            session,
            request_id=f"budget-seed-{total_tokens}",
            operation_type="answer_generation",
            execution_mode="rag_gemini",
            model_name="gemini-2.5-flash",
            usage=TokenUsageMetrics(
                model_name="gemini-2.5-flash",
                input_tokens=total_tokens // 2,
                output_tokens=total_tokens - (total_tokens // 2),
                total_tokens=total_tokens,
                usage_available=True,
                is_estimated=False,
                llm_latency_ms=20,
            ),
            latency_ms=20,
            success=True,
            tier_mode="free",
        )


def test_budget_thresholds_70_85_95_100_and_pipeline_degradation():
    cfg = PipelineConfig(
        token_budget=TokenBudgetConfig(
            daily_token_budget=1000,
            monthly_token_budget=10000,
            warning_threshold_pct=70,
            context_reduction_threshold_pct=85,
            sql_cache_prefer_threshold_pct=95,
            hard_stop_threshold_pct=100,
            max_input_context_tokens=1600,
            max_output_tokens=300,
        )
    )
    cfg.reranking.enabled = True
    cfg.reranking.provider = "gemini_reranker"
    cfg.context.max_chunks = 10
    cfg.context.max_context_tokens = 2000

    with db_transaction() as session:
        s0 = evaluate_budget_status(session, cfg)
        assert s0.state == "normal"
        assert s0.allow_optional_reranking is True
        assert s0.allow_optional_phrasing is True

    _seed_tokens(720)  # 72% -> warning
    with db_transaction() as session:
        s70 = evaluate_budget_status(session, cfg)
        assert s70.state == "warning"
        assert s70.warning_triggered is True
        assert s70.reduce_context_active is False

    _seed_tokens(150)  # total 870 -> 87% -> reduced_context
    with db_transaction() as session:
        s85 = evaluate_budget_status(session, cfg)
        assert s85.state == "reduced_context"
        assert s85.reduce_context_active is True
        assert s85.allow_optional_reranking is False
        assert s85.allow_optional_phrasing is False
        ctx_c, rerank_c, max_out = apply_budget_protection_to_pipeline(cfg, s85)
        assert ctx_c.max_context_tokens == 800  # min(2000, 1600) // 2
        assert ctx_c.max_chunks == 4
        assert ctx_c.compression_enabled is True
        assert rerank_c.enabled is False
        assert max_out == 300

    _seed_tokens(90)  # total 960 -> 96% -> prefer_sql_cache
    with db_transaction() as session:
        s95 = evaluate_budget_status(session, cfg)
        assert s95.state == "prefer_sql_cache"
        assert s95.prefer_sql_cache_active is True
        assert s95.hard_stop_active is False

    _seed_tokens(50)  # total 1010 -> 101% -> hard_stop
    with db_transaction() as session:
        s100 = evaluate_budget_status(session, cfg)
        assert s100.state == "hard_stop"
        assert s100.hard_stop_active is True
        assert s100.allow_nonessential_gemini is False


def test_concurrency_semaphore_and_context_cache_eligibility():
    tb_off = TokenBudgetConfig(context_caching_enabled=False, context_cache_min_tokens=1000)
    tb_on = TokenBudgetConfig(context_caching_enabled=True, context_cache_min_tokens=1000)
    assert evaluate_context_cache_eligibility(1500, tb_off) is False
    assert evaluate_context_cache_eligibility(800, tb_on) is False
    assert evaluate_context_cache_eligibility(1500, tb_on) is True

    # Limit concurrency to 1 and verify second caller fails with CONCURRENCY_LIMIT
    ready = threading.Event()
    release = threading.Event()

    def _hold():
        with acquire_gemini_slot(1, timeout_seconds=1.0):
            ready.set()
            release.wait(timeout=2.0)

    t = threading.Thread(target=_hold, daemon=True)
    t.start()
    assert ready.wait(timeout=2.0)
    try:
        with pytest.raises(GeminiServiceUnavailableError) as exc_info:
            with acquire_gemini_slot(1, timeout_seconds=0.1):
                pass
        assert exc_info.value.error_code == "CONCURRENCY_LIMIT"
    finally:
        release.set()
        t.join(timeout=2.0)


def test_deterministic_sql_continues_when_budget_exhausted_and_rag_explains_limit(monkeypatch):
    import app.api.query as query_api

    client = TestClient(app)
    app.dependency_overrides[get_current_date] = lambda: date(2026, 2, 1)

    # Save PipelineConfig via PUT /api/pipeline/config with a 1000 daily token budget (Save Configuration flow)
    cfg_resp = client.get("/api/pipeline/config").json()
    cfg_payload = cfg_resp["config"]
    cfg_payload["token_budget"]["daily_token_budget"] = 1000
    cfg_payload["token_budget"]["monthly_token_budget"] = 10000
    cfg_payload["token_budget"]["high_usage_protection_enabled"] = True
    save_resp = client.put("/api/pipeline/config", json={"config": cfg_payload})
    assert save_resp.status_code == 200
    assert save_resp.json()["config"]["token_budget"]["daily_token_budget"] == 1000

    # Exhaust budget (>= 100%)
    _seed_tokens(1200)

    # Ensure live Gemini is NEVER called when budget is exhausted
    def _fail_if_called(*args, **kwargs):
        raise AssertionError("Gemini must NOT be called when budget hard stop is active!")

    monkeypatch.setattr(query_api, "get_cached_genai_adapter", _fail_if_called)

    # 1. Exact SQL calculation query still runs cleanly
    sql_resp = client.post("/api/query", json={"query": "first week January profit"})
    assert sql_resp.status_code == 200
    sql_data = sql_resp.json()
    assert sql_data["execution_mode"] == "deterministic_sql"
    assert sql_data["gemini_called"] is False
    assert sql_data["calculation"]["record_count"] == 7
    assert sql_data["budget_status"]["hard_stop_active"] is True

    # 2. Qualitative RAG query falls back to chunk excerpts + explains token limit
    cand = RetrievedChunkCandidate(
        chunk_id="c-jan-07",
        content="2026-01-07 profit 12000 note weekend surge",
        score=0.91,
        rank=1,
        source_file_id="drive-file-jan-07",
        file_name="profit_2026-01-07.xlsx",
        sheet_name="Summary",
        row_number=2,
        record_date="2026-01-07",
        token_count=10,
        metadata={},
        retrieval_method="sparse_bm25",
    )
    monkeypatch.setattr(
        query_api,
        "retrieve_rag_candidates",
        lambda *a, **kw: RagRetrievalOutcome(
            query="Why did profit spike in January?",
            retrieval_method="sparse_bm25",
            dense_candidates=0,
            sparse_candidates=1,
            total_candidates_before_k=1,
            final_count=1,
            dense_latency_ms=0.0,
            sparse_latency_ms=2.0,
            fusion_latency_ms=0.0,
            total_latency_ms=2.0,
            candidates=[cand],
        ),
    )
    monkeypatch.setattr(
        query_api,
        "rerank_candidates",
        lambda *a, **kw: RerankOutcome(
            enabled=False,
            skipped=True,
            skip_reason="budget",
            provider="local_cross_scorer",
            model="local",
            strategy="score_fusion",
            input_count=1,
            output_count=1,
            candidates=[cand],
            comparisons=[],
            latency_ms=0.0,
        ),
    )
    rag_resp = client.post("/api/query", json={"query": "Why did profit spike in January?"})
    assert rag_resp.status_code == 200
    rag_data = rag_resp.json()
    assert rag_data["gemini_called"] is False
    assert "token budget is exhausted" in rag_data["answer"].lower()
    assert "deterministic" in rag_data["answer"].lower()
    assert rag_data["budget_status"]["hard_stop_active"] is True

    # 3. Unclear query also avoids Gemini and returns deterministic SQL guidance
    unclear_resp = client.post("/api/query", json={"query": "how is business doing"})
    assert unclear_resp.status_code == 200
    unclear_data = unclear_resp.json()
    assert unclear_data["gemini_called"] is False
    assert "token budget is exhausted" in unclear_data["answer"].lower()

    # 4. GET /api/llm/usage also exposes budget_status cleanly
    usage_resp = client.get("/api/llm/usage").json()
    assert usage_resp["budget_status"]["hard_stop_active"] is True
    assert usage_resp["budget_status"]["utilization_pct"] == 120.0

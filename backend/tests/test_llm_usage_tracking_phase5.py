"""Phase 5 tests: zero-fabrication token tracking and operation-level llm_usage_events."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import select

from app.analytics.tracker import compute_estimated_cost_usd, record_llm_usage_event
from app.api.query import get_current_date, get_llm_adapter
from app.config import get_settings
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
from app.llm.circuit_breaker import get_circuit_breaker_registry
from app.llm.query_parser import (
    GeminiServiceUnavailableError,
    GoogleGenAIInteractionsAdapter,
    TokenUsageMetrics,
)
from app.main import app
from app.pipeline.config_service import clear_config_cache
from app.rag.query_optimizer import get_query_cache
from app.rag.reranker import RerankOutcome
from app.rag.retriever import RagRetrievalOutcome, RetrievedChunkCandidate


@pytest.fixture(autouse=True)
def clean_db_for_phase5():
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


def test_adapter_never_fabricates_tokens_when_usage_missing():
    class _FakeInteractions:
        def create(self, **kwargs):
            return SimpleNamespace(
                status="completed",
                output_text='{"intent":"financial_query"}',
                outputs=[SimpleNamespace(type="text", text='{"intent":"financial_query"}')],
                usage=None,
            )

    class _FakeClient:
        def __init__(self):
            self.interactions = _FakeInteractions()

    adapter = GoogleGenAIInteractionsAdapter(api_key="dummy-key")
    adapter._client = _FakeClient()

    raw_json, usage = adapter.parse_structured(
        model="gemini-2.5-flash",
        system_instruction="Parse",
        user_query="What is the profit for Jan 1 to Jan 7 2026?",
        json_schema={"type": "object"},
    )
    assert raw_json == '{"intent":"financial_query"}'
    assert usage.usage_available is False
    assert usage.is_estimated is False
    assert usage.input_tokens is None
    assert usage.output_tokens is None
    assert usage.total_tokens is None


def test_adapter_extracts_real_and_cached_usage_metadata():
    class _FakeInteractions:
        def create(self, **kwargs):
            return SimpleNamespace(
                status="completed",
                output_text='{"answer":"ok"}',
                outputs=[SimpleNamespace(type="text", text='{"answer":"ok"}')],
                usage=SimpleNamespace(
                    total_input_tokens=140,
                    total_output_tokens=35,
                    total_tokens=175,
                    total_cached_tokens=80,
                    total_thought_tokens=12,
                ),
            )

    class _FakeClient:
        def __init__(self):
            self.interactions = _FakeInteractions()

    adapter = GoogleGenAIInteractionsAdapter(api_key="dummy-key")
    adapter._client = _FakeClient()

    _, usage = adapter.parse_structured(
        model="gemini-2.5-flash",
        system_instruction="Summarize",
        user_query="Explain profit drivers",
        json_schema={"type": "object"},
    )
    assert usage.usage_available is True
    assert usage.is_estimated is False
    assert usage.input_tokens == 140
    assert usage.output_tokens == 35
    assert usage.total_tokens == 175
    assert usage.cached_content_tokens == 80
    assert usage.thought_tokens == 12


def test_record_llm_usage_event_persists_null_when_unavailable_and_distinguishes_free_vs_paid():
    assert (
        compute_estimated_cost_usd(
            model_name="gemini-2.5-flash",
            input_tokens=1000,
            output_tokens=500,
            usage_available=True,
            tier_mode="free",
        )
        == Decimal("0.000000")
    )
    paid_cost = compute_estimated_cost_usd(
        model_name="gemini-2.5-flash",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        usage_available=True,
        tier_mode="paid",
    )
    assert paid_cost is not None and paid_cost > Decimal("0")
    assert (
        compute_estimated_cost_usd(
            model_name="gemini-2.5-flash",
            input_tokens=None,
            output_tokens=None,
            usage_available=False,
            tier_mode="paid",
        )
        is None
    )

    unavailable_usage = TokenUsageMetrics(
        model_name="gemini-2.5-flash",
        input_tokens=None,
        output_tokens=None,
        total_tokens=None,
        usage_available=False,
        is_estimated=False,
        llm_latency_ms=42,
    )
    with db_transaction() as session:
        ev_free = record_llm_usage_event(
            session,
            request_id="req-unavail-free",
            operation_type="answer_generation",
            execution_mode="rag_gemini",
            model_name="gemini-2.5-flash",
            usage=unavailable_usage,
            latency_ms=42,
            success=True,
            tier_mode="free",
        )
        ev_paid = record_llm_usage_event(
            session,
            request_id="req-unavail-paid",
            operation_type="answer_generation",
            execution_mode="rag_gemini",
            model_name="gemini-2.5-flash",
            usage=unavailable_usage,
            latency_ms=42,
            success=True,
            tier_mode="paid",
        )
        free_id = ev_free.id
        paid_id = ev_paid.id

    with db_transaction() as session:
        loaded_free = session.get(LLMUsageEvent, free_id)
        loaded_paid = session.get(LLMUsageEvent, paid_id)
        assert loaded_free is not None
        assert loaded_free.usage_available is False
        assert loaded_free.input_tokens is None
        assert loaded_free.output_tokens is None
        assert loaded_free.total_tokens is None
        assert loaded_free.estimated_cost_usd == Decimal("0.000000")
        assert loaded_paid is not None
        assert loaded_paid.usage_available is False
        assert loaded_paid.estimated_cost_usd is None


def test_query_endpoint_logs_query_understanding_and_429_failure_and_cache_hit():
    class _StubAdapter:
        def parse_structured(self, *, model, system_instruction, user_query, json_schema):
            if "rate limit" in user_query.lower():
                raise GeminiServiceUnavailableError("HTTP 429 Too Many Requests", error_code="429")
            return (
                '{"intent":"financial_query","aggregation_type":"SUM",'
                '"start_date":"2026-01-01","end_date":"2026-01-07","year":2026,"clarification_needed":false}',
                TokenUsageMetrics(
                    model_name=model,
                    input_tokens=110,
                    output_tokens=25,
                    total_tokens=135,
                    usage_available=True,
                    is_estimated=False,
                    llm_latency_ms=30,
                ),
            )

    app.dependency_overrides[get_llm_adapter] = lambda: _StubAdapter()
    app.dependency_overrides[get_current_date] = lambda: date(2026, 2, 1)
    client = TestClient(app)

    ok_resp = client.post(
        "/api/query",
        json={"query": "Total profit Jan 1 to Jan 7 2026"},
    )
    assert ok_resp.status_code == 200
    qid = ok_resp.json()["query_id"]

    err_resp = client.post("/api/query", json={"query": "trigger rate limit"})
    assert err_resp.status_code == 503

    # Also exercise deterministic route + cache hit without adapter override
    app.dependency_overrides.clear()
    app.dependency_overrides[get_current_date] = lambda: date(2026, 2, 1)
    det_1 = client.post("/api/query", json={"query": "first week January profit"})
    assert det_1.status_code == 200 and det_1.json()["cache_hit"] is False
    det_2 = client.post("/api/query", json={"query": "first week January profit"})
    assert det_2.status_code == 200 and det_2.json()["cache_hit"] is True

    with db_transaction() as session:
        events = list(
            session.scalars(select(LLMUsageEvent).order_by(LLMUsageEvent.id.asc())).all()
        )
    assert len(events) == 3

    qu_ok, qu_429, cache_ev = events
    assert qu_ok.operation_type == "query_understanding"
    assert qu_ok.query_id == qid
    assert qu_ok.success is True
    assert qu_ok.input_tokens == 110
    assert qu_ok.output_tokens == 25
    assert qu_ok.total_tokens == 135
    assert qu_ok.usage_available is True

    assert qu_429.operation_type == "query_understanding"
    assert qu_429.success is False
    assert qu_429.error_code == "429"
    assert qu_429.usage_available is False
    assert qu_429.total_tokens is None

    assert cache_ev.cache_hit is True
    assert cache_ev.execution_mode == "cache"
    assert cache_ev.usage_available is False


def test_rag_gemini_path_records_separate_embedding_reranking_and_answer_events(monkeypatch):
    import app.api.query as query_api

    class _RagAnswerAdapter:
        def parse_structured(self, *, model, system_instruction, user_query, json_schema, **kwargs):
            return (
                '{"answer":"Profit spiked on Jan 7 due to strong weekend sales."}',
                TokenUsageMetrics(
                    model_name=model,
                    input_tokens=320,
                    output_tokens=28,
                    total_tokens=348,
                    cached_content_tokens=100,
                    usage_available=True,
                    is_estimated=False,
                    llm_latency_ms=55,
                ),
            )

    def _fake_retrieve_rag_candidates(*args, **kwargs):
        cand = RetrievedChunkCandidate(
            chunk_id="chunk-jan-07",
            content="2026-01-07 profit 12000 note weekend surge",
            score=0.92,
            dense_score=0.92,
            sparse_score=0.88,
            rank=1,
            source_file_id="drive-file-jan-07",
            file_name="profit_2026-01-07.xlsx",
            sheet_name="Summary",
            row_number=2,
            record_date="2026-01-07",
            token_count=12,
            metadata={"date": "2026-01-07"},
            retrieval_method="hybrid",
        )
        return RagRetrievalOutcome(
            query="Why did profit spike in January?",
            retrieval_method="hybrid",
            fusion_algorithm="rrf",
            dense_candidates=1,
            sparse_candidates=1,
            total_candidates_before_k=1,
            final_count=1,
            dense_latency_ms=14.0,
            sparse_latency_ms=4.0,
            fusion_latency_ms=2.0,
            total_latency_ms=20.0,
            embedding_usage=TokenUsageMetrics(
                model_name="gemini-embedding-001",
                input_tokens=18,
                output_tokens=0,
                total_tokens=18,
                usage_available=True,
                is_estimated=False,
                llm_latency_ms=14,
            ),
            candidates=[cand],
        )

    def _fake_rerank_candidates(*args, **kwargs):
        cand = RetrievedChunkCandidate(
            chunk_id="chunk-jan-07",
            content="2026-01-07 profit 12000 note weekend surge",
            score=0.95,
            dense_score=0.92,
            sparse_score=0.88,
            rank=1,
            source_file_id="drive-file-jan-07",
            file_name="profit_2026-01-07.xlsx",
            sheet_name="Summary",
            row_number=2,
            record_date="2026-01-07",
            token_count=12,
            metadata={"date": "2026-01-07"},
            retrieval_method="hybrid",
        )
        return RerankOutcome(
            enabled=True,
            skipped=False,
            skip_reason=None,
            provider="gemini_reranker",
            model="gemini-2.5-flash-lite",
            strategy="pointwise",
            input_count=1,
            output_count=1,
            candidates=[cand],
            comparisons=[],
            latency_ms=33.0,
            usage=TokenUsageMetrics(
                model_name="gemini-2.5-flash-lite",
                input_tokens=95,
                output_tokens=12,
                total_tokens=107,
                usage_available=True,
                is_estimated=False,
                llm_latency_ms=33,
            ),
        )

    monkeypatch.setattr(query_api, "retrieve_rag_candidates", _fake_retrieve_rag_candidates)
    monkeypatch.setattr(query_api, "rerank_candidates", _fake_rerank_candidates)
    monkeypatch.setattr(query_api, "get_effective_gemini_api_key", lambda *a, **kw: "test-key")
    monkeypatch.setattr(query_api, "get_cached_genai_adapter", lambda *a, **kw: _RagAnswerAdapter())

    app.dependency_overrides[get_current_date] = lambda: date(2026, 2, 1)
    client = TestClient(app)

    resp = client.post("/api/query", json={"query": "Why did profit spike in January?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["execution_mode"] == "rag_gemini"
    assert body["gemini_called"] is True

    with db_transaction() as session:
        events = list(
            session.scalars(select(LLMUsageEvent).order_by(LLMUsageEvent.id.asc())).all()
        )
    by_op = {e.operation_type: e for e in events}
    assert set(by_op.keys()) == {"embedding_generation", "reranking", "answer_generation"}
    assert by_op["embedding_generation"].total_tokens == 18
    assert by_op["embedding_generation"].model_name == "gemini-embedding-001"
    assert by_op["reranking"].total_tokens == 107
    assert by_op["reranking"].model_name == "gemini-2.5-flash-lite"
    assert by_op["answer_generation"].total_tokens == 348
    assert by_op["answer_generation"].cached_content_tokens == 100
    assert by_op["answer_generation"].query_id == body["query_id"]

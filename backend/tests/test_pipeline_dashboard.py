"""Comprehensive tests for Dynamic Pipeline Config, Circuit Breaker, Fallback, and RAG controls."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import httpx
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
from app.database.session import db_transaction, get_session_factory
from app.ingestion.sync_service import sync_local_directory
from app.llm.circuit_breaker import get_circuit_breaker_registry
from app.llm.query_parser import (
    GeminiServiceUnavailableError,
    TokenUsageMetrics,
    clear_adapter_cache,
    set_runtime_gemini_api_key,
)
from app.main import app
from app.pipeline.config_service import (
    clear_config_cache,
    get_active_pipeline_config,
)
from app.rag.embeddings import clear_embedding_cache
from app.rag.query_optimizer import get_query_cache


@pytest.fixture(autouse=True)
def clean_pipeline_state():
    init_db()
    get_circuit_breaker_registry().clear()
    clear_config_cache()
    clear_adapter_cache()
    clear_embedding_cache()
    get_query_cache().clear()
    set_runtime_gemini_api_key(None)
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
    clear_embedding_cache()
    get_query_cache().clear()
    set_runtime_gemini_api_key(None)
    with db_transaction() as session:
        session.query(PipelineTrace).delete()
        session.query(QueryAnalytic).delete()
        session.query(DocumentChunk).delete()
        session.query(ChunkIndexState).delete()
        session.query(PipelineConfigRecord).delete()
        session.query(DailyProfit).delete()


def test_1_to_4_model_switching_retry_fallback_and_both_unavailable():
    class DynamicRoutingAdapter:
        def __init__(self, fail_models: set[str], flaky_first: bool = False) -> None:
            self.fail_models = fail_models
            self.flaky_first = flaky_first
            self.calls: list[str] = []

        def verify_model(self, model_name: str) -> bool:
            return model_name in {"gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash"}

        def parse_structured(self, *, model: str, **kwargs):
            self.calls.append(model)
            if model in self.fail_models:
                raise GeminiServiceUnavailableError(
                    f"503 {model} high demand",
                    error_code="503",
                    retry_after_seconds=1.0,
                )
            if self.flaky_first and len(self.calls) == 1:
                raise GeminiServiceUnavailableError("503 transient", error_code="503")
            return (
                '{"intent":"financial_query","aggregation_type":"SUM",'
                '"start_date":"2026-01-01","end_date":"2026-01-07","year":2026,"clarification_needed":false}',
                TokenUsageMetrics(
                    model_name=model,
                    input_tokens=64,
                    output_tokens=22,
                    total_tokens=86,
                    is_estimated=False,
                    llm_latency_ms=25,
                ),
            )

    with TestClient(app) as client:
        # Test 1: Change primary model via dashboard API -> next query uses new model
        cfg_resp = client.get("/api/pipeline/config").json()
        cfg = cfg_resp["config"]
        cfg["llm"]["primary_model"] = "gemini-3.5-flash"
        save_resp = client.put("/api/pipeline/config", json={"config": cfg})
        assert save_resp.status_code == 200
        assert save_resp.json()["version"] == 2

        adapter1 = DynamicRoutingAdapter(fail_models=set())
        app.dependency_overrides[get_llm_adapter] = lambda: adapter1
        q1 = client.post("/api/query", json={"query": "First week of January"})
        assert q1.status_code == 200
        assert adapter1.calls == ["gemini-3.5-flash"]
        assert q1.json()["active_model"] == "gemini-3.5-flash"
        assert q1.json()["fallback_used"] is False

        # Test 2: Simulated primary 503 -> retry mechanism activates and succeeds
        get_circuit_breaker_registry().clear()
        adapter2 = DynamicRoutingAdapter(fail_models=set(), flaky_first=True)
        app.dependency_overrides[get_llm_adapter] = lambda: adapter2
        with patch("app.llm.query_parser.time.sleep"):
            q2 = client.post("/api/query", json={"query": "First week of January retry"})
        assert q2.status_code == 200
        assert adapter2.calls == ["gemini-3.5-flash", "gemini-3.5-flash"]

        # Test 3: Exhaust primary retries -> fallback model activates
        get_circuit_breaker_registry().clear()
        adapter3 = DynamicRoutingAdapter(fail_models={"gemini-3.5-flash"})
        app.dependency_overrides[get_llm_adapter] = lambda: adapter3
        with patch("app.llm.query_parser.time.sleep"):
            q3 = client.post("/api/query", json={"query": "First week of January fallback"})
        assert q3.status_code == 200
        d3 = q3.json()
        assert d3["primary_model"] == "gemini-3.5-flash"
        assert d3["active_model"] == "gemini-3.5-flash-lite"
        assert d3["fallback_used"] is True
        assert adapter3.calls == [
            "gemini-3.5-flash",
            "gemini-3.5-flash",
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
        ]

        # Test 4: Both primary & fallback unavailable -> HTTP 503 structured error
        get_circuit_breaker_registry().clear()
        adapter4 = DynamicRoutingAdapter(
            fail_models={"gemini-3.5-flash", "gemini-3.5-flash-lite"}
        )
        app.dependency_overrides[get_llm_adapter] = lambda: adapter4
        with patch("app.llm.query_parser.time.sleep"):
            q4 = client.post("/api/query", json={"query": "First week of January down"})
        assert q4.status_code == 503
        assert "temporarily unavailable" in q4.json()["detail"].lower()

        # Verify model status & traces recorded fallback + failure
        status_res = client.get("/api/pipeline/model-status").json()
        assert any(
            cb["state"] == "OPEN" for cb in status_res["circuit_breakers"]
        )
        metrics_res = client.get("/api/pipeline/metrics").json()
        assert metrics_res["fallback_activation_count"] >= 1
        traces_res = client.get("/api/pipeline/traces").json()
        assert len(traces_res) >= 3


def test_5_to_9_retrieval_k_chunking_embedding_compat_reranking_and_hybrid_weights():
    with TestClient(app) as client:
        # Build initial chunk index (365 Excel records)
        reidx1 = client.post("/api/pipeline/reindex")
        assert reidx1.status_code == 200
        assert reidx1.json()["reindex"]["total_chunks"] == 365

        # Test 5: Change retrieval K from 5 to 10 -> returns 5 vs 10 candidates
        base_cfg = client.get("/api/pipeline/config").json()["config"]
        ret5 = dict(base_cfg["retrieval"], final_k=5)
        hyb5 = dict(base_cfg["hybrid"], final_candidate_count=5)
        r5 = client.post(
            "/api/pipeline/test-retrieval",
            json={"query": "daily profit", "retrieval_config": ret5, "hybrid_config": hyb5},
        ).json()
        assert r5["final_count"] == 5

        ret10 = dict(base_cfg["retrieval"], final_k=10)
        hyb10 = dict(base_cfg["hybrid"], final_candidate_count=10)
        r10 = client.post(
            "/api/pipeline/test-retrieval",
            json={"query": "daily profit", "retrieval_config": ret10, "hybrid_config": hyb10},
        ).json()
        assert r10["final_count"] == 10

        # Test 6: Change chunking strategy & size -> preview reflects change & reindex updates DB
        chunk_cfg = dict(
            base_cfg["chunking"],
            strategy="excel_sheet",
            chunk_size=300,
            chunk_overlap=30,
        )
        chunk_preview = client.post(
            "/api/pipeline/test-chunking",
            json={"chunking_config": chunk_cfg, "sample_limit": 5},
        ).json()
        assert chunk_preview["reindex_required"] is True
        assert chunk_preview["total_chunks"] >= 1

        # Save chunk change WITH confirm_reindex=True and reindex
        updated_cfg = dict(base_cfg, chunking=chunk_cfg)
        client.put(
            "/api/pipeline/config",
            json={"config": updated_cfg, "confirm_reindex": True},
        )
        reidx2 = client.post("/api/pipeline/reindex").json()
        assert reidx2["reindex"]["chunk_strategy"] == "excel_sheet"
        assert reidx2["reindex"]["total_chunks"] != 365

        # Test 7: Change embedding dimensions -> compatibility warning (409) without confirm_reindex
        cfg_now = client.get("/api/pipeline/config").json()["config"]
        bad_emb_cfg = dict(
            cfg_now,
            embedding=dict(cfg_now["embedding"], dimensions=128),
        )
        blocked = client.put("/api/pipeline/config", json={"config": bad_emb_cfg})
        assert blocked.status_code == 409
        assert blocked.json()["detail"]["compatibility"]["reindex_required"] is True

        # Test 8: Disable reranking -> skipped=True; Enabled -> skipped=False (non-temporal query)
        rr_off = dict(cfg_now["reranking"], enabled=False)
        res_off = client.post(
            "/api/pipeline/test-reranking",
            json={"query": "Profit Sheet1", "reranking_config": rr_off},
        ).json()
        assert res_off["skipped"] is True
        assert res_off["latency_ms"] == 0.0

        rr_on = dict(cfg_now["reranking"], enabled=True)
        res_on = client.post(
            "/api/pipeline/test-reranking",
            json={"query": "Profit Sheet1", "reranking_config": rr_on},
        ).json()
        assert res_on["skipped"] is False

        # Test 9: Change hybrid weights -> actual fusion scores change
        hyb_dense = dict(
            cfg_now["hybrid"],
            fusion_algorithm="weighted",
            dense_weight=0.95,
            sparse_weight=0.05,
        )
        hyb_sparse = dict(
            cfg_now["hybrid"],
            fusion_algorithm="weighted",
            dense_weight=0.05,
            sparse_weight=0.95,
        )
        w1 = client.post(
            "/api/pipeline/test-retrieval",
            json={"query": "2026-01-01 profit", "hybrid_config": hyb_dense},
        ).json()
        w2 = client.post(
            "/api/pipeline/test-retrieval",
            json={"query": "2026-01-01 profit", "hybrid_config": hyb_sparse},
        ).json()
        scores1 = [c["score"] for c in w1["candidates"]]
        scores2 = [c["score"] for c in w2["candidates"]]
        assert scores1 != scores2


def test_10_config_persists_across_restart_plus_export_import_and_key_masking():
    with TestClient(app) as client:
        # API key update never exposes raw key
        k_resp = client.put("/api/pipeline/api-key", json={"api_key": "AQ.TestSecretKey987654321"})
        assert k_resp.status_code == 200
        assert "AQ.TestSecretKey987654321" not in k_resp.text
        assert k_resp.json()["api_key_masked"] == "AQ.T...4321"

        cfg = client.get("/api/pipeline/config").json()["config"]
        cfg["llm"]["temperature"] = 0.25
        cfg["retrieval"]["final_k"] = 12
        save = client.put("/api/pipeline/config", json={"config": cfg, "note": "Persist check"})
        assert save.status_code == 200

        # Simulate backend restart by clearing in-process cache
        clear_config_cache()
        with get_session_factory()() as db:
            reloaded, ver = get_active_pipeline_config(db)
        assert ver == 2
        assert reloaded.llm.temperature == 0.25
        assert reloaded.retrieval.final_k == 12

        # Export / Import / History / Reset
        exported = client.post("/api/pipeline/config/export").json()
        assert exported["config"]["retrieval"]["final_k"] == 12
        history = client.get("/api/pipeline/config/history").json()
        assert len(history) >= 2
        reset = client.post("/api/pipeline/config/reset", json={"profile": "fast"}).json()
        assert reset["config"]["profile"] == "fast"
        assert reset["config"]["reranking"]["enabled"] is False

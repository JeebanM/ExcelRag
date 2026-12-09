"""FastAPI endpoints for Dynamic RAG Pipeline Configuration, Testing, Re-indexing, and Monitoring."""

from __future__ import annotations

from datetime import date, datetime, timezone
import math
import time
from typing import Any
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from app.analytics.tracker import record_llm_usage_event

from app.calculation.answer_phrasing import build_deterministic_answer
from app.calculation.calculator import calculate_financial_metric
from app.config import get_settings
from app.database.models import ChunkIndexState, PipelineTrace, QueryAnalytic
from app.database.repository import get_dataset_year_coverage
from app.database.session import get_db
from app.llm.circuit_breaker import CircuitBreakerSnapshot, get_circuit_breaker_registry
from app.llm.query_parser import (
    AggregationType,
    get_cached_genai_adapter,
    get_effective_gemini_api_key,
    mask_api_key,
    set_runtime_gemini_api_key,
)
from app.pipeline.config_schema import (
    ChunkingConfig,
    EmbeddingConfig,
    HybridSearchConfig,
    PipelineConfig,
    ProfileMode,
    RerankingConfig,
    RetrievalConfig,
    TemporalFilteringConfig,
    apply_profile_preset,
)
from app.pipeline.config_service import (
    ConfigUpdateBlockedError,
    ConfigVersionEntry,
    IndexCompatibilityReport,
    activate_config_version,
    check_index_compatibility,
    get_active_pipeline_config,
    list_config_history,
    reset_pipeline_config,
    save_pipeline_config,
)
from app.query_understanding.temporal import TemporalParseResult, parse_temporal_query
from app.rag.chunker import ChunkSourceRow, GeneratedChunk, chunk_excel_rows
from app.rag.embeddings import embed_texts
from app.rag.query_optimizer import get_query_cache
from app.rag.reranker import RerankOutcome, rerank_candidates
from app.rag.retriever import RagRetrievalOutcome, retrieve_rag_candidates
from app.rag.vector_store import ReindexResult, load_source_rows_from_db, reindex_all_documents
from app.retrieval.date_retriever import retrieve_records_by_date_range

router = APIRouter(tags=["Pipeline Configuration & Monitoring"])


class PipelineConfigResponse(BaseModel):
    config: PipelineConfig
    version: int
    compatibility: IndexCompatibilityReport
    api_key_configured: bool
    api_key_masked: str | None = None
    supported_options: dict[str, Any]


class UpdatePipelineConfigRequest(BaseModel):
    config: PipelineConfig
    note: str | None = Field(default=None, max_length=255)
    confirm_reindex: bool = False


class ResetPipelineConfigRequest(BaseModel):
    profile: ProfileMode = "balanced"


class ApplyProfileRequest(BaseModel):
    profile: ProfileMode


class ImportPipelineConfigRequest(BaseModel):
    config: PipelineConfig
    note: str | None = None
    confirm_reindex: bool = False


class ActivateVersionRequest(BaseModel):
    confirm_reindex: bool = False


class ApiKeyUpdateRequest(BaseModel):
    api_key: str = Field(..., min_length=8, max_length=512)


class TestModelRequest(BaseModel):
    model: str = Field(..., min_length=1, max_length=128)


class TestEmbeddingRequest(BaseModel):
    text: str = Field(
        default="Profit for 2026-01-01 was Rs. 1 in profit_2026-01-01.xlsx",
        min_length=1,
        max_length=4000,
    )
    embedding_config: EmbeddingConfig | None = None


class TestChunkingRequest(BaseModel):
    chunking_config: ChunkingConfig | None = None
    sample_limit: int = Field(default=5, ge=1, le=50)


class TestChunkingResponse(BaseModel):
    total_source_rows: int
    total_chunks: int
    original_preview: list[dict[str, Any]]
    chunks: list[GeneratedChunk]
    reindex_required: bool
    compatibility_reasons: list[str]
    latency_ms: float


class TestRetrievalRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    retrieval_config: RetrievalConfig | None = None
    hybrid_config: HybridSearchConfig | None = None
    temporal_filtering_config: TemporalFilteringConfig | None = None


class TestRerankingRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    reranking_config: RerankingConfig | None = None
    retrieval_config: RetrievalConfig | None = None
    temporal_filtering_config: TemporalFilteringConfig | None = None


class TestQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    temporal_filtering_config: TemporalFilteringConfig | None = None
    retrieval_config: RetrievalConfig | None = None
    reranking_config: RerankingConfig | None = None


class TestQueryMatchedFile(BaseModel):
    date: str | None = None
    file_name: str
    profit: float | None = None
    source_id: str
    in_date_range: bool = True
    score: float | None = None


class TestQueryAggregateDebug(BaseModel):
    operation: str
    start_date: str | None = None
    end_date: str | None = None
    has_data: bool = False
    result_value: float | None = None
    formatted_result: str = "N/A"
    record_count: int = 0
    expected_days: int = 0
    is_range_complete: bool = True
    missing_dates: list[str] = []


class TestQueryDebugResponse(BaseModel):
    query: str
    parsed_temporal: TemporalParseResult
    sql_filter_applied: str | None = None
    date_filter_applied: bool = False
    reranking_skipped: bool = True
    reranking_skip_reason: str | None = None
    files_matched: list[TestQueryMatchedFile] = []
    computed_aggregate: TestQueryAggregateDebug | None = None
    answer_preview: str
    latency_ms: float


class PipelineMetricsResponse(BaseModel):
    total_queries: int
    successful_queries: int
    failed_queries: int
    avg_response_time_ms: float
    avg_retrieval_latency_ms: float
    avg_reranking_latency_ms: float
    avg_embedding_latency_ms: float
    avg_llm_latency_ms: float
    total_gemini_api_calls: int
    total_input_tokens: int
    total_output_tokens: int
    cache_hit_rate: float
    fallback_activation_count: int
    primary_model_failures: int
    circuit_breakers: list[CircuitBreakerSnapshot]


class PipelineTraceItem(BaseModel):
    id: int
    request_id: str
    user_query: str
    profile_name: str
    primary_model: str
    active_model: str
    fallback_used: bool
    fallback_reason: str | None = None
    cache_hit: bool
    stages: list[dict[str, Any]]
    total_latency_ms: float
    status: str
    error_message: str | None = None
    created_at: datetime


def _supported_options_payload() -> dict[str, Any]:
    return {
        "llm_providers": ["google_gemini"],
        "embedding_providers": ["local_tfidf", "google_gemini"],
        "embedding_models": {
            "local_tfidf": ["tfidf-local"],
            "google_gemini": ["gemini-embedding-001", "gemini-embedding-2"],
        },
        "chunking_strategies": [
            "excel_row",
            "excel_sheet",
            "fixed_size",
            "recursive_character",
            "sentence",
            "token_based",
        ],
        "retrieval_strategies": [
            "hybrid",
            "dense",
            "sparse_bm25",
            "metadata_filtered",
            "mmr",
        ],
        "reranking_providers": ["local_cross_scorer", "gemini_reranker"],
        "default_year_behaviors": ["latest_data_year", "clock_year"],
        "profiles": ["fast", "balanced", "high_accuracy", "custom"],
    }


@router.get("/api/pipeline/config", response_model=PipelineConfigResponse)
def get_pipeline_config(db: Session = Depends(get_db)) -> PipelineConfigResponse:
    settings = get_settings()
    cfg, ver = get_active_pipeline_config(db, settings=settings)
    compat = check_index_compatibility(db, cfg)
    eff_key = get_effective_gemini_api_key(settings)
    return PipelineConfigResponse(
        config=cfg,
        version=ver,
        compatibility=compat,
        api_key_configured=bool(eff_key),
        api_key_masked=mask_api_key(eff_key),
        supported_options=_supported_options_payload(),
    )


@router.put("/api/pipeline/config", response_model=PipelineConfigResponse)
def update_pipeline_config(
    payload: UpdatePipelineConfigRequest,
    db: Session = Depends(get_db),
) -> PipelineConfigResponse:
    settings = get_settings()
    try:
        saved, ver, compat = save_pipeline_config(
            db,
            payload.config,
            note=payload.note,
            confirm_reindex=payload.confirm_reindex,
        )
    except ConfigUpdateBlockedError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": str(exc),
                "compatibility": exc.compatibility.model_dump(mode="json"),
            },
        ) from exc

    get_query_cache().clear()
    eff_key = get_effective_gemini_api_key(settings)
    return PipelineConfigResponse(
        config=saved,
        version=ver,
        compatibility=compat,
        api_key_configured=bool(eff_key),
        api_key_masked=mask_api_key(eff_key),
        supported_options=_supported_options_payload(),
    )


@router.post("/api/pipeline/config/reset", response_model=PipelineConfigResponse)
def reset_pipeline_config_endpoint(
    payload: ResetPipelineConfigRequest | None = None,
    db: Session = Depends(get_db),
) -> PipelineConfigResponse:
    settings = get_settings()
    profile: ProfileMode = payload.profile if payload else "balanced"
    saved, ver, compat = reset_pipeline_config(db, profile=profile, settings=settings)
    get_query_cache().clear()
    eff_key = get_effective_gemini_api_key(settings)
    return PipelineConfigResponse(
        config=saved,
        version=ver,
        compatibility=compat,
        api_key_configured=bool(eff_key),
        api_key_masked=mask_api_key(eff_key),
        supported_options=_supported_options_payload(),
    )


@router.post("/api/pipeline/config/profile")
def preview_profile_preset(
    payload: ApplyProfileRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    settings = get_settings()
    current, _ = get_active_pipeline_config(db, settings=settings)
    preset = apply_profile_preset(payload.profile, current, settings)
    compat = check_index_compatibility(db, preset)
    return {
        "config": preset.model_dump(mode="json"),
        "compatibility": compat.model_dump(mode="json"),
    }


@router.post("/api/pipeline/config/validate")
def validate_pipeline_config_endpoint(
    payload: PipelineConfig,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    compat = check_index_compatibility(db, payload)
    return {
        "valid": True,
        "config": payload.model_dump(mode="json"),
        "compatibility": compat.model_dump(mode="json"),
    }


@router.post("/api/pipeline/config/export")
def export_pipeline_config(db: Session = Depends(get_db)) -> dict[str, Any]:
    settings = get_settings()
    cfg, ver = get_active_pipeline_config(db, settings=settings)
    return {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "version": ver,
        "config": cfg.model_dump(mode="json"),
    }


@router.post("/api/pipeline/config/import", response_model=PipelineConfigResponse)
def import_pipeline_config(
    payload: ImportPipelineConfigRequest,
    db: Session = Depends(get_db),
) -> PipelineConfigResponse:
    settings = get_settings()
    try:
        saved, ver, compat = save_pipeline_config(
            db,
            payload.config,
            note=payload.note or "Imported JSON configuration",
            confirm_reindex=payload.confirm_reindex,
        )
    except ConfigUpdateBlockedError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": str(exc),
                "compatibility": exc.compatibility.model_dump(mode="json"),
            },
        ) from exc

    get_query_cache().clear()
    eff_key = get_effective_gemini_api_key(settings)
    return PipelineConfigResponse(
        config=saved,
        version=ver,
        compatibility=compat,
        api_key_configured=bool(eff_key),
        api_key_masked=mask_api_key(eff_key),
        supported_options=_supported_options_payload(),
    )


@router.get("/api/pipeline/config/history", response_model=list[ConfigVersionEntry])
def get_pipeline_config_history(
    limit: int = Query(default=30, ge=1, le=100),
    db: Session = Depends(get_db),
) -> list[ConfigVersionEntry]:
    return list_config_history(db, limit=limit)


@router.post("/api/pipeline/config/activate/{version}", response_model=PipelineConfigResponse)
def activate_pipeline_config_version(
    version: int,
    payload: ActivateVersionRequest | None = None,
    db: Session = Depends(get_db),
) -> PipelineConfigResponse:
    settings = get_settings()
    try:
        cfg, ver, compat = activate_config_version(
            db,
            version,
            confirm_reindex=bool(payload and payload.confirm_reindex),
        )
    except ConfigUpdateBlockedError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": str(exc),
                "compatibility": exc.compatibility.model_dump(mode="json"),
            },
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    get_query_cache().clear()
    eff_key = get_effective_gemini_api_key(settings)
    return PipelineConfigResponse(
        config=cfg,
        version=ver,
        compatibility=compat,
        api_key_configured=bool(eff_key),
        api_key_masked=mask_api_key(eff_key),
        supported_options=_supported_options_payload(),
    )


@router.put("/api/pipeline/api-key")
def update_gemini_api_key(payload: ApiKeyUpdateRequest) -> dict[str, Any]:
    """Store Gemini API key securely on backend memory (never returned raw)."""
    set_runtime_gemini_api_key(payload.api_key)
    eff = get_effective_gemini_api_key()
    return {
        "api_key_configured": bool(eff),
        "api_key_masked": mask_api_key(eff),
        "detail": "Gemini API key updated on backend.",
    }


@router.post("/api/pipeline/test-connection")
def test_gemini_connection() -> dict[str, Any]:
    """Verify live Gemini API connectivity and return supported text/embedding models."""
    settings = get_settings()
    api_key = get_effective_gemini_api_key(settings)
    if not api_key:
        return {
            "connected": False,
            "latency_ms": 0.0,
            "available_models": [],
            "detail": "GEMINI_API_KEY is not configured.",
        }

    t0 = time.perf_counter()
    try:
        adapter = get_cached_genai_adapter(
            api_key, timeout_seconds=settings.gemini_timeout_seconds
        )
        models = adapter.list_supported_text_models()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "connected": True,
            "latency_ms": latency_ms,
            "available_models": models,
            "detail": f"Connected to Gemini API ({len(models)} supported models discovered).",
        }
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "connected": False,
            "latency_ms": latency_ms,
            "available_models": [],
            "detail": f"Gemini connection check failed: {exc}",
        }


@router.post("/api/pipeline/test-model")
def test_gemini_model(
    payload: TestModelRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Verify model capability and run a lightweight structured Interactions API probe."""
    settings = get_settings()
    cfg, _ = get_active_pipeline_config(db, settings=settings)
    api_key = get_effective_gemini_api_key(settings)
    if not api_key:
        return {
            "model": payload.model,
            "available": False,
            "latency_ms": 0.0,
            "detail": "GEMINI_API_KEY is not configured.",
        }

    adapter = get_cached_genai_adapter(api_key, timeout_seconds=cfg.llm.timeout_seconds)
    breaker = get_circuit_breaker_registry()
    t0 = time.perf_counter()
    try:
        verified = adapter.verify_model(payload.model)
        if not verified:
            return {
                "model": payload.model,
                "available": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "circuit_state": breaker.get_snapshot(payload.model).model_dump(),
                "detail": f"Model '{payload.model}' is not verified for structured Interactions.",
            }

        raw, usage = adapter.parse_structured(
            model=payload.model,
            system_instruction="Parse daily-profit query into JSON.",
            user_query="Total profit for Jan 1 to Jan 7 2026",
            json_schema={
                "type": "object",
                "properties": {
                    "intent": {"type": "string"},
                    "aggregation_type": {"type": "string"},
                    "start_date": {"type": "string"},
                    "end_date": {"type": "string"},
                },
                "required": ["intent", "aggregation_type", "start_date", "end_date"],
            },
            generation_config={"temperature": cfg.llm.temperature, "max_output_tokens": 128},
        )
        breaker.record_success(payload.model)
        record_llm_usage_event(
            db,
            request_id=f"test-model-{uuid.uuid4().hex[:10]}",
            operation_type="query_understanding",
            execution_mode="pipeline_test",
            model_name=usage.model_name,
            usage=usage,
            latency_ms=usage.llm_latency_ms,
            success=True,
            tier_mode=getattr(getattr(cfg, "token_budget", None), "billing_tier", "free"),
            flush=False,
        )
        db.commit()
        return {
            "model": payload.model,
            "available": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "output_preview": raw[:300],
            "usage": usage.model_dump(),
            "circuit_state": breaker.get_snapshot(payload.model).model_dump(),
            "detail": f"Model '{payload.model}' responded cleanly.",
        }
    except Exception as exc:
        err_code = getattr(exc, "error_code", exc.__class__.__name__)
        breaker.record_failure(
            payload.model,
            error_code=str(err_code),
            failure_threshold=cfg.advanced.circuit_breaker_failure_threshold,
            recovery_timeout_seconds=cfg.advanced.circuit_breaker_recovery_seconds,
        )
        record_llm_usage_event(
            db,
            request_id=f"test-model-{uuid.uuid4().hex[:10]}",
            operation_type="query_understanding",
            execution_mode="pipeline_test",
            model_name=payload.model,
            usage=None,
            latency_ms=max(0, int(round((time.perf_counter() - t0) * 1000.0))),
            success=False,
            error_code=str(err_code),
            tier_mode=getattr(getattr(cfg, "token_budget", None), "billing_tier", "free"),
            flush=False,
        )
        db.commit()
        return {
            "model": payload.model,
            "available": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "circuit_state": breaker.get_snapshot(payload.model).model_dump(),
            "detail": str(exc),
        }


@router.post("/api/pipeline/test-embedding")
def test_embedding_pipeline(
    payload: TestEmbeddingRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Generate and preview a real embedding vector for the requested/active config."""
    settings = get_settings()
    cfg, _ = get_active_pipeline_config(db, settings=settings)
    emb_cfg = payload.embedding_config or cfg.embedding

    test_cfg = cfg.model_copy(update={"embedding": emb_cfg})
    compat = check_index_compatibility(db, test_cfg)
    try:
        res = embed_texts([payload.text], emb_cfg, settings=settings)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if res.usage is not None:
        record_llm_usage_event(
            db,
            request_id=f"test-embed-{uuid.uuid4().hex[:10]}",
            operation_type="embedding_generation",
            execution_mode="pipeline_test",
            model_name=res.usage.model_name,
            usage=res.usage,
            latency_ms=max(0, int(round(res.latency_ms))),
            success=True,
            tier_mode=getattr(getattr(cfg, "token_budget", None), "billing_tier", "free"),
            flush=False,
        )
        db.commit()

    vec = res.vectors[0] if res.vectors else []
    norm = round(math.sqrt(sum(v * v for v in vec)), 6) if vec else 0.0
    return {
        "provider": res.provider,
        "model": res.model,
        "dimensions": res.dimensions,
        "norm": norm,
        "preview_values": [round(v, 5) for v in vec[:12]],
        "cache_hits": res.cache_hits,
        "cache_misses": res.cache_misses,
        "latency_ms": res.latency_ms,
        "compatibility": compat.model_dump(mode="json"),
    }


@router.post("/api/pipeline/test-chunking", response_model=TestChunkingResponse)
def test_chunking_pipeline(
    payload: TestChunkingRequest,
    db: Session = Depends(get_db),
) -> TestChunkingResponse:
    """Preview and test Excel chunking without modifying the active database index."""
    t0 = time.perf_counter()
    settings = get_settings()
    cfg, _ = get_active_pipeline_config(db, settings=settings)
    chunk_cfg = payload.chunking_config or cfg.chunking

    all_rows = load_source_rows_from_db(db)
    if all_rows:
        sample_rows = all_rows[: payload.sample_limit]
    else:
        from datetime import date as dt_date

        sample_rows = [
            ChunkSourceRow(
                record_date=dt_date(2026, 1, idx + 1),
                profit=float(idx + 1),
                source_file_id=f"sample:profit_2026-01-0{idx + 1}.xlsx",
                file_name=f"profit_2026-01-0{idx + 1}.xlsx",
                source_type="sample",
                sheet_name="Sheet1",
                row_number=2,
            )
            for idx in range(min(5, payload.sample_limit))
        ]

    chunks = chunk_excel_rows(sample_rows, chunk_cfg)
    compat = check_index_compatibility(db, cfg.model_copy(update={"chunking": chunk_cfg}))

    return TestChunkingResponse(
        total_source_rows=len(sample_rows),
        total_chunks=len(chunks),
        original_preview=[
            {
                "date": r.record_date.isoformat(),
                "profit": r.profit,
                "file_name": r.file_name,
                "sheet_name": r.sheet_name,
                "row_number": r.row_number,
            }
            for r in sample_rows
        ],
        chunks=chunks,
        reindex_required=compat.reindex_required,
        compatibility_reasons=compat.reasons,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


@router.post("/api/pipeline/test-retrieval", response_model=RagRetrievalOutcome)
def test_retrieval_pipeline(
    payload: TestRetrievalRequest,
    db: Session = Depends(get_db),
) -> RagRetrievalOutcome:
    """Execute live RAG retrieval with optional override retrieval/hybrid/temporal settings."""
    settings = get_settings()
    cfg, _ = get_active_pipeline_config(db, settings=settings)
    effective = cfg.model_copy(deep=True)
    if payload.retrieval_config is not None:
        effective.retrieval = payload.retrieval_config
    if payload.hybrid_config is not None:
        effective.hybrid = payload.hybrid_config
    if payload.temporal_filtering_config is not None:
        effective.temporal_filtering = payload.temporal_filtering_config

    return retrieve_rag_candidates(
        db,
        payload.query,
        effective,
        settings=settings,
        today=date.today(),
    )


@router.post("/api/pipeline/test-reranking", response_model=RerankOutcome)
def test_reranking_pipeline(
    payload: TestRerankingRequest,
    db: Session = Depends(get_db),
) -> RerankOutcome:
    """Execute retrieval + reranking and return before/after ranking + date-range checks."""
    settings = get_settings()
    cfg, _ = get_active_pipeline_config(db, settings=settings)
    effective = cfg.model_copy(deep=True)
    if payload.retrieval_config is not None:
        effective.retrieval = payload.retrieval_config
    if payload.reranking_config is not None:
        effective.reranking = payload.reranking_config
    if payload.temporal_filtering_config is not None:
        effective.temporal_filtering = payload.temporal_filtering_config

    retrieval = retrieve_rag_candidates(
        db,
        payload.query,
        effective,
        settings=settings,
        today=date.today(),
    )
    outcome = rerank_candidates(
        payload.query,
        retrieval.candidates,
        effective.reranking,
        settings=settings,
        date_filter_applied=retrieval.date_filter_applied,
        date_start=retrieval.date_start,
        date_end=retrieval.date_end,
        sql_filter_applied=retrieval.sql_filter_applied,
        parsed_temporal=retrieval.parsed_temporal,
    )
    if not outcome.skipped and (outcome.usage is not None or outcome.fallback_triggered):
        record_llm_usage_event(
            db,
            request_id=f"test-rerank-{uuid.uuid4().hex[:10]}",
            operation_type="reranking",
            execution_mode="pipeline_test",
            model_name=(
                outcome.usage.model_name
                if outcome.usage is not None
                else effective.reranking.gemini_model
            ),
            usage=outcome.usage,
            latency_ms=max(0, int(round(outcome.latency_ms))),
            success=not outcome.fallback_triggered,
            error_code="RERANK_FALLBACK" if outcome.fallback_triggered else None,
            tier_mode=getattr(getattr(cfg, "token_budget", None), "billing_tier", "free"),
            flush=False,
        )
        db.commit()
    return outcome


@router.post("/api/pipeline/test-query", response_model=TestQueryDebugResponse)
def test_query_debug_pipeline(
    payload: TestQueryRequest,
    db: Session = Depends(get_db),
) -> TestQueryDebugResponse:
    """Run temporal parse, SQL filter, deterministic aggregate, and chunk preview for debugging."""
    t0 = time.perf_counter()
    settings = get_settings()
    cfg, _ = get_active_pipeline_config(db, settings=settings)
    effective = cfg.model_copy(deep=True)
    if payload.temporal_filtering_config is not None:
        effective.temporal_filtering = payload.temporal_filtering_config
    if payload.retrieval_config is not None:
        effective.retrieval = payload.retrieval_config
    if payload.reranking_config is not None:
        effective.reranking = payload.reranking_config

    today_dt = date.today()
    latest_year, available_years = get_dataset_year_coverage(db)
    temporal = parse_temporal_query(
        payload.query,
        today=today_dt,
        latest_data_year=latest_year,
        available_years=available_years,
        default_year_behavior=effective.temporal_filtering.default_year_behavior,
        first_week_days=effective.temporal_filtering.first_week_days,
        use_llm_fallback=False,
        settings=settings,
    )

    rag_res = retrieve_rag_candidates(
        db,
        payload.query,
        effective,
        settings=settings,
        temporal_parse=temporal if effective.temporal_filtering.enabled else None,
        today=today_dt,
    )
    rerank_res = rerank_candidates(
        payload.query,
        rag_res.candidates,
        effective.reranking,
        settings=settings,
        date_filter_applied=rag_res.date_filter_applied,
        date_start=rag_res.date_start,
        date_end=rag_res.date_end,
        sql_filter_applied=rag_res.sql_filter_applied,
        parsed_temporal=temporal,
    )

    computed_agg: TestQueryAggregateDebug | None = None
    matched_files: list[TestQueryMatchedFile] = []
    answer_preview = ""

    if temporal.needs_clarification:
        answer_preview = temporal.clarification_question or "Clarification needed."
    elif (
        effective.temporal_filtering.enabled
        and temporal.date_start is not None
        and temporal.date_end is not None
    ):
        op_map: dict[str, AggregationType] = {
            "sum": "SUM",
            "avg": "AVG",
            "max": "MAX",
            "min": "MIN",
            "list": "COUNT",
            "compare": "SUM",
            "none": "SUM",
        }
        agg_op = op_map.get(temporal.operation, "SUM")
        sql_ret = retrieve_records_by_date_range(
            db,
            start_date=temporal.date_start,
            end_date=temporal.date_end,
            aggregation_type=agg_op,
            expected_year=None,
        )
        calc = calculate_financial_metric(sql_ret)
        answer_preview = build_deterministic_answer(calc)
        computed_agg = TestQueryAggregateDebug(
            operation=agg_op,
            start_date=calc.start_date.isoformat(),
            end_date=calc.end_date.isoformat(),
            has_data=calc.has_data,
            result_value=float(calc.result_value) if calc.result_value is not None else None,
            formatted_result=calc.formatted_result,
            record_count=calc.record_count,
            expected_days=calc.expected_days,
            is_range_complete=calc.is_range_complete,
            missing_dates=calc.missing_dates,
        )
        matched_files = [
            TestQueryMatchedFile(
                date=rec.date.isoformat(),
                file_name=rec.file_name,
                profit=float(rec.profit),
                source_id=rec.drive_file_id,
                in_date_range=(temporal.date_start <= rec.date <= temporal.date_end),
            )
            for rec in calc.supporting_records
        ]
    else:
        matched_files = [
            TestQueryMatchedFile(
                date=c.record_date,
                file_name=c.file_name,
                profit=float(c.metadata.get("profit")) if isinstance(c.metadata.get("profit"), (int, float)) else None,
                source_id=c.source_file_id,
                in_date_range=True,
                score=c.score,
            )
            for c in rerank_res.candidates
        ]
        answer_preview = (
            f"Non-temporal retrieval returned {len(matched_files)} candidate chunk(s) "
            f"(score_threshold={effective.reranking.score_threshold})."
        )

    return TestQueryDebugResponse(
        query=payload.query,
        parsed_temporal=temporal,
        sql_filter_applied=rag_res.sql_filter_applied
        or (
            f"WHERE date BETWEEN '{temporal.date_start.isoformat()}' AND '{temporal.date_end.isoformat()}'"
            if temporal.date_start and temporal.date_end
            else None
        ),
        date_filter_applied=rag_res.date_filter_applied,
        reranking_skipped=rerank_res.skipped,
        reranking_skip_reason=rerank_res.skip_reason,
        files_matched=matched_files,
        computed_aggregate=computed_agg,
        answer_preview=answer_preview,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


@router.post("/api/pipeline/reindex")
def reindex_documents_endpoint(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Atomically chunk, embed, validate, and activate the PostgreSQL chunk index."""
    settings = get_settings()
    cfg, _ = get_active_pipeline_config(db, settings=settings)
    try:
        result: ReindexResult = reindex_all_documents(db, cfg, settings=settings)
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Re-indexing failed (existing index preserved): {exc}",
        ) from exc

    get_query_cache().clear()
    compat = check_index_compatibility(db, cfg)
    return {
        "reindex": result.model_dump(mode="json"),
        "compatibility": compat.model_dump(mode="json"),
    }


@router.get("/api/pipeline/metrics", response_model=PipelineMetricsResponse)
def get_pipeline_metrics(db: Session = Depends(get_db)) -> PipelineMetricsResponse:
    """Return real monitoring metrics aggregated from query_analytics, pipeline_traces, and circuit breakers."""
    agg = db.execute(
        select(
            func.count(QueryAnalytic.id).label("total"),
            func.coalesce(
                func.sum(case((QueryAnalytic.status == "completed", 1), else_=0)), 0
            ).label("ok"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            QueryAnalytic.status.in_(
                                ["rejected", "timeout", "unavailable", "failed"]
                            ),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("failed"),
            func.coalesce(func.avg(QueryAnalytic.latency_ms), 0.0).label("avg_ms"),
            func.coalesce(func.sum(QueryAnalytic.input_tokens), 0).label("in_tok"),
            func.coalesce(func.sum(QueryAnalytic.output_tokens), 0).label("out_tok"),
        )
    ).one()

    traces = list(
        db.scalars(select(PipelineTrace).order_by(PipelineTrace.id.desc()).limit(200)).all()
    )

    ret_latencies: list[float] = []
    rerank_latencies: list[float] = []
    emb_latencies: list[float] = []
    llm_latencies: list[float] = []
    cache_hits = 0
    fallback_count = 0

    for tr in traces:
        if tr.cache_hit:
            cache_hits += 1
        if tr.fallback_used:
            fallback_count += 1
        for st in tr.stages_json or []:
            name = st.get("stage", "")
            dur = float(st.get("duration_ms") or 0.0)
            if name in {"Dense Retrieval", "Sparse Retrieval", "Fusion"} and dur > 0:
                ret_latencies.append(dur)
            elif name == "Reranking" and st.get("status") != "skipped":
                rerank_latencies.append(dur)
            elif name == "LLM Generation" and dur > 0:
                llm_latencies.append(dur)
            if "embedding_ms" in (st.get("metrics") or {}):
                emb_latencies.append(float(st["metrics"]["embedding_ms"]))

    breaker_snapshots = get_circuit_breaker_registry().get_all_snapshots()
    primary_failures = sum(s.total_failures for s in breaker_snapshots)

    total_traces = len(traces)
    return PipelineMetricsResponse(
        total_queries=int(agg.total),
        successful_queries=int(agg.ok),
        failed_queries=int(agg.failed),
        avg_response_time_ms=round(float(agg.avg_ms), 2),
        avg_retrieval_latency_ms=round(
            sum(ret_latencies) / len(ret_latencies), 2
        )
        if ret_latencies
        else 0.0,
        avg_reranking_latency_ms=round(
            sum(rerank_latencies) / len(rerank_latencies), 2
        )
        if rerank_latencies
        else 0.0,
        avg_embedding_latency_ms=round(
            sum(emb_latencies) / len(emb_latencies), 2
        )
        if emb_latencies
        else 0.0,
        avg_llm_latency_ms=round(sum(llm_latencies) / len(llm_latencies), 2)
        if llm_latencies
        else 0.0,
        total_gemini_api_calls=int(agg.total),
        total_input_tokens=int(agg.in_tok),
        total_output_tokens=int(agg.out_tok),
        cache_hit_rate=round((cache_hits / total_traces) * 100.0, 2)
        if total_traces > 0
        else 0.0,
        fallback_activation_count=fallback_count,
        primary_model_failures=primary_failures,
        circuit_breakers=breaker_snapshots,
    )


@router.get("/api/pipeline/traces", response_model=list[PipelineTraceItem])
def get_pipeline_traces(
    limit: int = Query(default=25, ge=1, le=100),
    status_filter: str | None = Query(default=None, alias="status"),
    db: Session = Depends(get_db),
) -> list[PipelineTraceItem]:
    """Return recent multi-stage pipeline execution traces."""
    stmt = select(PipelineTrace)
    if status_filter:
        stmt = stmt.where(PipelineTrace.status == status_filter)
    rows = list(
        db.scalars(stmt.order_by(PipelineTrace.id.desc()).limit(limit)).all()
    )
    return [
        PipelineTraceItem(
            id=r.id,
            request_id=r.request_id,
            user_query=r.user_query,
            profile_name=r.profile_name,
            primary_model=r.primary_model,
            active_model=r.active_model,
            fallback_used=r.fallback_used,
            fallback_reason=r.fallback_reason,
            cache_hit=r.cache_hit,
            stages=r.stages_json,
            total_latency_ms=float(r.total_latency_ms),
            status=r.status,
            error_message=r.error_message,
            created_at=r.created_at,
        )
        for r in rows
    ]


@router.get("/api/pipeline/model-status")
def get_pipeline_model_status(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Return active primary/fallback models and per-model circuit breaker states."""
    settings = get_settings()
    cfg, ver = get_active_pipeline_config(db, settings=settings)
    breaker = get_circuit_breaker_registry()

    tracked_models = [cfg.llm.primary_model]
    if cfg.llm.fallback_model and cfg.llm.fallback_model not in tracked_models:
        tracked_models.append(cfg.llm.fallback_model)

    snapshots = [
        breaker.get_snapshot(
            m,
            failure_threshold=cfg.advanced.circuit_breaker_failure_threshold,
            recovery_timeout_seconds=cfg.advanced.circuit_breaker_recovery_seconds,
        ).model_dump()
        for m in tracked_models
    ]

    state_row = db.get(ChunkIndexState, 1)
    return {
        "config_version": ver,
        "profile": cfg.profile,
        "primary_model": cfg.llm.primary_model,
        "fallback_model": cfg.llm.fallback_model,
        "fallback_enabled": cfg.llm.fallback_enabled,
        "circuit_breakers": snapshots,
        "index_state": {
            "active_index_version": state_row.active_index_version if state_row else 0,
            "total_chunks": state_row.total_chunks if state_row else 0,
            "embedding_model": state_row.embedding_model if state_row else None,
        },
    }


@router.post("/api/pipeline/circuit-breaker/reset")
def reset_circuit_breakers() -> dict[str, Any]:
    """Manually reset all model circuit breakers to CLOSED."""
    get_circuit_breaker_registry().clear()
    return {"reset": True, "detail": "All model circuit breakers reset to CLOSED."}

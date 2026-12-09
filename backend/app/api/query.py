"""Natural-language financial query endpoint wired to dynamic PipelineConfig."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
import json
import logging
import time
from typing import Any
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.analytics.tracker import record_query_analytics
from app.calculation.answer_phrasing import (
    build_deterministic_answer,
    phrase_financial_answer,
)
from app.calculation.calculator import calculate_financial_metric
from app.config import get_settings
from app.database.models import PipelineTrace
from app.database.repository import get_dataset_year_coverage
from app.database.session import get_db
from app.llm.query_parser import (
    AggregationType,
    GeminiConfigurationError,
    GeminiQueryParseError,
    GeminiServiceUnavailableError,
    GeminiTimeoutError,
    InteractionsAdapterProtocol,
    LLMExecutionPolicy,
    ParsedFinancialQuery,
    QueryParseResult,
    TokenUsageMetrics,
    parse_natural_language_query,
)
from app.pipeline.config_schema import PipelineConfig
from app.pipeline.config_service import get_active_pipeline_config
from app.query_understanding.temporal import TemporalParseResult, parse_temporal_query
from app.rag.context_builder import build_rag_context
from app.rag.query_optimizer import (
    get_query_cache,
    transform_query_deterministically,
)
from app.rag.reranker import rerank_candidates
from app.rag.retriever import retrieve_rag_candidates
from app.retrieval.date_retriever import (
    RetrievalValidationError,
    retrieve_records_by_date_range,
)

router = APIRouter(tags=["Financial Query"])
pipeline_logger = logging.getLogger("excelrag.pipeline")


def get_llm_adapter() -> InteractionsAdapterProtocol | None:
    """FastAPI dependency hook allowing tests to inject a deterministic LLM adapter."""
    return None


def get_current_date() -> date:
    """FastAPI dependency injecting current calendar date so temporal logic stays testable."""
    return date.today()


def _elapsed_ms(start: float, end: float | None = None) -> float:
    stop = end if end is not None else time.perf_counter()
    return round(max(0.0, (stop - start) * 1000.0), 3)


def _log_stage(stage: str, request_id: str, **fields: Any) -> None:
    payload = {
        "event": "excelrag_pipeline",
        "stage": stage,
        "request_id": request_id,
        **fields,
    }
    pipeline_logger.info(json.dumps(payload, default=str))


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    enable_llm_phrasing: bool = True


class CalculationSummary(BaseModel):
    aggregation_type: AggregationType
    start_date: date
    end_date: date
    has_data: bool
    result_value: float | None
    formatted_result: str
    record_count: int
    expected_days: int
    is_range_complete: bool
    missing_dates: list[str]
    duplicate_dates: list[str]
    extremum_dates: list[str]
    warnings: list[str]


class SourceFileRecord(BaseModel):
    date: date
    profit: float
    drive_file_id: str
    file_name: str
    source_type: str
    last_synced_at: datetime


class PerformanceMetrics(BaseModel):
    """Measured wall-clock execution timings per pipeline stage in milliseconds."""

    gemini_parse_ms: float = Field(ge=0.0)
    postgres_retrieval_ms: float = Field(ge=0.0)
    python_calculation_ms: float = Field(ge=0.0)
    analytics_logging_ms: float = Field(ge=0.0)
    total_api_ms: float = Field(ge=0.0)


class QueryResponse(BaseModel):
    query_id: int
    status: str
    answer: str
    parsed_query: ParsedFinancialQuery
    calculation: CalculationSummary | None = None
    sources: list[SourceFileRecord] = []
    tokens: TokenUsageMetrics
    latency_ms: int
    performance_metrics: PerformanceMetrics
    primary_model: str | None = None
    active_model: str | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    cache_hit: bool = False
    pipeline_trace_id: int | None = None
    temporal_parse: TemporalParseResult | None = None
    sql_filter_applied: str | None = None
    answer_phrased_by_llm: bool = False


def _persist_analytics_and_trace(
    db: Session,
    *,
    request_id: str,
    user_query: str,
    parsed: ParsedFinancialQuery | None,
    usage: TokenUsageMetrics | None,
    model_name: str,
    latency_ms: int,
    retrieved_record_count: int,
    is_range_complete: bool,
    result_value: Decimal | None,
    result_summary: str | None,
    query_status: str,
    error_message: str | None = None,
    active_cfg: PipelineConfig | None = None,
    primary_model: str = "",
    active_model: str = "",
    fallback_used: bool = False,
    fallback_reason: str | None = None,
    cache_hit: bool = False,
    trace_stages: list[dict[str, Any]] | None = None,
    total_latency_ms: float = 0.0,
) -> tuple[int, int | None, float]:
    """Persist analytics + optional pipeline trace in one DB transaction."""
    t_log_start = time.perf_counter()
    row = record_query_analytics(
        db,
        user_query=user_query,
        parsed=parsed,
        usage=usage,
        model_name=model_name,
        latency_ms=latency_ms,
        retrieved_record_count=retrieved_record_count,
        is_range_complete=is_range_complete,
        result_value=result_value,
        result_summary=result_summary,
        status=query_status,
        error_message=error_message,
        flush=False,
    )

    trace_row: PipelineTrace | None = None
    if active_cfg is not None and active_cfg.advanced.pipeline_tracing:
        trace_row = PipelineTrace(
            request_id=request_id,
            user_query=user_query,
            profile_name=active_cfg.profile,
            primary_model=primary_model or active_cfg.llm.primary_model,
            active_model=active_model or model_name,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            cache_hit=cache_hit,
            stages_json=trace_stages or [],
            total_latency_ms=Decimal(str(round(total_latency_ms, 3))),
            status=query_status,
            error_message=error_message,
        )
        db.add(trace_row)

    try:
        db.commit()
    except Exception:
        db.rollback()
        raise

    duration_ms = _elapsed_ms(t_log_start)
    _log_stage(
        "analytics_logging",
        request_id,
        query_id=row.id,
        status=query_status,
        duration_ms=duration_ms,
    )
    return row.id, (trace_row.id if trace_row is not None else None), duration_ms


def _persist_error_safely(
    db: Session,
    *,
    request_id: str,
    user_query: str,
    parsed: ParsedFinancialQuery | None,
    usage: TokenUsageMetrics | None,
    model_name: str,
    latency_ms: int,
    query_status: str,
    error_message: str,
    active_cfg: PipelineConfig | None = None,
    trace_stages: list[dict[str, Any]] | None = None,
    total_latency_ms: float = 0.0,
) -> None:
    try:
        _persist_analytics_and_trace(
            db,
            request_id=request_id,
            user_query=user_query,
            parsed=parsed,
            usage=usage,
            model_name=model_name,
            latency_ms=latency_ms,
            retrieved_record_count=0,
            is_range_complete=False,
            result_value=None,
            result_summary=None,
            query_status=query_status,
            error_message=error_message,
            active_cfg=active_cfg,
            primary_model=active_cfg.llm.primary_model if active_cfg else model_name,
            active_model=model_name,
            trace_stages=trace_stages,
            total_latency_ms=total_latency_ms,
        )
    except Exception as exc:
        pipeline_logger.warning(
            "Failed to record error analytics for request_id=%s: %s",
            request_id,
            exc,
        )


def _run_rag_retrieval_stages(
    db: Session,
    *,
    cleaned_query: str,
    active_cfg: PipelineConfig,
    settings: Any,
    transformed_queries: list[str],
    trace_stages: list[dict[str, Any]],
    temporal_parse: TemporalParseResult | None = None,
    today: date | None = None,
) -> str | None:
    """Execute configured RAG retrieval, reranking, and context construction for tracing."""
    # Avoid invoking remote Gemini embeddings automatically during /api/query if chunks aren't indexed yet.
    if active_cfg.embedding.provider == "google_gemini":
        from app.database.models import ChunkIndexState

        state = db.get(ChunkIndexState, 1)
        if state is None or state.embedding_provider != "google_gemini":
            trace_stages.extend(
                [
                    {
                        "stage": "Dense Retrieval",
                        "status": "skipped",
                        "duration_ms": 0.0,
                        "metrics": {"reason": "Google Gemini embedding index not yet built; run Re-index in Pipeline Settings"},
                    },
                    {"stage": "Sparse Retrieval", "status": "skipped", "duration_ms": 0.0, "metrics": {}},
                    {"stage": "Fusion", "status": "skipped", "duration_ms": 0.0, "metrics": {}},
                    {"stage": "Reranking", "status": "skipped", "duration_ms": 0.0, "metrics": {}},
                    {"stage": "Context Construction", "status": "skipped", "duration_ms": 0.0, "metrics": {}},
                ]
            )
            return None

    rag_res = retrieve_rag_candidates(
        db,
        cleaned_query,
        active_cfg,
        settings=settings,
        query_variants=transformed_queries,
        temporal_parse=temporal_parse,
        today=today,
    )

    trace_stages.append(
        {
            "stage": "Dense Retrieval",
            "status": "completed" if rag_res.dense_candidates > 0 else "skipped",
            "duration_ms": rag_res.dense_latency_ms,
            "metrics": {
                "candidates": rag_res.dense_candidates,
                "metric": active_cfg.retrieval.similarity_metric,
                "sql_filter": rag_res.sql_filter_applied,
            },
        }
    )
    trace_stages.append(
        {
            "stage": "Sparse Retrieval",
            "status": "completed" if rag_res.sparse_candidates > 0 else "skipped",
            "duration_ms": rag_res.sparse_latency_ms,
            "metrics": {"candidates": rag_res.sparse_candidates, "algorithm": "BM25"},
        }
    )
    trace_stages.append(
        {
            "stage": "Fusion",
            "status": "completed" if rag_res.fusion_algorithm else "skipped",
            "duration_ms": rag_res.fusion_latency_ms,
            "metrics": {
                "algorithm": rag_res.fusion_algorithm or rag_res.retrieval_method,
                "final_k": rag_res.final_count,
                "date_filter_applied": rag_res.date_filter_applied,
            },
        }
    )

    rerank_res = rerank_candidates(
        cleaned_query,
        rag_res.candidates,
        active_cfg.reranking,
        settings=settings,
        date_filter_applied=rag_res.date_filter_applied,
        date_start=rag_res.date_start,
        date_end=rag_res.date_end,
        sql_filter_applied=rag_res.sql_filter_applied,
    )
    trace_stages.append(
        {
            "stage": "Reranking",
            "status": "skipped" if rerank_res.skipped else "completed",
            "duration_ms": rerank_res.latency_ms,
            "metrics": {
                "provider": rerank_res.provider,
                "skip_reason": rerank_res.skip_reason,
                "input_count": rerank_res.input_count,
                "output_count": rerank_res.output_count,
                "fallback_triggered": rerank_res.fallback_triggered,
            },
        }
    )

    ctx_cfg = active_cfg.context
    if rag_res.date_filter_applied and ctx_cfg.max_chunks < len(rerank_res.candidates):
        ctx_cfg = ctx_cfg.model_copy(update={"max_chunks": len(rerank_res.candidates)})

    ctx_res = build_rag_context(
        cleaned_query,
        rerank_res.candidates,
        ctx_cfg,
        expected_year=(
            temporal_parse.resolved_year
            if temporal_parse and temporal_parse.resolved_year
            else settings.expected_year
        ),
    )
    trace_stages.append(
        {
            "stage": "Context Construction",
            "status": "completed",
            "duration_ms": ctx_res.latency_ms,
            "metrics": {
                "included_chunks": ctx_res.included_count,
                "removed_chunks": ctx_res.removed_count,
                "context_tokens": ctx_res.total_context_tokens,
                "utilization_pct": ctx_res.context_utilization_pct,
            },
        }
    )
    return rag_res.sql_filter_applied


def _temporal_to_query_parse_result(
    temporal: TemporalParseResult,
    *,
    latency_ms: float,
    primary_model: str,
) -> QueryParseResult:
    op_map: dict[str, AggregationType] = {
        "sum": "SUM",
        "avg": "AVG",
        "max": "MAX",
        "min": "MIN",
        "list": "COUNT",
        "compare": "SUM",
        "none": "SUM",
    }
    if temporal.needs_clarification:
        parsed = ParsedFinancialQuery(
            intent="clarification_needed",
            aggregation_type=None,
            start_date=None,
            end_date=None,
            year=temporal.resolved_year,
            clarification_needed=True,
            clarification_question=temporal.clarification_question,
        )
    else:
        assert temporal.date_start is not None and temporal.date_end is not None
        parsed = ParsedFinancialQuery(
            intent="financial_query",
            aggregation_type=op_map.get(temporal.operation, "SUM"),
            start_date=temporal.date_start,
            end_date=temporal.date_end,
            year=temporal.date_end.year,
            clarification_needed=False,
        )
    usage = temporal.usage or TokenUsageMetrics(
        model_name=f"temporal-{temporal.parser_source}",
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        thought_tokens=0,
        is_estimated=False,
        llm_latency_ms=max(0, int(round(latency_ms))),
    )
    return QueryParseResult(
        parsed=parsed,
        usage=usage,
        primary_model=primary_model,
        active_model=usage.model_name,
        fallback_used=False,
        attempts_made=1 if temporal.parser_source == "gemini" else 0,
    )


@router.post("/api/query", response_model=QueryResponse)
def run_financial_query(
    payload: QueryRequest,
    db: Session = Depends(get_db),
    llm_adapter: InteractionsAdapterProtocol | None = Depends(get_llm_adapter),
    today: date = Depends(get_current_date),
) -> QueryResponse:
    """Execute dynamic RAG-configured query pipeline with deterministic SQL + Python math."""
    settings = get_settings()
    active_cfg, _ = get_active_pipeline_config(db, settings=settings)
    request_id = uuid.uuid4().hex[:12]
    cleaned_query = payload.query.strip()
    t_api_start = time.perf_counter()

    _log_stage("query_received", request_id, query_length=len(cleaned_query))

    trace_stages: list[dict[str, Any]] = [
        {
            "stage": "User Query",
            "status": "completed",
            "duration_ms": 0.0,
            "metrics": {"query_length": len(cleaned_query), "profile": active_cfg.profile},
        }
    ]

    # Check exact/semantic query cache (keyed to phrasing mode as well)
    cache_query_key = (
        cleaned_query
        if payload.enable_llm_phrasing
        else f"{cleaned_query} [phrasing=off]"
    )
    query_cache = get_query_cache()
    if llm_adapter is None:
        cached_payload, hit_type = query_cache.lookup(cache_query_key, active_cfg)
        if cached_payload is not None:
            total_ms = _elapsed_ms(t_api_start)
            cached_payload["cache_hit"] = True
            cached_payload["latency_ms"] = max(1, int(round(total_ms)))
            cached_payload["performance_metrics"] = PerformanceMetrics(
                gemini_parse_ms=0.0,
                postgres_retrieval_ms=0.0,
                python_calculation_ms=0.0,
                analytics_logging_ms=0.0,
                total_api_ms=total_ms,
            ).model_dump()
            trace_stages.append(
                {
                    "stage": "Final Answer",
                    "status": "completed",
                    "duration_ms": total_ms,
                    "metrics": {"cache_hit": hit_type},
                }
            )
            if active_cfg.advanced.pipeline_tracing:
                db.add(
                    PipelineTrace(
                        request_id=request_id,
                        user_query=cleaned_query,
                        profile_name=active_cfg.profile,
                        primary_model=active_cfg.llm.primary_model,
                        active_model=cached_payload.get("active_model")
                        or active_cfg.llm.primary_model,
                        fallback_used=bool(cached_payload.get("fallback_used")),
                        cache_hit=True,
                        stages_json=trace_stages,
                        total_latency_ms=Decimal(str(round(total_ms, 3))),
                        status="completed",
                    )
                )
                db.commit()
            return QueryResponse.model_validate(cached_payload)

    latest_year, available_years = get_dataset_year_coverage(db)

    # Optional query transformation stage (zero extra LLM calls)
    transform_res = transform_query_deterministically(
        cleaned_query,
        active_cfg.query_optimization,
        resolved_year=latest_year or settings.expected_year,
    )
    trace_stages.append(
        {
            "stage": "Query Transformation",
            "status": "completed" if transform_res.transformations_applied else "skipped",
            "duration_ms": transform_res.latency_ms,
            "metrics": {
                "applied": transform_res.transformations_applied,
                "variants": len(transform_res.transformed_queries),
            },
        }
    )

    llm_policy = LLMExecutionPolicy(
        primary_model=active_cfg.llm.primary_model,
        fallback_model=active_cfg.llm.fallback_model,
        fallback_enabled=active_cfg.llm.fallback_enabled,
        temperature=active_cfg.llm.temperature,
        top_p=active_cfg.llm.top_p,
        max_output_tokens=active_cfg.llm.max_output_tokens,
        timeout_seconds=active_cfg.llm.timeout_seconds,
        max_retries=active_cfg.llm.max_retries,
        initial_backoff_seconds=active_cfg.llm.initial_backoff_seconds,
        max_backoff_seconds=active_cfg.llm.max_backoff_seconds,
        circuit_breaker_failure_threshold=active_cfg.advanced.circuit_breaker_failure_threshold,
        circuit_breaker_recovery_seconds=active_cfg.advanced.circuit_breaker_recovery_seconds,
        system_instruction_override=active_cfg.context.system_instruction or None,
    )

    temporal_res: TemporalParseResult | None = None
    parse_result: QueryParseResult | None = None
    t_parse_start = time.perf_counter()

    if llm_adapter is None and active_cfg.temporal_filtering.enabled:
        temporal_res = parse_temporal_query(
            cleaned_query,
            today=today,
            latest_data_year=latest_year,
            available_years=available_years,
            default_year_behavior=active_cfg.temporal_filtering.default_year_behavior,
            first_week_days=active_cfg.temporal_filtering.first_week_days,
            use_llm_fallback=True,
            settings=settings,
            policy=llm_policy,
        )
        if temporal_res.needs_clarification or (
            temporal_res.date_start is not None and temporal_res.date_end is not None
        ):
            parse_result = _temporal_to_query_parse_result(
                temporal_res,
                latency_ms=_elapsed_ms(t_parse_start),
                primary_model=active_cfg.llm.primary_model,
            )
    elif active_cfg.temporal_filtering.enabled:
        temporal_res = parse_temporal_query(
            cleaned_query,
            today=today,
            latest_data_year=latest_year,
            available_years=available_years,
            default_year_behavior=active_cfg.temporal_filtering.default_year_behavior,
            first_week_days=active_cfg.temporal_filtering.first_week_days,
            use_llm_fallback=False,
            settings=settings,
        )

    if parse_result is None:
        try:
            parse_result = parse_natural_language_query(
                cleaned_query,
                settings=settings,
                adapter=llm_adapter,
                policy=llm_policy,
            )
        except GeminiConfigurationError as exc:
            total_ms = _elapsed_ms(t_api_start)
            _log_stage(
                "pipeline_error",
                request_id,
                error_type="GeminiConfigurationError",
                http_status=503,
                total_api_ms=total_ms,
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except GeminiTimeoutError as exc:
            gemini_ms = _elapsed_ms(t_parse_start)
            total_ms = _elapsed_ms(t_api_start)
            trace_stages.append(
                {
                    "stage": "LLM Generation",
                    "status": "failed",
                    "duration_ms": gemini_ms,
                    "metrics": {"error": str(exc)},
                }
            )
            _log_stage(
                "pipeline_error",
                request_id,
                error_type="GeminiTimeoutError",
                http_status=504,
                gemini_parse_ms=gemini_ms,
                total_api_ms=total_ms,
            )
            _persist_error_safely(
                db,
                request_id=request_id,
                user_query=cleaned_query,
                parsed=None,
                usage=None,
                model_name=active_cfg.llm.primary_model,
                latency_ms=max(1, int(round(total_ms))),
                query_status="timeout",
                error_message=str(exc),
                active_cfg=active_cfg,
                trace_stages=trace_stages,
                total_latency_ms=total_ms,
            )
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=str(exc),
            ) from exc
        except GeminiServiceUnavailableError as exc:
            gemini_ms = _elapsed_ms(t_parse_start)
            total_ms = _elapsed_ms(t_api_start)
            trace_stages.append(
                {
                    "stage": "LLM Generation",
                    "status": "failed",
                    "duration_ms": gemini_ms,
                    "metrics": {"error": str(exc)},
                }
            )
            _log_stage(
                "pipeline_error",
                request_id,
                error_type="GeminiServiceUnavailableError",
                http_status=503,
                gemini_parse_ms=gemini_ms,
                total_api_ms=total_ms,
            )
            _persist_error_safely(
                db,
                request_id=request_id,
                user_query=cleaned_query,
                parsed=None,
                usage=None,
                model_name=active_cfg.llm.primary_model,
                latency_ms=max(1, int(round(total_ms))),
                query_status="unavailable",
                error_message=str(exc),
                active_cfg=active_cfg,
                trace_stages=trace_stages,
                total_latency_ms=total_ms,
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except GeminiQueryParseError as exc:
            gemini_ms = _elapsed_ms(t_parse_start)
            total_ms = _elapsed_ms(t_api_start)
            trace_stages.append(
                {
                    "stage": "LLM Generation",
                    "status": "failed",
                    "duration_ms": gemini_ms,
                    "metrics": {"error": str(exc)},
                }
            )
            _log_stage(
                "pipeline_error",
                request_id,
                error_type="GeminiQueryParseError",
                http_status=422,
                gemini_parse_ms=gemini_ms,
                total_api_ms=total_ms,
            )
            _persist_error_safely(
                db,
                request_id=request_id,
                user_query=cleaned_query,
                parsed=None,
                usage=None,
                model_name=active_cfg.llm.primary_model,
                latency_ms=max(1, int(round(total_ms))),
                query_status="rejected",
                error_message=str(exc),
                active_cfg=active_cfg,
                trace_stages=trace_stages,
                total_latency_ms=total_ms,
            )
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    gemini_parse_ms = _elapsed_ms(t_parse_start)
    parsed = parse_result.parsed
    usage = parse_result.usage

    _log_stage(
        "gemini_parse",
        request_id,
        model=usage.model_name,
        primary_model=parse_result.primary_model,
        fallback_used=parse_result.fallback_used,
        intent=parsed.intent,
        duration_ms=gemini_parse_ms,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
        is_estimated=usage.is_estimated,
    )

    if parsed.intent in ("clarification_needed", "unsupported"):
        answer = (
            parsed.clarification_question
            or "Please clarify the date range and financial metric you want to calculate."
            if parsed.intent == "clarification_needed"
            else (
                "This assistant answers questions about 2026 daily profit records "
                "(SUM, AVG, MIN, MAX, COUNT over a date range)."
            )
        )
        trace_stages.append(
            {
                "stage": "LLM Generation",
                "status": "completed",
                "duration_ms": gemini_parse_ms,
                "metrics": {
                    "model": usage.model_name,
                    "fallback_used": parse_result.fallback_used,
                    "intent": parsed.intent,
                },
            }
        )
        trace_stages.append(
            {
                "stage": "Final Answer",
                "status": "completed",
                "duration_ms": 0.0,
                "metrics": {"intent": parsed.intent},
            }
        )
        pre_log_latency_ms = max(1, int(round(_elapsed_ms(t_api_start))))
        query_id, trace_id, analytics_logging_ms = _persist_analytics_and_trace(
            db,
            request_id=request_id,
            user_query=cleaned_query,
            parsed=parsed,
            usage=usage,
            model_name=usage.model_name,
            latency_ms=pre_log_latency_ms,
            retrieved_record_count=0,
            is_range_complete=True,
            result_value=None,
            result_summary=answer,
            query_status=parsed.intent,
            active_cfg=active_cfg,
            primary_model=parse_result.primary_model,
            active_model=parse_result.active_model,
            fallback_used=parse_result.fallback_used,
            fallback_reason=parse_result.fallback_reason,
            trace_stages=trace_stages,
            total_latency_ms=_elapsed_ms(t_api_start),
        )
        total_api_ms = _elapsed_ms(t_api_start)
        perf = PerformanceMetrics(
            gemini_parse_ms=gemini_parse_ms,
            postgres_retrieval_ms=0.0,
            python_calculation_ms=0.0,
            analytics_logging_ms=analytics_logging_ms,
            total_api_ms=total_api_ms,
        )
        _log_stage(
            "pipeline_complete",
            request_id,
            query_id=query_id,
            status=parsed.intent,
            performance_metrics=perf.model_dump(),
        )
        return QueryResponse(
            query_id=query_id,
            status=parsed.intent,
            answer=answer,
            parsed_query=parsed,
            calculation=None,
            sources=[],
            tokens=usage,
            latency_ms=max(1, int(round(total_api_ms))),
            performance_metrics=perf,
            primary_model=parse_result.primary_model,
            active_model=parse_result.active_model,
            fallback_used=parse_result.fallback_used,
            fallback_reason=parse_result.fallback_reason,
            cache_hit=False,
            pipeline_trace_id=trace_id,
            temporal_parse=temporal_res,
            sql_filter_applied=None,
            answer_phrased_by_llm=False,
        )

    assert parsed.start_date is not None
    assert parsed.end_date is not None
    assert parsed.aggregation_type is not None

    # Allow multi-year queries when parsed by temporal rules; enforce dataset year scope otherwise
    retrieval_expected_year = (
        None
        if (llm_adapter is None and temporal_res is not None and temporal_res.date_start is not None)
        else (latest_year or settings.expected_year)
    )
    sql_filter_desc = (
        f"WHERE date BETWEEN '{parsed.start_date.isoformat()}' AND '{parsed.end_date.isoformat()}'"
    )

    t_ret_start = time.perf_counter()
    try:
        retrieval = retrieve_records_by_date_range(
            db,
            start_date=parsed.start_date,
            end_date=parsed.end_date,
            aggregation_type=parsed.aggregation_type,
            expected_year=retrieval_expected_year,
        )
    except RetrievalValidationError as exc:
        retrieval_ms = _elapsed_ms(t_ret_start)
        total_ms = _elapsed_ms(t_api_start)
        _log_stage(
            "pipeline_error",
            request_id,
            error_type="RetrievalValidationError",
            http_status=422,
            postgres_retrieval_ms=retrieval_ms,
            total_api_ms=total_ms,
        )
        _persist_error_safely(
            db,
            request_id=request_id,
            user_query=cleaned_query,
            parsed=parsed,
            usage=usage,
            model_name=usage.model_name,
            latency_ms=max(1, int(round(total_ms))),
            query_status="rejected",
            error_message=str(exc),
            active_cfg=active_cfg,
            trace_stages=trace_stages,
            total_latency_ms=total_ms,
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    postgres_retrieval_ms = _elapsed_ms(t_ret_start)
    _log_stage(
        "postgres_retrieval",
        request_id,
        start_date=retrieval.start_date.isoformat(),
        end_date=retrieval.end_date.isoformat(),
        retrieved_days=retrieval.retrieved_days,
        expected_days=retrieval.expected_days,
        is_range_complete=retrieval.is_range_complete,
        duration_ms=postgres_retrieval_ms,
    )

    t_calc_start = time.perf_counter()
    calc = calculate_financial_metric(retrieval)
    python_calculation_ms = _elapsed_ms(t_calc_start)
    _log_stage(
        "python_calculation",
        request_id,
        aggregation_type=calc.aggregation_type,
        has_data=calc.has_data,
        record_count=calc.record_count,
        duration_ms=python_calculation_ms,
    )

    if llm_adapter is None:
        final_answer, phrased_by_llm, phrasing_usage = phrase_financial_answer(
            cleaned_query,
            calc,
            settings=settings,
            policy=llm_policy,
            enable_llm_phrasing=payload.enable_llm_phrasing,
        )
        if phrasing_usage is not None and usage.total_tokens == 0:
            usage = phrasing_usage
    else:
        final_answer = build_deterministic_answer(calc)
        phrased_by_llm = False

    # Record RAG subsystem stages cleanly for pipeline trace monitoring
    if active_cfg.advanced.pipeline_tracing:
        rag_sql_filter = _run_rag_retrieval_stages(
            db,
            cleaned_query=cleaned_query,
            active_cfg=active_cfg,
            settings=settings,
            transformed_queries=transform_res.transformed_queries,
            trace_stages=trace_stages,
            temporal_parse=temporal_res,
            today=today,
        )
        if rag_sql_filter:
            sql_filter_desc = rag_sql_filter

    trace_stages.append(
        {
            "stage": "LLM Generation",
            "status": "completed",
            "duration_ms": gemini_parse_ms,
            "metrics": {
                "model": usage.model_name,
                "fallback_used": parse_result.fallback_used,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "phrased_by_llm": phrased_by_llm,
            },
        }
    )
    trace_stages.append(
        {
            "stage": "Final Answer",
            "status": "completed",
            "duration_ms": round(postgres_retrieval_ms + python_calculation_ms, 3),
            "metrics": {
                "sql_rows": calc.record_count,
                "result": calc.formatted_result,
                "sql_filter": sql_filter_desc,
            },
        }
    )

    pre_log_latency_ms = max(1, int(round(_elapsed_ms(t_api_start))))
    query_id, trace_id, analytics_logging_ms = _persist_analytics_and_trace(
        db,
        request_id=request_id,
        user_query=cleaned_query,
        parsed=parsed,
        usage=usage,
        model_name=usage.model_name,
        latency_ms=pre_log_latency_ms,
        retrieved_record_count=calc.record_count,
        is_range_complete=calc.is_range_complete,
        result_value=calc.result_value,
        result_summary=final_answer,
        query_status="completed",
        active_cfg=active_cfg,
        primary_model=parse_result.primary_model,
        active_model=parse_result.active_model,
        fallback_used=parse_result.fallback_used,
        fallback_reason=parse_result.fallback_reason,
        trace_stages=trace_stages,
        total_latency_ms=_elapsed_ms(t_api_start),
    )

    total_api_ms = _elapsed_ms(t_api_start)
    perf = PerformanceMetrics(
        gemini_parse_ms=gemini_parse_ms,
        postgres_retrieval_ms=postgres_retrieval_ms,
        python_calculation_ms=python_calculation_ms,
        analytics_logging_ms=analytics_logging_ms,
        total_api_ms=total_api_ms,
    )
    _log_stage(
        "pipeline_complete",
        request_id,
        query_id=query_id,
        status="completed",
        performance_metrics=perf.model_dump(),
    )

    response_obj = QueryResponse(
        query_id=query_id,
        status="completed",
        answer=final_answer,
        parsed_query=parsed,
        calculation=CalculationSummary(
            aggregation_type=calc.aggregation_type,
            start_date=calc.start_date,
            end_date=calc.end_date,
            has_data=calc.has_data,
            result_value=float(calc.result_value)
            if calc.result_value is not None
            else None,
            formatted_result=calc.formatted_result,
            record_count=calc.record_count,
            expected_days=calc.expected_days,
            is_range_complete=calc.is_range_complete,
            missing_dates=calc.missing_dates,
            duplicate_dates=calc.duplicate_dates,
            extremum_dates=calc.extremum_dates,
            warnings=calc.warnings,
        ),
        sources=[
            SourceFileRecord(
                date=rec.date,
                profit=float(rec.profit),
                drive_file_id=rec.drive_file_id,
                file_name=rec.file_name,
                source_type=rec.source_type,
                last_synced_at=rec.last_synced_at,
            )
            for rec in calc.supporting_records
        ],
        tokens=usage,
        latency_ms=max(1, int(round(total_api_ms))),
        performance_metrics=perf,
        primary_model=parse_result.primary_model,
        active_model=parse_result.active_model,
        fallback_used=parse_result.fallback_used,
        fallback_reason=parse_result.fallback_reason,
        cache_hit=False,
        pipeline_trace_id=trace_id,
        temporal_parse=temporal_res,
        sql_filter_applied=sql_filter_desc,
        answer_phrased_by_llm=phrased_by_llm,
    )

    if llm_adapter is None:
        query_cache.store(cache_query_key, active_cfg, response_obj.model_dump(mode="json"))

    return response_obj

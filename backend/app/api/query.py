"""Natural-language financial query endpoint wired to dynamic PipelineConfig."""

from __future__ import annotations

from dataclasses import dataclass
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

from app.analytics.tracker import record_llm_usage_event, record_query_analytics
from app.calculation.answer_phrasing import (
    build_deterministic_answer,
    phrase_financial_answer,
)
from app.calculation.calculator import calculate_financial_metric
from app.config import get_settings
from app.database.models import DailyProfit, PipelineTrace
from app.database.repository import get_data_version, get_dataset_year_coverage
from app.database.session import get_db
from app.llm.budget_guard import (
    BudgetStatus,
    acquire_gemini_slot,
    apply_budget_protection_to_pipeline,
    evaluate_budget_status,
    evaluate_context_cache_eligibility,
)
from app.llm.circuit_breaker import get_circuit_breaker_registry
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
    get_cached_genai_adapter,
    get_effective_gemini_api_key,
    parse_natural_language_query,
)
from app.pipeline.config_schema import (
    ContextManagementConfig,
    PipelineConfig,
    RerankingConfig,
)
from app.pipeline.config_service import get_active_pipeline_config
from app.query_understanding.router import (
    ExecutionMode,
    classify_query_route,
    resolve_date_boundary_sql,
)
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
    execution_mode: ExecutionMode = "deterministic_sql"
    route_reason: str | None = None
    gemini_called: bool = False
    data_version: int = 1
    budget_status: dict[str, Any] | None = None


@dataclass
class _PendingLLMUsageEvent:
    """In-memory descriptor for an operation-level LLM usage event queued for commit."""

    operation_type: str
    model_name: str
    usage: TokenUsageMetrics | None = None
    execution_mode: str = "deterministic_sql"
    cache_hit: bool = False
    latency_ms: int = 0
    success: bool = True
    error_code: str | None = None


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
    llm_events: list[_PendingLLMUsageEvent] | None = None,
) -> tuple[int, int | None, float]:
    """Persist analytics, LLM usage events, and optional pipeline trace in one DB transaction."""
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
        flush=True,
    )

    tier_mode = getattr(getattr(active_cfg, "token_budget", None), "billing_tier", "free")
    for ev in llm_events or []:
        record_llm_usage_event(
            db,
            request_id=request_id,
            operation_type=ev.operation_type,
            execution_mode=ev.execution_mode,
            model_name=ev.model_name,
            usage=ev.usage,
            query_id=row.id,
            cache_hit=ev.cache_hit,
            latency_ms=ev.latency_ms,
            success=ev.success,
            error_code=ev.error_code,
            tier_mode=tier_mode,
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
    llm_events: list[_PendingLLMUsageEvent] | None = None,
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
            llm_events=llm_events,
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
    llm_events: list[_PendingLLMUsageEvent] | None = None,
    rerank_cfg: RerankingConfig | None = None,
    context_cfg: ContextManagementConfig | None = None,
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
    if llm_events is not None and rag_res.embedding_usage is not None:
        llm_events.append(
            _PendingLLMUsageEvent(
                operation_type="embedding_generation",
                model_name=rag_res.embedding_usage.model_name,
                usage=rag_res.embedding_usage,
                execution_mode="deterministic_sql",
                latency_ms=max(0, int(round(rag_res.dense_latency_ms))),
                success=True,
            )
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

    eff_rerank_cfg = rerank_cfg or active_cfg.reranking
    rerank_res = rerank_candidates(
        cleaned_query,
        rag_res.candidates,
        eff_rerank_cfg,
        settings=settings,
        date_filter_applied=rag_res.date_filter_applied,
        date_start=rag_res.date_start,
        date_end=rag_res.date_end,
        sql_filter_applied=rag_res.sql_filter_applied,
    )
    if llm_events is not None and not rerank_res.skipped:
        if rerank_res.usage is not None or rerank_res.fallback_triggered:
            llm_events.append(
                _PendingLLMUsageEvent(
                    operation_type="reranking",
                    model_name=(
                        rerank_res.usage.model_name
                        if rerank_res.usage is not None
                        else eff_rerank_cfg.gemini_model
                    ),
                    usage=rerank_res.usage,
                    execution_mode="deterministic_sql",
                    latency_ms=max(0, int(round(rerank_res.latency_ms))),
                    success=not rerank_res.fallback_triggered,
                    error_code="RERANK_FALLBACK" if rerank_res.fallback_triggered else None,
                )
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

    ctx_cfg = context_cfg or active_cfg.context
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


def _execute_rag_gemini_answer(
    db: Session,
    *,
    cleaned_query: str,
    active_cfg: PipelineConfig,
    settings: Any,
    transformed_queries: list[str],
    temporal_res: TemporalParseResult | None,
    today: date,
    llm_policy: LLMExecutionPolicy,
    trace_stages: list[dict[str, Any]],
    llm_events: list[_PendingLLMUsageEvent] | None = None,
    budget_status: BudgetStatus | None = None,
) -> tuple[str, list[SourceFileRecord], TokenUsageMetrics, bool, str | None, int]:
    """Execute RAG retrieval + rerank + context construction + Gemini grounded reasoning."""
    if budget_status is not None:
        eff_ctx_cfg, eff_rerank_cfg, _ = apply_budget_protection_to_pipeline(
            active_cfg, budget_status
        )
    else:
        eff_ctx_cfg = active_cfg.context
        eff_rerank_cfg = active_cfg.reranking

    rag_res = retrieve_rag_candidates(
        db,
        cleaned_query,
        active_cfg,
        settings=settings,
        query_variants=transformed_queries,
        temporal_parse=temporal_res,
        today=today,
    )
    if llm_events is not None and rag_res.embedding_usage is not None:
        llm_events.append(
            _PendingLLMUsageEvent(
                operation_type="embedding_generation",
                model_name=rag_res.embedding_usage.model_name,
                usage=rag_res.embedding_usage,
                execution_mode="rag_gemini",
                latency_ms=max(0, int(round(rag_res.dense_latency_ms))),
                success=True,
            )
        )
    rerank_res = rerank_candidates(
        cleaned_query,
        rag_res.candidates,
        eff_rerank_cfg,
        settings=settings,
        date_filter_applied=rag_res.date_filter_applied,
        date_start=rag_res.date_start,
        date_end=rag_res.date_end,
        sql_filter_applied=rag_res.sql_filter_applied,
        parsed_temporal=temporal_res,
    )
    if llm_events is not None and not rerank_res.skipped:
        if rerank_res.usage is not None or rerank_res.fallback_triggered:
            llm_events.append(
                _PendingLLMUsageEvent(
                    operation_type="reranking",
                    model_name=(
                        rerank_res.usage.model_name
                        if rerank_res.usage is not None
                        else eff_rerank_cfg.gemini_model
                    ),
                    usage=rerank_res.usage,
                    execution_mode="rag_gemini",
                    latency_ms=max(0, int(round(rerank_res.latency_ms))),
                    success=not rerank_res.fallback_triggered,
                    error_code="RERANK_FALLBACK" if rerank_res.fallback_triggered else None,
                )
            )
    ctx_res = build_rag_context(
        cleaned_query,
        rerank_res.candidates,
        eff_ctx_cfg,
        expected_year=(
            temporal_res.resolved_year
            if temporal_res and temporal_res.resolved_year
            else settings.expected_year
        ),
    )
    context_cache_eligible = evaluate_context_cache_eligibility(
        ctx_res.total_context_tokens, active_cfg.token_budget
    )

    trace_stages.extend(
        [
            {
                "stage": "Dense Retrieval",
                "status": "completed" if rag_res.dense_candidates > 0 else "skipped",
                "duration_ms": rag_res.dense_latency_ms,
                "metrics": {"candidates": rag_res.dense_candidates, "sql_filter": rag_res.sql_filter_applied},
            },
            {
                "stage": "Sparse Retrieval",
                "status": "completed" if rag_res.sparse_candidates > 0 else "skipped",
                "duration_ms": rag_res.sparse_latency_ms,
                "metrics": {"candidates": rag_res.sparse_candidates},
            },
            {
                "stage": "Reranking",
                "status": "skipped" if rerank_res.skipped else "completed",
                "duration_ms": rerank_res.latency_ms,
                "metrics": {"skip_reason": rerank_res.skip_reason, "output_count": rerank_res.output_count},
            },
            {
                "stage": "Context Construction",
                "status": "completed",
                "duration_ms": ctx_res.latency_ms,
                "metrics": {
                    "included_chunks": ctx_res.included_count,
                    "context_tokens": ctx_res.total_context_tokens,
                    "context_cache_eligible": context_cache_eligible,
                },
            },
        ]
    )

    # Map retrieved chunks back to active Drive/DailyProfit source metadata
    file_ids = list({c.source_file_id for c in ctx_res.included_chunks})
    sources: list[SourceFileRecord] = []
    if file_ids:
        from sqlalchemy import select

        dp_rows = list(
            db.scalars(
                select(DailyProfit)
                .where(DailyProfit.drive_file_id.in_(file_ids))
                .where(DailyProfit.is_active.is_(True))
                .order_by(DailyProfit.date.asc())
            ).all()
        )
        sources = [
            SourceFileRecord(
                date=r.date,
                profit=float(r.profit),
                drive_file_id=r.drive_file_id,
                file_name=r.file_name,
                source_type=r.source_type,
                last_synced_at=r.last_synced_at,
            )
            for r in dp_rows
        ]

    if not ctx_res.included_chunks:
        fallback_text = "No matching Excel chunks were found in the indexed Google Drive dataset."
        usage = TokenUsageMetrics(
            model_name="rag-no-chunks",
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            is_estimated=False,
            llm_latency_ms=0,
        )
        return fallback_text, sources, usage, False, rag_res.sql_filter_applied, 0

    snippet_preview = "\n".join(
        f"- {c.file_name} ({c.sheet_name} row {c.row_number}): {c.content.splitlines()[-1]}"
        for c in ctx_res.included_chunks[:8]
    )
    deterministic_summary = (
        f"Grounded summary from {len(ctx_res.included_chunks)} retrieved Excel chunk(s):\n"
        f"{snippet_preview}"
    )

    if budget_status is not None and not budget_status.allow_nonessential_gemini:
        budget_msg = (
            "Gemini token budget is exhausted (>= 100% hard stop); nonessential Gemini reasoning is paused until reset. "
            "Showing deterministic retrieved Excel excerpts instead "
            "(exact calculations like 'total profit Jan 1 to Jan 7' continue working with zero Gemini tokens):\n"
            f"{deterministic_summary}"
        )
        usage = TokenUsageMetrics(
            model_name="rag-budget-hard-stop",
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            is_estimated=False,
            llm_latency_ms=0,
        )
        return budget_msg, sources, usage, False, rag_res.sql_filter_applied, ctx_res.included_count

    api_key = get_effective_gemini_api_key(settings)
    model_name = llm_policy.primary_model.strip()
    breaker = get_circuit_breaker_registry()
    if not api_key or not model_name or not breaker.allow_request(
        model_name,
        failure_threshold=llm_policy.circuit_breaker_failure_threshold,
        recovery_timeout_seconds=llm_policy.circuit_breaker_recovery_seconds,
    ):
        usage = TokenUsageMetrics(
            model_name="rag-deterministic-fallback",
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            is_estimated=False,
            llm_latency_ms=0,
        )
        return deterministic_summary, sources, usage, False, rag_res.sql_filter_applied, ctx_res.included_count

    try:
        adapter = get_cached_genai_adapter(api_key, timeout_seconds=llm_policy.timeout_seconds)
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        }
        with acquire_gemini_slot(
            active_cfg.token_budget.max_concurrent_gemini_requests,
            timeout_seconds=min(llm_policy.timeout_seconds, 10.0),
        ):
            raw_json, usage = adapter.parse_structured(
                model=model_name,
                system_instruction=(
                    "Answer the user's question concisely using ONLY the retrieved Excel chunks. "
                    "Cite filenames/dates from the chunks and never invent numbers."
                ),
                user_query=ctx_res.rendered_prompt,
                json_schema=schema,
                generation_config={
                    "temperature": llm_policy.temperature,
                    "max_output_tokens": llm_policy.max_output_tokens,
                },
            )
        breaker.record_success(model_name)
        if llm_events is not None:
            llm_events.append(
                _PendingLLMUsageEvent(
                    operation_type="answer_generation",
                    model_name=usage.model_name,
                    usage=usage,
                    execution_mode="rag_gemini",
                    latency_ms=usage.llm_latency_ms,
                    success=True,
                )
            )
        parsed_ans = json.loads(raw_json or "{}").get("answer", "").strip()
        if parsed_ans:
            return parsed_ans, sources, usage, True, rag_res.sql_filter_applied, ctx_res.included_count
    except Exception as exc:
        if llm_events is not None:
            err_code = getattr(exc, "error_code", exc.__class__.__name__)
            llm_events.append(
                _PendingLLMUsageEvent(
                    operation_type="answer_generation",
                    model_name=model_name,
                    usage=None,
                    execution_mode="rag_gemini",
                    latency_ms=0,
                    success=False,
                    error_code=str(err_code),
                )
            )
        pipeline_logger.warning("RAG Gemini reasoning fell back to chunk summary: %s", exc)

    usage = TokenUsageMetrics(
        model_name="rag-deterministic-fallback",
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        is_estimated=False,
        llm_latency_ms=0,
    )
    return deterministic_summary, sources, usage, False, rag_res.sql_filter_applied, ctx_res.included_count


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

    latest_year, available_years = get_dataset_year_coverage(db)
    data_version = get_data_version(db)
    budget_status = evaluate_budget_status(db, active_cfg)
    eff_ctx_cfg, eff_rerank_cfg, eff_max_output = apply_budget_protection_to_pipeline(
        active_cfg, budget_status
    )

    # Pre-parse temporal bounds deterministically so cache keys & router have full context
    temporal_pre: TemporalParseResult | None = None
    if active_cfg.temporal_filtering.enabled:
        temporal_pre = parse_temporal_query(
            cleaned_query,
            today=today,
            latest_data_year=latest_year,
            available_years=available_years,
            default_year_behavior=active_cfg.temporal_filtering.default_year_behavior,
            first_week_days=active_cfg.temporal_filtering.first_week_days,
            use_llm_fallback=False,
            settings=settings,
        )

    cache_ds = temporal_pre.date_start.isoformat() if temporal_pre and temporal_pre.date_start else None
    cache_de = temporal_pre.date_end.isoformat() if temporal_pre and temporal_pre.date_end else None
    cache_metric = temporal_pre.metric if temporal_pre else None
    cache_op = temporal_pre.operation if temporal_pre else None

    # Check exact/semantic query cache (keyed to data_version, scope, and phrasing mode)
    cache_query_key = (
        cleaned_query
        if payload.enable_llm_phrasing
        else f"{cleaned_query} [phrasing=off]"
    )
    query_cache = get_query_cache()
    if llm_adapter is None:
        cached_payload, hit_type = query_cache.lookup(
            cache_query_key,
            active_cfg,
            data_version=data_version,
            date_start=cache_ds,
            date_end=cache_de,
            metric=cache_metric,
            operation=cache_op,
        )
        if cached_payload is not None:
            total_ms = _elapsed_ms(t_api_start)
            cached_payload["cache_hit"] = True
            cached_payload["execution_mode"] = "cache"
            cached_payload["gemini_called"] = False
            cached_payload["data_version"] = data_version
            cached_payload["budget_status"] = budget_status.model_dump()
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
                    "metrics": {"cache_hit": hit_type, "data_version": data_version},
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
            try:
                record_llm_usage_event(
                    db,
                    request_id=request_id,
                    operation_type="answer_generation",
                    execution_mode="cache",
                    model_name=str(
                        cached_payload.get("active_model") or active_cfg.llm.primary_model
                    ),
                    usage=None,
                    query_id=None,
                    cache_hit=True,
                    latency_ms=max(0, int(round(total_ms))),
                    success=True,
                    tier_mode=getattr(getattr(active_cfg, "token_budget", None), "billing_tier", "free"),
                    flush=False,
                )
                db.commit()
            except Exception:
                db.rollback()
            return QueryResponse.model_validate(cached_payload)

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
        max_output_tokens=eff_max_output,
        timeout_seconds=active_cfg.llm.timeout_seconds,
        max_retries=active_cfg.llm.max_retries,
        initial_backoff_seconds=active_cfg.llm.initial_backoff_seconds,
        max_backoff_seconds=active_cfg.llm.max_backoff_seconds,
        circuit_breaker_failure_threshold=active_cfg.advanced.circuit_breaker_failure_threshold,
        circuit_breaker_recovery_seconds=active_cfg.advanced.circuit_breaker_recovery_seconds,
        system_instruction_override=active_cfg.context.system_instruction or None,
    )

    temporal_res: TemporalParseResult | None = temporal_pre
    route_decision = (
        classify_query_route(cleaned_query, temporal_res)
        if llm_adapter is None and temporal_res is not None
        else None
    )

    # Path A1: Earliest / latest date boundary query in SQL (0 Gemini calls)
    if (
        llm_adapter is None
        and route_decision is not None
        and route_decision.date_boundary_query is not None
    ):
        t_ret = time.perf_counter()
        boundary = resolve_date_boundary_sql(db, route_decision.date_boundary_query)
        ret_ms = _elapsed_ms(t_ret)
        parsed_boundary = ParsedFinancialQuery(
            intent="financial_query",
            aggregation_type="COUNT",
            start_date=boundary.earliest_date,
            end_date=boundary.latest_date,
            year=boundary.latest_date.year if boundary.latest_date else latest_year,
            clarification_needed=False,
        ) if boundary.earliest_date and boundary.latest_date else ParsedFinancialQuery(
            intent="unsupported",
        )
        usage_zero = TokenUsageMetrics(
            model_name="sql-date-boundary",
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            is_estimated=False,
            llm_latency_ms=0,
        )
        pre_log_ms = max(1, int(round(_elapsed_ms(t_api_start))))
        qid, tid, log_ms = _persist_analytics_and_trace(
            db,
            request_id=request_id,
            user_query=cleaned_query,
            parsed=parsed_boundary,
            usage=usage_zero,
            model_name=usage_zero.model_name,
            latency_ms=pre_log_ms,
            retrieved_record_count=boundary.total_active_records,
            is_range_complete=True,
            result_value=Decimal(boundary.total_active_records),
            result_summary=boundary.answer_text,
            query_status="completed",
            active_cfg=active_cfg,
            trace_stages=trace_stages,
            total_latency_ms=_elapsed_ms(t_api_start),
        )
        total_api_ms = _elapsed_ms(t_api_start)
        resp_boundary = QueryResponse(
            query_id=qid,
            status="completed",
            answer=boundary.answer_text,
            parsed_query=parsed_boundary,
            calculation=None,
            sources=[],
            tokens=usage_zero,
            latency_ms=max(1, int(round(total_api_ms))),
            performance_metrics=PerformanceMetrics(
                gemini_parse_ms=0.0,
                postgres_retrieval_ms=ret_ms,
                python_calculation_ms=0.0,
                analytics_logging_ms=log_ms,
                total_api_ms=total_api_ms,
            ),
            primary_model=active_cfg.llm.primary_model,
            active_model=usage_zero.model_name,
            cache_hit=False,
            pipeline_trace_id=tid,
            temporal_parse=temporal_res,
            sql_filter_applied="SELECT MIN(date), MAX(date), COUNT(*) FROM daily_profits WHERE is_active = TRUE",
            answer_phrased_by_llm=False,
            execution_mode="deterministic_sql",
            route_reason=route_decision.reason,
            gemini_called=False,
            data_version=data_version,
            budget_status=budget_status.model_dump(),
        )
        query_cache.store(
            cache_query_key,
            active_cfg,
            resp_boundary.model_dump(mode="json"),
            data_version=data_version,
            date_start=cache_ds,
            date_end=cache_de,
            metric=cache_metric,
            operation=cache_op,
        )
        return resp_boundary

    # Path B: RAG + Gemini for semantic / explanation / summary / multi-sheet text queries
    pending_llm_events: list[_PendingLLMUsageEvent] = []
    if (
        llm_adapter is None
        and route_decision is not None
        and route_decision.execution_mode == "rag_gemini"
    ):
        t_rag_start = time.perf_counter()
        rag_answer, rag_sources, rag_usage, rag_gemini_called, rag_sql_filter, chunk_cnt = (
            _execute_rag_gemini_answer(
                db,
                cleaned_query=cleaned_query,
                active_cfg=active_cfg,
                settings=settings,
                transformed_queries=transform_res.transformed_queries,
                temporal_res=temporal_res,
                today=today,
                llm_policy=llm_policy,
                trace_stages=trace_stages,
                llm_events=pending_llm_events,
                budget_status=budget_status,
            )
        )
        rag_ms = _elapsed_ms(t_rag_start)
        parsed_rag = ParsedFinancialQuery(
            intent="financial_query" if (temporal_res and temporal_res.date_start) else "unsupported",
            aggregation_type="COUNT" if (temporal_res and temporal_res.date_start) else None,
            start_date=temporal_res.date_start if temporal_res else None,
            end_date=temporal_res.date_end if temporal_res else None,
            year=temporal_res.resolved_year if temporal_res else latest_year,
            clarification_needed=False,
        )
        pre_log_ms = max(1, int(round(_elapsed_ms(t_api_start))))
        qid, tid, log_ms = _persist_analytics_and_trace(
            db,
            request_id=request_id,
            user_query=cleaned_query,
            parsed=parsed_rag,
            usage=rag_usage,
            model_name=rag_usage.model_name,
            latency_ms=pre_log_ms,
            retrieved_record_count=chunk_cnt,
            is_range_complete=True,
            result_value=None,
            result_summary=rag_answer,
            query_status="completed",
            active_cfg=active_cfg,
            primary_model=active_cfg.llm.primary_model,
            active_model=rag_usage.model_name,
            trace_stages=trace_stages,
            total_latency_ms=_elapsed_ms(t_api_start),
            llm_events=pending_llm_events,
        )
        total_api_ms = _elapsed_ms(t_api_start)
        resp_rag = QueryResponse(
            query_id=qid,
            status="completed",
            answer=rag_answer,
            parsed_query=parsed_rag,
            calculation=None,
            sources=rag_sources,
            tokens=rag_usage,
            latency_ms=max(1, int(round(total_api_ms))),
            performance_metrics=PerformanceMetrics(
                gemini_parse_ms=float(rag_usage.llm_latency_ms),
                postgres_retrieval_ms=rag_ms,
                python_calculation_ms=0.0,
                analytics_logging_ms=log_ms,
                total_api_ms=total_api_ms,
            ),
            primary_model=active_cfg.llm.primary_model,
            active_model=rag_usage.model_name,
            cache_hit=False,
            pipeline_trace_id=tid,
            temporal_parse=temporal_res,
            sql_filter_applied=rag_sql_filter,
            answer_phrased_by_llm=rag_gemini_called,
            execution_mode="rag_gemini",
            route_reason=route_decision.reason,
            gemini_called=rag_gemini_called,
            data_version=data_version,
            budget_status=budget_status.model_dump(),
        )
        query_cache.store(
            cache_query_key,
            active_cfg,
            resp_rag.model_dump(mode="json"),
            data_version=data_version,
            date_start=cache_ds,
            date_end=cache_de,
            metric=cache_metric,
            operation=cache_op,
        )
        return resp_rag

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
            use_llm_fallback=budget_status.allow_nonessential_gemini and not budget_status.prefer_sql_cache_active,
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
            if temporal_res.parser_source == "gemini" and temporal_res.usage is not None:
                pending_llm_events.append(
                    _PendingLLMUsageEvent(
                        operation_type="query_understanding",
                        model_name=temporal_res.usage.model_name,
                        usage=temporal_res.usage,
                        execution_mode=(
                            "clarification"
                            if temporal_res.needs_clarification
                            else "deterministic_sql"
                        ),
                        latency_ms=temporal_res.usage.llm_latency_ms,
                        success=True,
                    )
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

    if parse_result is None and llm_adapter is None and not budget_status.allow_nonessential_gemini:
        limit_answer = (
            "Gemini token budget is exhausted (hard stop reached); natural-language LLM parsing is paused until reset. "
            "You can continue running exact deterministic SQL queries without Gemini tokens, for example: "
            "'total profit first week of January', 'average profit Q1', or 'highest profit day'."
        )
        limit_parsed = ParsedFinancialQuery(
            intent="clarification_needed",
            clarification_needed=True,
            clarification_question=limit_answer,
        )
        limit_usage = TokenUsageMetrics(
            model_name="budget-hard-stop",
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            is_estimated=False,
            llm_latency_ms=0,
        )
        parse_result = QueryParseResult(
            parsed=limit_parsed,
            usage=limit_usage,
            primary_model=active_cfg.llm.primary_model,
            active_model="budget-hard-stop",
            fallback_used=False,
        )

    if parse_result is None:
        try:
            if llm_adapter is None:
                with acquire_gemini_slot(
                    active_cfg.token_budget.max_concurrent_gemini_requests,
                    timeout_seconds=min(llm_policy.timeout_seconds, 10.0),
                ):
                    parse_result = parse_natural_language_query(
                        cleaned_query,
                        settings=settings,
                        adapter=llm_adapter,
                        policy=llm_policy,
                    )
            else:
                parse_result = parse_natural_language_query(
                    cleaned_query,
                    settings=settings,
                    adapter=llm_adapter,
                    policy=llm_policy,
                )
            pending_llm_events.append(
                _PendingLLMUsageEvent(
                    operation_type="query_understanding",
                    model_name=parse_result.usage.model_name,
                    usage=parse_result.usage,
                    execution_mode=(
                        "clarification"
                        if parse_result.parsed.intent == "clarification_needed"
                        else "deterministic_sql"
                    ),
                    latency_ms=parse_result.usage.llm_latency_ms,
                    success=True,
                )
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
            pending_llm_events.append(
                _PendingLLMUsageEvent(
                    operation_type="query_understanding",
                    model_name=active_cfg.llm.primary_model,
                    usage=None,
                    execution_mode="deterministic_sql",
                    latency_ms=max(0, int(round(gemini_ms))),
                    success=False,
                    error_code=str(getattr(exc, "error_code", "TIMEOUT")),
                )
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
                llm_events=pending_llm_events,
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
            pending_llm_events.append(
                _PendingLLMUsageEvent(
                    operation_type="query_understanding",
                    model_name=active_cfg.llm.primary_model,
                    usage=None,
                    execution_mode="deterministic_sql",
                    latency_ms=max(0, int(round(gemini_ms))),
                    success=False,
                    error_code=str(getattr(exc, "error_code", "503")),
                )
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
                llm_events=pending_llm_events,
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
            pending_llm_events.append(
                _PendingLLMUsageEvent(
                    operation_type="query_understanding",
                    model_name=active_cfg.llm.primary_model,
                    usage=None,
                    execution_mode="deterministic_sql",
                    latency_ms=max(0, int(round(gemini_ms))),
                    success=False,
                    error_code="PARSE_ERROR",
                )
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
                llm_events=pending_llm_events,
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
            llm_events=pending_llm_events,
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
            execution_mode="clarification" if parsed.intent == "clarification_needed" else "deterministic_sql",
            route_reason=route_decision.reason if route_decision else None,
            gemini_called=(
                llm_adapter is not None
                or (temporal_res is not None and temporal_res.parser_source == "gemini")
            ),
            data_version=data_version,
            budget_status=budget_status.model_dump(),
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
        allow_phrasing = payload.enable_llm_phrasing and budget_status.allow_optional_phrasing
        if allow_phrasing:
            with acquire_gemini_slot(
                active_cfg.token_budget.max_concurrent_gemini_requests,
                timeout_seconds=min(llm_policy.timeout_seconds, 10.0),
            ):
                final_answer, phrased_by_llm, phrasing_usage = phrase_financial_answer(
                    cleaned_query,
                    calc,
                    settings=settings,
                    policy=llm_policy,
                    enable_llm_phrasing=True,
                )
        else:
            final_answer, phrased_by_llm, phrasing_usage = phrase_financial_answer(
                cleaned_query,
                calc,
                settings=settings,
                policy=llm_policy,
                enable_llm_phrasing=False,
            )
        if phrased_by_llm and phrasing_usage is not None:
            pending_llm_events.append(
                _PendingLLMUsageEvent(
                    operation_type="answer_generation",
                    model_name=phrasing_usage.model_name,
                    usage=phrasing_usage,
                    execution_mode="deterministic_sql",
                    latency_ms=phrasing_usage.llm_latency_ms,
                    success=True,
                )
            )
        if phrasing_usage is not None and (usage.total_tokens or 0) == 0:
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
            llm_events=pending_llm_events,
            rerank_cfg=eff_rerank_cfg,
            context_cfg=eff_ctx_cfg,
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
        llm_events=pending_llm_events,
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
        execution_mode="deterministic_sql",
        route_reason=route_decision.reason if route_decision else "Parsed financial query executed deterministically.",
        gemini_called=(
            llm_adapter is not None
            or phrased_by_llm
            or (temporal_res is not None and temporal_res.parser_source == "gemini")
        ),
        data_version=data_version,
        budget_status=budget_status.model_dump(),
    )

    if llm_adapter is None:
        query_cache.store(
            cache_query_key,
            active_cfg,
            response_obj.model_dump(mode="json"),
            data_version=data_version,
            date_start=cache_ds,
            date_end=cache_de,
            metric=cache_metric,
            operation=cache_op,
        )

    return response_obj

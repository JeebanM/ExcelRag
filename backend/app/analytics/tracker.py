"""PostgreSQL persistence and aggregation for LLM token usage and query latency."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from app.database.models import LLMUsageEvent, QueryAnalytic
from app.llm.query_parser import ParsedFinancialQuery, TokenUsageMetrics

# Reference per-1M token USD pricing used ONLY when billing_tier='paid' and usage_available=True.
_PAID_TIER_RATES_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.8-flash": (0.15, 0.60),
    "gemini-3.5-flash": (0.15, 0.60),
    "gemini-3.5-flash-lite": (0.075, 0.30),
    "gemini-embedding-001": (0.02, 0.0),
    "gemini-embedding-2": (0.02, 0.0),
}


class AggregateTokenStats(BaseModel):
    total_queries: int
    successful_queries: int
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    avg_tokens_per_query: float
    avg_latency_ms: float
    actual_usage_queries: int
    estimated_usage_queries: int
    total_records_retrieved: int


class QueryHistoryItem(BaseModel):
    id: int
    user_query: str
    intent: str
    aggregation_type: str | None
    start_date: date | None
    end_date: date | None
    model_name: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    thought_tokens: int
    is_estimated: bool
    latency_ms: int
    retrieved_record_count: int
    is_range_complete: bool
    result_value: float | None
    result_summary: str | None
    status: str
    error_message: str | None
    created_at: datetime


class AnalyticsSummaryResponse(BaseModel):
    aggregate: AggregateTokenStats
    history: list[QueryHistoryItem]


def record_query_analytics(
    session: Session,
    *,
    user_query: str,
    parsed: ParsedFinancialQuery | None,
    usage: TokenUsageMetrics | None,
    model_name: str,
    latency_ms: int,
    retrieved_record_count: int,
    is_range_complete: bool,
    result_value: Decimal | None,
    result_summary: str | None,
    status: str,
    error_message: str | None = None,
    flush: bool = True,
) -> QueryAnalytic:
    """Insert a query analytics row capturing actual or estimated token usage."""
    parsed_dict: dict[str, Any] | None = (
        parsed.model_dump(mode="json") if parsed is not None else None
    )

    row = QueryAnalytic(
        user_query=user_query,
        intent=parsed.intent if parsed is not None else "error",
        aggregation_type=parsed.aggregation_type if parsed is not None else None,
        start_date=parsed.start_date if parsed is not None else None,
        end_date=parsed.end_date if parsed is not None else None,
        parsed_payload=parsed_dict,
        model_name=usage.model_name if usage is not None else model_name,
        input_tokens=(usage.input_tokens or 0) if usage is not None else 0,
        output_tokens=(usage.output_tokens or 0) if usage is not None else 0,
        total_tokens=(usage.total_tokens or 0) if usage is not None else 0,
        thought_tokens=(usage.thought_tokens or 0) if usage is not None else 0,
        is_estimated=(
            usage.is_estimated
            if usage is not None and usage.usage_available
            else True
        ),
        latency_ms=latency_ms,
        retrieved_record_count=retrieved_record_count,
        is_range_complete=is_range_complete,
        result_value=result_value,
        result_summary=result_summary,
        status=status,
        error_message=error_message,
    )
    session.add(row)
    if flush:
        session.flush()
    return row


def compute_estimated_cost_usd(
    *,
    model_name: str,
    input_tokens: int | None,
    output_tokens: int | None,
    usage_available: bool,
    tier_mode: str = "free",
) -> Decimal | None:
    """Return $0 on free tier, rate-card estimate on paid tier, or None when usage unavailable."""
    if tier_mode == "free":
        return Decimal("0.000000")
    if not usage_available or input_tokens is None:
        return None
    in_rate, out_rate = _PAID_TIER_RATES_PER_1M.get(model_name, (0.15, 0.60))
    out_tok = output_tokens or 0
    cost = ((input_tokens * in_rate) + (out_tok * out_rate)) / 1_000_000.0
    return Decimal(f"{cost:.6f}")


def record_llm_usage_event(
    session: Session,
    *,
    request_id: str,
    operation_type: str,
    execution_mode: str,
    model_name: str,
    usage: TokenUsageMetrics | None = None,
    query_id: int | None = None,
    cache_hit: bool = False,
    latency_ms: int = 0,
    success: bool = True,
    error_code: str | None = None,
    tier_mode: str = "free",
    flush: bool = True,
) -> LLMUsageEvent:
    """Persist granular operation-level usage without fabricating unavailable token counts."""
    usage_avail = bool(usage is not None and usage.usage_available)
    in_tok = usage.input_tokens if usage_avail and usage is not None else None
    out_tok = usage.output_tokens if usage_avail and usage is not None else None
    tot_tok = usage.total_tokens if usage_avail and usage is not None else None
    cached_tok = usage.cached_content_tokens if usage_avail and usage is not None else None
    thought_tok = usage.thought_tokens if usage_avail and usage is not None else None
    eff_latency = (
        usage.llm_latency_ms
        if usage is not None and usage.llm_latency_ms > 0
        else max(0, int(latency_ms))
    )
    est_cost = compute_estimated_cost_usd(
        model_name=model_name,
        input_tokens=in_tok,
        output_tokens=out_tok,
        usage_available=usage_avail,
        tier_mode=tier_mode,
    )

    event = LLMUsageEvent(
        request_id=request_id,
        query_id=query_id,
        operation_type=operation_type,
        execution_mode=execution_mode,
        model_name=model_name,
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=tot_tok,
        cached_content_tokens=cached_tok,
        thought_tokens=thought_tok,
        usage_available=usage_avail,
        cache_hit=cache_hit,
        latency_ms=eff_latency,
        success=success,
        error_code=error_code,
        tier_mode=tier_mode,
        estimated_cost_usd=est_cost,
    )
    session.add(event)
    if flush:
        session.flush()
    return event


def get_analytics_summary(
    session: Session,
    *,
    limit: int = 50,
    status_filter: str | None = None,
    search: str | None = None,
) -> AnalyticsSummaryResponse:
    """Return aggregate token statistics and filtered query execution history."""
    agg_stmt = select(
        func.count(QueryAnalytic.id).label("total_queries"),
        func.coalesce(
            func.sum(case((QueryAnalytic.status == "completed", 1), else_=0)), 0
        ).label("successful_queries"),
        func.coalesce(func.sum(QueryAnalytic.input_tokens), 0).label("total_input_tokens"),
        func.coalesce(func.sum(QueryAnalytic.output_tokens), 0).label("total_output_tokens"),
        func.coalesce(func.sum(QueryAnalytic.total_tokens), 0).label("total_tokens"),
        func.coalesce(func.avg(QueryAnalytic.total_tokens), 0.0).label("avg_tokens"),
        func.coalesce(func.avg(QueryAnalytic.latency_ms), 0.0).label("avg_latency_ms"),
        func.coalesce(
            func.sum(case((QueryAnalytic.is_estimated.is_(False), 1), else_=0)), 0
        ).label("actual_usage_queries"),
        func.coalesce(
            func.sum(case((QueryAnalytic.is_estimated.is_(True), 1), else_=0)), 0
        ).label("estimated_usage_queries"),
        func.coalesce(func.sum(QueryAnalytic.retrieved_record_count), 0).label(
            "total_records_retrieved"
        ),
    )
    agg_row = session.execute(agg_stmt).one()

    history_stmt = select(QueryAnalytic)
    if status_filter:
        history_stmt = history_stmt.where(QueryAnalytic.status == status_filter)
    if search and search.strip():
        pattern = f"%{search.strip()}%"
        history_stmt = history_stmt.where(QueryAnalytic.user_query.ilike(pattern))

    history_rows = list(
        session.scalars(
            history_stmt.order_by(QueryAnalytic.id.desc()).limit(limit)
        ).all()
    )

    return AnalyticsSummaryResponse(
        aggregate=AggregateTokenStats(
            total_queries=int(agg_row.total_queries),
            successful_queries=int(agg_row.successful_queries),
            total_input_tokens=int(agg_row.total_input_tokens),
            total_output_tokens=int(agg_row.total_output_tokens),
            total_tokens=int(agg_row.total_tokens),
            avg_tokens_per_query=round(float(agg_row.avg_tokens), 2),
            avg_latency_ms=round(float(agg_row.avg_latency_ms), 1),
            actual_usage_queries=int(agg_row.actual_usage_queries),
            estimated_usage_queries=int(agg_row.estimated_usage_queries),
            total_records_retrieved=int(agg_row.total_records_retrieved),
        ),
        history=[
            QueryHistoryItem(
                id=item.id,
                user_query=item.user_query,
                intent=item.intent,
                aggregation_type=item.aggregation_type,
                start_date=item.start_date,
                end_date=item.end_date,
                model_name=item.model_name,
                input_tokens=item.input_tokens,
                output_tokens=item.output_tokens,
                total_tokens=item.total_tokens,
                thought_tokens=item.thought_tokens,
                is_estimated=item.is_estimated,
                latency_ms=item.latency_ms,
                retrieved_record_count=item.retrieved_record_count,
                is_range_complete=item.is_range_complete,
                result_value=float(item.result_value)
                if item.result_value is not None
                else None,
                result_summary=item.result_summary,
                status=item.status,
                error_message=item.error_message,
                created_at=item.created_at,
            )
            for item in history_rows
        ],
    )

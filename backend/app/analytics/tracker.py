"""PostgreSQL persistence and aggregation for LLM token usage and query latency."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from app.database.models import QueryAnalytic
from app.llm.query_parser import ParsedFinancialQuery, TokenUsageMetrics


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
        input_tokens=usage.input_tokens if usage is not None else 0,
        output_tokens=usage.output_tokens if usage is not None else 0,
        total_tokens=usage.total_tokens if usage is not None else 0,
        thought_tokens=usage.thought_tokens if usage is not None else 0,
        is_estimated=usage.is_estimated if usage is not None else True,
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

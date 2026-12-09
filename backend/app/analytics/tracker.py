"""PostgreSQL persistence and aggregation for LLM token usage and query latency."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field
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


class LLMUsageModelBreakdown(BaseModel):
    model_name: str
    requests: int
    failed_requests: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cached_tokens: int
    avg_latency_ms: float
    estimated_cost_usd: float | None = None


class LLMUsageOperationBreakdown(BaseModel):
    operation_type: str
    requests: int
    failed_requests: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cached_tokens: int
    avg_latency_ms: float


class LLMUsageDailyTrend(BaseModel):
    date: date
    requests: int
    failed_requests: int
    cache_hits: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    error_429_count: int
    error_503_count: int


class LLMUsageEventItem(BaseModel):
    id: int
    request_id: str
    query_id: int | None = None
    operation_type: str
    execution_mode: str
    model_name: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cached_content_tokens: int | None = None
    thought_tokens: int | None = None
    usage_available: bool
    cache_hit: bool
    latency_ms: int
    success: bool
    error_code: str | None = None
    tier_mode: str
    estimated_cost_usd: float | None = None
    created_at: datetime


class LLMUsageSummaryResponse(BaseModel):
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    total_cached_tokens: int
    total_gemini_requests: int
    cache_hits: int
    cache_hit_rate_pct: float
    usage_available_requests: int
    usage_unavailable_requests: int
    failed_requests: int
    error_429_count: int
    error_503_count: int
    avg_tokens_per_query: float
    daily_tokens_used: int
    monthly_tokens_used: int
    billing_tier: str
    estimated_cost_usd: float | None = None
    cost_note: str
    by_model: list[LLMUsageModelBreakdown] = Field(default_factory=list)
    by_operation: list[LLMUsageOperationBreakdown] = Field(default_factory=list)
    daily_trends: list[LLMUsageDailyTrend] = Field(default_factory=list)
    recent_events: list[LLMUsageEventItem] = Field(default_factory=list)
    budget_status: dict[str, Any] | None = None


def _to_utc_date(dt: datetime) -> date:
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).date()
    return dt.date()


def get_llm_usage_summary(
    session: Session,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    model: str | None = None,
    operation_type: str | None = None,
    status_filter: str | None = None,
    limit: int = 100,
    today: date | None = None,
    billing_tier: str = "free",
) -> LLMUsageSummaryResponse:
    """Aggregate real Gemini operation-level telemetry without fabricating unavailable counts."""
    ref_today = today or datetime.now(timezone.utc).date()
    month_start_dt = datetime.combine(
        ref_today.replace(day=1), time.min, tzinfo=timezone.utc
    )

    stmt = select(LLMUsageEvent)
    if start_date is not None:
        stmt = stmt.where(
            LLMUsageEvent.created_at >= datetime.combine(start_date, time.min, tzinfo=timezone.utc)
        )
    if end_date is not None:
        stmt = stmt.where(
            LLMUsageEvent.created_at
            < datetime.combine(end_date + timedelta(days=1), time.min, tzinfo=timezone.utc)
        )
    if model and model.strip():
        stmt = stmt.where(LLMUsageEvent.model_name == model.strip())
    if operation_type and operation_type.strip():
        stmt = stmt.where(LLMUsageEvent.operation_type == operation_type.strip())
    if status_filter == "success":
        stmt = stmt.where(LLMUsageEvent.success.is_(True))
    elif status_filter == "failed":
        stmt = stmt.where(LLMUsageEvent.success.is_(False))

    events = list(session.scalars(stmt.order_by(LLMUsageEvent.id.desc())).all())

    # Daily/monthly consumption across all non-cache events this calendar month
    month_events = list(
        session.scalars(
            select(LLMUsageEvent)
            .where(LLMUsageEvent.created_at >= month_start_dt)
            .where(LLMUsageEvent.cache_hit.is_(False))
        ).all()
    )
    daily_tokens_used = sum(
        int(e.total_tokens)
        for e in month_events
        if e.usage_available and e.total_tokens is not None and _to_utc_date(e.created_at) == ref_today
    )
    monthly_tokens_used = sum(
        int(e.total_tokens)
        for e in month_events
        if e.usage_available and e.total_tokens is not None
    )

    total_in = 0
    total_out = 0
    total_tok = 0
    total_cached = 0
    gemini_requests = 0
    cache_hits = 0
    usage_avail_reqs = 0
    usage_unavail_reqs = 0
    failed_reqs = 0
    err_429 = 0
    err_503 = 0
    query_token_totals: dict[str, int] = defaultdict(int)
    paid_cost_sum = 0.0
    has_paid_cost = False

    model_buckets: dict[str, dict[str, Any]] = {}
    op_buckets: dict[str, dict[str, Any]] = {}
    day_buckets: dict[date, dict[str, Any]] = {}

    for ev in events:
        ev_date = _to_utc_date(ev.created_at)
        day_b = day_buckets.setdefault(
            ev_date,
            {
                "requests": 0,
                "failed_requests": 0,
                "cache_hits": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "error_429_count": 0,
                "error_503_count": 0,
            },
        )
        if ev.cache_hit:
            cache_hits += 1
            day_b["cache_hits"] += 1
            continue

        gemini_requests += 1
        day_b["requests"] += 1
        if not ev.success:
            failed_reqs += 1
            day_b["failed_requests"] += 1
        if ev.error_code == "429":
            err_429 += 1
            day_b["error_429_count"] += 1
        elif ev.error_code == "503":
            err_503 += 1
            day_b["error_503_count"] += 1

        in_t = int(ev.input_tokens) if ev.usage_available and ev.input_tokens is not None else 0
        out_t = int(ev.output_tokens) if ev.usage_available and ev.output_tokens is not None else 0
        tot_t = int(ev.total_tokens) if ev.usage_available and ev.total_tokens is not None else 0
        cac_t = (
            int(ev.cached_content_tokens)
            if ev.usage_available and ev.cached_content_tokens is not None
            else 0
        )

        if ev.usage_available and ev.total_tokens is not None:
            usage_avail_reqs += 1
            total_in += in_t
            total_out += out_t
            total_tok += tot_t
            total_cached += cac_t
            query_key = str(ev.query_id) if ev.query_id is not None else ev.request_id
            query_token_totals[query_key] += tot_t
            day_b["input_tokens"] += in_t
            day_b["output_tokens"] += out_t
            day_b["total_tokens"] += tot_t
        else:
            usage_unavail_reqs += 1

        if ev.tier_mode == "paid" and ev.estimated_cost_usd is not None:
            paid_cost_sum += float(ev.estimated_cost_usd)
            has_paid_cost = True

        mb = model_buckets.setdefault(
            ev.model_name,
            {
                "requests": 0,
                "failed_requests": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cached_tokens": 0,
                "latency_sum": 0,
                "cost_sum": 0.0,
                "has_cost": False,
            },
        )
        mb["requests"] += 1
        mb["failed_requests"] += 0 if ev.success else 1
        mb["input_tokens"] += in_t
        mb["output_tokens"] += out_t
        mb["total_tokens"] += tot_t
        mb["cached_tokens"] += cac_t
        mb["latency_sum"] += int(ev.latency_ms or 0)
        if ev.tier_mode == "paid" and ev.estimated_cost_usd is not None:
            mb["cost_sum"] += float(ev.estimated_cost_usd)
            mb["has_cost"] = True

        ob = op_buckets.setdefault(
            ev.operation_type,
            {
                "requests": 0,
                "failed_requests": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cached_tokens": 0,
                "latency_sum": 0,
            },
        )
        ob["requests"] += 1
        ob["failed_requests"] += 0 if ev.success else 1
        ob["input_tokens"] += in_t
        ob["output_tokens"] += out_t
        ob["total_tokens"] += tot_t
        ob["cached_tokens"] += cac_t
        ob["latency_sum"] += int(ev.latency_ms or 0)

    total_calls_with_cache = gemini_requests + cache_hits
    cache_hit_rate_pct = (
        round((cache_hits / total_calls_with_cache) * 100.0, 2)
        if total_calls_with_cache > 0
        else 0.0
    )
    avg_tokens_per_query = (
        round(sum(query_token_totals.values()) / len(query_token_totals), 2)
        if query_token_totals
        else 0.0
    )

    est_cost_total: float | None
    if billing_tier == "free" and not has_paid_cost:
        est_cost_total = 0.0
        cost_note = (
            "Free tier active ($0.00 estimated billing); subject to Google Gemini free-tier RPM/TPM/RPD quotas."
        )
    else:
        est_cost_total = round(paid_cost_sum, 6) if has_paid_cost else None
        cost_note = (
            "Estimated paid-tier API cost from recorded Gemini usage_metadata (requests without usage_metadata are excluded rather than fabricated)."
        )

    by_model = [
        LLMUsageModelBreakdown(
            model_name=m_name,
            requests=b["requests"],
            failed_requests=b["failed_requests"],
            input_tokens=b["input_tokens"],
            output_tokens=b["output_tokens"],
            total_tokens=b["total_tokens"],
            cached_tokens=b["cached_tokens"],
            avg_latency_ms=round(b["latency_sum"] / max(1, b["requests"]), 1),
            estimated_cost_usd=(
                round(b["cost_sum"], 6)
                if b["has_cost"]
                else (0.0 if billing_tier == "free" else None)
            ),
        )
        for m_name, b in sorted(model_buckets.items(), key=lambda kv: kv[1]["total_tokens"], reverse=True)
    ]

    by_operation = [
        LLMUsageOperationBreakdown(
            operation_type=op_name,
            requests=b["requests"],
            failed_requests=b["failed_requests"],
            input_tokens=b["input_tokens"],
            output_tokens=b["output_tokens"],
            total_tokens=b["total_tokens"],
            cached_tokens=b["cached_tokens"],
            avg_latency_ms=round(b["latency_sum"] / max(1, b["requests"]), 1),
        )
        for op_name, b in sorted(op_buckets.items(), key=lambda kv: kv[1]["requests"], reverse=True)
    ]

    daily_trends = [
        LLMUsageDailyTrend(
            date=d,
            requests=b["requests"],
            failed_requests=b["failed_requests"],
            cache_hits=b["cache_hits"],
            input_tokens=b["input_tokens"],
            output_tokens=b["output_tokens"],
            total_tokens=b["total_tokens"],
            error_429_count=b["error_429_count"],
            error_503_count=b["error_503_count"],
        )
        for d, b in sorted(day_buckets.items(), key=lambda kv: kv[0])
    ]

    recent_events = [
        LLMUsageEventItem(
            id=ev.id,
            request_id=ev.request_id,
            query_id=ev.query_id,
            operation_type=ev.operation_type,
            execution_mode=ev.execution_mode,
            model_name=ev.model_name,
            input_tokens=ev.input_tokens,
            output_tokens=ev.output_tokens,
            total_tokens=ev.total_tokens,
            cached_content_tokens=ev.cached_content_tokens,
            thought_tokens=ev.thought_tokens,
            usage_available=ev.usage_available,
            cache_hit=ev.cache_hit,
            latency_ms=ev.latency_ms,
            success=ev.success,
            error_code=ev.error_code,
            tier_mode=ev.tier_mode,
            estimated_cost_usd=(
                float(ev.estimated_cost_usd) if ev.estimated_cost_usd is not None else None
            ),
            created_at=ev.created_at,
        )
        for ev in events[:limit]
    ]

    return LLMUsageSummaryResponse(
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        total_tokens=total_tok,
        total_cached_tokens=total_cached,
        total_gemini_requests=gemini_requests,
        cache_hits=cache_hits,
        cache_hit_rate_pct=cache_hit_rate_pct,
        usage_available_requests=usage_avail_reqs,
        usage_unavailable_requests=usage_unavail_reqs,
        failed_requests=failed_reqs,
        error_429_count=err_429,
        error_503_count=err_503,
        avg_tokens_per_query=avg_tokens_per_query,
        daily_tokens_used=daily_tokens_used,
        monthly_tokens_used=monthly_tokens_used,
        billing_tier=billing_tier,
        estimated_cost_usd=est_cost_total,
        cost_note=cost_note,
        by_model=by_model,
        by_operation=by_operation,
        daily_trends=daily_trends,
        recent_events=recent_events,
    )

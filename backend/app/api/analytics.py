"""FastAPI analytics endpoint returning token usage history and aggregate stats."""

from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.analytics.tracker import (
    AnalyticsSummaryResponse,
    LLMUsageSummaryResponse,
    get_analytics_summary,
    get_llm_usage_summary,
)
from app.database.session import get_db
from app.llm.budget_guard import evaluate_budget_status
from app.pipeline.config_service import get_active_pipeline_config

router = APIRouter(tags=["Token Analytics"])


@router.get("/api/analytics", response_model=AnalyticsSummaryResponse)
def get_token_analytics(
    limit: int = Query(default=50, ge=1, le=200),
    status: str | None = Query(default=None),
    search: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> AnalyticsSummaryResponse:
    """Return aggregate token consumption statistics and query execution history."""
    return get_analytics_summary(
        db,
        limit=limit,
        status_filter=status,
        search=search,
    )


@router.get("/api/llm/usage", response_model=LLMUsageSummaryResponse)
def get_llm_usage_dashboard(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    model: str | None = Query(default=None),
    operation_type: str | None = Query(default=None),
    status: str | None = Query(default=None, pattern="^(success|failed)$"),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> LLMUsageSummaryResponse:
    """Return granular operation-level Gemini token usage, cache rate, errors, and cost note."""
    cfg, _ = get_active_pipeline_config(db)
    billing_tier = getattr(getattr(cfg, "token_budget", None), "billing_tier", "free")
    summary = get_llm_usage_summary(
        db,
        start_date=start_date,
        end_date=end_date,
        model=model,
        operation_type=operation_type,
        status_filter=status,
        limit=limit,
        billing_tier=billing_tier,
    )
    summary.budget_status = evaluate_budget_status(db, cfg).model_dump()
    return summary

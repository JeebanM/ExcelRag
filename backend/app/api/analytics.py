"""FastAPI analytics endpoint returning token usage history and aggregate stats."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.analytics.tracker import AnalyticsSummaryResponse, get_analytics_summary
from app.database.session import get_db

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

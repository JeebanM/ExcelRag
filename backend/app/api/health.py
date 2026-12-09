"""Health-check endpoint verifying API and PostgreSQL readiness."""

from datetime import datetime, timezone

from fastapi import APIRouter
from pydantic import BaseModel

from app.config import get_settings
from app.database.session import check_db_health

router = APIRouter(tags=["Health"])


class DatabaseHealth(BaseModel):
    connected: bool
    detail: str


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str
    expected_year: int
    timestamp: str
    database: DatabaseHealth


@router.get("/api/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """Return service and PostgreSQL connectivity status."""
    settings = get_settings()
    db_ok, db_detail = check_db_health()
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app_name=settings.app_name,
        environment=settings.app_env,
        expected_year=settings.expected_year,
        timestamp=datetime.now(timezone.utc).isoformat(),
        database=DatabaseHealth(connected=db_ok, detail=db_detail),
    )

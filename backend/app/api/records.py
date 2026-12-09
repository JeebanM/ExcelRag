"""FastAPI endpoint to inspect indexed PostgreSQL records and 2026 completeness."""

from __future__ import annotations

from datetime import date, datetime

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database.repository import get_dataset_completeness, list_daily_profits
from app.database.session import get_db
from app.ingestion.excel_processor import DatasetCompleteness

router = APIRouter(tags=["Indexed Records"])


class IndexedRecordItem(BaseModel):
    id: int
    date: date
    profit: float
    drive_file_id: str
    file_name: str
    source_type: str
    last_synced_at: datetime


class RecordsInspectionResponse(BaseModel):
    records: list[IndexedRecordItem]
    total: int
    limit: int
    offset: int
    completeness: DatasetCompleteness


@router.get("/api/records", response_model=RecordsInspectionResponse)
def inspect_indexed_records(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> RecordsInspectionResponse:
    """Inspect indexed daily_profits records with optional date filtering and pagination."""
    if start_date and end_date and start_date > end_date:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="start_date must be less than or equal to end_date.",
        )

    settings = get_settings()
    rows, total = list_daily_profits(
        db,
        start_date=start_date,
        end_date=end_date,
        limit=limit,
        offset=offset,
    )
    completeness = get_dataset_completeness(db, expected_year=settings.expected_year)

    return RecordsInspectionResponse(
        records=[
            IndexedRecordItem(
                id=row.id,
                date=row.date,
                profit=float(row.profit),
                drive_file_id=row.drive_file_id,
                file_name=row.file_name,
                source_type=row.source_type,
                last_synced_at=row.last_synced_at,
            )
            for row in rows
        ],
        total=total,
        limit=limit,
        offset=offset,
        completeness=completeness,
    )

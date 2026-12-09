"""Parameterized SQL date-based retrieval engine hitting ix_daily_profits_date."""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timedelta
from decimal import Decimal

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import DailyProfit
from app.llm.query_parser import AggregationType


class RetrievalValidationError(ValueError):
    """Raised when retrieval date parameters are invalid."""


class RetrievedRecord(BaseModel):
    """Single retrieved financial record with full Excel source audit metadata."""

    date: date
    profit: Decimal
    drive_file_id: str
    file_name: str
    source_type: str
    last_synced_at: datetime


class RetrievalResult(BaseModel):
    """Structured output from the date-based retrieval engine."""

    start_date: date
    end_date: date
    aggregation_type: AggregationType
    expected_days: int
    retrieved_days: int
    is_range_complete: bool
    missing_dates: list[str]
    duplicate_dates: list[str]
    warnings: list[str]
    records: list[RetrievedRecord]


def retrieve_records_by_date_range(
    session: Session,
    *,
    start_date: date,
    end_date: date,
    aggregation_type: AggregationType,
    expected_year: int | None = 2026,
) -> RetrievalResult:
    """Retrieve only records within [start_date, end_date] via parameterized SQL."""
    if start_date > end_date:
        raise RetrievalValidationError(
            f"start_date ({start_date.isoformat()}) must be <= end_date ({end_date.isoformat()})."
        )

    if expected_year is not None:
        year_start = date(expected_year, 1, 1)
        year_end = date(expected_year, 12, 31)
        if start_date < year_start or end_date > year_end:
            raise RetrievalValidationError(
                f"Requested range {start_date.isoformat()}..{end_date.isoformat()} is outside "
                f"expected {expected_year} bounds ({year_start.isoformat()}..{year_end.isoformat()})."
            )

    stmt = (
        select(
            DailyProfit.date,
            DailyProfit.profit,
            DailyProfit.drive_file_id,
            DailyProfit.file_name,
            DailyProfit.source_type,
            DailyProfit.last_synced_at,
        )
        .where(DailyProfit.is_active.is_(True))
        .where(DailyProfit.date >= start_date)
        .where(DailyProfit.date <= end_date)
        .order_by(DailyProfit.date.asc())
    )

    rows = session.execute(stmt).all()
    records = [
        RetrievedRecord(
            date=row.date,
            profit=Decimal(row.profit),
            drive_file_id=row.drive_file_id,
            file_name=row.file_name,
            source_type=row.source_type,
            last_synced_at=row.last_synced_at,
        )
        for row in rows
    ]

    expected_days = (end_date - start_date).days + 1
    expected_dates = [
        start_date + timedelta(days=offset) for offset in range(expected_days)
    ]

    date_counts = Counter(rec.date for rec in records)
    duplicate_dates = sorted(
        d.isoformat() for d, count in date_counts.items() if count > 1
    )
    present_set = set(date_counts.keys())
    missing_dates = [
        d.isoformat() for d in expected_dates if d not in present_set
    ]

    is_range_complete = (
        len(missing_dates) == 0
        and len(duplicate_dates) == 0
        and len(records) == expected_days
    )

    warnings: list[str] = []
    if missing_dates:
        preview = ", ".join(missing_dates[:5])
        suffix = f" (+{len(missing_dates) - 5} more)" if len(missing_dates) > 5 else ""
        warnings.append(
            f"Incomplete date range: retrieved {len(present_set)} of {expected_days} "
            f"expected days. Missing dates: {preview}{suffix}."
        )
    if duplicate_dates:
        warnings.append(
            f"Duplicate dates detected in retrieval: {', '.join(duplicate_dates)}."
        )

    return RetrievalResult(
        start_date=start_date,
        end_date=end_date,
        aggregation_type=aggregation_type,
        expected_days=expected_days,
        retrieved_days=len(records),
        is_range_complete=is_range_complete,
        missing_dates=missing_dates,
        duplicate_dates=duplicate_dates,
        warnings=warnings,
        records=records,
    )

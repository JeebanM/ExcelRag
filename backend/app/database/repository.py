"""Database repository helpers for daily_profits, sync_runs, and app_settings."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal

from sqlalchemy import extract, func, select
from sqlalchemy.orm import Session

from app.database.models import AppSetting, DailyProfit, DocumentChunk, SyncRun
from app.ingestion.excel_processor import DatasetCompleteness, compute_year_completeness


def get_dataset_year_coverage(session: Session) -> tuple[int | None, list[int]]:
    """Return (latest_year, sorted_available_years) from active indexed data without hardcoding."""
    years = sorted(
        {
            int(y)
            for y in session.scalars(
                select(extract("year", DailyProfit.date))
                .where(DailyProfit.is_active.is_(True))
                .distinct()
            ).all()
            if y is not None
        }
    )
    if not years:
        years = sorted(
            {
                int(y)
                for y in session.scalars(
                    select(extract("year", DocumentChunk.record_date))
                    .where(DocumentChunk.is_active.is_(True))
                    .where(DocumentChunk.record_date.is_not(None))
                    .distinct()
                ).all()
                if y is not None
            }
        )
    latest = years[-1] if years else None
    return latest, years


def get_dataset_completeness(
    session: Session, expected_year: int = 2026
) -> DatasetCompleteness:
    """Compute standardized completeness status from active indexed daily_profits dates."""
    stmt = (
        select(DailyProfit.date)
        .where(DailyProfit.is_active.is_(True))
        .order_by(DailyProfit.date.asc())
    )
    present_dates = list(session.scalars(stmt).all())
    return compute_year_completeness(present_dates, expected_year=expected_year)


def list_daily_profits(
    session: Session,
    start_date: date | None = None,
    end_date: date | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[DailyProfit], int]:
    """Return paginated active indexed daily_profits ordered chronologically."""
    stmt = select(DailyProfit).where(DailyProfit.is_active.is_(True))
    count_stmt = select(func.count(DailyProfit.id)).where(DailyProfit.is_active.is_(True))

    if start_date is not None:
        stmt = stmt.where(DailyProfit.date >= start_date)
        count_stmt = count_stmt.where(DailyProfit.date >= start_date)
    if end_date is not None:
        stmt = stmt.where(DailyProfit.date <= end_date)
        count_stmt = count_stmt.where(DailyProfit.date <= end_date)

    total = session.scalar(count_stmt) or 0
    rows = list(
        session.scalars(
            stmt.order_by(DailyProfit.date.asc()).offset(offset).limit(limit)
        ).all()
    )
    return rows, int(total)


def get_latest_sync_run(session: Session) -> SyncRun | None:
    """Return the most recent synchronization run record."""
    stmt = select(SyncRun).order_by(SyncRun.id.desc()).limit(1)
    return session.scalar(stmt)


def get_app_setting(session: Session, key: str) -> str | None:
    """Read a persistent runtime setting value."""
    row = session.get(AppSetting, key)
    return row.value if row else None


def set_app_setting(session: Session, key: str, value: str) -> None:
    """Upsert a persistent runtime setting value."""
    row = session.get(AppSetting, key)
    if row is None:
        session.add(AppSetting(key=key, value=value))
    else:
        row.value = value
        row.updated_at = datetime.now(timezone.utc)


DATA_VERSION_KEY = "dataset_version"


def get_data_version(session: Session) -> int:
    """Return monotonically increasing dataset version for cache invalidation."""
    raw = get_app_setting(session, DATA_VERSION_KEY)
    try:
        return int(raw) if raw is not None else 1
    except ValueError:
        return 1


def bump_data_version(session: Session) -> int:
    """Increment and return dataset_version inside the active DB transaction."""
    next_ver = get_data_version(session) + 1
    set_app_setting(session, DATA_VERSION_KEY, str(next_ver))
    return next_ver

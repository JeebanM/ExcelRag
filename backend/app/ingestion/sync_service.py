"""Incremental synchronization service for Google Drive and local Excel folders."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.models import DailyProfit, SyncRun
from app.database.repository import (
    get_app_setting,
    get_dataset_completeness,
    get_dataset_year_coverage,
)
from app.database.session import db_transaction
from app.ingestion.drive_client import (
    DriveAPIError,
    DriveClientProtocol,
    DriveConfigurationError,
    DrivePermissionError,
    GoogleDriveClient,
)
from app.ingestion.excel_processor import (
    DatasetCompleteness,
    ExcelValidationError,
    parse_excel_bytes,
)

DRIVE_FOLDER_SETTING_KEY = "google_drive_folder_id"


@dataclass(frozen=True)
class SyncCandidate:
    """Uniform representation of a Drive or local file to synchronize."""

    source_id: str
    file_name: str
    mime_type: str | None
    modified_time: datetime
    fetch_bytes: Callable[[], bytes]


class SyncErrorDetail(BaseModel):
    file_name: str
    source_id: str
    reason: str


class SyncResponse(BaseModel):
    run_id: int
    source_type: str
    folder_id: str | None
    status: str
    listing_complete: bool
    files_listed: int
    files_added: int
    files_updated: int
    files_unchanged: int
    files_deleted: int
    files_failed: int
    errors: list[SyncErrorDetail]
    completeness: DatasetCompleteness


def resolve_effective_drive_folder(
    session: Session, settings: Settings | None = None
) -> str | None:
    """Return runtime-configured Drive folder ID or fallback to .env setting."""
    cfg = settings or get_settings()
    stored = get_app_setting(session, DRIVE_FOLDER_SETTING_KEY)
    value = (stored if stored is not None else cfg.google_drive_folder_id).strip()
    return value or None


def _timestamps_match(left: datetime | None, right: datetime | None) -> bool:
    """Compare UTC timestamps ignoring sub-second precision differences."""
    if left is None or right is None:
        return False
    left_utc = left.astimezone(timezone.utc).replace(microsecond=0)
    right_utc = right.astimezone(timezone.utc).replace(microsecond=0)
    return left_utc == right_utc


def _synchronize_candidates(
    session: Session,
    *,
    source_type: str,
    folder_id: str | None,
    candidates: list[SyncCandidate],
    listing_complete: bool,
    listing_error: str | None,
    expected_year: int | None,
    allowed_years: Sequence[int] | None = None,
    use_allowed_years: bool = False,
) -> SyncResponse:
    """Incrementally sync candidate Excel files into daily_profits inside a transaction."""
    started_at = datetime.now(timezone.utc)
    now = started_at

    existing_all = list(session.scalars(select(DailyProfit)).all())
    by_source_id: dict[str, DailyProfit] = {row.drive_file_id: row for row in existing_all}
    by_date: dict[date, DailyProfit] = {row.date: row for row in existing_all}

    active_source_ids = {item.source_id for item in candidates}
    files_added = 0
    files_updated = 0
    files_unchanged = 0
    files_deleted = 0
    files_failed = 0
    errors: list[SyncErrorDetail] = []
    fatal_api_error = listing_error is not None

    if listing_error:
        errors.append(
            SyncErrorDetail(
                file_name="<folder-listing>",
                source_id=folder_id or source_type,
                reason=listing_error,
            )
        )

    for candidate in candidates:
        existing_row = by_source_id.get(candidate.source_id)
        if (
            existing_row is not None
            and existing_row.source_type == source_type
            and _timestamps_match(existing_row.drive_modified_time, candidate.modified_time)
            and existing_row.file_name == candidate.file_name
        ):
            files_unchanged += 1
            continue

        try:
            raw_bytes = candidate.fetch_bytes()
        except (DrivePermissionError, DriveAPIError, DriveConfigurationError) as exc:
            fatal_api_error = True
            files_failed += 1
            errors.append(
                SyncErrorDetail(
                    file_name=candidate.file_name,
                    source_id=candidate.source_id,
                    reason=str(exc),
                )
            )
            continue
        except Exception as exc:
            files_failed += 1
            errors.append(
                SyncErrorDetail(
                    file_name=candidate.file_name,
                    source_id=candidate.source_id,
                    reason=f"Failed to read file bytes: {exc}",
                )
            )
            continue

        try:
            extracted = parse_excel_bytes(
                content=raw_bytes,
                file_name=candidate.file_name,
                source_id=candidate.source_id,
                mime_type=candidate.mime_type,
                expected_year=None if use_allowed_years else expected_year,
                allowed_years=allowed_years if use_allowed_years else None,
            )
        except ExcelValidationError as exc:
            files_failed += 1
            errors.append(
                SyncErrorDetail(
                    file_name=candidate.file_name,
                    source_id=candidate.source_id,
                    reason=str(exc),
                )
            )
            continue

        date_owner = by_date.get(extracted.record_date)
        if date_owner is not None and date_owner.drive_file_id != candidate.source_id:
            # Allow replacement only if the previous owner was actually deleted in this verified complete listing.
            owner_still_present = (
                date_owner.source_type != source_type
                or date_owner.drive_file_id in active_source_ids
                or not listing_complete
                or fatal_api_error
            )
            if owner_still_present:
                files_failed += 1
                errors.append(
                    SyncErrorDetail(
                        file_name=candidate.file_name,
                        source_id=candidate.source_id,
                        reason=(
                            f"Duplicate date {extracted.record_date.isoformat()} conflicts with "
                            f"existing indexed file '{date_owner.file_name}' ({date_owner.drive_file_id})."
                        ),
                    )
                )
                continue

        if existing_row is not None:
            old_date = existing_row.date
            if old_date != extracted.record_date and old_date in by_date:
                del by_date[old_date]
            existing_row.date = extracted.record_date
            existing_row.profit = extracted.profit
            existing_row.file_name = candidate.file_name
            existing_row.source_type = source_type
            existing_row.drive_modified_time = candidate.modified_time
            existing_row.last_synced_at = now
            by_date[extracted.record_date] = existing_row
            files_updated += 1
        else:
            new_row = DailyProfit(
                date=extracted.record_date,
                profit=extracted.profit,
                drive_file_id=candidate.source_id,
                file_name=candidate.file_name,
                source_type=source_type,
                drive_modified_time=candidate.modified_time,
                last_synced_at=now,
            )
            session.add(new_row)
            by_source_id[candidate.source_id] = new_row
            by_date[extracted.record_date] = new_row
            files_added += 1

    # Flush inserts/updates before checking deletions or completeness.
    session.flush()

    # Safe deletion: NEVER delete DB records unless listing completed cleanly with no fatal API error.
    if listing_complete and not fatal_api_error:
        for existing_row in list(existing_all):
            if (
                existing_row.source_type == source_type
                and existing_row.drive_file_id not in active_source_ids
            ):
                session.delete(existing_row)
                files_deleted += 1
        session.flush()

    latest_year, _ = get_dataset_year_coverage(session)
    completeness_year = latest_year or expected_year or datetime.now(timezone.utc).year
    completeness = get_dataset_completeness(session, expected_year=completeness_year)

    if fatal_api_error and not listing_complete:
        run_status = "failed" if (files_added + files_updated + files_unchanged) == 0 else "partial"
    elif files_failed > 0 or fatal_api_error:
        run_status = "partial"
    else:
        run_status = "completed"

    error_summary = (
        "; ".join(f"{e.file_name}: {e.reason}" for e in errors[:20]) if errors else None
    )

    sync_run = SyncRun(
        source_type=source_type,
        folder_id=folder_id,
        status=run_status,
        listing_complete=listing_complete and not fatal_api_error,
        files_listed=len(candidates),
        files_added=files_added,
        files_updated=files_updated,
        files_unchanged=files_unchanged,
        files_deleted=files_deleted,
        files_failed=files_failed,
        error_summary=error_summary,
        started_at=started_at,
        completed_at=datetime.now(timezone.utc),
    )
    session.add(sync_run)
    session.flush()

    return SyncResponse(
        run_id=sync_run.id,
        source_type=source_type,
        folder_id=folder_id,
        status=run_status,
        listing_complete=sync_run.listing_complete,
        files_listed=len(candidates),
        files_added=files_added,
        files_updated=files_updated,
        files_unchanged=files_unchanged,
        files_deleted=files_deleted,
        files_failed=files_failed,
        errors=errors,
        completeness=completeness,
    )


def sync_google_drive(
    drive_client: DriveClientProtocol | None = None,
    settings: Settings | None = None,
) -> SyncResponse:
    """List, validate, and incrementally sync Excel files from Google Drive into PostgreSQL."""
    cfg = settings or get_settings()
    client = drive_client or GoogleDriveClient(cfg)

    with db_transaction() as session:
        folder_id = resolve_effective_drive_folder(session, cfg)
        if not folder_id:
            raise DriveConfigurationError(
                "Google Drive folder ID is not configured. Set GOOGLE_DRIVE_FOLDER_ID or configure it in the UI."
            )

        list_result = client.list_folder_files(folder_id)
        candidates = [
            SyncCandidate(
                source_id=item.file_id,
                file_name=item.name,
                mime_type=item.mime_type,
                modified_time=item.modified_time,
                fetch_bytes=lambda fid=item.file_id: client.download_file(fid),
            )
            for item in list_result.files
        ]

        return _synchronize_candidates(
            session,
            source_type="google_drive",
            folder_id=folder_id,
            candidates=candidates,
            listing_complete=list_result.listing_complete,
            listing_error=list_result.error,
            expected_year=cfg.expected_year,
            allowed_years=cfg.allowed_years,
            use_allowed_years=True,
        )


def sync_local_directory(
    directory: Path | str | None = None,
    settings: Settings | None = None,
) -> SyncResponse:
    """Incrementally sync Excel files from a local directory into PostgreSQL."""
    cfg = settings or get_settings()
    target_dir = Path(directory) if directory is not None else cfg.resolved_local_excel_dir
    if not target_dir.exists() or not target_dir.is_dir():
        raise FileNotFoundError(f"Local Excel directory does not exist: {target_dir}")

    file_paths = sorted(
        p for p in target_dir.iterdir() if p.is_file() and not p.name.startswith("~$")
    )

    candidates = [
        SyncCandidate(
            source_id=f"local:{path.name}",
            file_name=path.name,
            mime_type=None,
            modified_time=datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc),
            fetch_bytes=lambda p=path: p.read_bytes(),
        )
        for path in file_paths
    ]

    with db_transaction() as session:
        return _synchronize_candidates(
            session,
            source_type="local",
            folder_id=str(target_dir),
            candidates=candidates,
            listing_complete=True,
            listing_error=None,
            expected_year=cfg.expected_year,
            allowed_years=cfg.allowed_years,
            use_allowed_years=True,
        )

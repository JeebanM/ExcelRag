"""Incremental synchronization service for Google Drive (Changes API + listing) and local folders."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
import hashlib
import logging
from pathlib import Path
from typing import Callable, Sequence

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.models import DailyProfit, DriveFile, FileIngestionLog, SyncRun
from app.database.repository import (
    bump_data_version,
    get_app_setting,
    get_dataset_completeness,
    get_dataset_year_coverage,
    set_app_setting,
)
from app.database.session import db_transaction
from app.ingestion.drive_client import (
    DriveAPIError,
    DriveClientProtocol,
    DriveConfigurationError,
    DriveFileMetadata,
    DrivePermissionError,
    GoogleDriveClient,
    is_excel_drive_file,
)
from app.ingestion.excel_processor import (
    DatasetCompleteness,
    ExcelValidationError,
    extract_workbook_contents,
)
from app.pipeline.config_service import get_active_pipeline_config
from app.rag.chunker import ChunkSourceRow
from app.rag.query_optimizer import get_query_cache
from app.rag.vector_store import has_indexed_chunks_for_file, upsert_chunks_for_files

logger = logging.getLogger("excelrag.sync")

DRIVE_FOLDER_SETTING_KEY = "google_drive_folder_id"
DRIVE_CHANGES_TOKEN_PREFIX = "drive_changes_page_token:"


@dataclass(frozen=True)
class SyncCandidate:
    """Uniform representation of a Drive or local file to synchronize."""

    source_id: str
    file_name: str
    mime_type: str | None
    modified_time: datetime
    fetch_bytes: Callable[[], bytes]
    md5_checksum: str | None = None
    revision_id: str | None = None
    file_size: int | None = None


class SyncErrorDetail(BaseModel):
    file_name: str
    source_id: str
    reason: str


class SyncResponse(BaseModel):
    run_id: int
    source_type: str
    sync_mode: str = "full_listing"
    folder_id: str | None
    changes_page_token: str | None = None
    status: str
    listing_complete: bool
    files_listed: int
    files_added: int
    files_updated: int
    files_unchanged: int
    files_deleted: int
    files_failed: int
    chunks_reindexed: int = 0
    chunks_deactivated: int = 0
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


def _is_candidate_unchanged(
    candidate: SyncCandidate,
    existing_row: DailyProfit | None,
    drive_row: DriveFile | None,
    *,
    source_type: str,
) -> tuple[bool, bool]:
    """Return (content_unchanged, renamed_only)."""
    if existing_row is None or not existing_row.is_active:
        return False, False
    if existing_row.source_type != source_type:
        return False, False
    if drive_row is not None and (
        not drive_row.is_active or drive_row.ingestion_status == "failed"
    ):
        return False, False

    checksum_match = bool(
        candidate.md5_checksum
        and existing_row.md5_checksum
        and candidate.md5_checksum == existing_row.md5_checksum
    )
    revision_match = (
        candidate.revision_id is None
        or existing_row.drive_revision_id is None
        or candidate.revision_id == existing_row.drive_revision_id
    )
    time_match = _timestamps_match(existing_row.drive_modified_time, candidate.modified_time)

    if checksum_match or (time_match and revision_match):
        renamed_only = existing_row.file_name != candidate.file_name
        return True, renamed_only
    return False, False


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
    sync_mode: str = "full_listing",
    explicit_removed_ids: set[str] | None = None,
    new_changes_token: str | None = None,
    settings: Settings | None = None,
) -> SyncResponse:
    """Incrementally sync Excel files into daily_profits, drive_files, and document_chunks."""
    cfg = settings or get_settings()
    started_at = datetime.now(timezone.utc)
    now = started_at

    existing_all = list(session.scalars(select(DailyProfit)).all())
    by_source_id: dict[str, DailyProfit] = {row.drive_file_id: row for row in existing_all}
    by_date: dict[date, DailyProfit] = {row.date: row for row in existing_all}

    drive_rows_all = list(session.scalars(select(DriveFile)).all())
    drive_by_id: dict[str, DriveFile] = {row.drive_file_id: row for row in drive_rows_all}

    active_source_ids = {item.source_id for item in candidates}
    files_added = 0
    files_updated = 0
    files_unchanged = 0
    files_deleted = 0
    files_failed = 0
    errors: list[SyncErrorDetail] = []
    fatal_api_error = listing_error is not None

    changed_rows_by_file: dict[str, list[ChunkSourceRow]] = {}
    renamed_files: dict[str, str] = {}
    deleted_source_file_ids: list[str] = []
    pending_logs: list[tuple[str, str, str, str, str | None, str | None, str | None]] = []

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
        existing_drive = drive_by_id.get(candidate.source_id)

        unchanged, renamed_only = _is_candidate_unchanged(
            candidate,
            existing_row,
            existing_drive,
            source_type=source_type,
        )
        if unchanged and has_indexed_chunks_for_file(
            session,
            candidate.source_id,
            file_checksum=candidate.md5_checksum or (existing_row.md5_checksum if existing_row else None),
        ):
            if renamed_only and existing_row is not None:
                existing_row.file_name = candidate.file_name
                existing_row.last_synced_at = now
                if existing_drive is not None:
                    existing_drive.file_name = candidate.file_name
                    existing_drive.last_synced_at = now
                renamed_files[candidate.source_id] = candidate.file_name
                files_updated += 1
                pending_logs.append(
                    (
                        candidate.source_id,
                        candidate.file_name,
                        "renamed",
                        "success",
                        candidate.md5_checksum,
                        candidate.revision_id,
                        "Renamed in Drive without content change.",
                    )
                )
            else:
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
            pending_logs.append(
                (
                    candidate.source_id,
                    candidate.file_name,
                    "failed",
                    "failed",
                    candidate.md5_checksum,
                    candidate.revision_id,
                    str(exc),
                )
            )
            continue
        except Exception as exc:
            files_failed += 1
            msg = f"Failed to read file bytes: {exc}"
            errors.append(
                SyncErrorDetail(
                    file_name=candidate.file_name,
                    source_id=candidate.source_id,
                    reason=msg,
                )
            )
            pending_logs.append(
                (
                    candidate.source_id,
                    candidate.file_name,
                    "failed",
                    "failed",
                    candidate.md5_checksum,
                    candidate.revision_id,
                    msg,
                )
            )
            continue

        md5_hex = hashlib.md5(raw_bytes).hexdigest()
        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()

        try:
            workbook = extract_workbook_contents(
                content=raw_bytes,
                file_name=candidate.file_name,
                source_id=candidate.source_id,
                mime_type=candidate.mime_type,
                expected_year=None if use_allowed_years else expected_year,
                allowed_years=allowed_years if use_allowed_years else None,
            )
            extracted = workbook.primary_record
        except ExcelValidationError as exc:
            files_failed += 1
            errors.append(
                SyncErrorDetail(
                    file_name=candidate.file_name,
                    source_id=candidate.source_id,
                    reason=str(exc),
                )
            )
            if source_type == "google_drive":
                if existing_drive is None:
                    existing_drive = DriveFile(
                        drive_file_id=candidate.source_id,
                        folder_id=folder_id,
                        file_name=candidate.file_name,
                        mime_type=candidate.mime_type,
                        md5_checksum=md5_hex,
                        sha256_checksum=sha256_hex,
                        drive_modified_time=candidate.modified_time,
                        drive_revision_id=candidate.revision_id,
                        file_size=candidate.file_size or len(raw_bytes),
                        ingestion_status="failed",
                        is_active=True,
                        last_error=str(exc),
                        last_synced_at=now,
                    )
                    session.add(existing_drive)
                    drive_by_id[candidate.source_id] = existing_drive
                else:
                    existing_drive.ingestion_status = "failed"
                    existing_drive.last_error = str(exc)
                    existing_drive.last_synced_at = now
            pending_logs.append(
                (
                    candidate.source_id,
                    candidate.file_name,
                    "failed",
                    "failed",
                    md5_hex,
                    candidate.revision_id,
                    str(exc),
                )
            )
            continue

        date_owner = by_date.get(extracted.record_date)
        if (
            date_owner is not None
            and date_owner.is_active
            and date_owner.drive_file_id != candidate.source_id
        ):
            removed_in_delta = bool(
                explicit_removed_ids and date_owner.drive_file_id in explicit_removed_ids
            )
            owner_still_present = (
                date_owner.source_type != source_type
                or (
                    not removed_in_delta
                    and (
                        date_owner.drive_file_id in active_source_ids
                        or not listing_complete
                        or fatal_api_error
                    )
                )
            )
            if owner_still_present:
                files_failed += 1
                msg = (
                    f"Duplicate date {extracted.record_date.isoformat()} conflicts with "
                    f"existing indexed file '{date_owner.file_name}' ({date_owner.drive_file_id})."
                )
                errors.append(
                    SyncErrorDetail(
                        file_name=candidate.file_name,
                        source_id=candidate.source_id,
                        reason=msg,
                    )
                )
                pending_logs.append(
                    (
                        candidate.source_id,
                        candidate.file_name,
                        "failed",
                        "failed",
                        md5_hex,
                        candidate.revision_id,
                        msg,
                    )
                )
                continue

        # Upsert DailyProfit (preferring existing source row, or reusing inactive date row)
        target_profit = existing_row or date_owner
        is_update = existing_row is not None and existing_row.is_active
        if target_profit is not None:
            old_date = target_profit.date
            if old_date != extracted.record_date and old_date in by_date:
                del by_date[old_date]
            if target_profit.drive_file_id != candidate.source_id and target_profit.drive_file_id in by_source_id:
                del by_source_id[target_profit.drive_file_id]
            target_profit.date = extracted.record_date
            target_profit.profit = extracted.profit
            target_profit.drive_file_id = candidate.source_id
            target_profit.file_name = candidate.file_name
            target_profit.source_type = source_type
            target_profit.drive_modified_time = candidate.modified_time
            target_profit.mime_type = candidate.mime_type
            target_profit.md5_checksum = md5_hex
            target_profit.sha256_checksum = sha256_hex
            target_profit.drive_revision_id = candidate.revision_id
            target_profit.ingestion_status = "indexed"
            target_profit.is_active = True
            target_profit.deleted_at = None
            target_profit.last_synced_at = now
            by_source_id[candidate.source_id] = target_profit
            by_date[extracted.record_date] = target_profit
            if is_update:
                files_updated += 1
            else:
                files_added += 1
        else:
            new_row = DailyProfit(
                date=extracted.record_date,
                profit=extracted.profit,
                drive_file_id=candidate.source_id,
                file_name=candidate.file_name,
                source_type=source_type,
                drive_modified_time=candidate.modified_time,
                mime_type=candidate.mime_type,
                md5_checksum=md5_hex,
                sha256_checksum=sha256_hex,
                drive_revision_id=candidate.revision_id,
                ingestion_status="indexed",
                is_active=True,
                deleted_at=None,
                last_synced_at=now,
            )
            session.add(new_row)
            by_source_id[candidate.source_id] = new_row
            by_date[extracted.record_date] = new_row
            files_added += 1

        if source_type == "google_drive":
            if existing_drive is None:
                existing_drive = DriveFile(
                    drive_file_id=candidate.source_id,
                    folder_id=folder_id,
                    file_name=candidate.file_name,
                    mime_type=candidate.mime_type,
                    md5_checksum=md5_hex,
                    sha256_checksum=sha256_hex,
                    drive_modified_time=candidate.modified_time,
                    drive_revision_id=candidate.revision_id,
                    file_size=candidate.file_size or len(raw_bytes),
                    ingestion_status="indexed",
                    is_active=True,
                    verified_at=now,
                    last_error=None,
                    last_synced_at=now,
                    deleted_at=None,
                )
                session.add(existing_drive)
                drive_by_id[candidate.source_id] = existing_drive
            else:
                existing_drive.folder_id = folder_id
                existing_drive.file_name = candidate.file_name
                existing_drive.mime_type = candidate.mime_type
                existing_drive.md5_checksum = md5_hex
                existing_drive.sha256_checksum = sha256_hex
                existing_drive.drive_modified_time = candidate.modified_time
                existing_drive.drive_revision_id = candidate.revision_id
                existing_drive.file_size = candidate.file_size or len(raw_bytes)
                existing_drive.ingestion_status = "indexed"
                existing_drive.is_active = True
                existing_drive.verified_at = now
                existing_drive.last_error = None
                existing_drive.last_synced_at = now
                existing_drive.deleted_at = None

        chunk_rows: list[ChunkSourceRow] = []
        for sh_row in workbook.rows:
            if sh_row.record_date is None and sh_row.profit is None:
                continue
            chunk_rows.append(
                ChunkSourceRow(
                    record_date=sh_row.record_date or extracted.record_date,
                    profit=float(sh_row.profit if sh_row.profit is not None else extracted.profit),
                    source_file_id=candidate.source_id,
                    file_name=candidate.file_name,
                    source_type=source_type,
                    sheet_name=sh_row.sheet_name,
                    row_number=sh_row.row_number,
                    metric=sh_row.metric,
                    column_names=sh_row.column_names,
                    file_checksum=md5_hex,
                    drive_revision_id=candidate.revision_id,
                    extra_values=sh_row.values_by_column,
                )
            )
        if chunk_rows:
            changed_rows_by_file[candidate.source_id] = chunk_rows

        pending_logs.append(
            (
                candidate.source_id,
                candidate.file_name,
                "updated" if is_update else "added",
                "success",
                md5_hex,
                candidate.revision_id,
                f"Extracted {len(chunk_rows)} row(s) across {len(workbook.sheet_names)} sheet(s).",
            )
        )

    session.flush()

    # Soft-deactivate deleted files without losing audit history (requires complete listing or explicit Changes removal)
    if listing_complete and not fatal_api_error:
        for existing_row in list(existing_all):
            if not existing_row.is_active or existing_row.source_type != source_type:
                continue
            is_removed = (
                existing_row.drive_file_id in explicit_removed_ids
                if explicit_removed_ids is not None
                else existing_row.drive_file_id not in active_source_ids
            )
            if is_removed:
                existing_row.is_active = False
                existing_row.ingestion_status = "deleted"
                existing_row.deleted_at = now
                existing_row.last_synced_at = now
                deleted_source_file_ids.append(existing_row.drive_file_id)
                files_deleted += 1

                d_reg = drive_by_id.get(existing_row.drive_file_id)
                if d_reg is not None:
                    d_reg.is_active = False
                    d_reg.ingestion_status = "deleted"
                    d_reg.deleted_at = now
                    d_reg.last_synced_at = now

                pending_logs.append(
                    (
                        existing_row.drive_file_id,
                        existing_row.file_name,
                        "deleted",
                        "success",
                        existing_row.md5_checksum,
                        existing_row.drive_revision_id,
                        "Marked inactive/deleted after removal from Drive.",
                    )
                )
        session.flush()

    # Incremental per-file chunking & embedding ONLY for changed/deleted/renamed files
    chunks_reindexed = 0
    chunks_deactivated = 0
    if changed_rows_by_file or deleted_source_file_ids or renamed_files:
        pipeline_cfg, _ = get_active_pipeline_config(session, settings=cfg)
        try:
            chunk_stats = upsert_chunks_for_files(
                session,
                changed_rows_by_file=changed_rows_by_file,
                deleted_source_file_ids=deleted_source_file_ids,
                renamed_files=renamed_files,
                config=pipeline_cfg,
                settings=cfg,
            )
            chunks_reindexed = chunk_stats["chunks_added"]
            chunks_deactivated = chunk_stats["files_deactivated"]
        except Exception as exc:
            logger.warning("Incremental chunk indexing error (structured rows preserved): %s", exc)
            errors.append(
                SyncErrorDetail(
                    file_name="<chunk-index>",
                    source_id=folder_id or source_type,
                    reason=f"Incremental vector indexing warning: {exc}",
                )
            )
        bump_data_version(session)
        get_query_cache().clear()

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
        sync_mode=sync_mode,
        folder_id=folder_id,
        changes_page_token=new_changes_token,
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

    for fid, fname, action, log_status, md5_val, rev_val, detail in pending_logs:
        session.add(
            FileIngestionLog(
                sync_run_id=sync_run.id,
                drive_file_id=fid,
                file_name=fname,
                action=action,
                status=log_status,
                checksum_md5=md5_val,
                drive_revision_id=rev_val,
                detail=detail,
            )
        )
    session.flush()

    return SyncResponse(
        run_id=sync_run.id,
        source_type=source_type,
        sync_mode=sync_mode,
        folder_id=folder_id,
        changes_page_token=new_changes_token,
        status=run_status,
        listing_complete=sync_run.listing_complete,
        files_listed=len(candidates),
        files_added=files_added,
        files_updated=files_updated,
        files_unchanged=files_unchanged,
        files_deleted=files_deleted,
        files_failed=files_failed,
        chunks_reindexed=chunks_reindexed,
        chunks_deactivated=chunks_deactivated,
        errors=errors,
        completeness=completeness,
    )


def _to_drive_candidate(
    item: DriveFileMetadata,
    client: DriveClientProtocol,
) -> SyncCandidate:
    return SyncCandidate(
        source_id=item.file_id,
        file_name=item.name,
        mime_type=item.mime_type,
        modified_time=item.modified_time,
        md5_checksum=item.md5_checksum,
        revision_id=item.revision_id,
        file_size=item.size,
        fetch_bytes=lambda fid=item.file_id: client.download_file(fid),
    )


def sync_google_drive(
    drive_client: DriveClientProtocol | None = None,
    settings: Settings | None = None,
    *,
    use_changes_api: bool = True,
    force_full_sync: bool = False,
) -> SyncResponse:
    """Sync Excel files from Google Drive using Changes API delta when available, or full listing."""
    cfg = settings or get_settings()
    client = drive_client or GoogleDriveClient(cfg)

    with db_transaction() as session:
        folder_id = resolve_effective_drive_folder(session, cfg)
        if not folder_id:
            raise DriveConfigurationError(
                "Google Drive folder ID is not configured. Set GOOGLE_DRIVE_FOLDER_ID or configure it in the UI."
            )

        token_key = f"{DRIVE_CHANGES_TOKEN_PREFIX}{folder_id}"
        stored_token = get_app_setting(session, token_key)
        supports_changes = callable(getattr(client, "list_changes", None)) and callable(
            getattr(client, "get_changes_start_page_token", None)
        )

        # Fast incremental path via Google Drive Changes API when a valid page token exists
        if use_changes_api and not force_full_sync and stored_token and supports_changes:
            changes_res = client.list_changes(stored_token, folder_id=folder_id)  # type: ignore[attr-defined]
            if changes_res.complete:
                changed_candidates: list[SyncCandidate] = []
                removed_ids: set[str] = set()
                for ch in changes_res.changes:
                    if ch.removed or ch.file_meta is None:
                        removed_ids.add(ch.file_id)
                    elif is_excel_drive_file(ch.file_meta):
                        changed_candidates.append(_to_drive_candidate(ch.file_meta, client))

                next_token = changes_res.new_start_page_token or stored_token
                resp = _synchronize_candidates(
                    session,
                    source_type="google_drive",
                    folder_id=folder_id,
                    candidates=changed_candidates,
                    listing_complete=True,
                    listing_error=None,
                    expected_year=cfg.expected_year,
                    allowed_years=cfg.allowed_years,
                    use_allowed_years=True,
                    sync_mode="changes_api",
                    explicit_removed_ids=removed_ids,
                    new_changes_token=next_token,
                    settings=cfg,
                )
                if next_token:
                    set_app_setting(session, token_key, next_token)
                return resp
            logger.info("Changes API sync fell back to full folder listing: %s", changes_res.error)

        # Full folder listing path (initial sync, forced full sync, or fallback)
        captured_start_token: str | None = None
        if supports_changes:
            try:
                captured_start_token = client.get_changes_start_page_token()  # type: ignore[attr-defined]
            except Exception as exc:
                logger.warning("Could not obtain Drive Changes startPageToken: %s", exc)

        list_result = client.list_folder_files(folder_id)
        candidates = [_to_drive_candidate(item, client) for item in list_result.files]

        resp = _synchronize_candidates(
            session,
            source_type="google_drive",
            folder_id=folder_id,
            candidates=candidates,
            listing_complete=list_result.listing_complete,
            listing_error=list_result.error,
            expected_year=cfg.expected_year,
            allowed_years=cfg.allowed_years,
            use_allowed_years=True,
            sync_mode="full_listing",
            new_changes_token=captured_start_token if list_result.listing_complete else None,
            settings=cfg,
        )
        if list_result.listing_complete and captured_start_token and resp.status in {"completed", "partial"}:
            set_app_setting(session, token_key, captured_start_token)
        return resp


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
            sync_mode="local_directory",
            settings=cfg,
        )

"""Verified local-to-Google-Drive migration service with duplicate prevention and safe cleanup."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.models import DailyProfit, DriveFile, FileIngestionLog, SyncRun
from app.database.repository import bump_data_version, set_app_setting
from app.database.session import db_transaction
from app.ingestion.drive_client import (
    DriveClientProtocol,
    DriveConfigurationError,
    DriveFileMetadata,
    GoogleDriveClient,
)
from app.ingestion.excel_processor import ExcelValidationError, parse_excel_bytes
from app.ingestion.sync_service import (
    DRIVE_FOLDER_SETTING_KEY,
    resolve_effective_drive_folder,
)

logger = logging.getLogger("excelrag.migration")

SUPPORTED_EXCEL_SUFFIXES = {".xlsx", ".xls", ".xlsm"}


class MigrationFileResult(BaseModel):
    file_name: str
    status: str  # uploaded_verified | skipped_duplicate | failed
    drive_file_id: str | None = None
    md5_checksum: str | None = None
    sha256_checksum: str | None = None
    drive_revision_id: str | None = None
    record_date: str | None = None
    local_deleted: bool = False
    detail: str


class MigrationResponse(BaseModel):
    run_id: int
    folder_id: str
    folder_name: str | None = None
    local_files_scanned: int
    uploaded_verified: int
    skipped_duplicates: int
    failed_count: int
    local_files_deleted: int
    delete_local_after_verify: bool
    results: list[MigrationFileResult]


class LocalCleanupResponse(BaseModel):
    local_files_scanned: int
    deleted_count: int
    skipped_unverified_count: int
    deleted_files: list[str]
    skipped_files: list[str]


def _compute_checksums(data: bytes) -> tuple[str, str]:
    return hashlib.md5(data).hexdigest(), hashlib.sha256(data).hexdigest()


def _infer_mime_type(file_name: str) -> str:
    lower_name = file_name.lower()
    if lower_name.endswith(".xls"):
        return "application/vnd.ms-excel"
    if lower_name.endswith(".xlsm"):
        return "application/vnd.ms-excel.sheet.macroEnabled.12"
    return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _upsert_drive_and_profit_records(
    session: Session,
    *,
    folder_id: str,
    meta: DriveFileMetadata,
    md5_hex: str,
    sha256_hex: str,
    extracted_date,
    extracted_profit,
    local_path: Path,
    local_deleted: bool,
    now: datetime,
) -> None:
    drive_row = session.scalar(
        select(DriveFile).where(DriveFile.drive_file_id == meta.file_id)
    )
    if drive_row is None:
        drive_row = DriveFile(
            drive_file_id=meta.file_id,
            folder_id=folder_id,
            file_name=meta.name,
            mime_type=meta.mime_type or _infer_mime_type(meta.name),
            md5_checksum=md5_hex,
            sha256_checksum=sha256_hex,
            drive_modified_time=meta.modified_time,
            drive_revision_id=meta.revision_id,
            file_size=meta.size,
            ingestion_status="indexed",
            is_active=True,
            local_source_path=str(local_path),
            local_deleted=local_deleted,
            verified_at=now,
            last_error=None,
            last_synced_at=now,
            deleted_at=None,
        )
        session.add(drive_row)
    else:
        drive_row.folder_id = folder_id
        drive_row.file_name = meta.name
        drive_row.mime_type = meta.mime_type or drive_row.mime_type or _infer_mime_type(meta.name)
        drive_row.md5_checksum = md5_hex
        drive_row.sha256_checksum = sha256_hex
        drive_row.drive_modified_time = meta.modified_time
        drive_row.drive_revision_id = meta.revision_id
        drive_row.file_size = meta.size
        drive_row.ingestion_status = "indexed"
        drive_row.is_active = True
        drive_row.local_source_path = str(local_path)
        drive_row.local_deleted = drive_row.local_deleted or local_deleted
        drive_row.verified_at = now
        drive_row.last_error = None
        drive_row.last_synced_at = now
        drive_row.deleted_at = None

    # Upsert DailyProfit without creating duplicate date rows
    profit_by_file = session.scalar(
        select(DailyProfit).where(DailyProfit.drive_file_id == meta.file_id)
    )
    profit_by_date = session.scalar(
        select(DailyProfit).where(DailyProfit.date == extracted_date)
    )
    target_profit = profit_by_file or profit_by_date
    if target_profit is None:
        session.add(
            DailyProfit(
                date=extracted_date,
                profit=extracted_profit,
                drive_file_id=meta.file_id,
                file_name=meta.name,
                source_type="google_drive",
                drive_modified_time=meta.modified_time,
                mime_type=meta.mime_type or _infer_mime_type(meta.name),
                md5_checksum=md5_hex,
                sha256_checksum=sha256_hex,
                drive_revision_id=meta.revision_id,
                ingestion_status="indexed",
                is_active=True,
                deleted_at=None,
                last_synced_at=now,
            )
        )
    else:
        target_profit.date = extracted_date
        target_profit.profit = extracted_profit
        target_profit.drive_file_id = meta.file_id
        target_profit.file_name = meta.name
        target_profit.source_type = "google_drive"
        target_profit.drive_modified_time = meta.modified_time
        target_profit.mime_type = meta.mime_type or _infer_mime_type(meta.name)
        target_profit.md5_checksum = md5_hex
        target_profit.sha256_checksum = sha256_hex
        target_profit.drive_revision_id = meta.revision_id
        target_profit.ingestion_status = "indexed"
        target_profit.is_active = True
        target_profit.deleted_at = None
        target_profit.last_synced_at = now


def migrate_local_excels_to_drive(
    *,
    drive_client: DriveClientProtocol | None = None,
    settings: Settings | None = None,
    directory: Path | str | None = None,
    folder_id: str | None = None,
    create_folder_if_missing: bool = False,
    folder_name: str = "ExcelRAG Source Files",
    delete_local_after_verify: bool = False,
) -> MigrationResponse:
    """Upload local Excel files to Google Drive, verify round-trip checksums & DB registration."""
    cfg = settings or get_settings()
    client = drive_client or GoogleDriveClient(cfg)
    target_dir = Path(directory) if directory is not None else cfg.resolved_local_excel_dir
    if not target_dir.exists() or not target_dir.is_dir():
        raise FileNotFoundError(f"Local Excel directory does not exist: {target_dir}")

    started_at = datetime.now(timezone.utc)

    with db_transaction() as session:
        resolved_folder = (folder_id or resolve_effective_drive_folder(session, cfg) or "").strip()
        resolved_folder_name: str | None = None
        if not resolved_folder:
            if not create_folder_if_missing:
                raise DriveConfigurationError(
                    "Google Drive folder ID is not configured. Create or save a dedicated Drive folder first."
                )
            resolved_folder, resolved_folder_name = client.ensure_folder(folder_name)
            set_app_setting(session, DRIVE_FOLDER_SETTING_KEY, resolved_folder)
        else:
            status_obj = client.check_connection(resolved_folder)
            if not status_obj.connected:
                raise DriveConfigurationError(status_obj.detail)
            resolved_folder_name = status_obj.folder_name

        # List existing Drive files once for duplicate detection
        listing = client.list_folder_files(resolved_folder)
        if not listing.listing_complete:
            raise DriveConfigurationError(
                f"Failed to list Drive folder before migration: {listing.error}"
            )

        drive_by_md5: dict[str, DriveFileMetadata] = {
            f.md5_checksum: f for f in listing.files if f.md5_checksum
        }
        drive_by_name: dict[str, DriveFileMetadata] = {f.name: f for f in listing.files}

        local_files = sorted(
            p
            for p in target_dir.iterdir()
            if p.is_file()
            and not p.name.startswith("~$")
            and p.suffix.lower() in SUPPORTED_EXCEL_SUFFIXES
        )

        uploaded_verified = 0
        skipped_duplicates = 0
        failed_count = 0
        local_deleted_count = 0
        results: list[MigrationFileResult] = []
        changed_any = False

        sync_run = SyncRun(
            source_type="google_drive",
            sync_mode="migration",
            folder_id=resolved_folder,
            status="running",
            listing_complete=True,
            files_listed=len(local_files),
            started_at=started_at,
        )
        session.add(sync_run)
        session.flush()

        for path in local_files:
            now = datetime.now(timezone.utc)
            raw_bytes = path.read_bytes()
            local_md5, local_sha256 = _compute_checksums(raw_bytes)

            try:
                local_extracted = parse_excel_bytes(
                    content=raw_bytes,
                    file_name=path.name,
                    source_id=str(path),
                    expected_year=None,
                    allowed_years=cfg.allowed_years,
                )
            except ExcelValidationError as exc:
                failed_count += 1
                results.append(
                    MigrationFileResult(
                        file_name=path.name,
                        status="failed",
                        md5_checksum=local_md5,
                        sha256_checksum=local_sha256,
                        detail=f"Local Excel validation failed: {exc}",
                    )
                )
                session.add(
                    FileIngestionLog(
                        sync_run_id=sync_run.id,
                        drive_file_id=f"local:{path.name}",
                        file_name=path.name,
                        action="failed",
                        status="failed",
                        checksum_md5=local_md5,
                        detail=str(exc),
                    )
                )
                continue

            existing_same_md5 = drive_by_md5.get(local_md5)
            existing_same_name = drive_by_name.get(path.name)

            if existing_same_name is not None and (
                existing_same_md5 is None
                or existing_same_md5.file_id != existing_same_name.file_id
            ):
                # Same filename in Drive with different content -> do not overwrite or delete local
                failed_count += 1
                msg = (
                    f"Filename conflict: '{path.name}' already exists in Drive "
                    f"(id={existing_same_name.file_id}) with a different checksum."
                )
                results.append(
                    MigrationFileResult(
                        file_name=path.name,
                        status="failed",
                        drive_file_id=existing_same_name.file_id,
                        md5_checksum=local_md5,
                        sha256_checksum=local_sha256,
                        detail=msg,
                    )
                )
                session.add(
                    FileIngestionLog(
                        sync_run_id=sync_run.id,
                        drive_file_id=existing_same_name.file_id,
                        file_name=path.name,
                        action="failed",
                        status="failed",
                        checksum_md5=local_md5,
                        detail=msg,
                    )
                )
                continue

            if existing_same_md5 is not None:
                # Duplicate content already in Drive -> verify download & DB registration without re-uploading
                try:
                    dl_bytes = client.download_file(existing_same_md5.file_id)
                    dl_md5, dl_sha256 = _compute_checksums(dl_bytes)
                    if dl_sha256 != local_sha256 or dl_md5 != local_md5:
                        raise RuntimeError("Drive checksum mismatch on existing file verification.")
                    dl_extracted = parse_excel_bytes(
                        content=dl_bytes,
                        file_name=existing_same_md5.name,
                        source_id=existing_same_md5.file_id,
                        mime_type=existing_same_md5.mime_type,
                        expected_year=None,
                        allowed_years=cfg.allowed_years,
                    )
                    deleted_flag = False
                    _upsert_drive_and_profit_records(
                        session,
                        folder_id=resolved_folder,
                        meta=existing_same_md5,
                        md5_hex=local_md5,
                        sha256_hex=local_sha256,
                        extracted_date=dl_extracted.record_date,
                        extracted_profit=dl_extracted.profit,
                        local_path=path,
                        local_deleted=False,
                        now=now,
                    )
                    session.flush()
                    if delete_local_after_verify and path.exists():
                        path.unlink()
                        deleted_flag = True
                        local_deleted_count += 1
                        row_df = session.scalar(
                            select(DriveFile).where(
                                DriveFile.drive_file_id == existing_same_md5.file_id
                            )
                        )
                        if row_df is not None:
                            row_df.local_deleted = True

                    skipped_duplicates += 1
                    changed_any = True
                    session.add(
                        FileIngestionLog(
                            sync_run_id=sync_run.id,
                            drive_file_id=existing_same_md5.file_id,
                            file_name=existing_same_md5.name,
                            action="verified",
                            status="skipped",
                            checksum_md5=local_md5,
                            drive_revision_id=existing_same_md5.revision_id,
                            detail="Duplicate content already in Drive; verified & registered in PostgreSQL.",
                        )
                    )
                    results.append(
                        MigrationFileResult(
                            file_name=path.name,
                            status="skipped_duplicate",
                            drive_file_id=existing_same_md5.file_id,
                            md5_checksum=local_md5,
                            sha256_checksum=local_sha256,
                            drive_revision_id=existing_same_md5.revision_id,
                            record_date=dl_extracted.record_date.isoformat(),
                            local_deleted=deleted_flag,
                            detail="Already in Drive (matching MD5); verified and registered.",
                        )
                    )
                except Exception as exc:
                    failed_count += 1
                    results.append(
                        MigrationFileResult(
                            file_name=path.name,
                            status="failed",
                            drive_file_id=existing_same_md5.file_id,
                            md5_checksum=local_md5,
                            sha256_checksum=local_sha256,
                            detail=f"Duplicate verification failed: {exc}",
                        )
                    )
                continue

            # Upload new file to Drive, download back, verify checksum & workbook, then register
            try:
                mime_type = _infer_mime_type(path.name)
                uploaded_meta = client.upload_file(
                    resolved_folder,
                    path.name,
                    raw_bytes,
                    mime_type=mime_type,
                )
                if uploaded_meta.md5_checksum and uploaded_meta.md5_checksum != local_md5:
                    raise RuntimeError(
                        f"Drive reported MD5 {uploaded_meta.md5_checksum} != local {local_md5}."
                    )

                dl_bytes = client.download_file(uploaded_meta.file_id)
                dl_md5, dl_sha256 = _compute_checksums(dl_bytes)
                if dl_sha256 != local_sha256 or dl_md5 != local_md5:
                    raise RuntimeError(
                        "Downloaded verification bytes do not match uploaded local checksum."
                    )

                dl_extracted = parse_excel_bytes(
                    content=dl_bytes,
                    file_name=uploaded_meta.name,
                    source_id=uploaded_meta.file_id,
                    mime_type=uploaded_meta.mime_type,
                    expected_year=None,
                    allowed_years=cfg.allowed_years,
                )
                if (
                    dl_extracted.record_date != local_extracted.record_date
                    or dl_extracted.profit != local_extracted.profit
                ):
                    raise RuntimeError("Downloaded workbook content differs from local source.")

                _upsert_drive_and_profit_records(
                    session,
                    folder_id=resolved_folder,
                    meta=uploaded_meta,
                    md5_hex=local_md5,
                    sha256_hex=local_sha256,
                    extracted_date=dl_extracted.record_date,
                    extracted_profit=dl_extracted.profit,
                    local_path=path,
                    local_deleted=False,
                    now=now,
                )
                session.flush()

                deleted_flag = False
                if delete_local_after_verify and path.exists():
                    path.unlink()
                    deleted_flag = True
                    local_deleted_count += 1
                    row_df = session.scalar(
                        select(DriveFile).where(
                            DriveFile.drive_file_id == uploaded_meta.file_id
                        )
                    )
                    if row_df is not None:
                        row_df.local_deleted = True

                drive_by_md5[local_md5] = uploaded_meta
                drive_by_name[uploaded_meta.name] = uploaded_meta
                uploaded_verified += 1
                changed_any = True

                session.add(
                    FileIngestionLog(
                        sync_run_id=sync_run.id,
                        drive_file_id=uploaded_meta.file_id,
                        file_name=uploaded_meta.name,
                        action="uploaded",
                        status="success",
                        checksum_md5=local_md5,
                        drive_revision_id=uploaded_meta.revision_id,
                        detail="Uploaded to Drive, download-verified, and registered in PostgreSQL.",
                    )
                )
                results.append(
                    MigrationFileResult(
                        file_name=path.name,
                        status="uploaded_verified",
                        drive_file_id=uploaded_meta.file_id,
                        md5_checksum=local_md5,
                        sha256_checksum=local_sha256,
                        drive_revision_id=uploaded_meta.revision_id,
                        record_date=dl_extracted.record_date.isoformat(),
                        local_deleted=deleted_flag,
                        detail="Uploaded, download-verified, and registered in PostgreSQL.",
                    )
                )
            except Exception as exc:
                failed_count += 1
                logger.warning("Migration failed for %s: %s", path.name, exc)
                session.add(
                    FileIngestionLog(
                        sync_run_id=sync_run.id,
                        drive_file_id=f"pending:{path.name}",
                        file_name=path.name,
                        action="failed",
                        status="failed",
                        checksum_md5=local_md5,
                        detail=str(exc),
                    )
                )
                results.append(
                    MigrationFileResult(
                        file_name=path.name,
                        status="failed",
                        md5_checksum=local_md5,
                        sha256_checksum=local_sha256,
                        detail=str(exc),
                    )
                )

        if changed_any:
            bump_data_version(session)

        sync_run.files_added = uploaded_verified
        sync_run.files_unchanged = skipped_duplicates
        sync_run.files_failed = failed_count
        sync_run.status = "completed" if failed_count == 0 else (
            "partial" if (uploaded_verified + skipped_duplicates) > 0 else "failed"
        )
        sync_run.completed_at = datetime.now(timezone.utc)
        session.flush()

        return MigrationResponse(
            run_id=sync_run.id,
            folder_id=resolved_folder,
            folder_name=resolved_folder_name,
            local_files_scanned=len(local_files),
            uploaded_verified=uploaded_verified,
            skipped_duplicates=skipped_duplicates,
            failed_count=failed_count,
            local_files_deleted=local_deleted_count,
            delete_local_after_verify=delete_local_after_verify,
            results=results,
        )


def cleanup_verified_local_files(
    *,
    settings: Settings | None = None,
    directory: Path | str | None = None,
) -> LocalCleanupResponse:
    """Delete ONLY local Excel files already verified in Google Drive & PostgreSQL."""
    cfg = settings or get_settings()
    target_dir = Path(directory) if directory is not None else cfg.resolved_local_excel_dir
    if not target_dir.exists() or not target_dir.is_dir():
        return LocalCleanupResponse(
            local_files_scanned=0,
            deleted_count=0,
            skipped_unverified_count=0,
            deleted_files=[],
            skipped_files=[],
        )

    local_files = sorted(
        p
        for p in target_dir.iterdir()
        if p.is_file()
        and not p.name.startswith("~$")
        and p.suffix.lower() in SUPPORTED_EXCEL_SUFFIXES
    )

    deleted_files: list[str] = []
    skipped_files: list[str] = []

    with db_transaction() as session:
        for path in local_files:
            raw_bytes = path.read_bytes()
            _, local_sha256 = _compute_checksums(raw_bytes)

            drive_row = session.scalar(
                select(DriveFile)
                .where(DriveFile.is_active.is_(True))
                .where(DriveFile.ingestion_status == "indexed")
                .where(DriveFile.verified_at.is_not(None))
                .where(DriveFile.sha256_checksum == local_sha256)
                .limit(1)
            )
            if drive_row is None:
                skipped_files.append(path.name)
                continue

            profit_row = session.scalar(
                select(DailyProfit)
                .where(DailyProfit.drive_file_id == drive_row.drive_file_id)
                .where(DailyProfit.is_active.is_(True))
                .limit(1)
            )
            if profit_row is None:
                skipped_files.append(path.name)
                continue

            path.unlink()
            drive_row.local_deleted = True
            deleted_files.append(path.name)
            session.add(
                FileIngestionLog(
                    drive_file_id=drive_row.drive_file_id,
                    file_name=path.name,
                    action="local_deleted",
                    status="success",
                    checksum_md5=drive_row.md5_checksum,
                    drive_revision_id=drive_row.drive_revision_id,
                    detail="Local copy removed after verified Drive upload and PostgreSQL registration.",
                )
            )

    return LocalCleanupResponse(
        local_files_scanned=len(local_files),
        deleted_count=len(deleted_files),
        skipped_unverified_count=len(skipped_files),
        deleted_files=deleted_files,
        skipped_files=skipped_files,
    )

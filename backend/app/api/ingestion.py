"""FastAPI endpoints for Google Drive OAuth, configuration, sync, and ingestion status."""

from __future__ import annotations

from datetime import datetime
from urllib.parse import quote_plus

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import build_google_oauth_config, get_settings
from app.database.models import DriveFile, FileIngestionLog
from app.database.repository import (
    get_dataset_completeness,
    get_latest_sync_run,
    set_app_setting,
)
from app.database.session import db_transaction, get_db
from app.ingestion.drive_auth import (
    DriveConfigurationError,
    OAuthDriveAuthProvider,
    OAuthFlowError,
    OAuthStateError,
)
from app.ingestion.drive_client import (
    DriveAPIError,
    DriveClientProtocol,
    DrivePermissionError,
    DriveStatus,
    GoogleDriveClient,
)
from app.ingestion.excel_generator import generate_daily_profit_excels
from app.ingestion.excel_processor import DatasetCompleteness
from app.ingestion.migration_service import (
    LocalCleanupResponse,
    MigrationResponse,
    cleanup_verified_local_files,
    migrate_local_excels_to_drive,
)
from app.ingestion.sync_service import (
    DRIVE_FOLDER_SETTING_KEY,
    SyncResponse,
    resolve_effective_drive_folder,
    sync_google_drive,
    sync_local_directory,
)

router = APIRouter(tags=["Ingestion & Google Drive"])


def get_oauth_provider() -> OAuthDriveAuthProvider:
    """FastAPI dependency returning OAuthDriveAuthProvider (overridable in tests)."""
    return OAuthDriveAuthProvider(get_settings())


def get_drive_client() -> DriveClientProtocol:
    """FastAPI dependency returning GoogleDriveClient (overridable in tests)."""
    return GoogleDriveClient(get_settings())


class DriveFolderConfigRequest(BaseModel):
    folder_id: str = Field(..., min_length=1, max_length=255)


class CreateDriveFolderRequest(BaseModel):
    folder_name: str = Field(default="ExcelRAG Source Files", min_length=1, max_length=255)
    parent_id: str | None = Field(default=None, max_length=255)
    save_as_active: bool = True


class MigrateLocalRequest(BaseModel):
    folder_id: str | None = Field(default=None, max_length=255)
    create_folder_if_missing: bool = False
    folder_name: str = Field(default="ExcelRAG Source Files", min_length=1, max_length=255)
    delete_local_after_verify: bool = False


class CleanupLocalRequest(BaseModel):
    confirm: bool = False


class DriveFileRegistryItem(BaseModel):
    id: int
    drive_file_id: str
    folder_id: str | None = None
    file_name: str
    mime_type: str | None = None
    md5_checksum: str | None = None
    sha256_checksum: str | None = None
    drive_modified_time: datetime | None = None
    drive_revision_id: str | None = None
    file_size: int | None = None
    ingestion_status: str
    is_active: bool
    local_deleted: bool
    verified_at: datetime | None = None
    last_error: str | None = None
    last_synced_at: datetime


class FileIngestionLogItem(BaseModel):
    id: int
    sync_run_id: int | None = None
    drive_file_id: str
    file_name: str
    action: str
    status: str
    checksum_md5: str | None = None
    drive_revision_id: str | None = None
    detail: str | None = None
    created_at: datetime


class DriveFilesListResponse(BaseModel):
    total_registered: int
    indexed_count: int
    failed_count: int
    deleted_count: int
    local_files_remaining: int
    files: list[DriveFileRegistryItem]


class OAuthLoginResponse(BaseModel):
    authorization_url: str
    state: str


class OAuthCallbackResponse(BaseModel):
    status: str
    connected_account: str | None = None
    detail: str


class OAuthDisconnectResponse(BaseModel):
    disconnected: bool
    detail: str


class SyncRunSummary(BaseModel):
    id: int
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
    error_summary: str | None
    started_at: datetime
    completed_at: datetime | None


class IngestionStatusResponse(BaseModel):
    latest_run: SyncRunSummary | None
    completeness: DatasetCompleteness


class SampleGenerationResponse(BaseModel):
    files_created: int
    output_dir: str
    year: int
    expected_total_profit: str


@router.get("/api/drive/oauth/login", response_model=OAuthLoginResponse)
def drive_oauth_login(
    redirect: bool = Query(default=True),
    provider: OAuthDriveAuthProvider = Depends(get_oauth_provider),
):
    """Initiate Google OAuth 2.0 Authorization Code Flow using centralized canonical scopes."""
    settings = get_settings()
    if settings.google_auth_mode != "oauth":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"OAuth login requires GOOGLE_AUTH_MODE=oauth (currently '{settings.google_auth_mode}')."
            ),
        )

    try:
        auth_url, state = provider.build_authorization_url()
    except DriveConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if redirect:
        return RedirectResponse(url=auth_url, status_code=status.HTTP_302_FOUND)
    return OAuthLoginResponse(authorization_url=auth_url, state=state)


@router.get("/api/drive/oauth/callback", response_model=OAuthCallbackResponse)
def drive_oauth_callback(
    request: Request,
    code: str | None = Query(default=None),
    state: str | None = Query(default=None),
    error: str | None = Query(default=None),
    provider: OAuthDriveAuthProvider = Depends(get_oauth_provider),
):
    """Handle Google OAuth callback, validate CSRF state, and persist backend tokens."""
    settings = get_settings()
    try:
        frontend_base = build_google_oauth_config(settings).frontend_url
    except ValueError:
        frontend_base = settings.frontend_url.rstrip("/")
    wants_html = "text/html" in request.headers.get("accept", "").lower()

    def _error_response(message: str):
        if wants_html:
            return RedirectResponse(
                url=f"{frontend_base}/?oauth=error&message={quote_plus(message)}",
                status_code=status.HTTP_302_FOUND,
            )
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=message)

    if error:
        if error.strip().lower() == "access_denied":
            return _error_response(
                "Google Drive authorization was cancelled or denied by the user (access_denied)."
            )
        return _error_response(f"Google OAuth authorization denied: {error}")

    if not code or not code.strip():
        return _error_response("Missing authorization code from Google OAuth callback.")

    if not state or not state.strip():
        return _error_response("Missing OAuth state parameter.")

    try:
        provider.exchange_code(code=code.strip(), state=state.strip())
    except (OAuthStateError, OAuthFlowError, DriveConfigurationError) as exc:
        return _error_response(str(exc))

    connected_account: str | None = None
    try:
        client = GoogleDriveClient(settings, auth_provider=provider)
        service = client._build_service()
        connected_account = client._fetch_connected_account(service)
    except Exception:
        connected_account = None

    if wants_html:
        account_param = (
            f"&account={quote_plus(connected_account)}" if connected_account else ""
        )
        return RedirectResponse(
            url=f"{frontend_base}/?oauth=connected{account_param}",
            status_code=status.HTTP_302_FOUND,
        )

    return OAuthCallbackResponse(
        status="connected",
        connected_account=connected_account,
        detail="Google Drive OAuth authorization succeeded.",
    )


@router.post("/api/drive/oauth/disconnect", response_model=OAuthDisconnectResponse)
def drive_oauth_disconnect(
    provider: OAuthDriveAuthProvider = Depends(get_oauth_provider),
) -> OAuthDisconnectResponse:
    """Remove stored OAuth credentials from the backend."""
    removed = provider.disconnect()
    return OAuthDisconnectResponse(
        disconnected=removed,
        detail=(
            "Google Drive OAuth token removed from backend."
            if removed
            else "No stored OAuth token was found."
        ),
    )


@router.get("/api/drive/status", response_model=DriveStatus)
def get_drive_status(
    db: Session = Depends(get_db),
    client: DriveClientProtocol = Depends(get_drive_client),
) -> DriveStatus:
    """Return real Google Drive credential and folder connectivity status."""
    settings = get_settings()
    folder_id = resolve_effective_drive_folder(db, settings)
    return client.check_connection(folder_id)


@router.put("/api/drive/config", response_model=DriveStatus)
def configure_drive_folder(
    payload: DriveFolderConfigRequest,
    client: DriveClientProtocol = Depends(get_drive_client),
) -> DriveStatus:
    """Save the target Google Drive folder ID on the backend and verify connection."""
    cleaned = payload.folder_id.strip()
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="folder_id cannot be blank.",
        )

    with db_transaction() as session:
        set_app_setting(session, DRIVE_FOLDER_SETTING_KEY, cleaned)

    return client.check_connection(cleaned)


@router.post("/api/drive/folder/create", response_model=DriveStatus)
def create_drive_folder(
    payload: CreateDriveFolderRequest,
    client: DriveClientProtocol = Depends(get_drive_client),
) -> DriveStatus:
    """Find or create a dedicated Google Drive folder and optionally save it as active."""
    try:
        folder_id, _ = client.ensure_folder(
            payload.folder_name, parent_id=payload.parent_id
        )
    except DriveConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DrivePermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except DriveAPIError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    if payload.save_as_active:
        with db_transaction() as session:
            set_app_setting(session, DRIVE_FOLDER_SETTING_KEY, folder_id)

    return client.check_connection(folder_id)


@router.post("/api/drive/migrate-local", response_model=MigrationResponse)
def migrate_local_files_to_drive(
    payload: MigrateLocalRequest | None = None,
    client: DriveClientProtocol = Depends(get_drive_client),
) -> MigrationResponse:
    """Migrate local Excel files to Google Drive with download checksum verification."""
    req = payload or MigrateLocalRequest()
    try:
        return migrate_local_excels_to_drive(
            drive_client=client,
            folder_id=req.folder_id,
            create_folder_if_missing=req.create_folder_if_missing,
            folder_name=req.folder_name,
            delete_local_after_verify=req.delete_local_after_verify,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DriveConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DrivePermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except DriveAPIError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.post("/api/drive/cleanup-local", response_model=LocalCleanupResponse)
def cleanup_local_verified_files(payload: CleanupLocalRequest) -> LocalCleanupResponse:
    """Delete local Excel files ONLY after explicit confirmation and Drive/DB verification."""
    if not payload.confirm:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Explicit confirmation (confirm=true) is required before deleting local Excel files.",
        )
    return cleanup_verified_local_files()


@router.get("/api/drive/files", response_model=DriveFilesListResponse)
def list_registered_drive_files(
    include_deleted: bool = Query(default=True),
    limit: int = Query(default=500, ge=1, le=2000),
    db: Session = Depends(get_db),
) -> DriveFilesListResponse:
    """Return registered Google Drive Excel files and per-file ingestion status."""
    stmt = select(DriveFile)
    if not include_deleted:
        stmt = stmt.where(DriveFile.is_active.is_(True))
    rows = list(
        db.scalars(stmt.order_by(DriveFile.file_name.asc()).limit(limit)).all()
    )

    settings = get_settings()
    local_dir = settings.resolved_local_excel_dir
    local_remaining = 0
    if local_dir.exists() and local_dir.is_dir():
        local_remaining = sum(
            1
            for p in local_dir.iterdir()
            if p.is_file()
            and not p.name.startswith("~$")
            and p.suffix.lower() in {".xlsx", ".xls", ".xlsm"}
        )

    return DriveFilesListResponse(
        total_registered=len(rows),
        indexed_count=sum(1 for r in rows if r.ingestion_status == "indexed" and r.is_active),
        failed_count=sum(1 for r in rows if r.ingestion_status == "failed"),
        deleted_count=sum(1 for r in rows if not r.is_active or r.ingestion_status == "deleted"),
        local_files_remaining=local_remaining,
        files=[
            DriveFileRegistryItem(
                id=r.id,
                drive_file_id=r.drive_file_id,
                folder_id=r.folder_id,
                file_name=r.file_name,
                mime_type=r.mime_type,
                md5_checksum=r.md5_checksum,
                sha256_checksum=r.sha256_checksum,
                drive_modified_time=r.drive_modified_time,
                drive_revision_id=r.drive_revision_id,
                file_size=r.file_size,
                ingestion_status=r.ingestion_status,
                is_active=r.is_active,
                local_deleted=r.local_deleted,
                verified_at=r.verified_at,
                last_error=r.last_error,
                last_synced_at=r.last_synced_at,
            )
            for r in rows
        ],
    )


@router.get("/api/ingestion/logs", response_model=list[FileIngestionLogItem])
def get_file_ingestion_logs(
    limit: int = Query(default=100, ge=1, le=500),
    action: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    db: Session = Depends(get_db),
) -> list[FileIngestionLogItem]:
    """Return per-file ingestion, verification, rename, delete, and failure audit logs."""
    stmt = select(FileIngestionLog)
    if action:
        stmt = stmt.where(FileIngestionLog.action == action.strip())
    if status_filter:
        stmt = stmt.where(FileIngestionLog.status == status_filter.strip())
    rows = list(
        db.scalars(stmt.order_by(FileIngestionLog.id.desc()).limit(limit)).all()
    )
    return [
        FileIngestionLogItem(
            id=r.id,
            sync_run_id=r.sync_run_id,
            drive_file_id=r.drive_file_id,
            file_name=r.file_name,
            action=r.action,
            status=r.status,
            checksum_md5=r.checksum_md5,
            drive_revision_id=r.drive_revision_id,
            detail=r.detail,
            created_at=r.created_at,
        )
        for r in rows
    ]


@router.post("/api/drive/sync", response_model=SyncResponse)
def trigger_drive_sync(
    force_full: bool = Query(default=False),
    client: DriveClientProtocol = Depends(get_drive_client),
) -> SyncResponse:
    """Synchronize Excel files from Google Drive into PostgreSQL (Changes API + full fallback)."""
    try:
        return sync_google_drive(drive_client=client, force_full_sync=force_full)
    except DriveConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DrivePermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except DriveAPIError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.post("/api/drive/retry-failed", response_model=SyncResponse)
def retry_failed_drive_files(
    client: DriveClientProtocol = Depends(get_drive_client),
) -> SyncResponse:
    """Re-run Drive folder sync to recover previously failed files without reprocessing unchanged ones."""
    try:
        return sync_google_drive(drive_client=client, force_full_sync=True)
    except DriveConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DrivePermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except DriveAPIError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.post("/api/ingestion/generate-sample", response_model=SampleGenerationResponse)
def generate_sample_files() -> SampleGenerationResponse:
    """Generate 365 individual 2026 daily profit .xlsx files in LOCAL_EXCEL_DIR."""
    settings = get_settings()
    result = generate_daily_profit_excels(
        output_dir=settings.resolved_local_excel_dir,
        year=settings.expected_year,
    )
    return SampleGenerationResponse(
        files_created=result.files_created,
        output_dir=str(result.output_dir),
        year=result.year,
        expected_total_profit=str(result.expected_total_profit),
    )


@router.post("/api/ingestion/sync-local", response_model=SyncResponse)
def trigger_local_sync() -> SyncResponse:
    """Synchronize Excel files from LOCAL_EXCEL_DIR into PostgreSQL."""
    try:
        return sync_local_directory()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/api/ingestion/status", response_model=IngestionStatusResponse)
def get_ingestion_status(db: Session = Depends(get_db)) -> IngestionStatusResponse:
    """Return the latest sync run summary and standardized 2026 dataset completeness."""
    settings = get_settings()
    latest = get_latest_sync_run(db)
    completeness = get_dataset_completeness(db, expected_year=settings.expected_year)

    latest_summary = (
        SyncRunSummary(
            id=latest.id,
            source_type=latest.source_type,
            folder_id=latest.folder_id,
            status=latest.status,
            listing_complete=latest.listing_complete,
            files_listed=latest.files_listed,
            files_added=latest.files_added,
            files_updated=latest.files_updated,
            files_unchanged=latest.files_unchanged,
            files_deleted=latest.files_deleted,
            files_failed=latest.files_failed,
            error_summary=latest.error_summary,
            started_at=latest.started_at,
            completed_at=latest.completed_at,
        )
        if latest is not None
        else None
    )

    return IngestionStatusResponse(
        latest_run=latest_summary,
        completeness=completeness,
    )

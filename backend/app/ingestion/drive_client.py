"""Official Google Drive API client with pagination, retries, and auth abstraction."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Protocol

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.ingestion.drive_auth import (
    DRIVE_SCOPES,
    DriveAuthProvider,
    DriveConfigurationError,
    build_auth_provider,
)
from app.ingestion.excel_processor import (
    ExcelValidationError,
    validate_extension_and_mime,
)

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
GOOGLE_FOLDER_MIME = "application/vnd.google-apps.folder"


class DrivePermissionError(RuntimeError):
    """Raised on 401/403/404 Google Drive authorization or folder access errors."""


class DriveAPIError(RuntimeError):
    """Raised when Google Drive API fails after retries."""


@dataclass(frozen=True)
class DriveFileMetadata:
    """Metadata for a single file listed in a Google Drive folder."""

    file_id: str
    name: str
    mime_type: str | None
    modified_time: datetime
    md5_checksum: str | None = None
    size: int | None = None


@dataclass(frozen=True)
class DriveListResult:
    """Result of listing files in Google Drive, explicitly tracking completeness."""

    files: list[DriveFileMetadata]
    listing_complete: bool
    error: str | None = None


class DriveStatus(BaseModel):
    """Safe, non-secret Google Drive connectivity status for UI and health checks."""

    configured: bool
    connected: bool
    oauth_authorized: bool = False
    client_secrets_configured: bool = False
    connected_account: str | None = None
    auth_mode: str
    folder_id: str | None
    folder_name: str | None = None
    detail: str


class DriveClientProtocol(Protocol):
    """Protocol enabling clean dependency injection for Drive sync testing."""

    def check_connection(self, folder_id: str | None) -> DriveStatus: ...

    def list_folder_files(self, folder_id: str) -> DriveListResult: ...

    def download_file(self, file_id: str) -> bytes: ...


def _parse_rfc3339(ts: str | None) -> datetime:
    if not ts:
        return datetime.now(timezone.utc)
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def is_excel_drive_file(file_meta: DriveFileMetadata) -> bool:
    """Return True if file metadata matches supported .xlsx/.xls extensions and MIME rules."""
    if file_meta.mime_type == GOOGLE_FOLDER_MIME:
        return False
    try:
        validate_extension_and_mime(file_meta.name, mime_type=file_meta.mime_type)
        return True
    except ExcelValidationError:
        return False


def filter_excel_files(files: Iterable[DriveFileMetadata]) -> list[DriveFileMetadata]:
    """Filter listed Drive metadata down to valid .xlsx and .xls candidates."""
    return [item for item in files if is_excel_drive_file(item)]


def _execute_with_backoff(fn: Any, max_attempts: int = 4, base_delay: float = 0.75) -> Any:
    """Execute a Google API callable with exponential backoff on rate limits / 5xx."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except HttpError as exc:
            status = getattr(exc.resp, "status", None)
            if status in (401, 403):
                raise DrivePermissionError(
                    f"Google Drive permission denied (HTTP {status}). "
                    "Verify Google Drive authorization and folder access permissions."
                ) from exc
            if status == 404:
                raise DrivePermissionError(
                    "Google Drive folder or file not found (HTTP 404). "
                    "Verify the configured Folder ID and access permissions."
                ) from exc
            if status in RETRYABLE_STATUS_CODES and attempt < max_attempts:
                last_exc = exc
                time.sleep(base_delay * (2 ** (attempt - 1)))
                continue
            raise DriveAPIError(f"Google Drive API error (HTTP {status}): {exc}") from exc
        except Exception as exc:
            raise DriveAPIError(f"Unexpected Google Drive error: {exc}") from exc
    raise DriveAPIError(f"Google Drive API failed after retries: {last_exc}")


class GoogleDriveClient:
    """Production Google Drive API v3 client using pluggable OAuth/ServiceAccount/Local auth."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        auth_provider: DriveAuthProvider | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.auth_provider = auth_provider or build_auth_provider(self.settings)

    def _build_service(self) -> Any:
        creds = self.auth_provider.load_credentials()
        return build("drive", "v3", credentials=creds, cache_discovery=False)

    def _fetch_connected_account(self, service: Any) -> str | None:
        """Fetch non-secret Drive account label (email or display name) if available."""
        try:
            about = _execute_with_backoff(
                lambda: service.about().get(fields="user(displayName,emailAddress)").execute()
            )
            user = about.get("user") or {}
            email = user.get("emailAddress")
            name = user.get("displayName")
            if email and name and name != email:
                return f"{name} ({email})"
            return email or name
        except Exception:
            return None

    def check_connection(self, folder_id: str | None) -> DriveStatus:
        """Verify credentials and live accessibility of the configured Drive folder."""
        effective_folder = (
            folder_id or self.settings.google_drive_folder_id or ""
        ).strip() or None
        mode = self.settings.google_auth_mode.strip().lower()
        has_secrets = self.auth_provider.has_client_secrets()

        if mode == "local":
            return DriveStatus(
                configured=True,
                connected=False,
                oauth_authorized=False,
                client_secrets_configured=False,
                auth_mode=mode,
                folder_id=effective_folder,
                detail="Running in local Excel directory mode (GOOGLE_AUTH_MODE=local).",
            )

        try:
            service = self._build_service()
        except DriveConfigurationError as exc:
            return DriveStatus(
                configured=has_secrets,
                connected=False,
                oauth_authorized=False,
                client_secrets_configured=has_secrets,
                auth_mode=mode,
                folder_id=effective_folder,
                detail=str(exc),
            )
        except Exception as exc:
            return DriveStatus(
                configured=has_secrets,
                connected=False,
                oauth_authorized=False,
                client_secrets_configured=has_secrets,
                auth_mode=mode,
                folder_id=effective_folder,
                detail=f"Failed to load Google credentials: {exc}",
            )

        connected_account = self._fetch_connected_account(service)

        if not effective_folder:
            return DriveStatus(
                configured=True,
                connected=False,
                oauth_authorized=True,
                client_secrets_configured=has_secrets,
                connected_account=connected_account,
                auth_mode=mode,
                folder_id=None,
                detail=(
                    "Google Drive account authorized, but GOOGLE_DRIVE_FOLDER_ID is not set."
                ),
            )

        try:
            meta = _execute_with_backoff(
                lambda: service.files()
                .get(
                    fileId=effective_folder,
                    fields="id, name, mimeType",
                    supportsAllDrives=True,
                )
                .execute()
            )
        except (DrivePermissionError, DriveAPIError) as exc:
            return DriveStatus(
                configured=True,
                connected=False,
                oauth_authorized=True,
                client_secrets_configured=has_secrets,
                connected_account=connected_account,
                auth_mode=mode,
                folder_id=effective_folder,
                detail=str(exc),
            )

        return DriveStatus(
            configured=True,
            connected=True,
            oauth_authorized=True,
            client_secrets_configured=has_secrets,
            connected_account=connected_account,
            auth_mode=mode,
            folder_id=effective_folder,
            folder_name=meta.get("name"),
            detail="Connected to Google Drive folder.",
        )

    def list_folder_files(
        self,
        folder_id: str,
        *,
        excel_only: bool = False,
    ) -> DriveListResult:
        """List non-trashed files in folder_id across all pagination pages."""
        cleaned_folder = folder_id.strip()
        if not cleaned_folder:
            raise DriveConfigurationError("Google Drive folder ID is required.")

        service = self._build_service()
        collected: list[DriveFileMetadata] = []
        page_token: str | None = None

        try:
            while True:
                response = _execute_with_backoff(
                    lambda pt=page_token: service.files()
                    .list(
                        q=(
                            f"'{cleaned_folder}' in parents "
                            "and trashed = false "
                            f"and mimeType != '{GOOGLE_FOLDER_MIME}'"
                        ),
                        fields=(
                            "nextPageToken, "
                            "files(id, name, mimeType, modifiedTime, md5Checksum, size)"
                        ),
                        pageSize=1000,
                        pageToken=pt,
                        supportsAllDrives=True,
                        includeItemsFromAllDrives=True,
                    )
                    .execute()
                )
                for item in response.get("files", []):
                    meta = DriveFileMetadata(
                        file_id=item["id"],
                        name=item["name"],
                        mime_type=item.get("mimeType"),
                        modified_time=_parse_rfc3339(item.get("modifiedTime")),
                        md5_checksum=item.get("md5Checksum"),
                        size=int(item["size"]) if item.get("size") else None,
                    )
                    if not excel_only or is_excel_drive_file(meta):
                        collected.append(meta)
                page_token = response.get("nextPageToken")
                if not page_token:
                    break
        except (DrivePermissionError, DriveAPIError, DriveConfigurationError) as exc:
            return DriveListResult(
                files=collected,
                listing_complete=False,
                error=str(exc),
            )

        return DriveListResult(files=collected, listing_complete=True)

    def list_excel_files(self, folder_id: str) -> DriveListResult:
        """List only supported .xlsx and .xls files inside folder_id."""
        return self.list_folder_files(folder_id, excel_only=True)

    def download_file(self, file_id: str) -> bytes:
        """Download file bytes from Google Drive with retry support."""
        service = self._build_service()

        def _download() -> bytes:
            request = service.files().get_media(fileId=file_id, supportsAllDrives=True)
            buffer = io.BytesIO()
            downloader = MediaIoBaseDownload(buffer, request)
            done = False
            while not done:
                _, done = downloader.next_chunk()
            return buffer.getvalue()

        return _execute_with_backoff(_download)


__all__ = [
    "DRIVE_SCOPES",
    "DriveAPIError",
    "DriveClientProtocol",
    "DriveConfigurationError",
    "DriveFileMetadata",
    "DriveListResult",
    "DrivePermissionError",
    "DriveStatus",
    "GoogleDriveClient",
    "filter_excel_files",
    "is_excel_drive_file",
]

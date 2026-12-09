"""Unit and API tests for Google Drive OAuth 2.0, auth modes, listing, and error handling."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httplib2
import pytest
from fastapi.testclient import TestClient
from google.oauth2.credentials import Credentials
from googleapiclient.errors import HttpError
from pydantic import ValidationError

from app.api.ingestion import get_oauth_provider
from app.config.settings import Settings
from app.ingestion.drive_auth import (
    DRIVE_SCOPES,
    DriveConfigurationError,
    OAuthDriveAuthProvider,
    OAuthStateStore,
    build_auth_provider,
)
from app.ingestion.drive_client import (
    DriveAPIError,
    DriveFileMetadata,
    DrivePermissionError,
    GoogleDriveClient,
    filter_excel_files,
)
from app.main import app


def _write_dummy_client_secrets(path: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "web": {
                    "client_id": "test-client-id.apps.googleusercontent.com",
                    "project_id": "excelrag-test",
                    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                    "token_uri": "https://oauth2.googleapis.com/token",
                    "client_secret": "test-client-secret",
                    "redirect_uris": ["http://localhost:8000/api/drive/oauth/callback"],
                }
            }
        ),
        encoding="utf-8",
    )
    return path


def _make_http_error(status_code: int, reason: str = "Error") -> HttpError:
    resp = httplib2.Response({"status": str(status_code), "reason": reason})
    return HttpError(resp, b'{"error": {"message": "API error"}}')


def test_invalid_auth_mode_rejected_and_all_valid_modes_supported(tmp_path: Path):
    with pytest.raises(ValidationError, match="Invalid GOOGLE_AUTH_MODE"):
        Settings(google_auth_mode="invalid_mode")

    for mode in ("oauth", "service_account", "local"):
        cfg = Settings(google_auth_mode=mode)
        provider = build_auth_provider(cfg)
        assert provider.mode == mode

    # Default mode must be oauth
    default_cfg = Settings()
    assert default_cfg.google_auth_mode == "oauth"


def test_oauth_login_url_generation_and_callback_flow(tmp_path: Path):
    secrets_path = _write_dummy_client_secrets(tmp_path / "oauth-client.json")
    token_path = tmp_path / "google_oauth_token.json"
    state_store = OAuthStateStore()

    cfg = Settings(
        google_auth_mode="oauth",
        google_oauth_client_secrets_file=str(secrets_path),
        google_oauth_token_file=str(token_path),
        google_oauth_redirect_uri="http://localhost:8000/api/drive/oauth/callback",
        frontend_url="http://localhost:5173",
    )

    fake_creds = Credentials(
        token="access-token-123",
        refresh_token="refresh-token-456",
        token_uri="https://oauth2.googleapis.com/token",
        client_id="test-client-id.apps.googleusercontent.com",
        client_secret="test-client-secret",
        scopes=DRIVE_SCOPES,
    )

    class FakeFlow:
        def __init__(self, state: str | None = None):
            self.code_verifier = "pkce-verifier-xyz"
            self.credentials = fake_creds
            self._state = state
            self.fetched_code: str | None = None

        def authorization_url(self, **kwargs):
            st = kwargs.get("state", "generated-state")
            scope_str = "+".join(DRIVE_SCOPES)
            return (
                f"https://accounts.google.com/o/oauth2/auth?state={st}&scope={scope_str}&access_type={kwargs.get('access_type')}",
                st,
            )

        def fetch_token(self, code: str):
            self.fetched_code = code

    created_flows: list[FakeFlow] = []

    def fake_flow_factory(path: str, **kwargs):
        flow = FakeFlow(state=kwargs.get("state"))
        created_flows.append(flow)
        return flow

    provider = OAuthDriveAuthProvider(
        cfg,
        state_store=state_store,
        flow_factory=fake_flow_factory,
    )
    app.dependency_overrides[get_oauth_provider] = lambda: provider

    try:
        with patch("app.api.ingestion.get_settings", return_value=cfg):
            with TestClient(app) as client:
                # 1. Login URL generation (JSON inspection mode)
                login_resp = client.get("/api/drive/oauth/login?redirect=false")
                assert login_resp.status_code == 200
                login_data = login_resp.json()
                assert "https://accounts.google.com/o/oauth2/auth" in login_data["authorization_url"]
                assert "https://www.googleapis.com/auth/drive" in login_data["authorization_url"]
                state = login_data["state"]

                # 2. Invalid CSRF state rejected
                bad_state_resp = client.get(
                    "/api/drive/oauth/callback?code=auth_code_1&state=wrong_state"
                )
                assert bad_state_resp.status_code == 400
                assert "Invalid or expired OAuth state" in bad_state_resp.json()["detail"]

                # 3. Valid callback exchanges code and stores token securely
                cb_resp = client.get(
                    f"/api/drive/oauth/callback?code=auth_code_1&state={state}"
                )
                assert cb_resp.status_code == 200
                assert cb_resp.json()["status"] == "connected"
                assert token_path.exists()
                stored = json.loads(token_path.read_text(encoding="utf-8"))
                assert stored["refresh_token"] == "refresh-token-456"

                # 4. Replay of same state fails (single-use CSRF token)
                replay_resp = client.get(
                    f"/api/drive/oauth/callback?code=auth_code_1&state={state}"
                )
                assert replay_resp.status_code == 400

                # 5. Access denied error handling
                denied_resp = client.get("/api/drive/oauth/callback?error=access_denied")
                assert denied_resp.status_code == 400
                assert "access_denied" in denied_resp.json()["detail"]

                # 6. Disconnect removes token file
                disc_resp = client.post("/api/drive/oauth/disconnect")
                assert disc_resp.status_code == 200
                assert disc_resp.json()["disconnected"] is True
                assert not token_path.exists()
    finally:
        app.dependency_overrides.clear()


def test_oauth_token_auto_refresh_when_expired(tmp_path: Path):
    token_path = tmp_path / "google_oauth_token.json"
    expired_payload = {
        "token": "old-expired-token",
        "refresh_token": "valid-refresh-token",
        "token_uri": "https://oauth2.googleapis.com/token",
        "client_id": "test-client",
        "client_secret": "test-secret",
        "scopes": DRIVE_SCOPES,
        "expiry": (datetime.now(timezone.utc) - timedelta(hours=2)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
    }
    token_path.write_text(json.dumps(expired_payload), encoding="utf-8")

    cfg = Settings(
        google_auth_mode="oauth",
        google_oauth_token_file=str(token_path),
    )
    provider = OAuthDriveAuthProvider(cfg)

    def fake_refresh(self, request):
        self.token = "fresh-access-token"
        self.expiry = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=1)

    with patch.object(Credentials, "refresh", fake_refresh):
        creds = provider.load_credentials()

    assert creds.token == "fresh-access-token"
    persisted = json.loads(token_path.read_text(encoding="utf-8"))
    assert persisted["token"] == "fresh-access-token"


def test_missing_oauth_credentials_never_reports_connected(tmp_path: Path):
    cfg = Settings(
        google_auth_mode="oauth",
        google_oauth_client_secrets_file=str(tmp_path / "missing-client.json"),
        google_oauth_token_file=str(tmp_path / "missing-token.json"),
        google_drive_folder_id="folder_abc",
    )
    client = GoogleDriveClient(cfg)
    status = client.check_connection("folder_abc")
    assert status.connected is False
    assert status.oauth_authorized is False
    assert status.client_secrets_configured is False
    assert "Connect Google Drive" in status.detail

    provider = OAuthDriveAuthProvider(cfg)
    with pytest.raises(DriveConfigurationError, match="missing"):
        provider.build_authorization_url()


def test_drive_pagination_excel_filtering_and_api_error_handling(tmp_path: Path):
    token_path = tmp_path / "token.json"
    token_path.write_text("{}", encoding="utf-8")
    cfg = Settings(
        google_auth_mode="oauth",
        google_oauth_token_file=str(token_path),
        google_drive_folder_id="folder_xyz",
    )

    mock_service = MagicMock()
    # Two-page paginated response with mixed Excel and non-Excel files
    mock_service.files.return_value.list.return_value.execute.side_effect = [
        {
            "nextPageToken": "page_2",
            "files": [
                {
                    "id": "f1",
                    "name": "profit_2026-01-01.xlsx",
                    "mimeType": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    "modifiedTime": "2026-01-02T10:00:00Z",
                },
                {
                    "id": "f_txt",
                    "name": "notes.txt",
                    "mimeType": "text/plain",
                    "modifiedTime": "2026-01-02T10:00:00Z",
                },
            ],
        },
        {
            "files": [
                {
                    "id": "f2",
                    "name": "profit_2026-01-02.xls",
                    "mimeType": "application/vnd.ms-excel",
                    "modifiedTime": "2026-01-03T10:00:00Z",
                },
                {
                    "id": "f_gsheet",
                    "name": "sheet_unexported",
                    "mimeType": "application/vnd.google-apps.spreadsheet",
                    "modifiedTime": "2026-01-03T10:00:00Z",
                },
            ]
        },
    ]

    client = GoogleDriveClient(cfg)
    with patch.object(client, "_build_service", return_value=mock_service):
        excel_res = client.list_excel_files("folder_xyz")

    assert excel_res.listing_complete is True
    assert [f.file_id for f in excel_res.files] == ["f1", "f2"]

    # Direct Excel filter helper check (including generic octet-stream MIME)
    filtered = filter_excel_files(
        [
            DriveFileMetadata("1", "a.xlsx", "application/octet-stream", datetime.now(timezone.utc)),
            DriveFileMetadata("2", "b.xls", "application/vnd.ms-excel", datetime.now(timezone.utc)),
            DriveFileMetadata("3", "c.pdf", "application/pdf", datetime.now(timezone.utc)),
            DriveFileMetadata("4", "sub", "application/vnd.google-apps.folder", datetime.now(timezone.utc)),
        ]
    )
    assert [f.file_id for f in filtered] == ["1", "2"]

    # Permission error (403) -> listing_complete=False with explicit error
    mock_service.files.return_value.list.return_value.execute.side_effect = _make_http_error(403)
    with patch.object(client, "_build_service", return_value=mock_service):
        err_res = client.list_excel_files("folder_xyz")
    assert err_res.listing_complete is False
    assert "permission denied" in (err_res.error or "").lower()

    # Rate limit (429) retries and then raises DriveAPIError if persistent
    mock_service.files.return_value.get_media.side_effect = _make_http_error(429)
    with patch.object(client, "_build_service", return_value=mock_service), patch(
        "app.ingestion.drive_client.time.sleep"
    ):
        with pytest.raises(DriveAPIError, match="429"):
            client.download_file("f1")

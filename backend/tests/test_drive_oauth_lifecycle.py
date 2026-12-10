"""Comprehensive tests for centralized OAuth scopes, scope-mismatch handling, token lifecycle, and .xlsm."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from google.auth.exceptions import RefreshError
from google.oauth2.credentials import Credentials
import pandas as pd
import pytest

from app.api.ingestion import get_oauth_provider
from app.config import Settings, build_google_oauth_config
from app.ingestion.drive_auth import (
    GOOGLE_SCOPES,
    DriveAuthorizationRevokedError,
    DriveConfigurationError,
    DriveTokenExpiredError,
    OAuthDriveAuthProvider,
    OAuthFlowError,
    OAuthStateStore,
)
from app.ingestion.drive_client import DriveFileMetadata, GoogleDriveClient, is_excel_drive_file
from app.ingestion.excel_processor import parse_excel_bytes
from app.main import app


def _write_client_secrets(path: Path) -> Path:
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


def test_centralized_oauth_config_and_no_include_granted_scopes(tmp_path: Path):
    secrets_path = _write_client_secrets(tmp_path / "oauth-client.json")
    token_path = tmp_path / "google_oauth_token.json"
    cfg = Settings(
        google_auth_mode="oauth",
        google_oauth_client_secrets_file=str(secrets_path),
        google_oauth_token_file=str(token_path),
        google_oauth_redirect_uri="http://localhost:8000/api/drive/oauth/callback",
        frontend_url="http://localhost:5173",
    )

    oauth_cfg = build_google_oauth_config(cfg)
    assert oauth_cfg.scopes == ("https://www.googleapis.com/auth/drive",)
    assert GOOGLE_SCOPES == ("https://www.googleapis.com/auth/drive",)

    # Reject unsafe redirect URIs
    bad_cfg = Settings(
        google_oauth_redirect_uri="http://evil.example.com/api/drive/oauth/callback",
    )
    with pytest.raises(ValueError, match="https://"):
        build_google_oauth_config(bad_cfg)

    recorded_auth_kwargs: dict[str, object] = {}

    class InspectFlow:
        def __init__(self):
            self.code_verifier = "pkce-verifier-1"

        def authorization_url(self, **kwargs):
            recorded_auth_kwargs.update(kwargs)
            return "https://accounts.google.com/o/oauth2/auth?state=" + kwargs["state"], kwargs["state"]

    provider = OAuthDriveAuthProvider(
        cfg,
        state_store=OAuthStateStore(),
        flow_factory=lambda *a, **kw: InspectFlow(),
    )
    auth_url, _ = provider.build_authorization_url()
    assert "accounts.google.com" in auth_url
    assert "include_granted_scopes" not in recorded_auth_kwargs
    assert recorded_auth_kwargs["access_type"] == "offline"
    assert recorded_auth_kwargs["prompt"] == "consent"


def test_scope_changed_warning_handling_strict_validation(tmp_path: Path):
    secrets_path = _write_client_secrets(tmp_path / "oauth-client.json")
    token_path = tmp_path / "google_oauth_token.json"
    # Pre-seed an old read-only token so we verify backup creation on replacement
    token_path.write_text(
        json.dumps(
            {
                "token": "legacy-tok",
                "refresh_token": "legacy-ref",
                "token_uri": "https://oauth2.googleapis.com/token",
                "client_id": "cid",
                "client_secret": "csec",
                "scopes": ["https://www.googleapis.com/auth/drive.readonly"],
            }
        ),
        encoding="utf-8",
    )

    cfg = Settings(
        google_auth_mode="oauth",
        google_oauth_client_secrets_file=str(secrets_path),
        google_oauth_token_file=str(token_path),
        google_oauth_redirect_uri="http://localhost:8000/api/drive/oauth/callback",
        frontend_url="http://localhost:5173",
    )

    class MockSession:
        def __init__(self, scope):
            self.scope = scope
            self.token = {}

    class ScopeWarningFlow:
        def __init__(self, new_scopes: list[str]):
            self.code_verifier = "pkce-123"
            self.oauth2session = MockSession(list(GOOGLE_SCOPES))
            self._new_scopes = new_scopes

        def authorization_url(self, **kwargs):
            return "https://accounts.google.com/o/oauth2/auth", kwargs["state"]

        def fetch_token(self, code: str):
            warn = Warning(
                'Scope has changed from "https://www.googleapis.com/auth/drive" '
                f'to "{" ".join(self._new_scopes)}".'
            )
            warn.old_scope = list(GOOGLE_SCOPES)
            warn.new_scope = list(self._new_scopes)
            warn.token = {
                "access_token": "new-access-token",
                "refresh_token": "new-refresh-token",
                "token_type": "Bearer",
                "expires_in": 3600,
                "scope": " ".join(self._new_scopes),
            }
            raise warn

        @property
        def credentials(self):
            return Credentials(
                token=self.oauth2session.token["access_token"],
                refresh_token=self.oauth2session.token.get("refresh_token"),
                token_uri="https://oauth2.googleapis.com/token",
                client_id="cid",
                client_secret="csec",
                scopes=list(GOOGLE_SCOPES),
            )

    state_store = OAuthStateStore()

    # Case A: Google merged legacy drive.readonly + drive -> verified & accepted, backup created
    provider_ok = OAuthDriveAuthProvider(
        cfg,
        state_store=state_store,
        flow_factory=lambda *a, **kw: ScopeWarningFlow(
            [
                "https://www.googleapis.com/auth/drive.readonly",
                "https://www.googleapis.com/auth/drive",
            ]
        ),
    )
    _, st_ok = provider_ok.build_authorization_url()
    provider_ok.exchange_code(code="code-ok", state=st_ok)

    stored = json.loads(token_path.read_text(encoding="utf-8"))
    assert stored["token"] == "new-access-token"
    assert stored["scopes"] == ["https://www.googleapis.com/auth/drive"]
    backups = list(tmp_path.glob("google_oauth_token.json.bak.*"))
    assert len(backups) == 1
    assert secrets_path.exists()

    # Case B: Missing required `drive` scope (only drive.readonly granted) -> REJECTED!
    provider_missing = OAuthDriveAuthProvider(
        cfg,
        state_store=state_store,
        flow_factory=lambda *a, **kw: ScopeWarningFlow(
            ["https://www.googleapis.com/auth/drive.readonly"]
        ),
    )
    _, st_missing = provider_missing.build_authorization_url()
    with pytest.raises(OAuthFlowError, match="Required Google Drive permission"):
        provider_missing.exchange_code(code="code-missing", state=st_missing)

    # Case C: Unexpected scope outside policy -> REJECTED!
    provider_unexpected = OAuthDriveAuthProvider(
        cfg,
        state_store=state_store,
        flow_factory=lambda *a, **kw: ScopeWarningFlow(
            [
                "https://www.googleapis.com/auth/drive",
                "https://www.googleapis.com/auth/gmail.readonly",
            ]
        ),
    )
    _, st_bad = provider_unexpected.build_authorization_url()
    with pytest.raises(OAuthFlowError, match="unexpected scope"):
        provider_unexpected.exchange_code(code="code-bad", state=st_bad)


def test_token_lifecycle_revoked_expired_restart_and_concurrent_refresh(tmp_path: Path):
    secrets_path = _write_client_secrets(tmp_path / "oauth-client.json")
    token_path = tmp_path / "google_oauth_token.json"

    # 1. Expired token without refresh_token -> token_expired state
    token_path.write_text(
        json.dumps(
            {
                "token": "old-tok",
                "refresh_token": None,
                "token_uri": "https://oauth2.googleapis.com/token",
                "client_id": "cid",
                "client_secret": "csec",
                "scopes": list(GOOGLE_SCOPES),
                "expiry": (datetime.now(timezone.utc) - timedelta(hours=1)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
            }
        ),
        encoding="utf-8",
    )
    cfg = Settings(
        google_auth_mode="oauth",
        google_oauth_client_secrets_file=str(secrets_path),
        google_oauth_token_file=str(token_path),
        google_drive_folder_id="folder_1",
    )
    client = GoogleDriveClient(cfg)
    status_expired = client.check_connection("folder_1")
    assert status_expired.connection_state == "token_expired"
    assert status_expired.reauthorization_required is True

    # 2. Revoked refresh token -> authorization_revoked state + backup preserved
    token_path.write_text(
        json.dumps(
            {
                "token": "old-tok",
                "refresh_token": "revoked-ref",
                "token_uri": "https://oauth2.googleapis.com/token",
                "client_id": "cid",
                "client_secret": "csec",
                "scopes": list(GOOGLE_SCOPES),
                "expiry": (datetime.now(timezone.utc) - timedelta(hours=1)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
            }
        ),
        encoding="utf-8",
    )
    with patch.object(
        Credentials,
        "refresh",
        side_effect=RefreshError("invalid_grant: Token has been expired or revoked."),
    ):
        status_revoked = client.check_connection("folder_1")
    assert status_revoked.connection_state == "authorization_revoked"
    assert status_revoked.reauthorization_required is True
    assert len(list(tmp_path.glob("google_oauth_token.json.bak.*"))) >= 1

    # 3. Concurrent refresh triggers single refresh and survives simulated restart
    token_path.write_text(
        json.dumps(
            {
                "token": "old-tok",
                "refresh_token": "good-ref",
                "token_uri": "https://oauth2.googleapis.com/token",
                "client_id": "cid",
                "client_secret": "csec",
                "scopes": list(GOOGLE_SCOPES),
                "expiry": (datetime.now(timezone.utc) - timedelta(hours=1)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
            }
        ),
        encoding="utf-8",
    )
    refresh_calls = 0

    def fake_refresh(self, request):
        nonlocal refresh_calls
        refresh_calls += 1
        self.token = f"fresh-tok-{refresh_calls}"
        self.expiry = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=1)

    with patch.object(Credentials, "refresh", fake_refresh):
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(
                pool.map(
                    lambda _: OAuthDriveAuthProvider(cfg).load_credentials().token,
                    range(6),
                )
            )
    assert refresh_calls == 1
    assert all(tok == "fresh-tok-1" for tok in results)

    # New provider instance (simulating backend restart) reads valid token without re-refreshing
    restarted_provider = OAuthDriveAuthProvider(cfg)
    assert restarted_provider.load_credentials().token == "fresh-tok-1"


def test_xlsm_supported_and_html_callback_error_redirect_safe(tmp_path: Path):
    meta = DriveFileMetadata(
        file_id="f_xlsm",
        name="profit_2026-05-01.xlsm",
        mime_type="application/vnd.ms-excel.sheet.macroEnabled.12",
        modified_time=datetime.now(timezone.utc),
    )
    assert is_excel_drive_file(meta) is True

    buf = BytesIO()
    pd.DataFrame({"Date": ["2026-05-01"], "Profit": [121]}).to_excel(
        buf, index=False, engine="openpyxl"
    )
    rec = parse_excel_bytes(
        buf.getvalue(),
        file_name="profit_2026-05-01.xlsm",
        mime_type="application/vnd.ms-excel.sheet.macroEnabled.12",
    )
    assert rec.record_date.isoformat() == "2026-05-01"

    cfg = Settings(
        google_auth_mode="oauth",
        frontend_url="http://localhost:5173",
    )
    provider = OAuthDriveAuthProvider(cfg, state_store=OAuthStateStore())
    app.dependency_overrides[get_oauth_provider] = lambda: provider
    try:
        with patch("app.api.ingestion.get_settings", return_value=cfg):
            with TestClient(app) as client:
                resp = client.get(
                    "/api/drive/oauth/callback?error=access_denied",
                    headers={"Accept": "text/html"},
                    follow_redirects=False,
                )
                assert resp.status_code == 302
                loc = resp.headers["location"]
                assert loc.startswith("http://localhost:5173/?oauth=error")
                assert "access_denied" in loc
    finally:
        app.dependency_overrides.clear()

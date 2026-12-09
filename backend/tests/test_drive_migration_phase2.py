"""Phase 2 tests: Drive write scope detection, file registry, and verified local-to-Drive migration."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from app.api.ingestion import get_drive_client
from app.config.settings import Settings
from app.database.init_db import init_db
from app.database.models import (
    AppSetting,
    DailyProfit,
    DriveFile,
    FileIngestionLog,
    SyncRun,
)
from app.database.session import db_transaction, get_session_factory
from app.ingestion.drive_auth import DRIVE_SCOPES, OAuthDriveAuthProvider
from app.ingestion.drive_client import (
    DriveFileMetadata,
    DriveListResult,
    DrivePermissionError,
    DriveStatus,
)
from app.ingestion.migration_service import (
    cleanup_verified_local_files,
    migrate_local_excels_to_drive,
)
from app.main import app


def _make_xlsx(date_str: str, profit: float) -> bytes:
    buf = BytesIO()
    pd.DataFrame({"Date": [date_str], "Profit": [profit]}).to_excel(
        buf, index=False, engine="openpyxl"
    )
    return buf.getvalue()


class FakeWritableDriveClient:
    """In-memory Drive test double supporting folder creation, uploads, downloads, and fault injection."""

    def __init__(self, *, corrupt_download_for: set[str] | None = None) -> None:
        self.folders: dict[str, str] = {"folder_main": "ExcelRAG Source Files"}
        self.files: dict[str, bytes] = {}
        self.metas: dict[str, DriveFileMetadata] = {}
        self.uploads: list[str] = []
        self.downloads: list[str] = []
        self.corrupt_download_for = corrupt_download_for or set()
        self._seq = 0

    def check_connection(self, folder_id: str | None) -> DriveStatus:
        fid = (folder_id or "").strip() or None
        if not fid or fid not in self.folders:
            return DriveStatus(
                configured=True,
                connected=False,
                oauth_authorized=True,
                client_secrets_configured=True,
                connected_account="owner@example.com",
                auth_mode="oauth",
                folder_id=fid,
                has_write_scope=True,
                reauthorization_required=False,
                detail="Folder not configured or not found.",
            )
        return DriveStatus(
            configured=True,
            connected=True,
            oauth_authorized=True,
            client_secrets_configured=True,
            connected_account="owner@example.com",
            auth_mode="oauth",
            folder_id=fid,
            folder_name=self.folders[fid],
            has_write_scope=True,
            reauthorization_required=False,
            detail="Connected to Google Drive folder.",
        )

    def ensure_folder(self, folder_name: str, *, parent_id: str | None = None) -> tuple[str, str]:
        for fid, fname in self.folders.items():
            if fname == folder_name:
                return fid, fname
        self._seq += 1
        new_id = f"folder_{self._seq}"
        self.folders[new_id] = folder_name
        return new_id, folder_name

    def list_folder_files(self, folder_id: str, *, excel_only: bool = False) -> DriveListResult:
        return DriveListResult(
            files=[m for m in self.metas.values() if folder_id in m.parents],
            listing_complete=True,
        )

    def upload_file(
        self,
        folder_id: str,
        file_name: str,
        content: bytes,
        *,
        mime_type: str | None = None,
    ) -> DriveFileMetadata:
        self._seq += 1
        fid = f"drv_{self._seq}"
        md5_hex = hashlib.md5(content).hexdigest()
        meta = DriveFileMetadata(
            file_id=fid,
            name=file_name,
            mime_type=mime_type or "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            modified_time=datetime.now(timezone.utc),
            md5_checksum=md5_hex,
            size=len(content),
            revision_id=f"rev_{self._seq}",
            parents=(folder_id,),
        )
        self.files[fid] = content
        self.metas[fid] = meta
        self.uploads.append(file_name)
        return meta

    def download_file(self, file_id: str) -> bytes:
        self.downloads.append(file_id)
        meta = self.metas[file_id]
        if meta.name in self.corrupt_download_for:
            return b"corrupted-bytes"
        return self.files[file_id]


@pytest.fixture(autouse=True)
def clean_db():
    init_db()
    with db_transaction() as session:
        session.query(FileIngestionLog).delete()
        session.query(DriveFile).delete()
        session.query(DailyProfit).delete()
        session.query(SyncRun).delete()
        session.query(AppSetting).delete()
    yield
    app.dependency_overrides.clear()
    with db_transaction() as session:
        session.query(FileIngestionLog).delete()
        session.query(DriveFile).delete()
        session.query(DailyProfit).delete()
        session.query(SyncRun).delete()
        session.query(AppSetting).delete()


def test_drive_scope_upgraded_and_readonly_token_flags_reauth(tmp_path: Path):
    assert DRIVE_SCOPES == ["https://www.googleapis.com/auth/drive"]

    token_path = tmp_path / "readonly_token.json"
    token_path.write_text(
        json.dumps(
            {
                "token": "tok",
                "refresh_token": "ref",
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
        google_oauth_token_file=str(token_path),
    )
    provider = OAuthDriveAuthProvider(cfg)
    assert provider.has_write_scope() is False

    # After reauth with full drive scope
    token_path.write_text(
        json.dumps(
            {
                "token": "tok2",
                "refresh_token": "ref2",
                "token_uri": "https://oauth2.googleapis.com/token",
                "client_id": "cid",
                "client_secret": "csec",
                "scopes": DRIVE_SCOPES,
            }
        ),
        encoding="utf-8",
    )
    assert provider.has_write_scope() is True


def test_migrate_local_uploads_verifies_prevents_duplicates_and_keeps_local_by_default(tmp_path: Path):
    f1 = tmp_path / "profit_2026-01-01.xlsx"
    f2 = tmp_path / "profit_2026-01-02.xlsx"
    f1.write_bytes(_make_xlsx("2026-01-01", 10))
    f2.write_bytes(_make_xlsx("2026-01-02", 20))

    fake_drive = FakeWritableDriveClient()
    cfg = Settings(
        google_auth_mode="oauth",
        local_excel_dir=str(tmp_path),
        google_drive_folder_id="folder_main",
        allowed_years_raw="2026,2027",
    )

    # 1. First migration: uploads 2 files, verifies download checksums, keeps local files untouched!
    res1 = migrate_local_excels_to_drive(
        drive_client=fake_drive,
        settings=cfg,
        directory=tmp_path,
        folder_id="folder_main",
    )
    assert res1.local_files_scanned == 2
    assert res1.uploaded_verified == 2
    assert res1.skipped_duplicates == 0
    assert res1.failed_count == 0
    assert res1.local_files_deleted == 0
    assert res1.delete_local_after_verify is False
    assert fake_drive.uploads == ["profit_2026-01-01.xlsx", "profit_2026-01-02.xlsx"]
    assert f1.exists() and f2.exists()

    with get_session_factory()() as session:
        df_rows = session.query(DriveFile).order_by(DriveFile.file_name.asc()).all()
        assert len(df_rows) == 2
        assert all(r.ingestion_status == "indexed" and r.verified_at is not None for r in df_rows)
        assert all(r.local_deleted is False for r in df_rows)
        dp_rows = session.query(DailyProfit).all()
        assert len(dp_rows) == 2
        assert all(r.source_type == "google_drive" for r in dp_rows)

    # 2. Re-running migration skips duplicates (0 new uploads!)
    res2 = migrate_local_excels_to_drive(
        drive_client=fake_drive,
        settings=cfg,
        directory=tmp_path,
        folder_id="folder_main",
    )
    assert res2.uploaded_verified == 0
    assert res2.skipped_duplicates == 2
    assert fake_drive.uploads == ["profit_2026-01-01.xlsx", "profit_2026-01-02.xlsx"]

    # 3. Explicit cleanup removes ONLY verified local files; unverified files stay safe
    f_unverified = tmp_path / "profit_2026-01-03.xlsx"
    f_unverified.write_bytes(_make_xlsx("2026-01-03", 30))

    clean_res = cleanup_verified_local_files(settings=cfg, directory=tmp_path)
    assert clean_res.deleted_count == 2
    assert clean_res.skipped_unverified_count == 1
    assert not f1.exists() and not f2.exists()
    assert f_unverified.exists()


def test_corrupt_download_and_filename_conflict_preserve_local_files(tmp_path: Path):
    f_corrupt = tmp_path / "profit_2026-02-01.xlsx"
    f_corrupt.write_bytes(_make_xlsx("2026-02-01", 50))

    fake_drive = FakeWritableDriveClient(corrupt_download_for={"profit_2026-02-01.xlsx"})
    cfg = Settings(local_excel_dir=str(tmp_path), google_drive_folder_id="folder_main")

    res = migrate_local_excels_to_drive(
        drive_client=fake_drive,
        settings=cfg,
        directory=tmp_path,
        folder_id="folder_main",
        delete_local_after_verify=True,  # even if True, failed verify must NEVER delete!
    )
    assert res.failed_count == 1
    assert res.local_files_deleted == 0
    assert f_corrupt.exists()

    # Now upload a file to Drive with same name but different bytes -> conflict rejected
    fake_drive2 = FakeWritableDriveClient()
    fake_drive2.upload_file("folder_main", "profit_2026-02-01.xlsx", _make_xlsx("2026-02-01", 999))
    res_conflict = migrate_local_excels_to_drive(
        drive_client=fake_drive2,
        settings=cfg,
        directory=tmp_path,
        folder_id="folder_main",
    )
    assert res_conflict.failed_count == 1
    assert "Filename conflict" in res_conflict.results[0].detail
    assert f_corrupt.exists()


def test_drive_folder_create_migrate_files_and_cleanup_api_endpoints(tmp_path: Path):
    (tmp_path / "profit_2026-03-01.xlsx").write_bytes(_make_xlsx("2026-03-01", 100))
    fake_drive = FakeWritableDriveClient()
    cfg = Settings(
        google_auth_mode="oauth",
        local_excel_dir=str(tmp_path),
        allowed_years_raw="2026,2027",
    )
    app.dependency_overrides[get_drive_client] = lambda: fake_drive

    with (
        patch("app.api.ingestion.get_settings", return_value=cfg),
        patch("app.ingestion.migration_service.get_settings", return_value=cfg),
    ):
        with TestClient(app) as client:
            # 1. Create dedicated Drive folder
            fld = client.post(
                "/api/drive/folder/create",
                json={"folder_name": "My ExcelRAG Data", "save_as_active": True},
            )
            assert fld.status_code == 200
            assert fld.json()["connected"] is True
            assert fld.json()["folder_name"] == "My ExcelRAG Data"

            # 2. Migrate local files (default delete_local_after_verify=False)
            mig = client.post("/api/drive/migrate-local", json={})
            assert mig.status_code == 200
            mig_data = mig.json()
            assert mig_data["uploaded_verified"] == 1
            assert mig_data["local_files_deleted"] == 0

            # 3. Inspect /api/drive/files
            files_resp = client.get("/api/drive/files")
            assert files_resp.status_code == 200
            files_data = files_resp.json()
            assert files_data["indexed_count"] == 1
            assert files_data["local_files_remaining"] == 1
            assert files_data["files"][0]["file_name"] == "profit_2026-03-01.xlsx"

            # 4. Cleanup refuses confirm=false, succeeds with confirm=true
            refused = client.post("/api/drive/cleanup-local", json={"confirm": False})
            assert refused.status_code == 400

            cleaned = client.post("/api/drive/cleanup-local", json={"confirm": True})
            assert cleaned.status_code == 200
            assert cleaned.json()["deleted_count"] == 1
            assert not (tmp_path / "profit_2026-03-01.xlsx").exists()

"""Phase 3 tests: Changes API incremental sync, multi-sheet extraction, soft delete, and recovery."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from io import BytesIO
from unittest.mock import patch

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from app.api.ingestion import get_drive_client
from app.config.settings import Settings
from app.database.init_db import init_db
from app.database.models import (
    AppSetting,
    ChunkIndexState,
    DailyProfit,
    DocumentChunk,
    DriveFile,
    FileIngestionLog,
    PipelineConfigRecord,
    SyncRun,
)
from app.database.repository import get_data_version
from app.database.session import db_transaction, get_session_factory
from app.ingestion.drive_client import (
    DriveChangeItem,
    DriveChangesResult,
    DriveFileMetadata,
    DriveListResult,
    DriveStatus,
)
from app.ingestion.sync_service import sync_google_drive
from app.main import app


def _make_multi_sheet_xlsx(date_str: str, profit: float, region: str = "North") -> bytes:
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame(
            {"Date": [date_str], "Profit": [profit], "Region": [region]}
        ).to_excel(writer, sheet_name="Summary", index=False)
        pd.DataFrame(
            {"Date": [date_str], "Profit": [profit], "Note": [f"Store {region} daily close"]}
        ).to_excel(writer, sheet_name="Details", index=False)
    return buf.getvalue()


class ChangesAwareDriveClient:
    """Test double supporting full listing, download tracking, and Drive Changes API tokens."""

    def __init__(self) -> None:
        self.folder_id = "folder_primary"
        self.files: dict[str, bytes] = {}
        self.metas: dict[str, DriveFileMetadata] = {}
        self.download_calls: list[str] = []
        self.list_calls: int = 0
        self.changes_calls: list[str] = []
        self._page_token_seq = 1
        self._pending_changes: list[DriveChangeItem] = []

    def check_connection(self, folder_id: str | None) -> DriveStatus:
        return DriveStatus(
            configured=True,
            connected=True,
            oauth_authorized=True,
            client_secrets_configured=True,
            connected_account="owner@example.com",
            auth_mode="oauth",
            folder_id=folder_id,
            folder_name="ExcelRAG Drive",
            has_write_scope=True,
            detail="Connected",
        )

    def put_file(
        self,
        file_id: str,
        name: str,
        content: bytes,
        *,
        revision_id: str = "rev_1",
        modified_time: datetime | None = None,
        record_change: bool = False,
    ) -> None:
        md5_hex = hashlib.md5(content).hexdigest()
        meta = DriveFileMetadata(
            file_id=file_id,
            name=name,
            mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            modified_time=modified_time or datetime.now(timezone.utc),
            md5_checksum=md5_hex,
            size=len(content),
            revision_id=revision_id,
            parents=(self.folder_id,),
        )
        self.files[file_id] = content
        self.metas[file_id] = meta
        if record_change:
            self._pending_changes.append(
                DriveChangeItem(file_id=file_id, removed=False, file_meta=meta)
            )

    def delete_file(self, file_id: str, *, record_change: bool = True) -> None:
        self.files.pop(file_id, None)
        self.metas.pop(file_id, None)
        if record_change:
            self._pending_changes.append(
                DriveChangeItem(file_id=file_id, removed=True, file_meta=None)
            )

    def list_folder_files(self, folder_id: str, *, excel_only: bool = False) -> DriveListResult:
        self.list_calls += 1
        return DriveListResult(
            files=list(self.metas.values()),
            listing_complete=True,
        )

    def download_file(self, file_id: str) -> bytes:
        self.download_calls.append(file_id)
        return self.files[file_id]

    def get_changes_start_page_token(self) -> str:
        return f"tok_{self._page_token_seq}"

    def list_changes(self, page_token: str, *, folder_id: str | None = None) -> DriveChangesResult:
        self.changes_calls.append(page_token)
        batch = list(self._pending_changes)
        self._pending_changes.clear()
        self._page_token_seq += 1
        return DriveChangesResult(
            changes=batch,
            new_start_page_token=f"tok_{self._page_token_seq}",
            complete=True,
        )


@pytest.fixture(autouse=True)
def clean_db():
    init_db()
    with db_transaction() as session:
        session.query(FileIngestionLog).delete()
        session.query(DriveFile).delete()
        session.query(DocumentChunk).delete()
        session.query(ChunkIndexState).delete()
        session.query(DailyProfit).delete()
        session.query(SyncRun).delete()
        session.query(AppSetting).delete()
        session.query(PipelineConfigRecord).delete()
    yield
    app.dependency_overrides.clear()
    with db_transaction() as session:
        session.query(FileIngestionLog).delete()
        session.query(DriveFile).delete()
        session.query(DocumentChunk).delete()
        session.query(ChunkIndexState).delete()
        session.query(DailyProfit).delete()
        session.query(SyncRun).delete()
        session.query(AppSetting).delete()
        session.query(PipelineConfigRecord).delete()


def test_changes_api_incremental_sync_multisheet_rename_and_soft_delete():
    cfg = Settings(
        google_auth_mode="oauth",
        google_drive_folder_id="folder_primary",
        allowed_years_raw="2026,2027",
    )
    client = ChangesAwareDriveClient()
    t1 = datetime(2026, 1, 10, 10, 0, 0, tzinfo=timezone.utc)
    client.put_file(
        "drv_1",
        "profit_2026-01-01.xlsx",
        _make_multi_sheet_xlsx("2026-01-01", 100, "East"),
        revision_id="rev_1",
        modified_time=t1,
    )
    client.put_file(
        "drv_2",
        "profit_2026-01-02.xlsx",
        _make_multi_sheet_xlsx("2026-01-02", 200, "West"),
        revision_id="rev_1",
        modified_time=t1,
    )

    # 1. Initial sync -> full_listing, extracts both sheets per workbook, stores page token
    r1 = sync_google_drive(drive_client=client, settings=cfg)
    assert r1.sync_mode == "full_listing"
    assert r1.files_added == 2
    assert r1.chunks_reindexed == 4  # 2 sheets x 2 files
    assert client.download_calls == ["drv_1", "drv_2"]

    with get_session_factory()() as session:
        v1 = get_data_version(session)
        chunks_1 = (
            session.query(DocumentChunk)
            .filter(DocumentChunk.is_active.is_(True))
            .order_by(DocumentChunk.id.asc())
            .all()
        )
        assert len(chunks_1) == 4
        assert {c.sheet_name for c in chunks_1} == {"Summary", "Details"}
        assert all(c.file_checksum and c.drive_revision_id == "rev_1" for c in chunks_1)
        assert any("Region" in (c.column_names_json or []) for c in chunks_1)

    # 2. Rename drv_1 (same content/MD5) & update drv_2 & add drv_3 -> Changes API fast path
    client.download_calls.clear()
    client.put_file(
        "drv_1",
        "profit_2026-01-01_renamed.xlsx",
        client.files["drv_1"],
        revision_id="rev_1",
        modified_time=t1,
        record_change=True,
    )
    client.put_file(
        "drv_2",
        "profit_2026-01-02.xlsx",
        _make_multi_sheet_xlsx("2026-01-02", 250, "West"),
        revision_id="rev_2",
        modified_time=datetime(2026, 1, 11, 10, 0, 0, tzinfo=timezone.utc),
        record_change=True,
    )
    client.put_file(
        "drv_3",
        "profit_2026-01-03.xlsx",
        _make_multi_sheet_xlsx("2026-01-03", 300, "South"),
        revision_id="rev_1",
        modified_time=datetime(2026, 1, 11, 11, 0, 0, tzinfo=timezone.utc),
        record_change=True,
    )

    r2 = sync_google_drive(drive_client=client, settings=cfg)
    assert r2.sync_mode == "changes_api"
    assert r2.files_added == 1
    assert r2.files_updated == 2  # drv_1 renamed + drv_2 updated
    # drv_1 was renamed without content change -> NEVER re-downloaded!
    assert client.download_calls == ["drv_2", "drv_3"]

    with get_session_factory()() as session:
        assert get_data_version(session) > v1
        drv1_chunks = (
            session.query(DocumentChunk)
            .filter(DocumentChunk.source_file_id == "drv_1")
            .filter(DocumentChunk.is_active.is_(True))
            .all()
        )
        assert len(drv1_chunks) == 2
        assert all(c.file_name == "profit_2026-01-01_renamed.xlsx" for c in drv1_chunks)

    # 3. Delete drv_2 in Drive -> soft-deactivated across DriveFile, DailyProfit, DocumentChunk (audit kept!)
    client.delete_file("drv_2", record_change=True)
    r3 = sync_google_drive(drive_client=client, settings=cfg)
    assert r3.sync_mode == "changes_api"
    assert r3.files_deleted == 1

    with get_session_factory()() as session:
        df2 = session.query(DriveFile).filter(DriveFile.drive_file_id == "drv_2").one()
        assert df2.is_active is False
        assert df2.ingestion_status == "deleted"
        assert df2.deleted_at is not None

        dp2 = session.query(DailyProfit).filter(DailyProfit.drive_file_id == "drv_2").one()
        assert dp2.is_active is False
        assert dp2.ingestion_status == "deleted"

        active_chunks_2 = (
            session.query(DocumentChunk)
            .filter(DocumentChunk.source_file_id == "drv_2")
            .filter(DocumentChunk.is_active.is_(True))
            .all()
        )
        assert active_chunks_2 == []


def test_failed_file_recovery_and_ingestion_logs_api():
    cfg = Settings(
        google_auth_mode="oauth",
        google_drive_folder_id="folder_primary",
        allowed_years_raw="2026,2027",
    )
    client = ChangesAwareDriveClient()
    t1 = datetime(2026, 2, 1, 10, 0, 0, tzinfo=timezone.utc)
    client.put_file("drv_ok", "profit_2026-02-01.xlsx", _make_multi_sheet_xlsx("2026-02-01", 50), modified_time=t1)
    client.put_file("drv_bad", "profit_2026-02-02.xlsx", b"not-an-excel-file", modified_time=t1)

    app.dependency_overrides[get_drive_client] = lambda: client
    with (
        patch("app.ingestion.sync_service.get_settings", return_value=cfg),
        patch("app.api.ingestion.get_settings", return_value=cfg),
    ):
        with TestClient(app) as api_client:
            r1 = api_client.post("/api/drive/sync")
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["status"] == "partial"
            assert d1["files_added"] == 1
            assert d1["files_failed"] == 1

            logs_resp = api_client.get("/api/ingestion/logs?status=failed")
            assert logs_resp.status_code == 200
            assert len(logs_resp.json()) == 1
            assert logs_resp.json()[0]["file_name"] == "profit_2026-02-02.xlsx"

            # Fix the broken file in Drive and call /api/drive/retry-failed
            client.download_calls.clear()
            client.put_file(
                "drv_bad",
                "profit_2026-02-02.xlsx",
                _make_multi_sheet_xlsx("2026-02-02", 75),
                revision_id="rev_2",
                modified_time=datetime(2026, 2, 2, 10, 0, 0, tzinfo=timezone.utc),
            )
            r_retry = api_client.post("/api/drive/retry-failed")
            assert r_retry.status_code == 200
            d_retry = r_retry.json()
            assert d_retry["status"] == "completed"
            assert d_retry["files_added"] == 1
            assert d_retry["files_unchanged"] == 1
            # drv_ok was NOT re-downloaded during retry!
            assert client.download_calls == ["drv_bad"]

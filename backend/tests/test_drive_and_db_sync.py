"""Integration tests for PostgreSQL indexing, Drive sync, and safe deletion."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.database.init_db import init_db
from app.database.models import AppSetting, DailyProfit, QueryAnalytic, SyncRun
from app.database.session import db_transaction, get_engine
from app.ingestion.drive_client import (
    DriveFileMetadata,
    DriveListResult,
    DriveStatus,
)
from app.ingestion.sync_service import sync_google_drive, sync_local_directory
from app.main import app


def _xlsx_bytes(date_str: str, profit: float) -> bytes:
    buf = BytesIO()
    pd.DataFrame({"Date": [date_str], "Profit": [profit]}).to_excel(
        buf, index=False, engine="openpyxl"
    )
    return buf.getvalue()


class FakeDriveClient:
    """Deterministic Google Drive test double simulating pagination, edits, and errors."""

    def __init__(self, list_result: DriveListResult, payloads: dict[str, bytes]) -> None:
        self.list_result = list_result
        self.payloads = payloads
        self.download_calls: list[str] = []

    def check_connection(self, folder_id: str | None) -> DriveStatus:
        return DriveStatus(
            configured=True,
            connected=True,
            auth_mode="service_account",
            folder_id=folder_id,
            folder_name="Test Folder",
            detail="Connected",
        )

    def list_folder_files(self, folder_id: str) -> DriveListResult:
        return self.list_result

    def download_file(self, file_id: str) -> bytes:
        self.download_calls.append(file_id)
        return self.payloads[file_id]


@pytest.fixture(autouse=True)
def clean_database():
    init_db()
    with db_transaction() as session:
        session.query(DailyProfit).delete()
        session.query(SyncRun).delete()
        session.query(AppSetting).delete()
        session.query(QueryAnalytic).delete()
    yield
    with db_transaction() as session:
        session.query(DailyProfit).delete()
        session.query(SyncRun).delete()
        session.query(AppSetting).delete()


def test_postgres_has_single_unique_date_index():
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT indexname, indexdef FROM pg_indexes "
                "WHERE tablename = 'daily_profits'"
            )
        ).fetchall()
    index_names = {r[0]: r[1] for r in rows}
    assert "ix_daily_profits_date" in index_names
    assert "UNIQUE INDEX" in index_names["ix_daily_profits_date"].upper()
    # Ensure no redundant second index exists on the (date) column alone.
    date_only_indexes = [
        name for name, ddl in index_names.items() if ddl.endswith("(date)")
    ]
    assert date_only_indexes == ["ix_daily_profits_date"]


def test_drive_incremental_sync_skip_unchanged_and_safe_deletion():
    t1 = datetime(2026, 1, 10, 12, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 1, 11, 12, 0, 0, tzinfo=timezone.utc)

    with TestClient(app) as client:
        resp = client.put("/api/drive/config", json={"folder_id": "folder_123"})
        assert resp.status_code == 200

    # 1. Initial sync of 2 files
    drive1 = FakeDriveClient(
        list_result=DriveListResult(
            files=[
                DriveFileMetadata(
                    file_id="drv_1",
                    name="2026-01-01.xlsx",
                    mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    modified_time=t1,
                ),
                DriveFileMetadata(
                    file_id="drv_2",
                    name="2026-01-02.xlsx",
                    mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    modified_time=t1,
                ),
            ],
            listing_complete=True,
        ),
        payloads={
            "drv_1": _xlsx_bytes("2026-01-01", 1),
            "drv_2": _xlsx_bytes("2026-01-02", 2),
        },
    )
    res1 = sync_google_drive(drive_client=drive1)
    assert res1.files_added == 2
    assert res1.files_unchanged == 0
    assert drive1.download_calls == ["drv_1", "drv_2"]

    # 2. Re-sync with drv_1 unchanged and drv_2 modified -> drv_1 is NOT re-downloaded
    drive2 = FakeDriveClient(
        list_result=DriveListResult(
            files=[
                DriveFileMetadata(
                    file_id="drv_1",
                    name="2026-01-01.xlsx",
                    mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    modified_time=t1,
                ),
                DriveFileMetadata(
                    file_id="drv_2",
                    name="2026-01-02.xlsx",
                    mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    modified_time=t2,
                ),
            ],
            listing_complete=True,
        ),
        payloads={"drv_2": _xlsx_bytes("2026-01-02", 20)},
    )
    res2 = sync_google_drive(drive_client=drive2)
    assert res2.files_unchanged == 1
    assert res2.files_updated == 1
    assert drive2.download_calls == ["drv_2"]

    # 3. Incomplete Drive listing (listing_complete=False) MUST NOT delete drv_2
    drive_partial = FakeDriveClient(
        list_result=DriveListResult(
            files=[
                DriveFileMetadata(
                    file_id="drv_1",
                    name="2026-01-01.xlsx",
                    mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    modified_time=t1,
                )
            ],
            listing_complete=False,
            error="Simulated pagination timeout on page 2",
        ),
        payloads={},
    )
    res_partial = sync_google_drive(drive_client=drive_partial)
    assert res_partial.listing_complete is False
    assert res_partial.files_deleted == 0
    assert res_partial.completeness.indexed_unique_dates == 2

    # 4. Complete Drive listing missing drv_2 DOES delete drv_2
    drive_complete_delete = FakeDriveClient(
        list_result=DriveListResult(
            files=[
                DriveFileMetadata(
                    file_id="drv_1",
                    name="2026-01-01.xlsx",
                    mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    modified_time=t1,
                )
            ],
            listing_complete=True,
        ),
        payloads={},
    )
    res_del = sync_google_drive(drive_client=drive_complete_delete)
    assert res_del.listing_complete is True
    assert res_del.files_deleted == 1
    assert res_del.completeness.indexed_unique_dates == 1


def test_drive_sync_rejects_cross_file_duplicate_dates():
    t1 = datetime(2026, 1, 10, 12, 0, 0, tzinfo=timezone.utc)
    with TestClient(app) as client:
        client.put("/api/drive/config", json={"folder_id": "folder_dup"})

    drive = FakeDriveClient(
        list_result=DriveListResult(
            files=[
                DriveFileMetadata(
                    file_id="drv_a",
                    name="a.xlsx",
                    mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    modified_time=t1,
                ),
                DriveFileMetadata(
                    file_id="drv_b",
                    name="b.xlsx",
                    mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    modified_time=t1,
                ),
            ],
            listing_complete=True,
        ),
        payloads={
            "drv_a": _xlsx_bytes("2026-05-01", 10),
            "drv_b": _xlsx_bytes("2026-05-01", 999),
        },
    )
    res = sync_google_drive(drive_client=drive)
    assert res.files_added == 1
    assert res.files_failed == 1
    assert "Duplicate date 2026-05-01" in res.errors[0].reason


def test_local_sync_365_files_and_inspection_endpoints():
    res = sync_local_directory()
    assert res.files_listed == 365
    assert res.files_added == 365
    assert res.files_failed == 0
    assert res.completeness.expected_dates == 365
    assert res.completeness.indexed_unique_dates == 365
    assert res.completeness.is_complete_2026 is True
    assert res.completeness.missing_dates_2026 == []

    with TestClient(app) as client:
        records_resp = client.get("/api/records?start_date=2026-01-01&end_date=2026-01-07")
        assert records_resp.status_code == 200
        payload = records_resp.json()
        assert payload["total"] == 7
        assert [r["profit"] for r in payload["records"]] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        assert payload["completeness"]["is_complete_2026"] is True

        status_resp = client.get("/api/ingestion/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["latest_run"]["files_added"] == 365

        drive_status_resp = client.get("/api/drive/status")
        assert drive_status_resp.status_code == 200
        drive_payload = drive_status_resp.json()
        assert isinstance(drive_payload["connected"], bool)
        assert drive_payload["auth_mode"] in {"oauth", "service_account", "local"}

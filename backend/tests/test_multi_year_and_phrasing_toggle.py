"""Tests for multi-year Excel ingestion (ALLOWED_YEARS) and per-request phrasing toggle."""

from __future__ import annotations

from datetime import date
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api.query import get_current_date
from app.config.settings import Settings
from app.database.init_db import init_db
from app.database.models import (
    ChunkIndexState,
    DailyProfit,
    DocumentChunk,
    PipelineConfigRecord,
    PipelineTrace,
    QueryAnalytic,
)
from app.database.repository import get_dataset_year_coverage
from app.database.session import db_transaction, get_session_factory
from app.ingestion.sync_service import sync_local_directory
from app.main import app
from app.pipeline.config_service import clear_config_cache
from app.rag.query_optimizer import get_query_cache


def _xlsx_bytes(date_str: str, profit: float) -> bytes:
    buf = BytesIO()
    pd.DataFrame({"Date": [date_str], "Profit": [profit]}).to_excel(
        buf, index=False, engine="openpyxl"
    )
    return buf.getvalue()


@pytest.fixture(autouse=True)
def clean_state():
    init_db()
    clear_config_cache()
    get_query_cache().clear()
    with db_transaction() as session:
        session.query(PipelineTrace).delete()
        session.query(QueryAnalytic).delete()
        session.query(DocumentChunk).delete()
        session.query(ChunkIndexState).delete()
        session.query(PipelineConfigRecord).delete()
        session.query(DailyProfit).delete()
    yield
    app.dependency_overrides.clear()
    clear_config_cache()
    get_query_cache().clear()
    with db_transaction() as session:
        session.query(PipelineTrace).delete()
        session.query(QueryAnalytic).delete()
        session.query(DocumentChunk).delete()
        session.query(ChunkIndexState).delete()
        session.query(PipelineConfigRecord).delete()
        session.query(DailyProfit).delete()


def test_multi_year_local_sync_with_allowed_years(tmp_path: Path):
    (tmp_path / "profit_2026-01-01.xlsx").write_bytes(_xlsx_bytes("2026-01-01", 10))
    (tmp_path / "profit_2027-01-01.xlsx").write_bytes(_xlsx_bytes("2027-01-01", 25))
    (tmp_path / "profit_2028-01-01.xlsx").write_bytes(_xlsx_bytes("2028-01-01", 99))

    cfg_26_27 = Settings(expected_year=2026, allowed_years_raw="2026,2027")
    res = sync_local_directory(directory=tmp_path, settings=cfg_26_27)
    assert res.files_added == 2
    assert res.files_failed == 1
    assert "outside allowed years [2026, 2027]" in res.errors[0].reason

    with get_session_factory()() as session:
        latest, years = get_dataset_year_coverage(session)
        assert latest == 2027
        assert years == [2026, 2027]

    # Unrestricted wildcard '*' allows 2028 as well
    cfg_any = Settings(expected_year=2026, allowed_years_raw="*")
    res2 = sync_local_directory(directory=tmp_path, settings=cfg_any)
    assert res2.files_added == 1
    assert res2.files_failed == 0


def test_query_respects_enable_llm_phrasing_false():
    sync_local_directory()
    app.dependency_overrides[get_current_date] = lambda: date(2026, 12, 9)

    with patch("app.calculation.answer_phrasing.get_cached_genai_adapter") as mock_adapter:
        with TestClient(app) as client:
            resp = client.post(
                "/api/query",
                json={"query": "first week January profit", "enable_llm_phrasing": False},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["answer_phrased_by_llm"] is False
            assert data["calculation"]["result_value"] == 28.0
            mock_adapter.assert_not_called()

"""Tests for schema migration, backfill script, and dynamic year coverage."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal

from sqlalchemy import inspect

from app.database.init_db import init_db
from app.database.models import DailyProfit, DocumentChunk
from app.database.repository import get_dataset_year_coverage
from app.database.session import db_transaction, get_engine, get_session_factory
from app.ingestion.sync_service import sync_local_directory
from app.pipeline.config_schema import ChunkingConfig
from app.rag.chunker import ChunkSourceRow, chunk_excel_rows
from migrations.backfill_chunk_metadata import backfill_document_chunks


def test_schema_has_metric_and_composite_index_and_allows_future_years():
    init_db()
    insp = inspect(get_engine())
    chunk_cols = {c["name"] for c in insp.get_columns("document_chunks")}
    assert "record_date" in chunk_cols
    assert "metric" in chunk_cols

    chunk_indexes = {ix["name"] for ix in insp.get_indexes("document_chunks")}
    assert "ix_document_chunks_record_date" in chunk_indexes
    assert "ix_document_chunks_active_record_date" in chunk_indexes

    dp_checks = {ck["name"] for ck in insp.get_check_constraints("daily_profits")}
    assert "ck_daily_profits_year_2026" not in dp_checks

    # Verify future year row can be inserted and detected by get_dataset_year_coverage
    with db_transaction() as session:
        session.query(DailyProfit).delete()
        now = datetime.now(timezone.utc)
        session.add(
            DailyProfit(
                date=date(2027, 4, 15),
                profit=Decimal("123.45"),
                drive_file_id="fut_1",
                file_name="profit_2027-04-15.xlsx",
                source_type="local",
                last_synced_at=now,
            )
        )

    with get_session_factory()() as session:
        latest, years = get_dataset_year_coverage(session)
        assert latest == 2027
        assert years == [2027]

    # Restore 365 local rows cleanly
    with db_transaction() as session:
        session.query(DailyProfit).delete()
    sync_local_directory()


def test_backfill_populates_missing_record_date_and_metric():
    init_db()
    with db_transaction() as session:
        session.query(DocumentChunk).filter(
            DocumentChunk.chunk_id == "test_backfill_chunk_1"
        ).delete()
        session.add(
            DocumentChunk(
                chunk_id="test_backfill_chunk_1",
                source_file_id="local:profit_2027-02-14.xlsx",
                file_name="profit_2027-02-14.xlsx",
                sheet_name="Sheet1",
                row_number=2,
                record_date=None,
                metric="",
                content="Profit on 2027-02-14 was Rs. 500",
                token_count=7,
                metadata_json={"file_name": "profit_2027-02-14.xlsx"},
                embedding_json=[0.1, 0.2],
                embedding_model="tfidf-local",
                embedding_dimensions=2,
                chunk_strategy="excel_row",
                chunk_size=400,
                chunk_overlap=50,
                index_version=1,
                is_active=True,
            )
        )

    with db_transaction() as session:
        summary = backfill_document_chunks(session)
        assert summary["dates_updated"] >= 1
        assert summary["metrics_updated"] >= 1

    with get_session_factory()() as session:
        row = (
            session.query(DocumentChunk)
            .filter(DocumentChunk.chunk_id == "test_backfill_chunk_1")
            .one()
        )
        assert row.record_date == date(2027, 2, 14)
        assert row.metric == "profit"

    with db_transaction() as session:
        session.query(DocumentChunk).filter(
            DocumentChunk.chunk_id == "test_backfill_chunk_1"
        ).delete()


def test_chunker_extracts_non_2026_dates_in_text_strategies():
    row = ChunkSourceRow(
        record_date=date(2028, 3, 5),
        profit=99.0,
        source_file_id="local:profit_2028-03-05.xlsx",
        file_name="profit_2028-03-05.xlsx",
        source_type="local",
    )
    chunks = chunk_excel_rows([row], ChunkingConfig(strategy="fixed_size", chunk_size=200, chunk_overlap=20))
    assert len(chunks) >= 1
    assert chunks[0].record_date == date(2028, 3, 5)
    assert chunks[0].metadata["metric"] == "profit"

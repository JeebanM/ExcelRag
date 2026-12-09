"""Tests for SQL metadata pre-filtered retrieval and top-k bypass/capping."""

from __future__ import annotations

from datetime import date
import logging

import pytest

from app.database.init_db import init_db
from app.database.models import ChunkIndexState, DailyProfit, DocumentChunk
from app.database.session import db_transaction, get_session_factory
from app.ingestion.sync_service import sync_local_directory
from app.pipeline.config_schema import PipelineConfig
from app.rag.retriever import retrieve_rag_candidates
from app.rag.vector_store import reindex_all_documents


@pytest.fixture(scope="module")
def seeded_chunks():
    init_db()
    with db_transaction() as session:
        session.query(DocumentChunk).delete()
        session.query(ChunkIndexState).delete()
        session.query(DailyProfit).delete()
    sync_local_directory()
    with get_session_factory()() as session:
        reindex_all_documents(session, PipelineConfig())
    yield
    with db_transaction() as session:
        session.query(DocumentChunk).delete()
        session.query(ChunkIndexState).delete()
        session.query(DailyProfit).delete()


def test_first_week_january_returns_exact_7_files_bypassing_top_k(seeded_chunks):
    cfg = PipelineConfig()
    cfg.retrieval.final_k = 3
    cfg.hybrid.final_candidate_count = 3

    with get_session_factory()() as session:
        res = retrieve_rag_candidates(
            session,
            "first week January profit",
            cfg,
            today=date(2026, 12, 9),
        )

    assert res.date_filter_applied is True
    assert res.date_start == "2026-01-01"
    assert res.date_end == "2026-01-07"
    assert "BETWEEN '2026-01-01' AND '2026-01-07'" in (res.sql_filter_applied or "")
    assert res.final_count == 7
    assert [c.file_name for c in res.candidates] == [
        f"profit_2026-01-0{d}.xlsx" for d in range(1, 8)
    ]
    assert all(c.record_date and c.record_date.startswith("2026-01-0") for c in res.candidates)


def test_temporal_retrieval_caps_and_logs_warning(seeded_chunks, caplog):
    cfg = PipelineConfig()
    cfg.temporal_filtering.max_files_cap = 5

    with caplog.at_level(logging.WARNING, logger="excelrag.retrieval"):
        with get_session_factory()() as session:
            res = retrieve_rag_candidates(
                session,
                "first week January profit",
                cfg,
                today=date(2026, 12, 9),
            )

    assert res.capped is True
    assert res.final_count == 5
    assert any("max_files_cap=5" in rec.message for rec in caplog.records)


def test_non_temporal_query_respects_final_k(seeded_chunks):
    cfg = PipelineConfig()
    cfg.retrieval.final_k = 5
    cfg.hybrid.final_candidate_count = 5

    with get_session_factory()() as session:
        res = retrieve_rag_candidates(
            session,
            "daily profit",
            cfg,
            today=date(2026, 12, 9),
        )

    assert res.date_filter_applied is False
    assert res.final_count == 5

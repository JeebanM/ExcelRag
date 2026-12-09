"""Tests for reranker threshold default, date-range skipping, dynamic final_k, and fallback."""

from __future__ import annotations

from app.pipeline.config_schema import PipelineConfig, RerankingConfig
from app.rag.reranker import rerank_candidates
from app.rag.retriever import RetrievedChunkCandidate


def _make_candidate(day: int, score: float = 0.015) -> RetrievedChunkCandidate:
    d_str = f"2026-01-{day:02d}"
    return RetrievedChunkCandidate(
        chunk_id=f"chk_{day}",
        content=f"Workbook: profit_{d_str}.xlsx\nDate: {d_str}\nProfit: Rs. {day}",
        score=score,
        dense_score=0.2,
        sparse_score=1.5,
        rank=day,
        source_file_id=f"local:profit_{d_str}.xlsx",
        file_name=f"profit_{d_str}.xlsx",
        sheet_name="Sheet1",
        row_number=2,
        record_date=d_str,
        token_count=12,
        metadata={"record_date": d_str},
        retrieval_method="hybrid",
    )


def test_default_score_threshold_is_0_3_and_old_configs_preserve_saved_value():
    fresh = RerankingConfig()
    assert fresh.score_threshold == 0.3

    legacy_saved = PipelineConfig.model_validate({"reranking": {"score_threshold": 0.0}})
    assert legacy_saved.reranking.score_threshold == 0.0


def test_reranker_skips_when_exact_date_range_matched_and_expands_final_k():
    cands = [_make_candidate(d) for d in range(1, 8)]
    cfg = RerankingConfig(
        enabled=True,
        provider="gemini_reranker",
        model="gemini-3.5-flash-lite",
        final_k=5,
    )
    out = rerank_candidates(
        "first week January profit",
        cands,
        cfg,
        date_filter_applied=True,
        date_start="2026-01-01",
        date_end="2026-01-07",
        sql_filter_applied="WHERE is_active = TRUE AND record_date BETWEEN '2026-01-01' AND '2026-01-07'",
    )
    assert out.skipped is True
    assert out.skip_reason == "exact_date_range_matched"
    assert out.effective_final_k == 7
    assert out.output_count == 7
    assert out.latency_ms == 0.0
    assert all(item.in_date_range for item in out.comparisons)


def test_gemini_reranker_uses_real_scores_and_filters_by_threshold():
    cands = [_make_candidate(1), _make_candidate(2), _make_candidate(3)]

    class StubScorer:
        def score_candidates(self, *, query, items, model, timeout_seconds):
            return {
                "chk_1": 0.91,
                "chk_2": 0.15,  # below 0.3 -> filtered out
                "chk_3": 0.62,
            }

    cfg = RerankingConfig(
        enabled=True,
        provider="gemini_reranker",
        model="gemini-3.5-flash-lite",
        final_k=5,
        score_threshold=0.3,
    )
    out = rerank_candidates(
        "profit margin explanation",
        cands,
        cfg,
        date_filter_applied=False,
        scorer=StubScorer(),
    )
    assert out.skipped is False
    assert out.filtered_out_count == 1
    assert [c.chunk_id for c in out.candidates] == ["chk_1", "chk_3"]
    assert [c.score for c in out.candidates] == [0.91, 0.62]


def test_reranker_failure_falls_back_to_original_order_without_dropping_candidates():
    cands = [_make_candidate(1, score=0.016), _make_candidate(2, score=0.012)]

    class FailingScorer:
        def score_candidates(self, **kwargs):
            raise RuntimeError("503 unavailable")

    cfg = RerankingConfig(
        enabled=True,
        provider="gemini_reranker",
        model="gemini-3.5-flash-lite",
        score_threshold=0.3,
        fallback_behavior="keep_original_order",
    )
    out = rerank_candidates(
        "profit margin explanation",
        cands,
        cfg,
        date_filter_applied=False,
        scorer=FailingScorer(),
    )
    assert out.fallback_triggered is True
    assert "503 unavailable" in (out.error_message or "")
    assert [c.chunk_id for c in out.candidates] == ["chk_1", "chk_2"]

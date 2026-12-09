"""Configurable Dense, Sparse BM25, Hybrid (RRF/Weighted), Metadata, and MMR retriever."""

from __future__ import annotations

import calendar
from collections import Counter
from datetime import date
import logging
import math
import re
import time
from typing import Any

from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.config import Settings
from app.database.models import ChunkIndexState, DocumentChunk
from app.database.repository import get_dataset_year_coverage
from app.llm.query_parser import TokenUsageMetrics
from app.pipeline.config_schema import PipelineConfig
from app.query_understanding.temporal import TemporalParseResult, parse_temporal_query
from app.rag.embeddings import compute_similarity, embed_texts
from app.rag.vector_store import get_active_chunks, reindex_all_documents

logger = logging.getLogger("excelrag.retrieval")


class RetrievedChunkCandidate(BaseModel):
    chunk_id: str
    content: str
    score: float
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rank: int
    source_file_id: str
    file_name: str
    sheet_name: str
    row_number: int
    record_date: str | None = None
    token_count: int
    metadata: dict[str, Any]
    retrieval_method: str


class RagRetrievalOutcome(BaseModel):
    query: str
    retrieval_method: str
    fusion_algorithm: str | None = None
    dense_candidates: int
    sparse_candidates: int
    total_candidates_before_k: int
    final_count: int
    dense_latency_ms: float
    sparse_latency_ms: float
    fusion_latency_ms: float
    total_latency_ms: float
    auto_indexed: bool = False
    date_filter_applied: bool = False
    date_start: str | None = None
    date_end: str | None = None
    sql_filter_applied: str | None = None
    capped: bool = False
    max_files_cap: int | None = None
    parsed_temporal: TemporalParseResult | None = None
    embedding_usage: TokenUsageMetrics | None = None
    candidates: list[RetrievedChunkCandidate]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _bm25_scores(
    query: str, chunks: list[DocumentChunk], *, k1: float = 1.5, b: float = 0.75
) -> dict[int, float]:
    """Compute BM25 Okapi relevance scores across indexed DocumentChunk rows."""
    q_terms = _tokenize(query)
    if not q_terms or not chunks:
        return {}

    doc_tokens: list[list[str]] = [_tokenize(c.content) for c in chunks]
    n_docs = len(chunks)
    avgdl = sum(len(dt) for dt in doc_tokens) / max(1, n_docs)

    df: Counter[str] = Counter()
    for dt in doc_tokens:
        for term in set(dt):
            df[term] += 1

    scores: dict[int, float] = {}
    for chunk, dt in zip(chunks, doc_tokens):
        if not dt:
            scores[chunk.id] = 0.0
            continue
        tf = Counter(dt)
        dl = len(dt)
        score = 0.0
        for term in q_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            doc_freq = df.get(term, 0)
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(1e-9, avgdl)))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        scores[chunk.id] = score
    return scores


def _matches_metadata_filters(
    chunk: DocumentChunk, filters: dict[str, Any]
) -> bool:
    if not filters:
        return True
    meta = chunk.metadata_json or {}
    for key, expected in filters.items():
        if expected is None or expected == "":
            continue
        if key == "start_date":
            if chunk.record_date is None or chunk.record_date.isoformat() < str(expected):
                return False
            continue
        if key == "end_date":
            if chunk.record_date is None or chunk.record_date.isoformat() > str(expected):
                return False
            continue
        actual = meta.get(key)
        if actual is None and hasattr(chunk, key):
            actual = getattr(chunk, key)
        if str(actual).lower() != str(expected).lower():
            return False
    return True


def _normalize_scores(raw_map: dict[int, float]) -> dict[int, float]:
    if not raw_map:
        return {}
    vals = list(raw_map.values())
    lo, hi = min(vals), max(vals)
    if hi - lo <= 1e-12:
        return {k: (1.0 if v > 0 else 0.0) for k, v in raw_map.items()}
    return {k: (v - lo) / (hi - lo) for k, v in raw_map.items()}


def _resolve_sql_date_bounds(
    temporal: TemporalParseResult | None,
    metadata_filters: dict[str, Any],
) -> tuple[date | None, date | None, str | None]:
    """Combine parsed temporal dates and explicit metadata_filters into SQL bounds."""
    start_dt = temporal.date_start if temporal else None
    end_dt = temporal.date_end if temporal else None

    raw_start = metadata_filters.get("start_date")
    raw_end = metadata_filters.get("end_date")
    raw_month = str(metadata_filters.get("month") or "").strip()

    if raw_month and re.fullmatch(r"\d{4}-\d{2}", raw_month):
        y, m = int(raw_month[:4]), int(raw_month[5:7])
        if 1 <= m <= 12:
            m_start = date(y, m, 1)
            m_end = date(y, m, calendar.monthrange(y, m)[1])
            start_dt = max(start_dt, m_start) if start_dt else m_start
            end_dt = min(end_dt, m_end) if end_dt else m_end

    if raw_start:
        try:
            fs = date.fromisoformat(str(raw_start)[:10])
            start_dt = max(start_dt, fs) if start_dt else fs
        except ValueError:
            pass
    if raw_end:
        try:
            fe = date.fromisoformat(str(raw_end)[:10])
            end_dt = min(end_dt, fe) if end_dt else fe
        except ValueError:
            pass

    if start_dt is not None and end_dt is not None:
        sql_desc = (
            f"WHERE is_active = TRUE AND record_date BETWEEN "
            f"'{start_dt.isoformat()}' AND '{end_dt.isoformat()}'"
        )
        return start_dt, end_dt, sql_desc
    return start_dt, end_dt, None


def retrieve_rag_candidates(
    session: Session,
    query: str,
    config: PipelineConfig,
    *,
    settings: Settings | None = None,
    query_variants: list[str] | None = None,
    temporal_parse: TemporalParseResult | None = None,
    today: date | None = None,
) -> RagRetrievalOutcome:
    """Execute SQL metadata pre-filtered + Dense/Sparse/Hybrid/MMR retrieval."""
    t_total_start = time.perf_counter()
    auto_indexed = False

    state = session.get(ChunkIndexState, 1)
    if state is None or state.total_chunks == 0:
        existing_any = get_active_chunks(session, limit=1)
        if not existing_any:
            reindex_res = reindex_all_documents(session, config, settings=settings)
            if reindex_res.total_chunks > 0:
                auto_indexed = True

    temporal_cfg = config.temporal_filtering
    resolved_temporal = temporal_parse
    if resolved_temporal is None and temporal_cfg.enabled:
        latest_year, available_years = get_dataset_year_coverage(session)
        clock_today = today or date.today()
        resolved_temporal = parse_temporal_query(
            query,
            today=clock_today,
            latest_data_year=latest_year,
            available_years=available_years,
            default_year_behavior=temporal_cfg.default_year_behavior,
            first_week_days=temporal_cfg.first_week_days,
            use_llm_fallback=False,
            settings=settings,
        )

    sql_start, sql_end, sql_filter_desc = _resolve_sql_date_bounds(
        resolved_temporal if temporal_cfg.enabled else None,
        config.retrieval.metadata_filters,
    )
    date_filter_applied = sql_start is not None and sql_end is not None

    max_cap = temporal_cfg.max_files_cap if date_filter_applied else None
    query_limit = (max_cap + 1) if max_cap is not None else None

    # Hard SQL WHERE record_date BETWEEN start AND end BEFORE vector/keyword search
    sql_chunks = get_active_chunks(
        session,
        start_date=sql_start,
        end_date=sql_end,
        limit=query_limit,
    )

    capped = False
    if max_cap is not None and len(sql_chunks) > max_cap:
        logger.warning(
            "Temporal retrieval for %s..%s exceeded max_files_cap=%d; truncating results.",
            sql_start.isoformat() if sql_start else None,
            sql_end.isoformat() if sql_end else None,
            max_cap,
        )
        sql_chunks = sql_chunks[:max_cap]
        capped = True

    filtered_chunks = [
        c for c in sql_chunks if _matches_metadata_filters(c, config.retrieval.metadata_filters)
    ]

    if not filtered_chunks:
        return RagRetrievalOutcome(
            query=query,
            retrieval_method=config.retrieval.strategy,
            fusion_algorithm=config.hybrid.fusion_algorithm if config.hybrid.enabled else None,
            dense_candidates=0,
            sparse_candidates=0,
            total_candidates_before_k=0,
            final_count=0,
            dense_latency_ms=0.0,
            sparse_latency_ms=0.0,
            fusion_latency_ms=0.0,
            total_latency_ms=round((time.perf_counter() - t_total_start) * 1000.0, 3),
            auto_indexed=auto_indexed,
            date_filter_applied=date_filter_applied,
            date_start=sql_start.isoformat() if sql_start else None,
            date_end=sql_end.isoformat() if sql_end else None,
            sql_filter_applied=sql_filter_desc,
            capped=capped,
            max_files_cap=max_cap,
            parsed_temporal=resolved_temporal,
            candidates=[],
        )

    strategy = config.retrieval.strategy
    use_hybrid = (
        strategy == "hybrid"
        or (strategy == "mmr" and config.hybrid.enabled)
        or (strategy == "metadata_filtered" and config.hybrid.enabled)
    )
    run_dense = strategy in {"dense", "hybrid", "mmr", "metadata_filtered"} or use_hybrid
    run_sparse = strategy in {"sparse_bm25", "hybrid", "mmr", "metadata_filtered"} or use_hybrid

    queries = [q for q in (query_variants or [query]) if q.strip()] or [query]
    chunk_by_id = {c.id: c for c in filtered_chunks}

    dense_raw: dict[int, float] = {}
    dense_ms = 0.0
    emb_usage: TokenUsageMetrics | None = None
    if run_dense:
        t_d0 = time.perf_counter()
        q_emb_res = embed_texts(queries, config.embedding, settings=settings)
        emb_usage = q_emb_res.usage
        for q_vec in q_emb_res.vectors:
            for c in filtered_chunks:
                if len(c.embedding_json) == len(q_vec):
                    sim = compute_similarity(
                        q_vec, c.embedding_json, metric=config.retrieval.similarity_metric
                    )
                    if c.id not in dense_raw or sim > dense_raw[c.id]:
                        dense_raw[c.id] = sim
        dense_ms = round((time.perf_counter() - t_d0) * 1000.0, 3)

    sparse_raw: dict[int, float] = {}
    sparse_ms = 0.0
    if run_sparse:
        t_s0 = time.perf_counter()
        for q_text in queries:
            q_scores = _bm25_scores(q_text, filtered_chunks)
            for cid, sc in q_scores.items():
                if cid not in sparse_raw or sc > sparse_raw[cid]:
                    sparse_raw[cid] = sc
        sparse_ms = round((time.perf_counter() - t_s0) * 1000.0, 3)

    t_f0 = time.perf_counter()
    if date_filter_applied:
        # Bypass top-k limits when a non-empty date range is active
        dense_limit = len(filtered_chunks)
        sparse_limit = len(filtered_chunks)
    else:
        dense_limit = (
            config.hybrid.dense_candidate_count
            if use_hybrid
            else config.retrieval.dense_k
        )
        sparse_limit = (
            config.hybrid.sparse_candidate_count
            if use_hybrid
            else config.retrieval.sparse_k
        )

    dense_ranked = sorted(
        dense_raw.items(), key=lambda kv: kv[1], reverse=True
    )[: (dense_limit if date_filter_applied else max(dense_limit, config.retrieval.candidate_count))]
    sparse_ranked = sorted(
        sparse_raw.items(), key=lambda kv: kv[1], reverse=True
    )[: (sparse_limit if date_filter_applied else max(sparse_limit, config.retrieval.candidate_count))]

    combined_scores: dict[int, float] = {}
    fusion_used: str | None = None

    if strategy == "dense" or (run_dense and not run_sparse):
        combined_scores = dict(dense_ranked)
    elif strategy == "sparse_bm25" or (run_sparse and not run_dense):
        combined_scores = dict(sparse_ranked)
    else:
        fusion_used = config.hybrid.fusion_algorithm
        if fusion_used == "rrf":
            rrf_k = config.hybrid.rrf_k
            w_d = config.hybrid.dense_weight
            w_s = config.hybrid.sparse_weight
            for rank_idx, (cid, _) in enumerate(dense_ranked, start=1):
                combined_scores[cid] = combined_scores.get(cid, 0.0) + (
                    w_d / (rrf_k + rank_idx)
                )
            for rank_idx, (cid, _) in enumerate(sparse_ranked, start=1):
                combined_scores[cid] = combined_scores.get(cid, 0.0) + (
                    w_s / (rrf_k + rank_idx)
                )
        else:
            norm_d = _normalize_scores(dict(dense_ranked))
            norm_s = _normalize_scores(dict(sparse_ranked))
            total_w = max(1e-9, config.hybrid.dense_weight + config.hybrid.sparse_weight)
            w_d = config.hybrid.dense_weight / total_w
            w_s = config.hybrid.sparse_weight / total_w
            all_ids = set(norm_d.keys()) | set(norm_s.keys())
            for cid in all_ids:
                combined_scores[cid] = (w_d * norm_d.get(cid, 0.0)) + (
                    w_s * norm_s.get(cid, 0.0)
                )

    # Ensure every SQL-matched in-range chunk is preserved when a date filter is active
    if date_filter_applied:
        for chunk in filtered_chunks:
            combined_scores.setdefault(chunk.id, 1.0)
        ordered_ids = [c.id for c in filtered_chunks]
        final_k = len(ordered_ids)
        final_ids = ordered_ids[:final_k]
    else:
        if config.retrieval.min_similarity > 0.0:
            combined_scores = {
                cid: sc
                for cid, sc in combined_scores.items()
                if (
                    dense_raw.get(cid, 0.0) >= config.retrieval.min_similarity
                    if run_dense
                    else sc >= config.retrieval.min_similarity
                )
            }

        ordered_ids = [
            cid
            for cid, _ in sorted(
                combined_scores.items(), key=lambda kv: kv[1], reverse=True
            )
        ]

        final_k = min(
            config.retrieval.final_k,
            config.hybrid.final_candidate_count if use_hybrid else config.retrieval.final_k,
        )
        if strategy == "mmr" and len(ordered_ids) > 1:
            lam = config.retrieval.mmr_lambda
            pool = ordered_ids[: max(config.retrieval.candidate_count, final_k * 2)]
            selected: list[int] = []
            remaining = list(pool)
            norm_rel = _normalize_scores({cid: combined_scores[cid] for cid in pool})
            while remaining and len(selected) < final_k:
                if not selected:
                    best = max(remaining, key=lambda c: norm_rel.get(c, 0.0))
                else:
                    def _mmr_val(cid: int) -> float:
                        cand_vec = chunk_by_id[cid].embedding_json
                        max_sim = max(
                            compute_similarity(
                                cand_vec,
                                chunk_by_id[sel].embedding_json,
                                metric=config.retrieval.similarity_metric,
                            )
                            for sel in selected
                        )
                        return lam * norm_rel.get(cid, 0.0) - (1.0 - lam) * max_sim

                    best = max(remaining, key=_mmr_val)
                selected.append(best)
                remaining.remove(best)
            final_ids = selected
        else:
            final_ids = ordered_ids[:final_k]

    fusion_ms = round((time.perf_counter() - t_f0) * 1000.0, 3)

    candidates = [
        RetrievedChunkCandidate(
            chunk_id=chunk_by_id[cid].chunk_id,
            content=chunk_by_id[cid].content,
            score=round(combined_scores[cid], 6),
            dense_score=round(dense_raw.get(cid, 0.0), 6),
            sparse_score=round(sparse_raw.get(cid, 0.0), 6),
            rank=idx,
            source_file_id=chunk_by_id[cid].source_file_id,
            file_name=chunk_by_id[cid].file_name,
            sheet_name=chunk_by_id[cid].sheet_name,
            row_number=chunk_by_id[cid].row_number,
            record_date=(
                chunk_by_id[cid].record_date.isoformat()
                if chunk_by_id[cid].record_date
                else None
            ),
            token_count=chunk_by_id[cid].token_count,
            metadata=chunk_by_id[cid].metadata_json,
            retrieval_method=strategy,
        )
        for idx, cid in enumerate(final_ids, start=1)
    ]

    total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 3)
    return RagRetrievalOutcome(
        query=query,
        retrieval_method=strategy,
        fusion_algorithm=fusion_used,
        dense_candidates=len(dense_ranked),
        sparse_candidates=len(sparse_ranked),
        total_candidates_before_k=len(ordered_ids),
        final_count=len(candidates),
        dense_latency_ms=dense_ms,
        sparse_latency_ms=sparse_ms,
        fusion_latency_ms=fusion_ms,
        total_latency_ms=total_ms,
        auto_indexed=auto_indexed,
        date_filter_applied=date_filter_applied,
        date_start=sql_start.isoformat() if sql_start else None,
        date_end=sql_end.isoformat() if sql_end else None,
        sql_filter_applied=sql_filter_desc,
        capped=capped,
        max_files_cap=max_cap,
        parsed_temporal=resolved_temporal,
        embedding_usage=emb_usage,
        candidates=candidates,
    )

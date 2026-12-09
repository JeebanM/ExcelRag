"""Configurable RAG reranker (local cross-feature scorer + structured Gemini scorer)."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Protocol, Sequence

from google import genai
from google.genai import types
from pydantic import BaseModel

from app.config import Settings
from app.llm.query_parser import TokenUsageMetrics, get_effective_gemini_api_key
from app.pipeline.config_schema import RerankingConfig
from app.query_understanding.temporal import TemporalParseResult
from app.rag.retriever import RetrievedChunkCandidate

logger = logging.getLogger("excelrag.reranker")


class GeminiRerankScorerProtocol(Protocol):
    """Protocol allowing unit tests to inject a deterministic Gemini rerank scorer."""

    def score_candidates(
        self,
        *,
        query: str,
        items: list[dict[str, Any]],
        model: str,
        timeout_seconds: float,
    ) -> dict[str, float]: ...


class RerankComparisonItem(BaseModel):
    chunk_id: str
    file_name: str
    record_date: str | None = None
    before_rank: int
    after_rank: int
    original_score: float
    rerank_score: float
    in_date_range: bool = True
    content_preview: str


class RerankOutcome(BaseModel):
    enabled: bool
    skipped: bool
    skip_reason: str | None = None
    provider: str
    model: str
    strategy: str
    input_count: int
    output_count: int
    effective_final_k: int = 0
    score_threshold_applied: float = 0.0
    filtered_out_count: int = 0
    out_of_range_count: int = 0
    date_filter_applied: bool = False
    date_start: str | None = None
    date_end: str | None = None
    sql_filter_applied: str | None = None
    parsed_temporal: TemporalParseResult | None = None
    usage: TokenUsageMetrics | None = None
    latency_ms: float
    fallback_triggered: bool = False
    error_message: str | None = None
    candidates: list[RetrievedChunkCandidate]
    comparisons: list[RerankComparisonItem]


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _is_in_date_range(
    record_date: str | None,
    date_start: str | None,
    date_end: str | None,
) -> bool:
    if not date_start or not date_end:
        return True
    if not record_date:
        return False
    return date_start <= record_date <= date_end


def _local_cross_score(
    query: str,
    candidate: RetrievedChunkCandidate,
    *,
    normalized_base: float | None = None,
) -> float:
    """Compute cross-feature relevance score combining lexical overlap, phrase, and retrieval score."""
    q_tokens = _tokenize(query)
    c_tokens = _tokenize(candidate.content)
    if not q_tokens:
        return candidate.score

    overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
    q_nums = {t for t in q_tokens if any(ch.isdigit() for ch in t)}
    c_nums = {t for t in c_tokens if any(ch.isdigit() for ch in t)}
    numeric_bonus = (len(q_nums & c_nums) / max(1, len(q_nums))) if q_nums else 0.0
    phrase_bonus = 0.15 if query.strip().lower() in candidate.content.lower() else 0.0

    base = (
        min(1.0, max(0.0, normalized_base))
        if normalized_base is not None
        else min(1.0, max(0.0, candidate.score))
    )
    combined = (0.45 * overlap) + (0.20 * numeric_bonus) + (0.25 * base) + phrase_bonus
    return round(min(1.0, combined), 6)


def _gemini_relevance_scores(
    query: str,
    candidates: Sequence[RetrievedChunkCandidate],
    config: RerankingConfig,
    *,
    settings: Settings | None = None,
    scorer: GeminiRerankScorerProtocol | None = None,
) -> tuple[dict[str, float], TokenUsageMetrics | None]:
    items = [
        {
            "chunk_id": c.chunk_id,
            "file_name": c.file_name,
            "record_date": c.record_date,
            "text": c.content[:400],
        }
        for c in candidates[: config.batch_size]
    ]

    if scorer is not None:
        t_sc = time.perf_counter()
        raw_scores = scorer.score_candidates(
            query=query,
            items=items,
            model=config.model,
            timeout_seconds=config.timeout_seconds,
        )
        return (
            {
                str(k): round(max(0.0, min(1.0, float(v))), 6)
                for k, v in raw_scores.items()
            },
            TokenUsageMetrics(
                model_name=config.model,
                input_tokens=None,
                output_tokens=None,
                total_tokens=None,
                usage_available=False,
                is_estimated=False,
                llm_latency_ms=max(1, int((time.perf_counter() - t_sc) * 1000)),
            ),
        )

    api_key = get_effective_gemini_api_key(settings)
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required for gemini_reranker.")

    timeout_ms = max(1000, int(config.timeout_seconds * 1000))
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )

    prompt = (
        f"Query: {query}\n"
        "Score each candidate independently on a continuous relevance scale from 0.0 to 1.0 "
        "(0.0=irrelevant, 0.3=weakly related, 0.7=relevant, 1.0=exact match). "
        "Do NOT return rank-derived placeholders.\n"
        f"Candidates:\n{json.dumps(items)}"
    )
    schema = {
        "type": "object",
        "properties": {
            "scores": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "chunk_id": {"type": "string"},
                        "score": {"type": "number"},
                    },
                    "required": ["chunk_id", "score"],
                },
            }
        },
        "required": ["scores"],
    }

    t_call = time.perf_counter()
    interaction = client.interactions.create(
        model=config.model,
        input=prompt,
        system_instruction=(
            "You are a precision document relevance scorer. Return a real 0.0-1.0 "
            "relevance score for every chunk_id in JSON."
        ),
        store=False,
        automatic_continuation=False,
        timeout=config.timeout_seconds,
        generation_config={"temperature": 0.0, "max_output_tokens": 512},
        response_format={"type": "text", "mime_type": "application/json", "schema": schema},
    )
    call_ms = max(1, int((time.perf_counter() - t_call) * 1000))
    u = getattr(interaction, "usage", None)
    if u is not None:
        in_tok = int(getattr(u, "total_input_tokens", None) or 0)
        out_tok = int(getattr(u, "total_output_tokens", None) or 0)
        thought_tok = int(getattr(u, "total_thought_tokens", None) or 0)
        cached_raw = getattr(u, "total_cached_tokens", None) or getattr(u, "cached_content_token_count", None)
        rerank_usage = TokenUsageMetrics(
            model_name=config.model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=int(getattr(u, "total_tokens", None) or (in_tok + out_tok + thought_tok)),
            cached_content_tokens=int(cached_raw) if cached_raw is not None else None,
            thought_tokens=thought_tok,
            usage_available=True,
            is_estimated=False,
            llm_latency_ms=call_ms,
        )
    else:
        rerank_usage = TokenUsageMetrics(
            model_name=config.model,
            input_tokens=None,
            output_tokens=None,
            total_tokens=None,
            usage_available=False,
            is_estimated=False,
            llm_latency_ms=call_ms,
        )

    payload = json.loads(interaction.output_text or "{}")
    parsed_scores = {
        str(row["chunk_id"]): round(max(0.0, min(1.0, float(row["score"]))), 6)
        for row in payload.get("scores", [])
    }
    if not parsed_scores:
        raise RuntimeError("Gemini reranker returned empty relevance scores.")
    return parsed_scores, rerank_usage


def rerank_candidates(
    query: str,
    candidates: Sequence[RetrievedChunkCandidate],
    config: RerankingConfig,
    *,
    settings: Settings | None = None,
    date_filter_applied: bool = False,
    date_start: str | None = None,
    date_end: str | None = None,
    sql_filter_applied: str | None = None,
    parsed_temporal: TemporalParseResult | None = None,
    scorer: GeminiRerankScorerProtocol | None = None,
) -> RerankOutcome:
    """Rerank non-temporal chunks or skip cleanly when an exact date range already matched."""
    all_candidates = list(candidates)
    effective_final_k = (
        max(config.final_k, len(all_candidates))
        if date_filter_applied
        else config.final_k
    )
    pool = all_candidates if date_filter_applied else all_candidates[: config.candidate_count]

    def _build_passthrough(skip_reason: str, *, enabled_flag: bool) -> RerankOutcome:
        kept = pool[:effective_final_k]
        comparisons: list[RerankComparisonItem] = []
        out_of_range = 0
        for idx, c in enumerate(kept, start=1):
            in_range = _is_in_date_range(c.record_date, date_start, date_end)
            if not in_range:
                out_of_range += 1
            comparisons.append(
                RerankComparisonItem(
                    chunk_id=c.chunk_id,
                    file_name=c.file_name,
                    record_date=c.record_date,
                    before_rank=idx,
                    after_rank=idx,
                    original_score=c.score,
                    rerank_score=c.score,
                    in_date_range=in_range,
                    content_preview=c.content[:140],
                )
            )
        return RerankOutcome(
            enabled=enabled_flag,
            skipped=True,
            skip_reason=skip_reason,
            provider=config.provider,
            model=config.model,
            strategy=config.strategy,
            input_count=len(pool),
            output_count=len(kept),
            effective_final_k=effective_final_k,
            score_threshold_applied=config.score_threshold,
            filtered_out_count=0,
            out_of_range_count=out_of_range,
            date_filter_applied=date_filter_applied,
            date_start=date_start,
            date_end=date_end,
            sql_filter_applied=sql_filter_applied,
            parsed_temporal=parsed_temporal,
            latency_ms=0.0,
            candidates=kept,
            comparisons=comparisons,
        )

    if not config.enabled:
        return _build_passthrough("reranking_disabled", enabled_flag=False)

    # Skip LLM/reranker when SQL date filter already returned exact requested range
    all_in_range = bool(pool) and all(
        _is_in_date_range(c.record_date, date_start, date_end) for c in pool
    )
    if date_filter_applied and (not pool or all_in_range):
        return _build_passthrough("exact_date_range_matched", enabled_flag=True)

    t0 = time.perf_counter()
    if not pool:
        return RerankOutcome(
            enabled=True,
            skipped=False,
            provider=config.provider,
            model=config.model,
            strategy=config.strategy,
            input_count=0,
            output_count=0,
            effective_final_k=effective_final_k,
            score_threshold_applied=config.score_threshold,
            date_filter_applied=date_filter_applied,
            date_start=date_start,
            date_end=date_end,
            sql_filter_applied=sql_filter_applied,
            parsed_temporal=parsed_temporal,
            latency_ms=0.0,
            candidates=[],
            comparisons=[],
        )

    fallback_triggered = False
    error_message: str | None = None
    rerank_usage: TokenUsageMetrics | None = None
    scored_pairs: list[tuple[RetrievedChunkCandidate, int, float]] = []

    if config.provider == "gemini_reranker":
        try:
            score_map, rerank_usage = _gemini_relevance_scores(
                query, pool, config, settings=settings, scorer=scorer
            )
            for idx, cand in enumerate(pool, start=1):
                new_score = score_map.get(cand.chunk_id, 0.0)
                scored_pairs.append((cand, idx, new_score))
        except Exception as exc:
            if config.fallback_behavior == "raise_error":
                raise
            logger.warning("Gemini reranker failed; keeping original retrieval order: %s", exc)
            fallback_triggered = True
            error_message = str(exc)
            for idx, cand in enumerate(pool, start=1):
                scored_pairs.append((cand, idx, cand.score))
    else:
        raw_scores = [c.score for c in pool]
        lo, hi = min(raw_scores), max(raw_scores)
        for idx, cand in enumerate(pool, start=1):
            norm_base = (
                (cand.score - lo) / (hi - lo)
                if (hi - lo) > 1e-12
                else (1.0 if cand.score > 0 else 0.0)
            )
            scored_pairs.append(
                (cand, idx, _local_cross_score(query, cand, normalized_base=norm_base))
            )

    if fallback_triggered:
        # Preserve original retrieval order without threshold-dropping all RRF candidates
        filtered = list(scored_pairs)
        filtered_out_count = 0
    else:
        filtered = [
            (cand, before_rank, new_score)
            for cand, before_rank, new_score in scored_pairs
            if new_score >= config.score_threshold
        ]
        filtered_out_count = len(scored_pairs) - len(filtered)
        filtered.sort(key=lambda item: item[2], reverse=True)

    top = filtered[:effective_final_k]

    reranked_candidates: list[RetrievedChunkCandidate] = []
    comparisons: list[RerankComparisonItem] = []
    out_of_range_count = 0

    for after_rank, (cand, before_rank, new_score) in enumerate(top, start=1):
        in_range = _is_in_date_range(cand.record_date, date_start, date_end)
        if not in_range:
            out_of_range_count += 1
        updated = cand.model_copy(update={"rank": after_rank, "score": new_score})
        reranked_candidates.append(updated)
        comparisons.append(
            RerankComparisonItem(
                chunk_id=cand.chunk_id,
                file_name=cand.file_name,
                record_date=cand.record_date,
                before_rank=before_rank,
                after_rank=after_rank,
                original_score=cand.score,
                rerank_score=new_score,
                in_date_range=in_range,
                content_preview=cand.content[:140],
            )
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return RerankOutcome(
        enabled=True,
        skipped=False,
        provider=config.provider,
        model=config.model,
        strategy=config.strategy,
        input_count=len(pool),
        output_count=len(reranked_candidates),
        effective_final_k=effective_final_k,
        score_threshold_applied=config.score_threshold,
        filtered_out_count=filtered_out_count,
        out_of_range_count=out_of_range_count,
        date_filter_applied=date_filter_applied,
        date_start=date_start,
        date_end=date_end,
        sql_filter_applied=sql_filter_applied,
        parsed_temporal=parsed_temporal,
        usage=rerank_usage,
        latency_ms=elapsed_ms,
        fallback_triggered=fallback_triggered,
        error_message=error_message,
        candidates=reranked_candidates,
        comparisons=comparisons,
    )

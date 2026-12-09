"""Configurable RAG reranker (local cross-feature scorer + optional Gemini listwise)."""

from __future__ import annotations

import json
import re
import time
from typing import Sequence

from google import genai
from google.genai import types
from pydantic import BaseModel

from app.config import Settings
from app.llm.query_parser import get_effective_gemini_api_key
from app.pipeline.config_schema import RerankingConfig
from app.rag.retriever import RetrievedChunkCandidate


class RerankComparisonItem(BaseModel):
    chunk_id: str
    file_name: str
    record_date: str | None = None
    before_rank: int
    after_rank: int
    original_score: float
    rerank_score: float
    content_preview: str


class RerankOutcome(BaseModel):
    enabled: bool
    skipped: bool
    provider: str
    model: str
    strategy: str
    input_count: int
    output_count: int
    latency_ms: float
    fallback_triggered: bool = False
    error_message: str | None = None
    candidates: list[RetrievedChunkCandidate]
    comparisons: list[RerankComparisonItem]


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _local_cross_score(
    query: str,
    candidate: RetrievedChunkCandidate,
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

    base = min(1.0, max(0.0, candidate.score))
    combined = (0.45 * overlap) + (0.20 * numeric_bonus) + (0.25 * base) + phrase_bonus
    return round(min(1.0, combined), 6)


def _gemini_listwise_scores(
    query: str,
    candidates: Sequence[RetrievedChunkCandidate],
    config: RerankingConfig,
    settings: Settings | None = None,
) -> dict[str, float]:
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

    items = [
        {"chunk_id": c.chunk_id, "text": c.content[:400]}
        for c in candidates[: config.batch_size]
    ]
    prompt = (
        f"Query: {query}\n"
        f"Score relevance from 0.0 to 1.0 for each chunk:\n{json.dumps(items)}"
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

    interaction = client.interactions.create(
        model=config.model,
        input=prompt,
        system_instruction="Return relevance scores between 0.0 and 1.0 for each chunk_id.",
        store=False,
        automatic_continuation=False,
        timeout=config.timeout_seconds,
        response_format={"type": "text", "mime_type": "application/json", "schema": schema},
    )
    payload = json.loads(interaction.output_text or "{}")
    return {
        str(row["chunk_id"]): max(0.0, min(1.0, float(row["score"])))
        for row in payload.get("scores", [])
    }


def rerank_candidates(
    query: str,
    candidates: Sequence[RetrievedChunkCandidate],
    config: RerankingConfig,
    *,
    settings: Settings | None = None,
) -> RerankOutcome:
    """Rerank retrieved chunks when enabled; otherwise skip cleanly preserving order."""
    pool = list(candidates[: config.candidate_count])

    if not config.enabled:
        comparisons = [
            RerankComparisonItem(
                chunk_id=c.chunk_id,
                file_name=c.file_name,
                record_date=c.record_date,
                before_rank=idx,
                after_rank=idx,
                original_score=c.score,
                rerank_score=c.score,
                content_preview=c.content[:140],
            )
            for idx, c in enumerate(pool, start=1)
        ]
        return RerankOutcome(
            enabled=False,
            skipped=True,
            provider=config.provider,
            model=config.model,
            strategy=config.strategy,
            input_count=len(pool),
            output_count=len(pool),
            latency_ms=0.0,
            candidates=pool,
            comparisons=comparisons,
        )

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
            latency_ms=0.0,
            candidates=[],
            comparisons=[],
        )

    fallback_triggered = False
    error_message: str | None = None
    scored_pairs: list[tuple[RetrievedChunkCandidate, int, float]] = []

    if config.provider == "gemini_reranker":
        try:
            score_map = _gemini_listwise_scores(query, pool, config, settings=settings)
            for idx, cand in enumerate(pool, start=1):
                new_score = score_map.get(cand.chunk_id, _local_cross_score(query, cand))
                scored_pairs.append((cand, idx, new_score))
        except Exception as exc:
            if config.fallback_behavior == "raise_error":
                raise
            fallback_triggered = True
            error_message = str(exc)
            for idx, cand in enumerate(pool, start=1):
                scored_pairs.append((cand, idx, cand.score))
    else:
        # local_cross_scorer
        for idx, cand in enumerate(pool, start=1):
            scored_pairs.append((cand, idx, _local_cross_score(query, cand)))

    # Filter by threshold and sort descending by rerank score
    filtered = [
        (cand, before_rank, new_score)
        for cand, before_rank, new_score in scored_pairs
        if new_score >= config.score_threshold
    ]
    filtered.sort(key=lambda item: item[2], reverse=True)
    top = filtered[: config.final_k]

    reranked_candidates: list[RetrievedChunkCandidate] = []
    comparisons: list[RerankComparisonItem] = []

    for after_rank, (cand, before_rank, new_score) in enumerate(top, start=1):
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
        latency_ms=elapsed_ms,
        fallback_triggered=fallback_triggered,
        error_message=error_message,
        candidates=reranked_candidates,
        comparisons=comparisons,
    )

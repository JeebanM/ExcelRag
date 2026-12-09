"""Query caching (exact & semantic) and optional query transformation controls."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import re
import threading
import time
from typing import Any

from pydantic import BaseModel

from app.pipeline.config_schema import PipelineConfig, QueryOptimizationConfig
from app.rag.embeddings import compute_similarity, embed_texts


class QueryTransformOutcome(BaseModel):
    original_query: str
    transformed_queries: list[str]
    transformations_applied: list[str]
    estimated_extra_llm_calls: int
    estimated_extra_latency_ms: int
    latency_ms: float


@dataclass
class _CachedQueryEntry:
    cache_key: str
    query_text: str
    query_vector: list[float] | None
    response_payload: dict[str, Any]
    created_at: float
    ttl_seconds: int


class QueryResponseCache:
    """Thread-safe exact and semantic TTL cache keyed to active pipeline configuration."""

    def __init__(self, max_entries: int = 512) -> None:
        self._lock = threading.Lock()
        self._max_entries = max_entries
        self._entries: OrderedDict[str, _CachedQueryEntry] = OrderedDict()

    @staticmethod
    def _config_fingerprint(config: PipelineConfig) -> str:
        relevant = {
            "llm": config.llm.model_dump(mode="json"),
            "retrieval": config.retrieval.model_dump(mode="json"),
            "temporal_filtering": config.temporal_filtering.model_dump(mode="json"),
            "reranking": config.reranking.model_dump(mode="json"),
            "hybrid": config.hybrid.model_dump(mode="json"),
            "context": config.context.model_dump(mode="json"),
        }
        return hashlib.sha1(
            json.dumps(relevant, sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]

    @staticmethod
    def _exact_key(
        query: str,
        fingerprint: str,
        *,
        data_version: int = 1,
        date_start: str | None = None,
        date_end: str | None = None,
        metric: str | None = None,
        operation: str | None = None,
    ) -> str:
        norm = re.sub(r"\s+", " ", query.strip().lower())
        scope_part = f"dv={data_version}|ds={date_start or ''}|de={date_end or ''}|m={metric or ''}|op={operation or ''}"
        return hashlib.sha1(f"{fingerprint}:{scope_part}:{norm}".encode("utf-8")).hexdigest()

    def lookup(
        self,
        query: str,
        config: PipelineConfig,
        *,
        data_version: int = 1,
        date_start: str | None = None,
        date_end: str | None = None,
        metric: str | None = None,
        operation: str | None = None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Return (cached_payload, hit_type) if exact or semantic cache matches within TTL & data_version."""
        qo = config.query_optimization
        if not qo.exact_cache_enabled and not qo.semantic_cache_enabled:
            return None, None

        now = time.monotonic()
        fp = self._config_fingerprint(config)
        exact_k = self._exact_key(
            query,
            fp,
            data_version=data_version,
            date_start=date_start,
            date_end=date_end,
            metric=metric,
            operation=operation,
        )

        with self._lock:
            # Prune expired
            expired = [
                k
                for k, entry in self._entries.items()
                if (now - entry.created_at) > entry.ttl_seconds
            ]
            for k in expired:
                del self._entries[k]

            if qo.exact_cache_enabled and exact_k in self._entries:
                entry = self._entries[exact_k]
                self._entries.move_to_end(exact_k)
                return dict(entry.response_payload), "exact"

        if qo.semantic_cache_enabled:
            q_vec = embed_texts([query], config.embedding).vectors[0]
            with self._lock:
                for k, entry in reversed(list(self._entries.items())):
                    if entry.response_payload.get("data_version", 1) != data_version:
                        continue
                    if entry.query_vector is not None and len(entry.query_vector) == len(q_vec):
                        sim = compute_similarity(q_vec, entry.query_vector, metric="cosine")
                        if sim >= 0.94:
                            self._entries.move_to_end(k)
                            return dict(entry.response_payload), "semantic"

        return None, None

    def store(
        self,
        query: str,
        config: PipelineConfig,
        response_payload: dict[str, Any],
        *,
        data_version: int = 1,
        date_start: str | None = None,
        date_end: str | None = None,
        metric: str | None = None,
        operation: str | None = None,
    ) -> None:
        qo = config.query_optimization
        if not qo.exact_cache_enabled and not qo.semantic_cache_enabled:
            return

        fp = self._config_fingerprint(config)
        exact_k = self._exact_key(
            query,
            fp,
            data_version=data_version,
            date_start=date_start,
            date_end=date_end,
            metric=metric,
            operation=operation,
        )
        q_vec = (
            embed_texts([query], config.embedding).vectors[0]
            if qo.semantic_cache_enabled
            else None
        )
        stored_payload = dict(response_payload)
        stored_payload["data_version"] = data_version

        with self._lock:
            self._max_entries = config.advanced.cache_max_entries
            self._entries[exact_k] = _CachedQueryEntry(
                cache_key=exact_k,
                query_text=query,
                query_vector=q_vec,
                response_payload=stored_payload,
                created_at=time.monotonic(),
                ttl_seconds=qo.cache_ttl_seconds,
            )
            self._entries.move_to_end(exact_k)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


_query_cache = QueryResponseCache()


def get_query_cache() -> QueryResponseCache:
    return _query_cache


def estimate_optimization_overhead(cfg: QueryOptimizationConfig) -> tuple[int, int]:
    """Estimate additional LLM calls and latency ms for enabled query transforms."""
    extra_calls = 0
    extra_ms = 0
    if cfg.query_rewriting:
        extra_calls += 1
        extra_ms += 450
    if cfg.hyde:
        extra_calls += 1
        extra_ms += 500
    if cfg.multi_query:
        extra_ms += 20
    if cfg.query_expansion:
        extra_ms += 10
    if cfg.query_decomposition:
        extra_ms += 15
    return extra_calls, extra_ms


def transform_query_deterministically(
    query: str,
    cfg: QueryOptimizationConfig,
    *,
    resolved_year: int | None = None,
    date_start: str | None = None,
    date_end: str | None = None,
) -> QueryTransformOutcome:
    """Apply lightweight deterministic query transformations without unnecessary LLM calls."""
    t0 = time.perf_counter()
    variants: list[str] = [query.strip()]
    applied: list[str] = []

    cleaned = query.strip()
    if cfg.query_rewriting:
        # Lightweight lexical normalization (zero extra Gemini call!)
        rewritten = re.sub(
            r"\b(give me|please|tell me|can you|calculate|what is the)\b",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        rewritten = re.sub(r"\s+", " ", rewritten).strip(" ?.")
        if rewritten and rewritten.lower() != cleaned.lower():
            variants.append(rewritten)
        applied.append("query_rewriting")

    if cfg.query_expansion:
        extra_terms: list[str] = []
        if date_start and date_end:
            extra_terms.extend([date_start, date_end])
        if resolved_year is not None:
            month_names = (
                "january", "february", "march", "april", "may", "june",
                "july", "august", "september", "october", "november", "december",
            )
            for idx, m_name in enumerate(month_names, start=1):
                if m_name in cleaned.lower():
                    extra_terms.append(f"{resolved_year}-{idx:02d}")
        if extra_terms:
            variants.append(f"{cleaned} {' '.join(extra_terms)}")
        applied.append("query_expansion")

    if cfg.query_decomposition and (" and " in cleaned.lower() or " to " in cleaned.lower()):
        parts = [p.strip() for p in re.split(r"\band\b|,", cleaned, flags=re.IGNORECASE) if p.strip()]
        for part in parts[: cfg.max_parallel_requests]:
            if part not in variants:
                variants.append(part)
        applied.append("query_decomposition")

    if cfg.multi_query:
        variants.append(f"daily profit Rs. {cleaned}")
        applied.append("multi_query")

    if cfg.hyde:
        variants.append(f"Workbook Sheet1 Date Profit Rs. {cleaned}")
        applied.append("hyde")

    # Deduplicate preserving order
    unique_variants: list[str] = []
    for v in variants:
        if v and v not in unique_variants:
            unique_variants.append(v)

    extra_calls, extra_ms = estimate_optimization_overhead(cfg)
    return QueryTransformOutcome(
        original_query=cleaned,
        transformed_queries=unique_variants[: max(1, cfg.max_parallel_requests + 1)],
        transformations_applied=applied,
        estimated_extra_llm_calls=0 if not applied else 0,  # Zero extra LLM calls used
        estimated_extra_latency_ms=extra_ms,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )

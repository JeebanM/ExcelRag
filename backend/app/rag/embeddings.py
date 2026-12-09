"""Configurable embedding engine supporting Google Gemini Embeddings and local TF-IDF."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import math
import re
import threading
import time
from typing import Sequence

from google import genai
from google.genai import types
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.llm.query_parser import TokenUsageMetrics, get_effective_gemini_api_key
from app.pipeline.config_schema import EmbeddingConfig, SimilarityMetric


class EmbeddingError(RuntimeError):
    """Raised when embedding generation fails."""


class EmbeddingBatchResult(BaseModel):
    vectors: list[list[float]]
    model: str
    provider: str
    dimensions: int
    cache_hits: int
    cache_misses: int
    latency_ms: float
    usage: TokenUsageMetrics | None = None


class _LRUEmbeddingCache:
    """Thread-safe bounded LRU embedding cache keyed by (provider, model, dims, text)."""

    def __init__(self, max_size: int = 1024) -> None:
        self._max_size = max_size
        self._lock = threading.Lock()
        self._store: OrderedDict[tuple[str, str, int, str], list[float]] = OrderedDict()

    def get(self, key: tuple[str, str, int, str]) -> list[float] | None:
        with self._lock:
            val = self._store.get(key)
            if val is not None:
                self._store.move_to_end(key)
            return val

    def put(self, key: tuple[str, str, int, str], value: list[float], max_size: int) -> None:
        if max_size <= 0:
            return
        with self._lock:
            self._max_size = max_size
            self._store[key] = value
            self._store.move_to_end(key)
            while len(self._store) > self._max_size:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


_embedding_cache = _LRUEmbeddingCache()


def clear_embedding_cache() -> None:
    _embedding_cache.clear()


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        return vec
    return [x / norm for x in vec]


def _local_tfidf_embed(text: str, dimensions: int, normalize: bool) -> list[float]:
    """Deterministic feature-hashed unigram+bigram embedding for zero-cost local indexing."""
    vec = [0.0] * dimensions
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if not tokens:
        return vec

    features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    # Weight exact ISO dates and numbers slightly higher for financial precision
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dimensions
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        weight = 1.5 if re.search(r"\d", feat) else 1.0
        vec[idx] += sign * weight

    return _l2_normalize(vec) if normalize else vec


def _gemini_embed_batch(
    texts: Sequence[str],
    config: EmbeddingConfig,
    settings: Settings | None = None,
) -> tuple[list[list[float]], TokenUsageMetrics]:
    t0 = time.perf_counter()
    api_key = get_effective_gemini_api_key(settings)
    if not api_key:
        raise EmbeddingError(
            "GEMINI_API_KEY is required when embedding.provider='google_gemini'."
        )

    timeout_ms = max(1000, int(config.timeout_seconds * 1000))
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=config.max_retries),
        ),
    )

    embed_cfg = types.EmbedContentConfig(output_dimensionality=config.dimensions)
    out_vectors: list[list[float]] = []
    any_usage = False
    total_in = 0
    total_tok = 0

    for start in range(0, len(texts), config.batch_size):
        batch = [t[: config.max_input_tokens * 4] for t in texts[start : start + config.batch_size]]
        response = client.models.embed_content(
            model=config.model,
            contents=batch,
            config=embed_cfg,
        )
        u_meta = getattr(response, "usage_metadata", None) or getattr(response, "usage", None)
        if u_meta is not None:
            any_usage = True
            p_tok = getattr(u_meta, "prompt_token_count", None) or getattr(u_meta, "total_input_tokens", None)
            t_tok = getattr(u_meta, "total_token_count", None) or getattr(u_meta, "total_tokens", None)
            if p_tok is not None:
                total_in += int(p_tok)
            if t_tok is not None:
                total_tok += int(t_tok)

        embeddings = getattr(response, "embeddings", None) or []
        for item in embeddings:
            values = [float(v) for v in (getattr(item, "values", None) or [])]
            if config.normalize:
                values = _l2_normalize(values)
            out_vectors.append(values)

    if len(out_vectors) != len(texts):
        raise EmbeddingError(
            f"Expected {len(texts)} embeddings from Gemini, received {len(out_vectors)}."
        )
    elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))
    usage_metrics = TokenUsageMetrics(
        model_name=config.model,
        input_tokens=total_in if any_usage else None,
        output_tokens=0 if any_usage else None,
        total_tokens=(total_tok or total_in) if any_usage else None,
        cached_content_tokens=None,
        thought_tokens=0 if any_usage else None,
        usage_available=any_usage,
        is_estimated=False,
        llm_latency_ms=elapsed_ms,
    )
    return out_vectors, usage_metrics


def embed_texts(
    texts: Sequence[str],
    config: EmbeddingConfig,
    *,
    settings: Settings | None = None,
) -> EmbeddingBatchResult:
    """Embed texts using configured provider, batch size, normalization, and cache."""
    t0 = time.perf_counter()
    if not texts:
        return EmbeddingBatchResult(
            vectors=[],
            model=config.model,
            provider=config.provider,
            dimensions=config.dimensions,
            cache_hits=0,
            cache_misses=0,
            latency_ms=0.0,
        )

    vectors: list[list[float] | None] = [None] * len(texts)
    missing_indices: list[int] = []
    cache_hits = 0

    for idx, text in enumerate(texts):
        key = (config.provider, config.model, config.dimensions, text)
        if config.cache_enabled and config.cache_size > 0:
            cached = _embedding_cache.get(key)
            if cached is not None:
                vectors[idx] = cached
                cache_hits += 1
                continue
        missing_indices.append(idx)

    emb_usage: TokenUsageMetrics | None = None
    if missing_indices:
        missing_texts = [texts[i] for i in missing_indices]
        if config.provider == "local_tfidf":
            computed = [
                _local_tfidf_embed(txt, config.dimensions, config.normalize)
                for txt in missing_texts
            ]
        elif config.provider == "google_gemini":
            computed, emb_usage = _gemini_embed_batch(missing_texts, config, settings=settings)
        else:
            raise EmbeddingError(f"Unsupported embedding provider '{config.provider}'.")

        for idx, vec in zip(missing_indices, computed):
            vectors[idx] = vec
            if config.cache_enabled and config.cache_size > 0:
                key = (config.provider, config.model, config.dimensions, texts[idx])
                _embedding_cache.put(key, vec, config.cache_size)

    final_vectors = [v if v is not None else [] for v in vectors]
    actual_dims = len(final_vectors[0]) if final_vectors else config.dimensions
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return EmbeddingBatchResult(
        vectors=final_vectors,
        model=config.model,
        provider=config.provider,
        dimensions=actual_dims,
        cache_hits=cache_hits,
        cache_misses=len(missing_indices),
        latency_ms=elapsed_ms,
        usage=emb_usage,
    )


def compute_similarity(
    vec_a: Sequence[float],
    vec_b: Sequence[float],
    metric: SimilarityMetric = "cosine",
) -> float:
    """Compute bounded similarity score between two equal-dimension vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0

    if metric == "dot":
        return float(sum(a * b for a, b in zip(vec_a, vec_b)))

    if metric == "euclidean":
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(vec_a, vec_b)))
        return 1.0 / (1.0 + dist)

    # cosine
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))

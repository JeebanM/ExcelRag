"""Pydantic schema for all configurable ExcelRAG pipeline subsystems."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from app.config import Settings, get_settings

ProfileMode = Literal["fast", "balanced", "high_accuracy", "custom"]
LLMProvider = Literal["google_gemini"]
EmbeddingProvider = Literal["google_gemini", "local_tfidf"]
SimilarityMetric = Literal["cosine", "dot", "euclidean"]
ChunkingStrategy = Literal[
    "excel_row",
    "excel_sheet",
    "fixed_size",
    "recursive_character",
    "sentence",
    "token_based",
]
TokenizerType = Literal["whitespace", "tiktoken_approx"]
RetrievalStrategy = Literal["hybrid", "dense", "sparse_bm25", "metadata_filtered", "mmr"]
RerankingProvider = Literal["local_cross_scorer", "gemini_reranker"]
RerankingStrategy = Literal["score_fusion", "llm_listwise"]
RerankFallbackBehavior = Literal["keep_original_order", "raise_error"]
FusionAlgorithm = Literal["rrf", "weighted"]
ContextOrdering = Literal["relevance_desc", "chronological", "reverse"]
TruncationStrategy = Literal["drop_tail", "truncate_chunk"]
DefaultYearBehavior = Literal["latest_data_year", "clock_year"]
BillingTierMode = Literal["free", "paid"]


class LLMConfig(BaseModel):
    provider: LLMProvider = "google_gemini"
    primary_model: str = Field(default="gemini-3.8-flash", min_length=1, max_length=128)
    fallback_model: str = Field(default="gemini-3.5-flash-lite", max_length=128)
    fallback_enabled: bool = True
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=40, ge=1, le=100)
    max_output_tokens: int = Field(default=512, ge=64, le=8192)
    timeout_seconds: float = Field(default=60.0, ge=1.0, le=300.0)
    streaming: bool = False
    max_retries: int = Field(default=3, ge=1, le=10)
    initial_backoff_seconds: float = Field(default=2.0, ge=0.2, le=60.0)
    max_backoff_seconds: float = Field(default=30.0, ge=1.0, le=300.0)


class EmbeddingConfig(BaseModel):
    provider: EmbeddingProvider = "local_tfidf"
    model: str = Field(default="tfidf-local", min_length=1, max_length=128)
    dimensions: int = Field(default=256, ge=32, le=3072)
    batch_size: int = Field(default=32, ge=1, le=256)
    max_input_tokens: int = Field(default=512, ge=32, le=8192)
    normalize: bool = True
    similarity_metric: SimilarityMetric = "cosine"
    cache_enabled: bool = True
    cache_size: int = Field(default=1024, ge=0, le=20000)
    timeout_seconds: float = Field(default=30.0, ge=1.0, le=120.0)
    max_retries: int = Field(default=2, ge=1, le=5)

    @model_validator(mode="after")
    def validate_provider_model(self) -> "EmbeddingConfig":
        if self.provider == "google_gemini" and self.model not in {
            "gemini-embedding-001",
            "gemini-embedding-2",
        }:
            raise ValueError(
                "Google Gemini embedding provider supports 'gemini-embedding-001' or 'gemini-embedding-2'."
            )
        if self.provider == "local_tfidf" and self.model != "tfidf-local":
            self.model = "tfidf-local"
        return self


class ChunkingConfig(BaseModel):
    strategy: ChunkingStrategy = "excel_row"
    chunk_size: int = Field(default=400, ge=50, le=4000)
    chunk_overlap: int = Field(default=50, ge=0, le=1000)
    min_chunk_size: int = Field(default=20, ge=1, le=1000)
    max_chunk_size: int = Field(default=1200, ge=100, le=8000)
    tokenizer: TokenizerType = "whitespace"
    preserve_headers: bool = True
    preserve_table_structure: bool = True
    include_sheet_name: bool = True
    include_row_numbers: bool = True
    include_column_names: bool = True
    include_workbook_metadata: bool = True

    @model_validator(mode="after")
    def validate_chunk_bounds(self) -> "ChunkingConfig":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size.")
        if self.min_chunk_size > self.max_chunk_size:
            raise ValueError("min_chunk_size must be <= max_chunk_size.")
        return self


class RetrievalConfig(BaseModel):
    strategy: RetrievalStrategy = "hybrid"
    dense_k: int = Field(default=10, ge=1, le=100)
    sparse_k: int = Field(default=10, ge=1, le=100)
    final_k: int = Field(default=10, ge=1, le=100)
    min_similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    similarity_metric: SimilarityMetric = "cosine"
    candidate_count: int = Field(default=20, ge=1, le=200)
    mmr_lambda: float = Field(default=0.7, ge=0.0, le=1.0)
    metadata_filters: dict[str, Any] = Field(default_factory=dict)


class RerankingConfig(BaseModel):
    enabled: bool = True
    provider: RerankingProvider = "local_cross_scorer"
    model: str = Field(default="local-cross-scorer-v1", min_length=1, max_length=128)
    strategy: RerankingStrategy = "score_fusion"
    candidate_count: int = Field(default=15, ge=1, le=100)
    final_k: int = Field(default=5, ge=1, le=100)
    score_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    batch_size: int = Field(default=16, ge=1, le=64)
    timeout_seconds: float = Field(default=15.0, ge=1.0, le=120.0)
    fallback_behavior: RerankFallbackBehavior = "keep_original_order"


class HybridSearchConfig(BaseModel):
    enabled: bool = True
    dense_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    sparse_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    fusion_algorithm: FusionAlgorithm = "rrf"
    rrf_k: int = Field(default=60, ge=1, le=200)
    dense_candidate_count: int = Field(default=10, ge=1, le=100)
    sparse_candidate_count: int = Field(default=10, ge=1, le=100)
    final_candidate_count: int = Field(default=10, ge=1, le=100)

    @model_validator(mode="after")
    def validate_weights(self) -> "HybridSearchConfig":
        if self.enabled and (self.dense_weight + self.sparse_weight) <= 0.0:
            raise ValueError("dense_weight + sparse_weight must be > 0 when hybrid search is enabled.")
        return self


class ContextManagementConfig(BaseModel):
    max_context_tokens: int = Field(default=2000, ge=128, le=32000)
    max_chunks: int = Field(default=10, ge=1, le=100)
    compression_enabled: bool = False
    deduplication_enabled: bool = True
    ordering: ContextOrdering = "relevance_desc"
    include_citations: bool = True
    include_source_metadata: bool = True
    prompt_template: str = Field(
        default=(
            "Question: {query}\n"
            "Dataset Scope: FY {expected_year} Daily Profit Records\n"
            "Context:\n{context}"
        ),
        min_length=10,
        max_length=4000,
    )
    system_instruction: str = Field(default="", max_length=4000)
    truncation_strategy: TruncationStrategy = "drop_tail"


class QueryOptimizationConfig(BaseModel):
    query_rewriting: bool = False
    query_expansion: bool = False
    multi_query: bool = False
    query_decomposition: bool = False
    hyde: bool = False
    semantic_cache_enabled: bool = False
    exact_cache_enabled: bool = True
    cache_ttl_seconds: int = Field(default=300, ge=10, le=86400)
    max_parallel_requests: int = Field(default=2, ge=1, le=8)


class AdvancedSettingsConfig(BaseModel):
    max_concurrent_requests: int = Field(default=10, ge=1, le=100)
    request_queue_size: int = Field(default=50, ge=1, le=500)
    global_timeout_seconds: float = Field(default=90.0, ge=5.0, le=600.0)
    circuit_breaker_failure_threshold: int = Field(default=3, ge=1, le=20)
    circuit_breaker_recovery_seconds: int = Field(default=60, ge=5, le=3600)
    debug_logging: bool = False
    pipeline_tracing: bool = True
    batch_size: int = Field(default=32, ge=1, le=256)
    max_chunks_per_reindex: int = Field(default=5000, ge=50, le=50000)
    cache_max_entries: int = Field(default=512, ge=16, le=10000)


class TemporalFilteringConfig(BaseModel):
    enabled: bool = True
    first_week_days: int = Field(default=7, ge=1, le=14)
    default_year_behavior: DefaultYearBehavior = "latest_data_year"
    max_files_cap: int = Field(default=366, ge=1, le=2000)


class TokenBudgetConfig(BaseModel):
    enabled: bool = True
    daily_token_budget: int = Field(default=250_000, ge=1000, le=100_000_000)
    monthly_token_budget: int = Field(default=5_000_000, ge=5000, le=1_000_000_000)
    warning_threshold_pct: int = Field(default=70, ge=1, le=100)
    context_reduction_threshold_pct: int = Field(default=85, ge=1, le=100)
    sql_cache_prefer_threshold_pct: int = Field(default=95, ge=1, le=100)
    hard_stop_threshold_pct: int = Field(default=100, ge=1, le=100)
    max_input_context_tokens: int = Field(default=2000, ge=200, le=32000)
    max_output_tokens: int = Field(default=512, ge=64, le=8192)
    max_concurrent_gemini_requests: int = Field(default=5, ge=1, le=50)
    enable_gemini_reranking: bool = True
    enable_llm_phrasing: bool = True
    high_usage_protection_enabled: bool = True
    context_caching_enabled: bool = False
    context_cache_min_tokens: int = Field(default=1500, ge=256, le=32000)
    billing_tier: BillingTierMode = "free"


class PipelineConfig(BaseModel):
    """Complete centralized configuration controlling the ExcelRAG pipeline."""

    profile: ProfileMode = "balanced"
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    temporal_filtering: TemporalFilteringConfig = Field(
        default_factory=TemporalFilteringConfig
    )
    reranking: RerankingConfig = Field(default_factory=RerankingConfig)
    hybrid: HybridSearchConfig = Field(default_factory=HybridSearchConfig)
    context: ContextManagementConfig = Field(default_factory=ContextManagementConfig)
    query_optimization: QueryOptimizationConfig = Field(
        default_factory=QueryOptimizationConfig
    )
    advanced: AdvancedSettingsConfig = Field(default_factory=AdvancedSettingsConfig)
    token_budget: TokenBudgetConfig = Field(default_factory=TokenBudgetConfig)


def build_default_pipeline_config(settings: Settings | None = None) -> PipelineConfig:
    """Construct default Balanced configuration seeded from .env settings."""
    cfg = settings or get_settings()
    return PipelineConfig(
        profile="balanced",
        llm=LLMConfig(
            primary_model=cfg.gemini_model.strip() or "gemini-3.8-flash",
            fallback_model=cfg.gemini_fallback_model.strip(),
            fallback_enabled=cfg.gemini_fallback_enabled,
            timeout_seconds=cfg.gemini_timeout_seconds,
            max_retries=cfg.gemini_max_retries,
            initial_backoff_seconds=cfg.gemini_initial_backoff_seconds,
            max_backoff_seconds=cfg.gemini_max_backoff_seconds,
        ),
        advanced=AdvancedSettingsConfig(
            circuit_breaker_failure_threshold=cfg.circuit_breaker_failure_threshold,
            circuit_breaker_recovery_seconds=cfg.circuit_breaker_recovery_seconds,
        ),
    )


def apply_profile_preset(
    profile: ProfileMode,
    current: PipelineConfig | None = None,
    settings: Settings | None = None,
) -> PipelineConfig:
    """Apply a supported configuration preset without enabling unsupported providers."""
    base = (current or build_default_pipeline_config(settings)).model_copy(deep=True)
    base.profile = profile

    if profile == "custom":
        return base

    if profile == "fast":
        base.llm.primary_model = "gemini-3.5-flash-lite"
        base.llm.fallback_model = "gemini-3.8-flash"
        base.llm.fallback_enabled = True
        base.llm.temperature = 0.0
        base.llm.max_output_tokens = 256
        base.llm.timeout_seconds = 30.0
        base.retrieval.strategy = "sparse_bm25"
        base.retrieval.final_k = 5
        base.retrieval.candidate_count = 10
        base.reranking.enabled = False
        base.hybrid.enabled = False
        base.context.max_chunks = 5
        base.context.max_context_tokens = 1200
        base.query_optimization.exact_cache_enabled = True
        base.query_optimization.semantic_cache_enabled = False
        base.query_optimization.query_rewriting = False
        base.query_optimization.query_expansion = False
        base.query_optimization.multi_query = False
        base.query_optimization.hyde = False
        return base

    if profile == "balanced":
        base.llm.primary_model = "gemini-3.8-flash"
        base.llm.fallback_model = "gemini-3.5-flash-lite"
        base.llm.fallback_enabled = True
        base.llm.temperature = 0.0
        base.llm.max_output_tokens = 512
        base.llm.timeout_seconds = 60.0
        base.retrieval.strategy = "hybrid"
        base.retrieval.dense_k = 10
        base.retrieval.sparse_k = 10
        base.retrieval.final_k = 10
        base.retrieval.candidate_count = 20
        base.reranking.enabled = True
        base.reranking.provider = "local_cross_scorer"
        base.reranking.final_k = 5
        base.hybrid.enabled = True
        base.hybrid.dense_weight = 0.6
        base.hybrid.sparse_weight = 0.4
        base.context.max_chunks = 10
        base.context.max_context_tokens = 2000
        base.context.deduplication_enabled = True
        base.query_optimization.exact_cache_enabled = True
        return base

    # high_accuracy
    base.llm.primary_model = "gemini-3.8-flash"
    base.llm.fallback_model = "gemini-3.5-flash-lite"
    base.llm.fallback_enabled = True
    base.llm.temperature = 0.0
    base.llm.max_output_tokens = 1024
    base.llm.timeout_seconds = 60.0
    base.retrieval.strategy = "mmr"
    base.retrieval.dense_k = 20
    base.retrieval.sparse_k = 20
    base.retrieval.final_k = 15
    base.retrieval.candidate_count = 30
    base.retrieval.mmr_lambda = 0.75
    base.reranking.enabled = True
    base.reranking.provider = "local_cross_scorer"
    base.reranking.candidate_count = 20
    base.reranking.final_k = 10
    base.hybrid.enabled = True
    base.hybrid.dense_weight = 0.65
    base.hybrid.sparse_weight = 0.35
    base.context.max_chunks = 15
    base.context.max_context_tokens = 4000
    base.context.deduplication_enabled = True
    base.query_optimization.exact_cache_enabled = True
    return base

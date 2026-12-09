"""Token budget evaluation, tiered protection (70/85/95/100%), and Gemini concurrency control."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, time, timezone
import threading
from typing import Iterator, Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import LLMUsageEvent
from app.llm.query_parser import GeminiServiceUnavailableError
from app.pipeline.config_schema import (
    ContextManagementConfig,
    PipelineConfig,
    RerankingConfig,
    TokenBudgetConfig,
)

BudgetProtectionState = Literal[
    "normal",
    "warning",
    "reduced_context",
    "prefer_sql_cache",
    "hard_stop",
]

_SEMAPHORE_LOCK = threading.Lock()
_CONCURRENCY_SEMAPHORES: dict[int, threading.BoundedSemaphore] = {}


class BudgetStatus(BaseModel):
    enabled: bool = True
    high_usage_protection_enabled: bool = True
    billing_tier: str = "free"
    daily_tokens_used: int = 0
    monthly_tokens_used: int = 0
    daily_token_budget: int = 250_000
    monthly_token_budget: int = 5_000_000
    daily_utilization_pct: float = 0.0
    monthly_utilization_pct: float = 0.0
    utilization_pct: float = 0.0
    state: BudgetProtectionState = "normal"
    warning_triggered: bool = False
    reduce_context_active: bool = False
    prefer_sql_cache_active: bool = False
    hard_stop_active: bool = False
    allow_optional_reranking: bool = True
    allow_optional_phrasing: bool = True
    allow_nonessential_gemini: bool = True
    warnings: list[str] = Field(default_factory=list)


def _to_utc_date(dt: datetime) -> date:
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).date()
    return dt.date()


def _get_concurrency_semaphore(max_concurrent: int) -> threading.BoundedSemaphore:
    bounded = max(1, int(max_concurrent))
    with _SEMAPHORE_LOCK:
        sem = _CONCURRENCY_SEMAPHORES.get(bounded)
        if sem is None:
            sem = threading.BoundedSemaphore(bounded)
            _CONCURRENCY_SEMAPHORES[bounded] = sem
        return sem


@contextmanager
def acquire_gemini_slot(
    max_concurrent: int,
    *,
    timeout_seconds: float = 5.0,
) -> Iterator[None]:
    """Enforce max concurrent Gemini requests without busy waiting."""
    sem = _get_concurrency_semaphore(max_concurrent)
    acquired = sem.acquire(timeout=max(0.05, float(timeout_seconds)))
    if not acquired:
        raise GeminiServiceUnavailableError(
            "Concurrent Gemini request limit reached; try again shortly or use a deterministic date query.",
            error_code="CONCURRENCY_LIMIT",
        )
    try:
        yield
    finally:
        sem.release()


def evaluate_context_cache_eligibility(prompt_tokens: int, tb: TokenBudgetConfig) -> bool:
    """Return True when Gemini context caching is enabled and prompt crosses min token benefit threshold."""
    return bool(tb.context_caching_enabled and prompt_tokens >= tb.context_cache_min_tokens)


def evaluate_budget_status(
    db: Session,
    cfg: PipelineConfig,
    *,
    today: date | None = None,
) -> BudgetStatus:
    """Compute real daily/monthly token consumption from llm_usage_events and protection tier."""
    tb = cfg.token_budget
    ref_today = today or datetime.now(timezone.utc).date()
    month_start_dt = datetime.combine(
        ref_today.replace(day=1), time.min, tzinfo=timezone.utc
    )

    events = list(
        db.scalars(
            select(LLMUsageEvent)
            .where(LLMUsageEvent.created_at >= month_start_dt)
            .where(LLMUsageEvent.cache_hit.is_(False))
            .where(LLMUsageEvent.usage_available.is_(True))
            .where(LLMUsageEvent.total_tokens.is_not(None))
        ).all()
    )

    daily_used = sum(
        int(e.total_tokens)
        for e in events
        if e.total_tokens is not None and _to_utc_date(e.created_at) == ref_today
    )
    monthly_used = sum(int(e.total_tokens) for e in events if e.total_tokens is not None)

    daily_pct = round((daily_used / max(1, tb.daily_token_budget)) * 100.0, 2)
    monthly_pct = round((monthly_used / max(1, tb.monthly_token_budget)) * 100.0, 2)
    util_pct = round(max(daily_pct, monthly_pct), 2)

    if not tb.enabled or not tb.high_usage_protection_enabled:
        return BudgetStatus(
            enabled=tb.enabled,
            high_usage_protection_enabled=tb.high_usage_protection_enabled,
            billing_tier=tb.billing_tier,
            daily_tokens_used=daily_used,
            monthly_tokens_used=monthly_used,
            daily_token_budget=tb.daily_token_budget,
            monthly_token_budget=tb.monthly_token_budget,
            daily_utilization_pct=daily_pct,
            monthly_utilization_pct=monthly_pct,
            utilization_pct=util_pct,
            state="normal",
            allow_optional_reranking=tb.enable_gemini_reranking,
            allow_optional_phrasing=tb.enable_llm_phrasing,
            allow_nonessential_gemini=True,
        )

    warning_hit = util_pct >= tb.warning_threshold_pct
    reduce_hit = util_pct >= tb.context_reduction_threshold_pct
    prefer_sql_hit = util_pct >= tb.sql_cache_prefer_threshold_pct
    hard_stop_hit = util_pct >= tb.hard_stop_threshold_pct

    state: BudgetProtectionState = "normal"
    warnings: list[str] = []
    if hard_stop_hit:
        state = "hard_stop"
        warnings.append(
            f"Token budget exhausted ({util_pct:.1f}% >= {tb.hard_stop_threshold_pct}%): "
            "nonessential Gemini calls are paused until reset; deterministic SQL queries remain available."
        )
    elif prefer_sql_hit:
        state = "prefer_sql_cache"
        warnings.append(
            f"Critical token budget ({util_pct:.1f}% >= {tb.sql_cache_prefer_threshold_pct}%): "
            "preferring cache and deterministic SQL, skipping optional Gemini calls."
        )
    elif reduce_hit:
        state = "reduced_context"
        warnings.append(
            f"High token usage ({util_pct:.1f}% >= {tb.context_reduction_threshold_pct}%): "
            "reducing context window and disabling optional Gemini reranking/phrasing."
        )
    elif warning_hit:
        state = "warning"
        warnings.append(
            f"Token budget warning ({util_pct:.1f}% >= {tb.warning_threshold_pct}%): "
            f"daily={daily_used}/{tb.daily_token_budget}, monthly={monthly_used}/{tb.monthly_token_budget}."
        )

    return BudgetStatus(
        enabled=tb.enabled,
        high_usage_protection_enabled=tb.high_usage_protection_enabled,
        billing_tier=tb.billing_tier,
        daily_tokens_used=daily_used,
        monthly_tokens_used=monthly_used,
        daily_token_budget=tb.daily_token_budget,
        monthly_token_budget=tb.monthly_token_budget,
        daily_utilization_pct=daily_pct,
        monthly_utilization_pct=monthly_pct,
        utilization_pct=util_pct,
        state=state,
        warning_triggered=warning_hit,
        reduce_context_active=reduce_hit,
        prefer_sql_cache_active=prefer_sql_hit,
        hard_stop_active=hard_stop_hit,
        allow_optional_reranking=tb.enable_gemini_reranking and not reduce_hit and not hard_stop_hit,
        allow_optional_phrasing=tb.enable_llm_phrasing and not reduce_hit and not hard_stop_hit,
        allow_nonessential_gemini=not hard_stop_hit,
        warnings=warnings,
    )


def apply_budget_protection_to_pipeline(
    cfg: PipelineConfig,
    budget_status: BudgetStatus,
) -> tuple[ContextManagementConfig, RerankingConfig, int]:
    """Clamp context/output tokens and downgrade optional reranking under high token usage."""
    tb = cfg.token_budget
    eff_context_tokens = min(cfg.context.max_context_tokens, tb.max_input_context_tokens)
    eff_max_chunks = cfg.context.max_chunks
    eff_compression = cfg.context.compression_enabled

    if budget_status.reduce_context_active:
        eff_context_tokens = max(250, eff_context_tokens // 2)
        eff_max_chunks = min(eff_max_chunks, 4)
        eff_compression = True

    ctx_cfg = cfg.context.model_copy(
        update={
            "max_context_tokens": eff_context_tokens,
            "max_chunks": eff_max_chunks,
            "compression_enabled": eff_compression,
        }
    )

    rerank_cfg = cfg.reranking
    if not budget_status.allow_optional_reranking and cfg.reranking.provider == "gemini_reranker":
        rerank_cfg = cfg.reranking.model_copy(update={"enabled": False})

    eff_max_output = min(cfg.llm.max_output_tokens, tb.max_output_tokens)
    return ctx_cfg, rerank_cfg, eff_max_output

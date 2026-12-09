"""Deterministic & optional lightweight Gemini answer phrasing (zero LLM arithmetic)."""

from __future__ import annotations

from datetime import date
import logging
from typing import Any

from app.calculation.calculator import CalculationResult, _format_inr
from app.config import Settings, get_settings
from app.llm.circuit_breaker import CircuitBreakerRegistry, get_circuit_breaker_registry
from app.llm.query_parser import (
    LLMExecutionPolicy,
    TokenUsageMetrics,
    get_cached_genai_adapter,
    get_effective_gemini_api_key,
)

logger = logging.getLogger("excelrag.phrasing")


def _short_date_label(iso_date: str) -> str:
    try:
        dt = date.fromisoformat(iso_date)
        return f"{dt.strftime('%b')} {dt.day}"
    except ValueError:
        return iso_date


def build_deterministic_answer(calc: CalculationResult) -> str:
    """Format a deterministic answer listing included dates and flagging any missing days."""
    if not calc.has_data:
        return calc.answer_text

    included_dates = [rec.date.isoformat() for rec in calc.supporting_records]
    if len(included_dates) <= 10:
        included_note = f" Included dates ({len(included_dates)}): {', '.join(included_dates)}."
    else:
        included_note = (
            f" Included dates ({len(included_dates)}): "
            f"{included_dates[0]} through {included_dates[-1]}."
        )

    missing_note = ""
    if calc.missing_dates:
        missing_labels = [
            f"no file for {_short_date_label(d)} ({d})" for d in calc.missing_dates[:7]
        ]
        extra = (
            f" (+{len(calc.missing_dates) - 7} more)"
            if len(calc.missing_dates) > 7
            else ""
        )
        missing_note = (
            f" Incomplete date range ({calc.record_count}/{calc.expected_days} days present; "
            f"missing dates were not replaced with zero): {'; '.join(missing_labels)}{extra}."
        )

    # Start from the deterministic headline (strip the generic warning if we build the richer one)
    base_headline = calc.answer_text.split(" Warning: incomplete date range", 1)[0].strip()
    return f"{base_headline}{included_note}{missing_note}".strip()


def phrase_financial_answer(
    user_query: str,
    calc: CalculationResult,
    *,
    settings: Settings | None = None,
    policy: LLMExecutionPolicy | None = None,
    breaker: CircuitBreakerRegistry | None = None,
    enable_llm_phrasing: bool = True,
) -> tuple[str, bool, TokenUsageMetrics | None]:
    """Phrase final answer via optional lightweight Gemini call; never computes numbers."""
    deterministic = build_deterministic_answer(calc)
    if not enable_llm_phrasing or not calc.has_data:
        return deterministic, False, None

    cfg = settings or get_settings()
    api_key = get_effective_gemini_api_key(cfg)
    model_name = (
        policy.primary_model.strip()
        if policy and policy.primary_model.strip()
        else cfg.gemini_model.strip()
    )
    if not api_key or not model_name:
        return deterministic, False, None

    registry = breaker or get_circuit_breaker_registry()
    failure_threshold = (
        policy.circuit_breaker_failure_threshold
        if policy
        else cfg.circuit_breaker_failure_threshold
    )
    recovery_seconds = (
        policy.circuit_breaker_recovery_seconds
        if policy
        else cfg.circuit_breaker_recovery_seconds
    )
    if not registry.allow_request(
        model_name,
        failure_threshold=failure_threshold,
        recovery_timeout_seconds=recovery_seconds,
    ):
        return deterministic, False, None

    try:
        adapter = get_cached_genai_adapter(
            api_key,
            timeout_seconds=min(
                15.0,
                policy.timeout_seconds if policy else cfg.gemini_timeout_seconds,
            ),
        )
        breakdown = [
            {
                "date": rec.date.isoformat(),
                "file": rec.file_name,
                "profit": _format_inr(rec.profit),
            }
            for rec in calc.supporting_records[:31]
        ]
        payload_ctx: dict[str, Any] = {
            "question": user_query,
            "operation": calc.aggregation_type,
            "date_start": calc.start_date.isoformat(),
            "date_end": calc.end_date.isoformat(),
            "computed_result": calc.formatted_result,
            "record_count": calc.record_count,
            "expected_days": calc.expected_days,
            "included_dates": [r.date.isoformat() for r in calc.supporting_records[:31]],
            "missing_dates": [
                f"{_short_date_label(d)} ({d})" for d in calc.missing_dates[:14]
            ],
            "per_day_breakdown": breakdown,
        }
        import json

        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        }
        raw_json, usage = adapter.parse_structured(
            model=model_name,
            system_instruction=(
                "Write a concise financial summary using ONLY the pre-computed JSON facts. "
                "Do NOT perform any math or alter computed_result. "
                "Explicitly mention which dates were included and flag every missing date "
                "(e.g. 'no file for Jan 3'). If missing_dates is non-empty, include the phrase "
                "'incomplete date range'."
            ),
            user_query=json.dumps(payload_ctx),
            json_schema=schema,
            generation_config={"temperature": 0.0, "max_output_tokens": 256},
        )
        registry.record_success(model_name)
        parsed = json.loads(raw_json or "{}")
        phrased = str(parsed.get("answer") or "").strip()
        if not phrased or calc.formatted_result not in phrased:
            return deterministic, False, usage
        if calc.missing_dates and "incomplete date range" not in phrased.lower():
            return deterministic, False, usage
        return phrased, True, usage
    except Exception as exc:
        logger.warning("Optional LLM answer phrasing fell back to deterministic text: %s", exc)
        return deterministic, False, None

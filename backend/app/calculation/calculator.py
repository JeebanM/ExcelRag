"""Deterministic Python financial calculation engine (no LLM arithmetic)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from pydantic import BaseModel

from app.llm.query_parser import AggregationType
from app.retrieval.date_retriever import RetrievalResult, RetrievedRecord


class CalculationError(ValueError):
    """Raised when retrieved financial inputs are invalid for deterministic calculation."""


class CalculationResult(BaseModel):
    """Reproducible Python financial calculation result with full provenance."""

    aggregation_type: AggregationType
    start_date: date
    end_date: date
    has_data: bool
    result_value: Decimal | None
    formatted_result: str
    record_count: int
    expected_days: int
    is_range_complete: bool
    missing_dates: list[str]
    duplicate_dates: list[str]
    extremum_dates: list[str]
    warnings: list[str]
    answer_text: str
    supporting_records: list[RetrievedRecord]


def _validate_profit(value: Decimal) -> Decimal:
    try:
        dec = Decimal(value)
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise CalculationError(f"Invalid numeric profit value: {value!r}") from exc
    if not dec.is_finite():
        raise CalculationError(f"Non-finite profit value encountered: {value!r}")
    return dec


def _format_inr(value: Decimal) -> str:
    """Format Decimal cleanly as INR without floating-point drift."""
    quantized = value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if quantized == quantized.to_integral_value():
        return f"Rs. {int(quantized):,}"
    return f"Rs. {quantized:,.2f}"


def calculate_financial_metric(retrieval: RetrievalResult) -> CalculationResult:
    """Compute SUM, AVG, MIN, MAX, or COUNT deterministically in Python."""
    op = retrieval.aggregation_type
    records = retrieval.records
    warnings = list(retrieval.warnings)

    if not records:
        empty_msg = (
            f"No profit records are indexed for {retrieval.start_date.isoformat()} "
            f"to {retrieval.end_date.isoformat()} ({retrieval.expected_days} expected days). "
            "Missing dates were not treated as zero."
        )
        if empty_msg not in warnings:
            warnings.append(empty_msg)
        return CalculationResult(
            aggregation_type=op,
            start_date=retrieval.start_date,
            end_date=retrieval.end_date,
            has_data=False,
            result_value=None,
            formatted_result="No data",
            record_count=0,
            expected_days=retrieval.expected_days,
            is_range_complete=False,
            missing_dates=retrieval.missing_dates,
            duplicate_dates=retrieval.duplicate_dates,
            extremum_dates=[],
            warnings=warnings,
            answer_text=empty_msg,
            supporting_records=[],
        )

    profits = [_validate_profit(rec.profit) for rec in records]
    extremum_dates: list[str] = []

    if op == "SUM":
        value = sum(profits, Decimal("0.00")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        formatted = _format_inr(value)
        headline = (
            f"Total profit from {retrieval.start_date.isoformat()} to "
            f"{retrieval.end_date.isoformat()} is {formatted} "
            f"across {len(records)} daily record(s)."
        )
    elif op == "AVG":
        total = sum(profits, Decimal("0.00"))
        value = (total / Decimal(len(profits))).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
        formatted = _format_inr(value)
        headline = (
            f"Average daily profit from {retrieval.start_date.isoformat()} to "
            f"{retrieval.end_date.isoformat()} is {formatted} "
            f"across {len(records)} daily record(s)."
        )
    elif op == "MIN":
        min_profit = min(profits)
        value = min_profit.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        extremum_dates = [
            rec.date.isoformat()
            for rec, p in zip(records, profits)
            if p == min_profit
        ]
        formatted = _format_inr(value)
        headline = (
            f"Lowest daily profit from {retrieval.start_date.isoformat()} to "
            f"{retrieval.end_date.isoformat()} was {formatted} "
            f"on {', '.join(extremum_dates)}."
        )
    elif op == "MAX":
        max_profit = max(profits)
        value = max_profit.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        extremum_dates = [
            rec.date.isoformat()
            for rec, p in zip(records, profits)
            if p == max_profit
        ]
        formatted = _format_inr(value)
        headline = (
            f"Highest daily profit from {retrieval.start_date.isoformat()} to "
            f"{retrieval.end_date.isoformat()} was {formatted} "
            f"on {', '.join(extremum_dates)}."
        )
    elif op == "COUNT":
        value = Decimal(len(records))
        formatted = f"{len(records)} record(s)"
        headline = (
            f"Found {len(records)} valid daily profit record(s) from "
            f"{retrieval.start_date.isoformat()} to {retrieval.end_date.isoformat()}."
        )
    else:
        raise CalculationError(f"Unsupported aggregation operation: {op}")

    if not retrieval.is_range_complete:
        warning_note = (
            f" Warning: incomplete date range ({len(records)}/{retrieval.expected_days} "
            f"days present; missing dates were not replaced with zero)."
        )
        answer_text = headline + warning_note
    else:
        answer_text = headline

    return CalculationResult(
        aggregation_type=op,
        start_date=retrieval.start_date,
        end_date=retrieval.end_date,
        has_data=True,
        result_value=value,
        formatted_result=formatted,
        record_count=len(records),
        expected_days=retrieval.expected_days,
        is_range_complete=retrieval.is_range_complete,
        missing_dates=retrieval.missing_dates,
        duplicate_dates=retrieval.duplicate_dates,
        extremum_dates=extremum_dates,
        warnings=warnings,
        answer_text=answer_text,
        supporting_records=records,
    )

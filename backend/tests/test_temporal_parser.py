"""Unit tests for the temporal query parser (rules + clock/year injection + Gemini fallback)."""

from __future__ import annotations

from datetime import date
import json

import pytest

from app.llm.circuit_breaker import CircuitBreakerRegistry
from app.llm.query_parser import (
    GeminiServiceUnavailableError,
    LLMExecutionPolicy,
    TokenUsageMetrics,
)
from app.query_understanding.temporal import (
    TemporalParseResult,
    parse_temporal_query,
    resolve_default_year,
)


def test_first_week_january_profit_rules():
    res = parse_temporal_query(
        "first week January profit",
        today=date(2026, 12, 9),
        latest_data_year=2026,
        use_llm_fallback=False,
    )
    assert res.date_start == date(2026, 1, 1)
    assert res.date_end == date(2026, 1, 7)
    assert res.granularity == "week"
    assert res.metric == "profit"
    assert res.operation == "sum"
    assert res.confidence >= 0.9
    assert res.parser_source == "rules"


def test_first_week_configurable_days_and_dynamic_year():
    res = parse_temporal_query(
        "first week of January profit",
        today=date(2028, 5, 1),
        latest_data_year=2028,
        first_week_days=5,
        use_llm_fallback=False,
    )
    assert res.date_start == date(2028, 1, 1)
    assert res.date_end == date(2028, 1, 5)
    assert res.resolved_year == 2028

    # Without explicit year in query, defaults to latest_data_year (not hardcoded 2026)
    res_future = parse_temporal_query(
        "profit for February",
        today=date(2027, 6, 15),
        available_years=[2025, 2027],
        use_llm_fallback=False,
    )
    assert res_future.date_start == date(2027, 2, 1)
    assert res_future.date_end == date(2027, 2, 28)

    assert (
        resolve_default_year(
            today=date(2030, 1, 1),
            latest_data_year=None,
            available_years=None,
            default_year_behavior="latest_data_year",
        )
        == 2030
    )


def test_last_week_anchored_to_injected_clock():
    # 2026-12-09 is a Wednesday -> this week Mon 2026-12-07..Sun 2026-12-13
    # -> last week is Mon 2026-11-30..Sun 2026-12-06
    res = parse_temporal_query(
        "last week",
        today=date(2026, 12, 9),
        latest_data_year=2026,
        use_llm_fallback=False,
    )
    assert res.date_start == date(2026, 11, 30)
    assert res.date_end == date(2026, 12, 6)
    assert res.granularity == "week"
    assert res.operation == "sum"
    assert res.parser_source == "rules"


def test_q1_2026_and_relative_phrases():
    q1 = parse_temporal_query(
        "Q1 2026",
        today=date(2026, 12, 9),
        latest_data_year=2026,
        use_llm_fallback=False,
    )
    assert q1.date_start == date(2026, 1, 1)
    assert q1.date_end == date(2026, 3, 31)
    assert q1.granularity == "quarter"

    this_month = parse_temporal_query(
        "average profit this month",
        today=date(2026, 12, 9),
        latest_data_year=2026,
        use_llm_fallback=False,
    )
    assert this_month.date_start == date(2026, 12, 1)
    assert this_month.date_end == date(2026, 12, 31)
    assert this_month.granularity == "month"
    assert this_month.operation == "avg"

    yday = parse_temporal_query(
        "yesterday profit",
        today=date(2026, 3, 1),
        latest_data_year=2026,
        use_llm_fallback=False,
    )
    assert yday.date_start == date(2026, 2, 28)
    assert yday.date_end == date(2026, 2, 28)
    assert yday.granularity == "day"


def test_single_day_and_range_queries():
    single = parse_temporal_query(
        "profit on Jan 7",
        today=date(2026, 12, 9),
        latest_data_year=2026,
        use_llm_fallback=False,
    )
    assert single.date_start == date(2026, 1, 7)
    assert single.date_end == date(2026, 1, 7)
    assert single.granularity == "day"
    assert single.metric == "profit"

    rng = parse_temporal_query(
        "Jan 3 to Jan 10",
        today=date(2026, 12, 9),
        latest_data_year=2026,
        use_llm_fallback=False,
    )
    assert rng.date_start == date(2026, 1, 3)
    assert rng.date_end == date(2026, 1, 10)
    assert rng.granularity == "range"

    between = parse_temporal_query(
        "between 2027-04-01 and 2027-04-05 max profit",
        today=date(2027, 5, 1),
        latest_data_year=2027,
        use_llm_fallback=False,
    )
    assert between.date_start == date(2027, 4, 1)
    assert between.date_end == date(2027, 4, 5)
    assert between.granularity == "range"
    assert between.operation == "max"


def test_query_with_no_date_returns_granularity_none():
    res = parse_temporal_query(
        "how is profit calculated?",
        today=date(2026, 12, 9),
        latest_data_year=2026,
        use_llm_fallback=False,
    )
    assert res.date_start is None
    assert res.date_end is None
    assert res.granularity == "none"
    assert res.needs_clarification is False
    assert res.parser_source == "none"


def test_ambiguous_query_requests_clarification():
    for q in ("profit on the 5th", "recent profit", "first week profit"):
        res = parse_temporal_query(
            q,
            today=date(2026, 12, 9),
            latest_data_year=2026,
            use_llm_fallback=False,
        )
        assert res.date_start is None
        assert res.date_end is None
        assert res.granularity == "none"
        assert res.needs_clarification is True
        assert res.confidence < 0.5


def test_gemini_structured_fallback_when_rules_fail_and_circuit_breaker_fallback():
    class TemporalStubAdapter:
        def __init__(self, fail_primary: bool = False) -> None:
            self.fail_primary = fail_primary
            self.calls: list[dict] = []

        def verify_model(self, model_name: str) -> bool:
            return model_name in {"gemini-3.8-flash", "gemini-3.5-flash-lite"}

        def parse_structured(
            self,
            *,
            model: str,
            system_instruction: str,
            user_query: str,
            json_schema: dict,
            generation_config: dict | None = None,
        ):
            self.calls.append(
                {
                    "model": model,
                    "generation_config": generation_config,
                    "schema_keys": list(json_schema.get("properties", {}).keys()),
                }
            )
            if self.fail_primary and model == "gemini-3.8-flash":
                raise GeminiServiceUnavailableError("503", error_code="503")
            payload = {
                "date_start": "2026-01-10",
                "date_end": "2026-01-20",
                "granularity": "range",
                "metric": "profit",
                "operation": "sum",
                "confidence": 0.85,
                "needs_clarification": False,
            }
            return json.dumps(payload), TokenUsageMetrics(
                model_name=model,
                input_tokens=40,
                output_tokens=20,
                total_tokens=60,
                is_estimated=False,
                llm_latency_ms=10,
            )

    policy = LLMExecutionPolicy(
        primary_model="gemini-3.8-flash",
        fallback_model="gemini-3.5-flash-lite",
        fallback_enabled=True,
        temperature=0.0,
        max_retries=1,
    )
    adapter = TemporalStubAdapter(fail_primary=True)
    breaker = CircuitBreakerRegistry()

    # "mid-January" bypasses rules and triggers Gemini structured fallback at temp=0.0
    res = parse_temporal_query(
        "mid-January profit total",
        today=date(2026, 12, 9),
        latest_data_year=2026,
        use_llm_fallback=True,
        adapter=adapter,
        policy=policy,
        breaker=breaker,
    )
    assert isinstance(res, TemporalParseResult)
    assert res.parser_source == "gemini"
    assert res.date_start == date(2026, 1, 10)
    assert res.date_end == date(2026, 1, 20)
    assert res.operation == "sum"
    assert adapter.calls[0]["generation_config"]["temperature"] == 0.0
    assert adapter.calls[1]["model"] == "gemini-3.5-flash-lite"
    assert "date_start" in adapter.calls[0]["schema_keys"]

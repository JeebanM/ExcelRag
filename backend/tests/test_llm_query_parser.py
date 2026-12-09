"""Unit tests for Gemini query parser, strict JSON validation, and token tracking."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import httpx
import pytest
from google.genai._gaos.types.interactions import Usage

from app.config.settings import Settings
from app.llm.circuit_breaker import get_circuit_breaker_registry
from app.llm.query_parser import (
    GeminiConfigurationError,
    GeminiQueryParseError,
    GeminiServiceUnavailableError,
    GeminiTimeoutError,
    GoogleGenAIInteractionsAdapter,
    TokenUsageMetrics,
    clear_adapter_cache,
    get_cached_genai_adapter,
    parse_natural_language_query,
)


@pytest.fixture(autouse=True)
def reset_llm_test_state():
    get_circuit_breaker_registry().clear()
    clear_adapter_cache()
    yield
    get_circuit_breaker_registry().clear()
    clear_adapter_cache()


class StubAdapter:
    def __init__(self, raw_json: str, *, is_estimated: bool = False) -> None:
        self.raw_json = raw_json
        self.is_estimated = is_estimated
        self.last_call: dict[str, object] = {}

    def parse_structured(
        self,
        *,
        model: str,
        system_instruction: str,
        user_query: str,
        json_schema: dict[str, object],
    ) -> tuple[str, TokenUsageMetrics]:
        self.last_call = {
            "model": model,
            "system_instruction": system_instruction,
            "user_query": user_query,
            "json_schema": json_schema,
        }
        return self.raw_json, TokenUsageMetrics(
            model_name=model,
            input_tokens=84,
            output_tokens=29,
            total_tokens=113,
            thought_tokens=0,
            is_estimated=self.is_estimated,
            llm_latency_ms=142,
        )


def test_parses_first_week_of_january_and_captures_actual_tokens():
    adapter = StubAdapter(
        '{"intent":"financial_query","aggregation_type":"SUM",'
        '"start_date":"2026-01-01","end_date":"2026-01-07",'
        '"year":2026,"clarification_needed":false}'
    )
    settings = Settings(gemini_model="gemini-3.8-flash", gemini_api_key="test-key")
    result = parse_natural_language_query(
        "Give me the total profit for the first week of January.",
        settings=settings,
        adapter=adapter,
    )
    assert result.parsed.intent == "financial_query"
    assert result.parsed.aggregation_type == "SUM"
    assert result.parsed.start_date == date(2026, 1, 1)
    assert result.parsed.end_date == date(2026, 1, 7)
    assert result.usage.input_tokens == 84
    assert result.usage.output_tokens == 29
    assert result.usage.total_tokens == 113
    assert result.usage.is_estimated is False


def test_parses_clarification_needed_for_ambiguous_query():
    adapter = StubAdapter(
        '{"intent":"clarification_needed","aggregation_type":null,'
        '"start_date":null,"end_date":null,"year":2026,'
        '"clarification_needed":true,'
        '"clarification_question":"Which month or date range in 2026 should I inspect?"}'
    )
    settings = Settings(gemini_model="gemini-3.8-flash", gemini_api_key="test-key")
    result = parse_natural_language_query(
        "What was the profit recently?",
        settings=settings,
        adapter=adapter,
    )
    assert result.parsed.intent == "clarification_needed"
    assert result.parsed.clarification_needed is True
    assert "date range" in (result.parsed.clarification_question or "").lower()


def test_rejects_inverted_date_range_and_out_of_year_dates():
    settings = Settings(gemini_model="gemini-3.8-flash", gemini_api_key="test-key")

    inverted = StubAdapter(
        '{"intent":"financial_query","aggregation_type":"SUM",'
        '"start_date":"2026-03-15","end_date":"2026-03-01","year":2026,"clarification_needed":false}'
    )
    with pytest.raises(GeminiQueryParseError, match="strict schema validation"):
        parse_natural_language_query("Calculate profit", settings=settings, adapter=inverted)

    wrong_year = StubAdapter(
        '{"intent":"financial_query","aggregation_type":"SUM",'
        '"start_date":"2025-01-01","end_date":"2025-01-07","year":2025,"clarification_needed":false}'
    )
    with pytest.raises(GeminiQueryParseError, match="outside the indexed 2026 dataset"):
        parse_natural_language_query("2025 Jan profit", settings=settings, adapter=wrong_year)


def test_requires_api_key_when_using_live_adapter():
    settings = Settings(gemini_model="gemini-3.8-flash", gemini_api_key="")
    with pytest.raises(GeminiConfigurationError, match="GEMINI_API_KEY"):
        parse_natural_language_query("Total profit for February", settings=settings)


def test_google_genai_adapter_extracts_real_usage_model():
    adapter = GoogleGenAIInteractionsAdapter(api_key="dummy-key")
    captured_kwargs: dict[str, object] = {}

    def fake_create(**kwargs):
        captured_kwargs.update(kwargs)
        return SimpleNamespace(
            output_text='{"intent":"financial_query","aggregation_type":"MAX","start_date":"2026-01-01","end_date":"2026-12-31","year":2026,"clarification_needed":false}',
            usage=Usage(
                total_input_tokens=110,
                total_output_tokens=32,
                total_thought_tokens=5,
                total_tokens=147,
            ),
        )

    adapter._client = SimpleNamespace(
        interactions=SimpleNamespace(create=fake_create)
    )
    raw, usage = adapter.parse_structured(
        model="gemini-3.8-flash",
        system_instruction="sys",
        user_query="Which day had the highest profit?",
        json_schema={"type": "object"},
    )
    assert '"MAX"' in raw
    assert captured_kwargs["response_format"]["mime_type"] == "application/json"
    assert captured_kwargs["timeout"] == 60.0
    assert usage.input_tokens == 110
    assert usage.output_tokens == 32
    assert usage.thought_tokens == 5
    assert usage.total_tokens == 147
    assert usage.is_estimated is False


def test_cached_genai_adapter_reuses_client_and_handles_timeout_and_503():
    clear_adapter_cache()
    a1 = get_cached_genai_adapter("key-1", timeout_seconds=12.0)
    a2 = get_cached_genai_adapter("key-1", timeout_seconds=12.0)
    a3 = get_cached_genai_adapter("key-1", timeout_seconds=20.0)
    assert a1 is a2
    assert a1 is not a3

    # Timeout handling
    def raise_timeout(**kwargs):
        raise httpx.ReadTimeout("timed out")

    a1._client = SimpleNamespace(interactions=SimpleNamespace(create=raise_timeout))
    with pytest.raises(GeminiTimeoutError, match="12.0s"):
        a1.parse_structured(
            model="gemini-3.8-flash",
            system_instruction="sys",
            user_query="test",
            json_schema={"type": "object"},
        )

    # 503 overload handling
    def raise_503(**kwargs):
        raise RuntimeError("Error code: 503 - service_unavailable high demand")

    a1._client = SimpleNamespace(interactions=SimpleNamespace(create=raise_503))
    with pytest.raises(GeminiServiceUnavailableError, match="temporarily unavailable"):
        a1.parse_structured(
            model="gemini-3.8-flash",
            system_instruction="sys",
            user_query="test",
            json_schema={"type": "object"},
        )


def test_transient_retries_succeed_with_exponential_backoff_and_logging(caplog):
    import json
    import logging
    from unittest.mock import patch

    class FlakyAdapter:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def parse_structured(self, *, model: str, **kwargs):
            self.calls.append(model)
            if len(self.calls) == 1:
                raise GeminiServiceUnavailableError("503 high demand", error_code="503")
            if len(self.calls) == 2:
                raise GeminiServiceUnavailableError("429 rate limit", error_code="429")
            return (
                '{"intent":"financial_query","aggregation_type":"SUM",'
                '"start_date":"2026-01-01","end_date":"2026-01-07","year":2026,"clarification_needed":false}',
                TokenUsageMetrics(
                    model_name=model,
                    input_tokens=80,
                    output_tokens=25,
                    total_tokens=105,
                    is_estimated=False,
                    llm_latency_ms=40,
                ),
            )

    adapter = FlakyAdapter()
    settings = Settings(
        gemini_model="gemini-3.8-flash",
        gemini_api_key="super-secret-api-key",
        gemini_max_retries=3,
    )
    sleeps: list[float] = []

    with caplog.at_level(logging.WARNING, logger="excelrag.llm"):
        with patch("app.llm.query_parser.time.sleep", side_effect=sleeps.append):
            result = parse_natural_language_query(
                "First week of January",
                settings=settings,
                adapter=adapter,
            )

    assert len(adapter.calls) == 3
    assert result.parsed.start_date == date(2026, 1, 1)
    assert result.usage.total_tokens == 105
    # Exponential backoff ~2s then ~4s (with +/-20% jitter for GEMINI_INITIAL_BACKOFF=2.0)
    assert len(sleeps) == 2
    assert 1.6 <= sleeps[0] <= 2.4
    assert 3.2 <= sleeps[1] <= 4.8

    retry_logs = [
        json.loads(r.message)
        for r in caplog.records
        if r.name == "excelrag.llm" and "gemini_retry" in r.message
    ]
    assert len(retry_logs) == 2
    assert retry_logs[0]["attempt"] == 1
    assert retry_logs[0]["error_code"] == "503"
    assert retry_logs[0]["model"] == "gemini-3.8-flash"
    assert retry_logs[1]["attempt"] == 2
    assert retry_logs[1]["error_code"] == "429"
    # Never log API keys
    assert "super-secret-api-key" not in caplog.text


def test_exhausted_retries_and_permanent_errors_never_retried():
    from unittest.mock import patch

    class Always503Adapter:
        def __init__(self) -> None:
            self.calls = 0

        def parse_structured(self, **kwargs):
            self.calls += 1
            raise GeminiServiceUnavailableError("503 high demand", error_code="503")

    class PermanentErrorAdapter:
        def __init__(self, exc: Exception) -> None:
            self.exc = exc
            self.calls = 0

        def parse_structured(self, **kwargs):
            self.calls += 1
            raise self.exc

    sleeps: list[float] = []
    always_503 = Always503Adapter()
    settings = Settings(
        gemini_model="gemini-3.8-flash",
        gemini_api_key="test-key",
        gemini_max_retries=3,
        gemini_fallback_enabled=False,
    )
    with patch("app.llm.query_parser.time.sleep", side_effect=sleeps.append):
        with pytest.raises(GeminiServiceUnavailableError, match="temporarily unavailable"):
            parse_natural_language_query(
                "Total profit",
                settings=settings,
                adapter=always_503,
            )
    assert always_503.calls == 3
    assert len(sleeps) == 2

    # Reset breaker before verifying permanent errors on same model
    get_circuit_breaker_registry().clear()

    # Permanent 401 auth error -> zero retries
    perm_auth = PermanentErrorAdapter(GeminiConfigurationError("Invalid API key"))
    sleeps.clear()
    with patch("app.llm.query_parser.time.sleep", side_effect=sleeps.append):
        with pytest.raises(GeminiConfigurationError, match="Invalid API key"):
            parse_natural_language_query("Total profit", settings=settings, adapter=perm_auth)
    assert perm_auth.calls == 1
    assert sleeps == []

    # Permanent 400 malformed request -> zero retries
    perm_bad = PermanentErrorAdapter(GeminiQueryParseError("BadRequest 400"))
    with patch("app.llm.query_parser.time.sleep", side_effect=sleeps.append):
        with pytest.raises(GeminiQueryParseError, match="400"):
            parse_natural_language_query("Total profit", settings=settings, adapter=perm_bad)
    assert perm_bad.calls == 1
    assert sleeps == []


def test_optional_fallback_model_used_only_when_verified():
    from unittest.mock import patch

    class FallbackAdapter:
        def __init__(self, allow_fallback: bool) -> None:
            self.allow_fallback = allow_fallback
            self.models_called: list[str] = []

        def verify_model(self, model_name: str) -> bool:
            return self.allow_fallback and model_name == "gemini-3.5-flash-lite"

        def parse_structured(self, *, model: str, **kwargs):
            self.models_called.append(model)
            if model == "gemini-3.8-flash":
                raise GeminiServiceUnavailableError("503", error_code="503")
            return (
                '{"intent":"financial_query","aggregation_type":"SUM",'
                '"start_date":"2026-01-01","end_date":"2026-01-07","year":2026,"clarification_needed":false}',
                TokenUsageMetrics(
                    model_name=model,
                    input_tokens=70,
                    output_tokens=20,
                    total_tokens=90,
                    is_estimated=False,
                    llm_latency_ms=30,
                ),
            )

    settings = Settings(
        gemini_model="gemini-3.8-flash",
        gemini_fallback_model="gemini-3.5-flash-lite",
        gemini_api_key="test-key",
        gemini_max_retries=2,
    )

    verified_adapter = FallbackAdapter(allow_fallback=True)
    with patch("app.llm.query_parser.time.sleep"):
        res = parse_natural_language_query(
            "First week of January",
            settings=settings,
            adapter=verified_adapter,
        )
    assert verified_adapter.models_called == [
        "gemini-3.8-flash",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
    ]
    assert res.usage.model_name == "gemini-3.5-flash-lite"

    unverified_adapter = FallbackAdapter(allow_fallback=False)
    with patch("app.llm.query_parser.time.sleep"):
        with pytest.raises(GeminiServiceUnavailableError):
            parse_natural_language_query(
                "First week of January",
                settings=settings,
                adapter=unverified_adapter,
            )
    assert unverified_adapter.models_called == ["gemini-3.8-flash", "gemini-3.8-flash"]

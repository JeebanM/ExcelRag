"""Gemini LLM natural-language query parser with retries, Retry-After, fallback, and circuit breakers."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from functools import lru_cache
import json
import logging
import random
import re
import threading
import time
from datetime import date
from typing import Any, Literal, Protocol

import httpx
from google import genai
from google.genai import types
from google.genai._interactions_errors import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    ConflictError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
    UnprocessableEntityError,
)
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from app.config import Settings, get_settings
from app.llm.circuit_breaker import CircuitBreakerRegistry, get_circuit_breaker_registry

logger = logging.getLogger("excelrag.llm")

AggregationType = Literal["SUM", "AVG", "MIN", "MAX", "COUNT"]
QueryIntent = Literal["financial_query", "clarification_needed", "unsupported"]

TRANSIENT_HTTP_STATUS_CODES = {429, 500, 502, 503, 504}
PERMANENT_HTTP_STATUS_CODES = {400, 401, 403, 404, 409, 422}
DEPRECATED_OR_NON_TEXT_MODEL_MARKERS = (
    "gemini-1.5-",
    "gemini-2.0-",
    "embedding",
    "-tts",
    "-image",
    "nano-banana",
    "omni",
    "transcribe",
    "lyria",
    "imagen",
    "veo",
)

SYSTEM_INSTRUCTION = (
    "Parse daily-profit questions into JSON parameters. Never compute totals.\n"
    "Rules:\n"
    "- Default year is {expected_year} (365 days: {expected_year}-01-01 to {expected_year}-12-31, Feb has 28 days).\n"
    "- If user specifies another year, output that year.\n"
    "- 'first week of January' = Jan 1-7; 'first N days of M' = day 1..N; 'last N days of M' = last N calendar days of M.\n"
    "- Whole-year extrema/counts (e.g. 'highest profit day', 'total profit for the year') use {expected_year}-01-01 to {expected_year}-12-31.\n"
    "- Aggregations: SUM, AVG, MIN, MAX, COUNT.\n"
    "- If date range or metric is ambiguous (e.g. 'recent', 'the 5th' with no month), set intent='clarification_needed', clarification_needed=true, and ask a brief clarification_question.\n"
    "- If unrelated to profit analytics, set intent='unsupported'."
)

# Server-side runtime API key override (never returned raw to frontend or logged).
_api_key_lock = threading.Lock()
_runtime_gemini_api_key: str | None = None


def set_runtime_gemini_api_key(api_key: str | None) -> None:
    """Store or clear an in-memory runtime Gemini API key override on the backend."""
    global _runtime_gemini_api_key
    with _api_key_lock:
        cleaned = (api_key or "").strip()
        _runtime_gemini_api_key = cleaned or None
    clear_adapter_cache()


def get_effective_gemini_api_key(settings: Settings | None = None) -> str:
    """Return runtime override API key if set, otherwise .env GEMINI_API_KEY."""
    with _api_key_lock:
        if _runtime_gemini_api_key:
            return _runtime_gemini_api_key
    cfg = settings or get_settings()
    return cfg.gemini_api_key.strip()


def mask_api_key(api_key: str) -> str | None:
    """Return a safe masked preview (never returning the secret)."""
    cleaned = api_key.strip()
    if not cleaned:
        return None
    if len(cleaned) <= 8:
        return "*" * len(cleaned)
    return f"{cleaned[:4]}...{cleaned[-4:]}"


class GeminiConfigurationError(RuntimeError):
    """Raised when GEMINI_API_KEY/GEMINI_MODEL is missing or rejected (401/403)."""


class GeminiTimeoutError(RuntimeError):
    """Raised when Gemini requests time out after bounded retries."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "TIMEOUT",
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.retry_after_seconds = retry_after_seconds


class GeminiServiceUnavailableError(RuntimeError):
    """Raised when Gemini remains temporarily unavailable (503/502/500/429) after retries."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "503",
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.retry_after_seconds = retry_after_seconds


class GeminiQueryParseError(RuntimeError):
    """Raised when the LLM fails permanently or returns invalid structured output."""


class ParsedFinancialQuery(BaseModel):
    """Strictly validated structured query schema emitted by Gemini."""

    intent: QueryIntent
    aggregation_type: AggregationType | None = None
    start_date: date | None = None
    end_date: date | None = None
    year: int | None = None
    clarification_needed: bool = False
    clarification_question: str | None = None

    @field_validator("aggregation_type", mode="before")
    @classmethod
    def normalize_aggregation_case(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @model_validator(mode="after")
    def validate_semantics(self) -> "ParsedFinancialQuery":
        if self.intent == "financial_query":
            if self.clarification_needed:
                raise ValueError("financial_query cannot have clarification_needed=True")
            if self.aggregation_type is None:
                raise ValueError("financial_query requires aggregation_type")
            if self.start_date is None or self.end_date is None:
                raise ValueError("financial_query requires start_date and end_date")
            if self.start_date > self.end_date:
                raise ValueError("start_date must be <= end_date")
        elif self.intent == "clarification_needed":
            if not self.clarification_question or not self.clarification_question.strip():
                self.clarification_question = (
                    "Please clarify the specific date range and metric (SUM, AVG, MIN, MAX, or COUNT)."
                )
            self.clarification_needed = True
        return self


_PARSED_QUERY_JSON_SCHEMA: dict[str, Any] = ParsedFinancialQuery.model_json_schema()


@lru_cache(maxsize=8)
def _get_system_instruction(expected_year: int) -> str:
    """Cache formatted system instruction per year to avoid repeated string work."""
    return SYSTEM_INSTRUCTION.format(expected_year=expected_year)


class TokenUsageMetrics(BaseModel):
    """Token consumption captured from Gemini API usage metadata (never fabricated)."""

    model_name: str
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    cached_content_tokens: int | None = Field(default=None, ge=0)
    thought_tokens: int | None = Field(default=0, ge=0)
    usage_available: bool = True
    is_estimated: bool = False
    llm_latency_ms: int = Field(ge=0, default=0)


class QueryParseResult(BaseModel):
    """Combined validated query specification, actual token telemetry, and fallback metadata."""

    parsed: ParsedFinancialQuery
    usage: TokenUsageMetrics
    primary_model: str = ""
    active_model: str = ""
    fallback_used: bool = False
    fallback_reason: str | None = None
    attempts_made: int = 1


@dataclass(frozen=True)
class LLMExecutionPolicy:
    """Runtime execution policy derived from PipelineConfig + Settings."""

    primary_model: str
    fallback_model: str
    fallback_enabled: bool
    temperature: float | None = None
    top_p: float | None = None
    max_output_tokens: int | None = None
    timeout_seconds: float = 60.0
    max_retries: int = 3
    initial_backoff_seconds: float = 2.0
    max_backoff_seconds: float = 30.0
    circuit_breaker_failure_threshold: int = 3
    circuit_breaker_recovery_seconds: int = 60
    system_instruction_override: str | None = None


class InteractionsAdapterProtocol(Protocol):
    """Protocol for calling Gemini Interactions API (enables deterministic unit testing)."""

    def parse_structured(
        self,
        *,
        model: str,
        system_instruction: str,
        user_query: str,
        json_schema: dict[str, Any],
        generation_config: dict[str, Any] | None = None,
    ) -> tuple[str, TokenUsageMetrics]: ...


def _extract_status_code(exc: BaseException) -> int | None:
    """Extract numeric HTTP status code from SDK or HTTP exception objects safely."""
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        sc = getattr(resp, "status_code", None)
        if isinstance(sc, int):
            return sc
    match = re.search(r"\b(4\d{2}|5\d{2})\b", str(exc))
    return int(match.group(1)) if match else None


def _extract_retry_after_seconds(exc: BaseException) -> float | None:
    """Extract numeric Retry-After header (seconds) if returned by upstream HTTP response."""
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else getattr(exc, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        parsed = float(str(raw).strip())
        return parsed if parsed > 0 else None
    except ValueError:
        return None


def _compute_backoff_seconds(
    retry_index: int,
    *,
    initial_backoff: float = 2.0,
    max_backoff: float = 30.0,
    retry_after_seconds: float | None = None,
) -> float:
    """Compute bounded exponential backoff with jitter, honoring Retry-After if valid."""
    if retry_after_seconds is not None and retry_after_seconds > 0:
        return round(min(max_backoff, retry_after_seconds), 3)
    base = min(max_backoff, initial_backoff * (2**retry_index))
    jittered = base * random.uniform(0.8, 1.2)
    return round(min(max_backoff, jittered), 3)


def _is_model_name_compatible(model_name: str) -> bool:
    """Reject empty, legacy 1.5/2.0, or non-text/multimodal-specialized model IDs."""
    cleaned = model_name.strip().lower()
    if not cleaned:
        return False
    return not any(marker in cleaned for marker in DEPRECATED_OR_NON_TEXT_MODEL_MARKERS)


class GoogleGenAIInteractionsAdapter:
    """Official google-genai SDK adapter using cached client with SDK retries disabled."""

    def __init__(
        self,
        api_key: str,
        *,
        timeout_seconds: float = 60.0,
    ) -> None:
        self._timeout_seconds = timeout_seconds
        timeout_ms = max(1000, int(timeout_seconds * 1000))
        # Set SDK retry attempts=1 so application-level retries never stack on top of SDK retries.
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        self._model_verification_cache: dict[str, bool] = {}

    def verify_model(self, model_name: str) -> bool:
        """Verify that a configured model exists and supports text generation."""
        if not _is_model_name_compatible(model_name):
            return False

        cached = self._model_verification_cache.get(model_name)
        if cached is not None:
            return cached

        try:
            model_info = self._client.models.get(model=model_name)
            actions = [
                str(a).lower()
                for a in (getattr(model_info, "supported_actions", None) or [])
            ]
            supported = (
                not actions
                or "generatecontent" in actions
                or "createinteraction" in actions
                or "interactions" in actions
            )
        except Exception as exc:
            logger.warning(
                json.dumps(
                    {
                        "event": "excelrag_llm",
                        "stage": "model_verification_failed",
                        "model": model_name,
                        "error_type": exc.__class__.__name__,
                        "error_code": _extract_status_code(exc),
                    }
                )
            )
            supported = False

        self._model_verification_cache[model_name] = supported
        return supported

    def list_supported_text_models(self) -> list[dict[str, Any]]:
        """Query live Google Gemini models supported by this API key."""
        results: list[dict[str, Any]] = []
        for model_obj in self._client.models.list():
            raw_name = getattr(model_obj, "name", "") or ""
            short_name = raw_name.replace("models/", "", 1)
            actions = list(getattr(model_obj, "supported_actions", None) or [])
            lower_actions = {str(a).lower() for a in actions}
            if "generatecontent" not in lower_actions and "createinteraction" not in lower_actions:
                continue
            if not _is_model_name_compatible(short_name):
                continue
            results.append(
                {
                    "id": short_name,
                    "display_name": getattr(model_obj, "display_name", None) or short_name,
                    "input_token_limit": getattr(model_obj, "input_token_limit", None),
                    "output_token_limit": getattr(model_obj, "output_token_limit", None),
                    "supported_actions": actions,
                }
            )
        return results

    def parse_structured(
        self,
        *,
        model: str,
        system_instruction: str,
        user_query: str,
        json_schema: dict[str, Any],
        generation_config: dict[str, Any] | None = None,
    ) -> tuple[str, TokenUsageMetrics]:
        t0 = time.perf_counter()
        create_kwargs: dict[str, Any] = {
            "model": model,
            "input": user_query,
            "system_instruction": system_instruction,
            "store": False,
            "automatic_continuation": False,
            "timeout": self._timeout_seconds,
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": json_schema,
            },
        }
        if generation_config:
            # Only pass Interactions-supported GenerationConfig keys.
            supported_gen = {
                k: v
                for k, v in generation_config.items()
                if k in {"temperature", "top_p", "max_output_tokens"} and v is not None
            }
            if supported_gen:
                create_kwargs["generation_config"] = supported_gen

        try:
            interaction = self._client.interactions.create(**create_kwargs)
        except (TimeoutError, httpx.TimeoutException, APITimeoutError) as exc:
            raise GeminiTimeoutError(
                f"Gemini request timed out after {self._timeout_seconds:.1f}s.",
                error_code="TIMEOUT",
            ) from exc
        except (
            APIConnectionError,
            httpx.ConnectError,
            httpx.NetworkError,
            ConnectionError,
        ) as exc:
            raise GeminiServiceUnavailableError(
                "Network error communicating with Gemini API.",
                error_code="NETWORK_ERROR",
            ) from exc
        except (AuthenticationError, PermissionDeniedError) as exc:
            code = _extract_status_code(exc)
            raise GeminiConfigurationError(
                f"Gemini API authentication or permission failed (HTTP {code or 401}). "
                "Verify GEMINI_API_KEY configuration."
            ) from exc
        except (
            BadRequestError,
            NotFoundError,
            ConflictError,
            UnprocessableEntityError,
        ) as exc:
            code = _extract_status_code(exc)
            raise GeminiQueryParseError(
                f"Gemini rejected the request (HTTP {code or 400})."
            ) from exc
        except (RateLimitError, InternalServerError) as exc:
            code = _extract_status_code(exc) or 503
            raise GeminiServiceUnavailableError(
                "Gemini is temporarily unavailable due to high demand or rate limits.",
                error_code=str(code),
                retry_after_seconds=_extract_retry_after_seconds(exc),
            ) from exc
        except APIStatusError as exc:
            code = _extract_status_code(exc)
            if code in TRANSIENT_HTTP_STATUS_CODES:
                raise GeminiServiceUnavailableError(
                    "Gemini is temporarily unavailable due to a transient upstream error.",
                    error_code=str(code),
                    retry_after_seconds=_extract_retry_after_seconds(exc),
                ) from exc
            if code in (401, 403):
                raise GeminiConfigurationError(
                    f"Gemini API authentication or permission failed (HTTP {code})."
                ) from exc
            raise GeminiQueryParseError(
                f"Gemini rejected the request (HTTP {code or 400})."
            ) from exc
        except Exception as exc:
            code = _extract_status_code(exc)
            lowered = str(exc).lower()
            if code in (401, 403) or "api_key_invalid" in lowered or "invalid api key" in lowered:
                raise GeminiConfigurationError(
                    "Gemini API authentication failed. Verify GEMINI_API_KEY configuration."
                ) from exc
            if code in PERMANENT_HTTP_STATUS_CODES:
                raise GeminiQueryParseError(
                    f"Gemini rejected the request (HTTP {code})."
                ) from exc
            if (
                code in TRANSIENT_HTTP_STATUS_CODES
                or "high demand" in lowered
                or "service_unavailable" in lowered
            ):
                raise GeminiServiceUnavailableError(
                    "Gemini is temporarily unavailable due to high demand.",
                    error_code=str(code or 503),
                    retry_after_seconds=_extract_retry_after_seconds(exc),
                ) from exc
            if "timed out" in lowered or "timeout" in lowered:
                raise GeminiTimeoutError(
                    f"Gemini request timed out after {self._timeout_seconds:.1f}s.",
                    error_code="TIMEOUT",
                ) from exc
            raise GeminiQueryParseError(
                f"Gemini request failed ({exc.__class__.__name__})."
            ) from exc

        elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))

        raw_text = interaction.output_text or ""
        usage = getattr(interaction, "usage", None)

        if usage is not None:
            in_tok = int(getattr(usage, "total_input_tokens", None) or 0)
            out_tok = int(getattr(usage, "total_output_tokens", None) or 0)
            thought_tok = int(getattr(usage, "total_thought_tokens", None) or 0)
            raw_cached = (
                getattr(usage, "total_cached_tokens", None)
                or getattr(usage, "cached_content_token_count", None)
            )
            cached_tok = int(raw_cached) if raw_cached is not None else None
            tot_tok = int(
                getattr(usage, "total_tokens", None) or (in_tok + out_tok + thought_tok)
            )
            metrics = TokenUsageMetrics(
                model_name=model,
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=tot_tok,
                cached_content_tokens=cached_tok,
                thought_tokens=thought_tok,
                usage_available=True,
                is_estimated=False,
                llm_latency_ms=elapsed_ms,
            )
        else:
            # Never fabricate or estimate token counts when Gemini omits usage metadata
            metrics = TokenUsageMetrics(
                model_name=model,
                input_tokens=None,
                output_tokens=None,
                total_tokens=None,
                cached_content_tokens=None,
                thought_tokens=None,
                usage_available=False,
                is_estimated=False,
                llm_latency_ms=elapsed_ms,
            )

        return raw_text, metrics


_adapter_lock = threading.Lock()
_adapter_cache: dict[tuple[str, float], GoogleGenAIInteractionsAdapter] = {}


def get_cached_genai_adapter(
    api_key: str,
    *,
    timeout_seconds: float = 60.0,
) -> GoogleGenAIInteractionsAdapter:
    """Return a cached GoogleGenAIInteractionsAdapter to reuse HTTP/TLS connections."""
    key = (api_key, float(timeout_seconds))
    with _adapter_lock:
        adapter = _adapter_cache.get(key)
        if adapter is None:
            adapter = GoogleGenAIInteractionsAdapter(
                api_key=api_key,
                timeout_seconds=timeout_seconds,
            )
            _adapter_cache[key] = adapter
            logger.info(
                "Initialized cached Gemini client (timeout=%.1fs, sdk_retries=disabled).",
                timeout_seconds,
            )
        return adapter


def clear_adapter_cache() -> None:
    """Clear cached Gemini clients (useful in tests)."""
    with _adapter_lock:
        _adapter_cache.clear()


def validate_against_dataset_scope(
    parsed: ParsedFinancialQuery,
    expected_year: int = 2026,
) -> ParsedFinancialQuery:
    """Validate that extracted query dates fall strictly within expected_year."""
    if parsed.intent != "financial_query":
        return parsed

    assert parsed.start_date is not None and parsed.end_date is not None
    min_date = date(expected_year, 1, 1)
    max_date = date(
        expected_year,
        12,
        calendar.monthrange(expected_year, 12)[1],
    )
    if parsed.start_date < min_date or parsed.end_date > max_date:
        raise GeminiQueryParseError(
            f"Requested date range {parsed.start_date.isoformat()} to "
            f"{parsed.end_date.isoformat()} is outside the indexed {expected_year} "
            f"dataset ({min_date.isoformat()} to {max_date.isoformat()})."
        )
    if parsed.year is not None and parsed.year != expected_year:
        raise GeminiQueryParseError(
            f"Requested year {parsed.year} is outside the indexed {expected_year} dataset."
        )
    return parsed


def _call_adapter_parse(
    adapter: InteractionsAdapterProtocol,
    *,
    model_name: str,
    system_prompt: str,
    user_query: str,
    generation_config: dict[str, Any] | None,
) -> tuple[str, TokenUsageMetrics]:
    """Call adapter.parse_structured while preserving compatibility with minimal stubs."""
    kwargs: dict[str, Any] = {
        "model": model_name,
        "system_instruction": system_prompt,
        "user_query": user_query,
        "json_schema": _PARSED_QUERY_JSON_SCHEMA,
    }
    if generation_config:
        try:
            return adapter.parse_structured(**kwargs, generation_config=generation_config)
        except TypeError:
            return adapter.parse_structured(**kwargs)
    return adapter.parse_structured(**kwargs)


def _invoke_with_transient_retries(
    *,
    adapter: InteractionsAdapterProtocol,
    model_name: str,
    system_prompt: str,
    user_query: str,
    max_attempts: int,
    initial_backoff: float,
    max_backoff: float,
    generation_config: dict[str, Any] | None,
    breaker: CircuitBreakerRegistry,
    failure_threshold: int,
    recovery_timeout_seconds: int,
) -> tuple[str, TokenUsageMetrics, int]:
    """Execute a Gemini structured parse call with circuit breaker and bounded backoff."""
    if not breaker.allow_request(
        model_name,
        failure_threshold=failure_threshold,
        recovery_timeout_seconds=recovery_timeout_seconds,
    ):
        logger.warning(
            json.dumps(
                {
                    "event": "excelrag_llm",
                    "stage": "circuit_breaker_short_circuit",
                    "model": model_name,
                }
            )
        )
        raise GeminiServiceUnavailableError(
            f"Circuit breaker is OPEN for model '{model_name}'.",
            error_code="CIRCUIT_OPEN",
        )

    last_transient_exc: GeminiTimeoutError | GeminiServiceUnavailableError | None = None
    attempts_made = 0

    for attempt in range(1, max_attempts + 1):
        attempts_made = attempt
        t0 = time.perf_counter()
        try:
            raw_json, usage = _call_adapter_parse(
                adapter,
                model_name=model_name,
                system_prompt=system_prompt,
                user_query=user_query,
                generation_config=generation_config,
            )
            breaker.record_success(model_name)
            return raw_json, usage, attempts_made
        except (GeminiConfigurationError, GeminiQueryParseError):
            # Permanent auth/client/schema errors must never be retried or trigger fallback.
            raise
        except (GeminiTimeoutError, GeminiServiceUnavailableError) as exc:
            last_transient_exc = exc
            err_code = getattr(exc, "error_code", exc.__class__.__name__)
            breaker.record_failure(
                model_name,
                error_code=err_code,
                failure_threshold=failure_threshold,
                recovery_timeout_seconds=recovery_timeout_seconds,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            will_retry = attempt < max_attempts
            delay = (
                _compute_backoff_seconds(
                    attempt - 1,
                    initial_backoff=initial_backoff,
                    max_backoff=max_backoff,
                    retry_after_seconds=getattr(exc, "retry_after_seconds", None),
                )
                if will_retry
                else 0.0
            )
            logger.warning(
                json.dumps(
                    {
                        "event": "excelrag_llm",
                        "stage": "gemini_retry",
                        "attempt": attempt,
                        "max_attempts": max_attempts,
                        "model": model_name,
                        "error_code": err_code,
                        "elapsed_ms": elapsed_ms,
                        "will_retry": will_retry,
                        "backoff_seconds": delay,
                    }
                )
            )
            if will_retry:
                time.sleep(delay)
                continue
            break

    assert last_transient_exc is not None
    raise last_transient_exc


def _can_use_fallback_model(
    *,
    adapter: InteractionsAdapterProtocol,
    fallback_model: str,
    primary_model: str,
    fallback_enabled: bool,
) -> bool:
    """Only allow fallback when enabled, explicitly configured, and verified compatible."""
    if not fallback_enabled:
        return False
    cleaned = fallback_model.strip()
    if not cleaned or cleaned == primary_model.strip():
        return False
    verifier = getattr(adapter, "verify_model", None)
    if callable(verifier):
        return bool(verifier(cleaned))
    return _is_model_name_compatible(cleaned)


def parse_natural_language_query(
    user_query: str,
    *,
    settings: Settings | None = None,
    adapter: InteractionsAdapterProtocol | None = None,
    policy: LLMExecutionPolicy | None = None,
    breaker: CircuitBreakerRegistry | None = None,
) -> QueryParseResult:
    """Convert a natural-language question into a validated ParsedFinancialQuery."""
    cleaned_query = user_query.strip()
    if not cleaned_query:
        raise GeminiQueryParseError("Query text cannot be empty.")

    cfg = settings or get_settings()
    active_policy = policy or LLMExecutionPolicy(
        primary_model=cfg.gemini_model.strip(),
        fallback_model=cfg.gemini_fallback_model.strip(),
        fallback_enabled=cfg.gemini_fallback_enabled,
        timeout_seconds=cfg.gemini_timeout_seconds,
        max_retries=cfg.gemini_max_retries,
        initial_backoff_seconds=cfg.gemini_initial_backoff_seconds,
        max_backoff_seconds=cfg.gemini_max_backoff_seconds,
        circuit_breaker_failure_threshold=cfg.circuit_breaker_failure_threshold,
        circuit_breaker_recovery_seconds=cfg.circuit_breaker_recovery_seconds,
    )

    model_name = active_policy.primary_model.strip()
    if not model_name:
        raise GeminiConfigurationError("GEMINI_MODEL is not configured.")

    if adapter is None:
        api_key = get_effective_gemini_api_key(cfg)
        if not api_key:
            raise GeminiConfigurationError(
                "GEMINI_API_KEY is not configured. Add a valid Gemini API key on the backend."
            )
        adapter = get_cached_genai_adapter(
            api_key,
            timeout_seconds=active_policy.timeout_seconds,
        )

    system_prompt = (
        active_policy.system_instruction_override.strip()
        if active_policy.system_instruction_override
        and active_policy.system_instruction_override.strip()
        else _get_system_instruction(cfg.expected_year)
    )
    generation_config = {
        "temperature": active_policy.temperature,
        "top_p": active_policy.top_p,
        "max_output_tokens": active_policy.max_output_tokens,
    }
    max_attempts = max(1, min(10, int(active_policy.max_retries)))
    registry = breaker or get_circuit_breaker_registry()

    fallback_used = False
    fallback_reason: str | None = None
    active_model = model_name
    total_attempts = 0

    try:
        raw_json, usage, attempts = _invoke_with_transient_retries(
            adapter=adapter,
            model_name=model_name,
            system_prompt=system_prompt,
            user_query=cleaned_query,
            max_attempts=max_attempts,
            initial_backoff=active_policy.initial_backoff_seconds,
            max_backoff=active_policy.max_backoff_seconds,
            generation_config=generation_config,
            breaker=registry,
            failure_threshold=active_policy.circuit_breaker_failure_threshold,
            recovery_timeout_seconds=active_policy.circuit_breaker_recovery_seconds,
        )
        total_attempts += attempts
    except (GeminiTimeoutError, GeminiServiceUnavailableError) as primary_exc:
        fallback_model = active_policy.fallback_model.strip()
        if _can_use_fallback_model(
            adapter=adapter,
            fallback_model=fallback_model,
            primary_model=model_name,
            fallback_enabled=active_policy.fallback_enabled,
        ):
            fallback_reason = (
                f"Primary model '{model_name}' failed with "
                f"{getattr(primary_exc, 'error_code', '503')}"
            )
            logger.warning(
                json.dumps(
                    {
                        "event": "excelrag_llm",
                        "stage": "gemini_fallback_attempt",
                        "primary_model": model_name,
                        "fallback_model": fallback_model,
                        "reason_code": getattr(primary_exc, "error_code", "503"),
                    }
                )
            )
            try:
                raw_json, usage, fb_attempts = _invoke_with_transient_retries(
                    adapter=adapter,
                    model_name=fallback_model,
                    system_prompt=system_prompt,
                    user_query=cleaned_query,
                    max_attempts=1,
                    initial_backoff=active_policy.initial_backoff_seconds,
                    max_backoff=active_policy.max_backoff_seconds,
                    generation_config=generation_config,
                    breaker=registry,
                    failure_threshold=active_policy.circuit_breaker_failure_threshold,
                    recovery_timeout_seconds=active_policy.circuit_breaker_recovery_seconds,
                )
                fallback_used = True
                active_model = fallback_model
                total_attempts += fb_attempts
            except GeminiTimeoutError as fb_timeout:
                raise GeminiTimeoutError(
                    "Both primary and fallback Gemini models timed out. Please try again shortly.",
                    error_code=fb_timeout.error_code,
                ) from fb_timeout
            except GeminiServiceUnavailableError as fb_unavail:
                raise GeminiServiceUnavailableError(
                    "Both primary and fallback Gemini models are temporarily unavailable. Please try again in a few moments.",
                    error_code=fb_unavail.error_code,
                ) from fb_unavail
        elif isinstance(primary_exc, GeminiTimeoutError):
            raise GeminiTimeoutError(
                "Gemini is temporarily taking too long to respond. Please try again shortly.",
                error_code=primary_exc.error_code,
            ) from primary_exc
        else:
            raise GeminiServiceUnavailableError(
                "Gemini is temporarily unavailable due to high demand. Please try again in a few moments.",
                error_code=primary_exc.error_code,
            ) from primary_exc
    except (GeminiConfigurationError, GeminiQueryParseError):
        raise
    except Exception as exc:
        raise GeminiQueryParseError(
            f"Gemini API request failed ({exc.__class__.__name__})."
        ) from exc

    if not raw_json.strip():
        raise GeminiQueryParseError("Gemini returned an empty response.")

    try:
        parsed = ParsedFinancialQuery.model_validate_json(raw_json)
    except ValidationError as exc:
        raise GeminiQueryParseError(
            f"Gemini output failed strict schema validation: {exc}"
        ) from exc

    validated = validate_against_dataset_scope(parsed, expected_year=cfg.expected_year)
    return QueryParseResult(
        parsed=validated,
        usage=usage,
        primary_model=model_name,
        active_model=active_model,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        attempts_made=max(1, total_attempts),
    )

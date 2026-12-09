"""Temporal and financial intent parser (deterministic rules first, Gemini JSON fallback)."""

from __future__ import annotations

import calendar
from datetime import date, timedelta
import json
import logging
import re
from typing import Any, Literal, Sequence

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from app.config import Settings, get_settings
from app.llm.circuit_breaker import CircuitBreakerRegistry, get_circuit_breaker_registry
from app.llm.query_parser import (
    GeminiConfigurationError,
    GeminiQueryParseError,
    GeminiServiceUnavailableError,
    GeminiTimeoutError,
    InteractionsAdapterProtocol,
    LLMExecutionPolicy,
    TokenUsageMetrics,
    _can_use_fallback_model,
    _invoke_with_transient_retries,
    get_cached_genai_adapter,
    get_effective_gemini_api_key,
)

logger = logging.getLogger("excelrag.temporal")

GranularityType = Literal["day", "week", "month", "quarter", "year", "range", "none"]
OperationType = Literal["sum", "avg", "max", "min", "list", "compare", "none"]
DefaultYearBehavior = Literal["latest_data_year", "clock_year"]

MONTH_NAME_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_MONTH_PATTERN = (
    r"january|jan|february|feb|march|mar|april|apr|may|june|jun|"
    r"july|jul|august|aug|september|sept|sep|october|oct|november|nov|december|dec"
)

_ORDINAL_WORDS: dict[str, int] = {
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
}

_NUMBER_WORDS: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "fourteen": 14,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
}

_METRIC_ALIASES: tuple[tuple[str, str], ...] = (
    ("profit", "profit"),
    ("profits", "profit"),
    ("earnings", "profit"),
    ("net income", "profit"),
    ("income", "income"),
    ("revenue", "revenue"),
    ("sales", "sales"),
    ("margin", "margin"),
)

_TEMPORAL_CUE_RE = re.compile(
    rf"\b(?:{_MONTH_PATTERN}|"
    r"q[1-4]|quarter|week|month|year|today|yesterday|tomorrow|"
    r"recent|recently|lately|earlier|ago|last|this|next|past|"
    r"between|from|since|until|through|during|"
    r"\d{4}-\d{2}-\d{2}|"
    r"(?:1st|2nd|3rd|[4-9]th|[12]\dth|3[01]th|30th|31st|21st|22nd|23rd))\b",
    re.IGNORECASE,
)

_AMBIGUOUS_CUE_RE = re.compile(
    r"\b(?:recent|recently|lately|earlier|some\s+days|a\s+few\s+days|"
    r"the\s+(?:1st|2nd|3rd|[4-9]th|[12]\dth|30th|31st|21st|22nd|23rd))\b",
    re.IGNORECASE,
)


class TemporalParseResult(BaseModel):
    """Structured temporal + financial intent parsed from a natural-language query."""

    date_start: date | None = None
    date_end: date | None = None
    granularity: GranularityType = "none"
    metric: str = "profit"
    operation: OperationType = "none"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    parser_source: Literal["rules", "gemini", "none"] = "rules"
    resolved_year: int | None = None
    needs_clarification: bool = False
    clarification_question: str | None = None
    usage: TokenUsageMetrics | None = None

    @field_validator("granularity", mode="before")
    @classmethod
    def _norm_granularity(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("operation", mode="before")
    @classmethod
    def _norm_operation(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("metric", mode="before")
    @classmethod
    def _norm_metric(cls, value: Any) -> str:
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
        return "profit"

    @model_validator(mode="after")
    def _validate_range(self) -> "TemporalParseResult":
        if (self.date_start is None) != (self.date_end is None):
            raise ValueError("date_start and date_end must both be set or both be null.")
        if self.date_start is not None and self.date_end is not None:
            if self.date_start > self.date_end:
                raise ValueError("date_start must be <= date_end.")
            if self.granularity == "none":
                self.granularity = "day" if self.date_start == self.date_end else "range"
        elif self.granularity != "none":
            self.granularity = "none"
        return self


class _GeminiTemporalPayload(BaseModel):
    """Schema requested from Gemini structured-JSON fallback."""

    date_start: date | None = None
    date_end: date | None = None
    granularity: GranularityType = "none"
    metric: str = "profit"
    operation: OperationType = "none"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    needs_clarification: bool = False
    clarification_question: str | None = None


_GEMINI_TEMPORAL_SCHEMA: dict[str, Any] = _GeminiTemporalPayload.model_json_schema()


def resolve_default_year(
    *,
    today: date,
    latest_data_year: int | None = None,
    available_years: Sequence[int] | None = None,
    default_year_behavior: DefaultYearBehavior = "latest_data_year",
) -> int:
    """Resolve the default year without any hardcoded calendar literal."""
    years = sorted({int(y) for y in (available_years or ()) if y is not None})
    if default_year_behavior == "clock_year":
        return today.year
    if latest_data_year is not None:
        return int(latest_data_year)
    if years:
        return years[-1]
    return today.year


def _detect_metric(text: str) -> str:
    lowered = text.lower()
    for alias, canonical in _METRIC_ALIASES:
        if re.search(rf"\b{re.escape(alias)}\b", lowered):
            return canonical
    return "profit"


def _has_financial_metric_mention(text: str) -> bool:
    lowered = text.lower()
    return any(
        re.search(rf"\b{re.escape(alias)}\b", lowered) for alias, _ in _METRIC_ALIASES
    )


def _detect_operation(text: str, *, has_temporal: bool) -> OperationType:
    lowered = text.lower()
    if re.search(r"\b(compare|comparison|versus|vs\.?|difference\s+between|change\s+from)\b", lowered):
        return "compare"
    if re.search(r"\b(average|avg|mean|daily\s+average|per\s+day)\b", lowered):
        return "avg"
    if re.search(r"\b(max|maximum|highest|peak|best|largest|biggest)\b", lowered):
        return "max"
    if re.search(r"\b(min|minimum|lowest|worst|smallest|least)\b", lowered):
        return "min"
    if re.search(r"\b(total|sum|overall|combined|aggregate|cumulative)\b", lowered):
        return "sum"
    if re.search(r"\b(list|files|records|rows|entries|breakdown)\b", lowered):
        return "list"
    if has_temporal and _has_financial_metric_mention(lowered):
        return "sum"
    if has_temporal and re.search(r"\b(q[1-4]|week|month|quarter|year|yesterday|today)\b", lowered):
        return "sum"
    return "none"


def _month_bounds(year: int, month: int) -> tuple[date, date]:
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, 1), date(year, month, last_day)


def _quarter_bounds(year: int, quarter: int) -> tuple[date, date]:
    start_month = (quarter - 1) * 3 + 1
    end_month = start_month + 2
    return date(year, start_month, 1), _month_bounds(year, end_month)[1]


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _parse_int_or_word(raw: str) -> int | None:
    cleaned = raw.strip().lower()
    if cleaned.isdigit():
        return int(cleaned)
    return _NUMBER_WORDS.get(cleaned)


def _parse_single_date_token(token: str, default_year: int) -> tuple[date | None, int | None]:
    """Parse ISO date or Month+Day / Day+Month expression, returning (date, explicit_year)."""
    cleaned = re.sub(r"\s+", " ", token.strip().rstrip(",."))

    iso_match = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", cleaned)
    if iso_match:
        y, m, d = int(iso_match.group(1)), int(iso_match.group(2)), int(iso_match.group(3))
        return _safe_date(y, m, d), y

    # Month Day[, Year] e.g. "Jan 7", "January 7th, 2026"
    md_match = re.fullmatch(
        rf"({_MONTH_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:\s*,?\s*(\d{{4}}))?",
        cleaned,
        re.IGNORECASE,
    )
    if md_match:
        month = MONTH_NAME_MAP[md_match.group(1).lower()]
        day = int(md_match.group(2))
        explicit_year = int(md_match.group(3)) if md_match.group(3) else None
        year = explicit_year if explicit_year is not None else default_year
        return _safe_date(year, month, day), explicit_year

    # Day Month[, Year] e.g. "1 March", "15th March 2026"
    dm_match = re.fullmatch(
        rf"(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_PATTERN})(?:\s*,?\s*(\d{{4}}))?",
        cleaned,
        re.IGNORECASE,
    )
    if dm_match:
        day = int(dm_match.group(1))
        month = MONTH_NAME_MAP[dm_match.group(2).lower()]
        explicit_year = int(dm_match.group(3)) if dm_match.group(3) else None
        year = explicit_year if explicit_year is not None else default_year
        return _safe_date(year, month, day), explicit_year

    return None, None


def _try_deterministic_rules(
    query: str,
    *,
    today: date,
    default_year: int,
    first_week_days: int,
) -> TemporalParseResult | None:
    """Attempt deterministic temporal + operation parsing. Returns None if rules cannot decide."""
    cleaned = re.sub(r"\s+", " ", query.strip())
    lowered = cleaned.lower()
    metric = _detect_metric(cleaned)

    # 0. Explicit ambiguity markers without full date context (e.g. "recent profit", "profit on the 5th")
    has_month = bool(re.search(rf"\b({_MONTH_PATTERN})\b", lowered))
    has_iso = bool(re.search(r"\b\d{4}-\d{2}-\d{2}\b", lowered))
    has_quarter = bool(re.search(r"\bq[1-4]\b", lowered))
    has_relative_anchor = bool(
        re.search(
            r"\b(?:today|yesterday|last\s+week|this\s+week|last\s+month|this\s+month|"
            r"last\s+quarter|this\s+quarter|last\s+year|this\s+year|"
            r"(?:last|past)\s+\d+\s+days?)\b",
            lowered,
        )
    )

    if _AMBIGUOUS_CUE_RE.search(lowered) and not (has_month or has_iso or has_quarter or has_relative_anchor):
        op = _detect_operation(cleaned, has_temporal=False)
        return TemporalParseResult(
            date_start=None,
            date_end=None,
            granularity="none",
            metric=metric,
            operation=op,
            confidence=0.25,
            parser_source="rules",
            resolved_year=default_year,
            needs_clarification=True,
            clarification_question="Please specify an exact date or range (for example, 'Jan 5' or 'first week of January').",
        )

    # 1. Explicit date range: "between X and Y", "from X to Y", "X to Y", "X - Y"
    date_token_re = (
        rf"(?:\d{{4}}-\d{{1,2}}-\d{{1,2}}|"
        rf"(?:{_MONTH_PATTERN})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:\s*,?\s*\d{{4}})?|"
        rf"\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{_MONTH_PATTERN})(?:\s*,?\s*\d{{4}})?)"
    )
    range_match = re.search(
        rf"\bbetween\s+({date_token_re})\s+and\s+({date_token_re})",
        cleaned,
        re.IGNORECASE,
    ) or re.search(
        rf"(?:\bfrom\s+)?({date_token_re})\s+(?:to|through|until|-)\s+({date_token_re})",
        cleaned,
        re.IGNORECASE,
    )
    if range_match:
        raw_start, raw_end = range_match.group(1), range_match.group(2)
        end_dt, end_year = _parse_single_date_token(raw_end, default_year)
        start_dt, start_year = _parse_single_date_token(
            raw_start, end_year if end_year is not None else default_year
        )
        if start_year is not None and end_year is None:
            end_dt, _ = _parse_single_date_token(raw_end, start_year)
        if start_dt is not None and end_dt is not None:
            if start_dt > end_dt:
                return TemporalParseResult(
                    date_start=None,
                    date_end=None,
                    granularity="none",
                    metric=metric,
                    operation=_detect_operation(cleaned, has_temporal=False),
                    confidence=0.2,
                    parser_source="rules",
                    resolved_year=start_dt.year,
                    needs_clarification=True,
                    clarification_question=(
                        f"Start date {start_dt.isoformat()} is after end date {end_dt.isoformat()}. "
                        "Please clarify the intended date range."
                    ),
                )
            return TemporalParseResult(
                date_start=start_dt,
                date_end=end_dt,
                granularity="day" if start_dt == end_dt else "range",
                metric=metric,
                operation=_detect_operation(cleaned, has_temporal=True),
                confidence=0.98,
                parser_source="rules",
                resolved_year=end_dt.year,
            )

    # Shorthand same-month range: "Jan 3 to 10 [2026]" or "January 3-10"
    shorthand_match = re.search(
        rf"\b({_MONTH_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?\s*(?:to|through|until|-)\s*(\d{{1,2}})(?:st|nd|rd|th)?(?:\s*,?\s*(\d{{4}}))?\b",
        lowered,
    )
    if shorthand_match:
        month = MONTH_NAME_MAP[shorthand_match.group(1)]
        d1 = int(shorthand_match.group(2))
        d2 = int(shorthand_match.group(3))
        year = int(shorthand_match.group(4)) if shorthand_match.group(4) else default_year
        start_dt = _safe_date(year, month, d1)
        end_dt = _safe_date(year, month, d2)
        if start_dt and end_dt and start_dt <= end_dt:
            return TemporalParseResult(
                date_start=start_dt,
                date_end=end_dt,
                granularity="range",
                metric=metric,
                operation=_detect_operation(cleaned, has_temporal=True),
                confidence=0.96,
                parser_source="rules",
                resolved_year=year,
            )

    # 2. First/nth/last week of month: "first week [of] January [2026]" or "January first week"
    week_month_match = re.search(
        rf"\b(first|1st|second|2nd|third|3rd|fourth|4th|last)\s+week(?:\s+(?:of|in))?\s+({_MONTH_PATTERN})(?:\s*,?\s*(\d{{4}}))?\b",
        lowered,
    ) or re.search(
        rf"\b({_MONTH_PATTERN})\s+(first|1st|second|2nd|third|3rd|fourth|4th|last)\s+week(?:\s*,?\s*(\d{{4}}))?\b",
        lowered,
    )
    if week_month_match:
        g1, g2, g3 = week_month_match.group(1), week_month_match.group(2), week_month_match.group(3)
        if g1 in _ORDINAL_WORDS or g1 == "last":
            ordinal_raw, month_raw = g1, g2
        else:
            month_raw, ordinal_raw = g1, g2
        month = MONTH_NAME_MAP[month_raw]
        year = int(g3) if g3 else default_year
        days_in_month = calendar.monthrange(year, month)[1]
        span = max(1, min(first_week_days, days_in_month))
        if ordinal_raw == "last":
            start_day = max(1, days_in_month - span + 1)
            end_day = days_in_month
        else:
            wk_idx = _ORDINAL_WORDS[ordinal_raw]
            if wk_idx == 1:
                start_day, end_day = 1, span
            else:
                start_day = min(days_in_month, (wk_idx - 1) * 7 + 1)
                end_day = min(days_in_month, start_day + 6)
        return TemporalParseResult(
            date_start=date(year, month, start_day),
            date_end=date(year, month, end_day),
            granularity="week",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=True),
            confidence=0.97,
            parser_source="rules",
            resolved_year=year,
        )

    # "first week" without a month -> ambiguous, needs clarification
    if re.search(r"\b(first|1st|second|2nd|third|3rd|fourth|4th)\s+week\b", lowered) and not has_month:
        return TemporalParseResult(
            date_start=None,
            date_end=None,
            granularity="none",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=False),
            confidence=0.3,
            parser_source="rules",
            resolved_year=default_year,
            needs_clarification=True,
            clarification_question="Which month's week are you asking about (for example, 'first week of January')?",
        )

    # 3. First/last N days of month: "last 10 days of June [2026]"
    ndays_month_match = re.search(
        rf"\b(first|last)\s+(\d{{1,2}}|[a-z]+)\s+days?\s+(?:of|in)\s+({_MONTH_PATTERN})(?:\s*,?\s*(\d{{4}}))?\b",
        lowered,
    )
    if ndays_month_match:
        edge = ndays_month_match.group(1)
        count = _parse_int_or_word(ndays_month_match.group(2))
        month = MONTH_NAME_MAP[ndays_month_match.group(3)]
        year = int(ndays_month_match.group(4)) if ndays_month_match.group(4) else default_year
        if count is not None and count >= 1:
            days_in_month = calendar.monthrange(year, month)[1]
            clamped = min(count, days_in_month)
            if edge == "first":
                start_dt, end_dt = date(year, month, 1), date(year, month, clamped)
            else:
                start_dt = date(year, month, days_in_month - clamped + 1)
                end_dt = date(year, month, days_in_month)
            return TemporalParseResult(
                date_start=start_dt,
                date_end=end_dt,
                granularity="range",
                metric=metric,
                operation=_detect_operation(cleaned, has_temporal=True),
                confidence=0.96,
                parser_source="rules",
                resolved_year=year,
            )

    # 4. Relative expressions anchored to injected `today`
    if re.search(r"\btoday\b", lowered):
        return TemporalParseResult(
            date_start=today,
            date_end=today,
            granularity="day",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=True),
            confidence=0.99,
            parser_source="rules",
            resolved_year=today.year,
        )

    if re.search(r"\byesterday\b", lowered):
        yday = today - timedelta(days=1)
        return TemporalParseResult(
            date_start=yday,
            date_end=yday,
            granularity="day",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=True),
            confidence=0.99,
            parser_source="rules",
            resolved_year=yday.year,
        )

    if re.search(r"\bthis\s+week\b", lowered):
        start_dt = today - timedelta(days=today.weekday())
        end_dt = start_dt + timedelta(days=6)
        return TemporalParseResult(
            date_start=start_dt,
            date_end=end_dt,
            granularity="week",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=True),
            confidence=0.95,
            parser_source="rules",
            resolved_year=start_dt.year,
        )

    if re.search(r"\blast\s+week\b", lowered) and not has_month:
        this_week_start = today - timedelta(days=today.weekday())
        start_dt = this_week_start - timedelta(days=7)
        end_dt = this_week_start - timedelta(days=1)
        return TemporalParseResult(
            date_start=start_dt,
            date_end=end_dt,
            granularity="week",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=True),
            confidence=0.95,
            parser_source="rules",
            resolved_year=start_dt.year,
        )

    last_n_days = re.search(r"\b(?:last|past)\s+(\d{1,3})\s+days?\b", lowered)
    if last_n_days and not has_month:
        n_days = max(1, int(last_n_days.group(1)))
        start_dt = today - timedelta(days=n_days - 1)
        return TemporalParseResult(
            date_start=start_dt,
            date_end=today,
            granularity="range",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=True),
            confidence=0.93,
            parser_source="rules",
            resolved_year=today.year,
        )

    if re.search(r"\bthis\s+month\b", lowered):
        start_dt, end_dt = _month_bounds(today.year, today.month)
        return TemporalParseResult(
            date_start=start_dt,
            date_end=end_dt,
            granularity="month",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=True),
            confidence=0.97,
            parser_source="rules",
            resolved_year=today.year,
        )

    if re.search(r"\blast\s+month\b", lowered):
        prev_month = 12 if today.month == 1 else today.month - 1
        prev_year = today.year - 1 if today.month == 1 else today.year
        start_dt, end_dt = _month_bounds(prev_year, prev_month)
        return TemporalParseResult(
            date_start=start_dt,
            date_end=end_dt,
            granularity="month",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=True),
            confidence=0.97,
            parser_source="rules",
            resolved_year=prev_year,
        )

    if re.search(r"\bthis\s+quarter\b", lowered):
        q = ((today.month - 1) // 3) + 1
        start_dt, end_dt = _quarter_bounds(today.year, q)
        return TemporalParseResult(
            date_start=start_dt,
            date_end=end_dt,
            granularity="quarter",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=True),
            confidence=0.96,
            parser_source="rules",
            resolved_year=today.year,
        )

    if re.search(r"\blast\s+quarter\b", lowered):
        q = ((today.month - 1) // 3) + 1
        prev_q, prev_y = (4, today.year - 1) if q == 1 else (q - 1, today.year)
        start_dt, end_dt = _quarter_bounds(prev_y, prev_q)
        return TemporalParseResult(
            date_start=start_dt,
            date_end=end_dt,
            granularity="quarter",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=True),
            confidence=0.96,
            parser_source="rules",
            resolved_year=prev_y,
        )

    if re.search(r"\bthis\s+year\b", lowered):
        return TemporalParseResult(
            date_start=date(today.year, 1, 1),
            date_end=date(today.year, 12, 31),
            granularity="year",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=True),
            confidence=0.97,
            parser_source="rules",
            resolved_year=today.year,
        )

    if re.search(r"\blast\s+year\b", lowered):
        y = today.year - 1
        return TemporalParseResult(
            date_start=date(y, 1, 1),
            date_end=date(y, 12, 31),
            granularity="year",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=True),
            confidence=0.97,
            parser_source="rules",
            resolved_year=y,
        )

    # 5. Quarters: "Q1 2026", "2026 Q1", "Q1", "first quarter of 2026"
    q_match = (
        re.search(r"\bq([1-4])(?:\s+(?:of\s+)?(\d{4}))?\b", lowered)
        or re.search(r"\b(\d{4})\s*q([1-4])\b", lowered)
    )
    if q_match:
        if q_match.group(1) in {"1", "2", "3", "4"}:
            q_num = int(q_match.group(1))
            y = int(q_match.group(2)) if q_match.group(2) else default_year
        else:
            y = int(q_match.group(1))
            q_num = int(q_match.group(2))
        start_dt, end_dt = _quarter_bounds(y, q_num)
        return TemporalParseResult(
            date_start=start_dt,
            date_end=end_dt,
            granularity="quarter",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=True),
            confidence=0.97,
            parser_source="rules",
            resolved_year=y,
        )

    word_q_match = re.search(
        r"\b(first|1st|second|2nd|third|3rd|fourth|4th|last)\s+quarter(?:\s+(?:of|in))?(?:\s+(\d{4}))?\b",
        lowered,
    )
    if word_q_match:
        ord_raw = word_q_match.group(1)
        q_num = 4 if ord_raw == "last" else _ORDINAL_WORDS[ord_raw]
        y = int(word_q_match.group(2)) if word_q_match.group(2) else default_year
        start_dt, end_dt = _quarter_bounds(y, q_num)
        return TemporalParseResult(
            date_start=start_dt,
            date_end=end_dt,
            granularity="quarter",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=True),
            confidence=0.95,
            parser_source="rules",
            resolved_year=y,
        )

    # 6. Single specific date: "2026-01-07", "Jan 7", "7 January 2026"
    single_iso = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", lowered)
    if single_iso:
        y, m, d = int(single_iso.group(1)), int(single_iso.group(2)), int(single_iso.group(3))
        dt = _safe_date(y, m, d)
        if dt is None:
            return TemporalParseResult(
                granularity="none",
                metric=metric,
                operation=_detect_operation(cleaned, has_temporal=False),
                confidence=0.2,
                parser_source="rules",
                resolved_year=y,
                needs_clarification=True,
                clarification_question=f"Invalid calendar date '{single_iso.group(0)}'.",
            )
        return TemporalParseResult(
            date_start=dt,
            date_end=dt,
            granularity="day",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=True),
            confidence=0.99,
            parser_source="rules",
            resolved_year=y,
        )

    single_md = re.search(
        rf"\b({_MONTH_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:\s*,?\s*(\d{{4}}))?\b",
        lowered,
    ) or re.search(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_PATTERN})(?:\s*,?\s*(\d{{4}}))?\b",
        lowered,
    )
    if single_md:
        dt, explicit_y = _parse_single_date_token(single_md.group(0), default_year)
        if dt is None:
            return TemporalParseResult(
                granularity="none",
                metric=metric,
                operation=_detect_operation(cleaned, has_temporal=False),
                confidence=0.2,
                parser_source="rules",
                resolved_year=explicit_y or default_year,
                needs_clarification=True,
                clarification_question=f"'{single_md.group(0)}' is not a valid calendar date.",
            )
        return TemporalParseResult(
            date_start=dt,
            date_end=dt,
            granularity="day",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=True),
            confidence=0.97,
            parser_source="rules",
            resolved_year=dt.year,
        )

    # 7. Whole Month: "January", "January 2026", "February" (skip vague modifiers like "mid-January")
    month_only = re.search(rf"\b({_MONTH_PATTERN})(?:\s*,?\s*(\d{{4}}))?\b", lowered)
    if month_only and not re.search(
        rf"\b(?:mid|early|late)[-\s]+(?:{_MONTH_PATTERN})\b", lowered
    ):
        month = MONTH_NAME_MAP[month_only.group(1)]
        year = int(month_only.group(2)) if month_only.group(2) else default_year
        start_dt, end_dt = _month_bounds(year, month)
        return TemporalParseResult(
            date_start=start_dt,
            date_end=end_dt,
            granularity="month",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=True),
            confidence=0.95,
            parser_source="rules",
            resolved_year=year,
        )

    # 8. Whole Year or dataset-wide extrema ("entire year", "2026 profit", "highest profit day")
    explicit_year_match = re.search(r"\b((?:19|20)\d{2})\b", lowered)
    if explicit_year_match:
        y = int(explicit_year_match.group(1))
        return TemporalParseResult(
            date_start=date(y, 1, 1),
            date_end=date(y, 12, 31),
            granularity="year",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=True),
            confidence=0.93,
            parser_source="rules",
            resolved_year=y,
        )

    if re.search(r"\b(entire\s+year|whole\s+year|full\s+year|for\s+the\s+year|all\s+year)\b", lowered):
        return TemporalParseResult(
            date_start=date(default_year, 1, 1),
            date_end=date(default_year, 12, 31),
            granularity="year",
            metric=metric,
            operation=_detect_operation(cleaned, has_temporal=True),
            confidence=0.92,
            parser_source="rules",
            resolved_year=default_year,
        )

    # Whole-dataset extrema queries like "Which day had the highest profit?"
    op_no_temp = _detect_operation(cleaned, has_temporal=False)
    if op_no_temp in {"max", "min"} and _has_financial_metric_mention(lowered):
        return TemporalParseResult(
            date_start=date(default_year, 1, 1),
            date_end=date(default_year, 12, 31),
            granularity="year",
            metric=metric,
            operation=op_no_temp,
            confidence=0.88,
            parser_source="rules",
            resolved_year=default_year,
        )

    # 9. Non-temporal query (no temporal cues found at all) -> return granularity="none" without LLM call
    if not _TEMPORAL_CUE_RE.search(lowered):
        return TemporalParseResult(
            date_start=None,
            date_end=None,
            granularity="none",
            metric=metric,
            operation=op_no_temp,
            confidence=0.9,
            parser_source="none",
            resolved_year=default_year,
            needs_clarification=False,
        )

    # Unhandled temporal cue -> let Gemini structured fallback handle it if available
    return None


def _parse_with_gemini_fallback(
    query: str,
    *,
    today: date,
    default_year: int,
    first_week_days: int,
    settings: Settings,
    adapter: InteractionsAdapterProtocol | None,
    policy: LLMExecutionPolicy | None,
    breaker: CircuitBreakerRegistry | None,
) -> TemporalParseResult | None:
    """Invoke Gemini structured-JSON fallback (low temperature) when rules cannot resolve."""
    active_policy = policy or LLMExecutionPolicy(
        primary_model=settings.gemini_model.strip(),
        fallback_model=settings.gemini_fallback_model.strip(),
        fallback_enabled=settings.gemini_fallback_enabled,
        temperature=0.0,
        top_p=0.95,
        max_output_tokens=256,
        timeout_seconds=settings.gemini_timeout_seconds,
        max_retries=settings.gemini_max_retries,
        initial_backoff_seconds=settings.gemini_initial_backoff_seconds,
        max_backoff_seconds=settings.gemini_max_backoff_seconds,
        circuit_breaker_failure_threshold=settings.circuit_breaker_failure_threshold,
        circuit_breaker_recovery_seconds=settings.circuit_breaker_recovery_seconds,
    )

    model_name = active_policy.primary_model.strip()
    if not model_name:
        return None

    resolved_adapter = adapter
    if resolved_adapter is None:
        api_key = get_effective_gemini_api_key(settings)
        if not api_key:
            return None
        resolved_adapter = get_cached_genai_adapter(
            api_key, timeout_seconds=active_policy.timeout_seconds
        )

    system_instruction = (
        "Extract temporal date range and financial operation from the user query into JSON.\n"
        f"- Reference today's date: {today.isoformat()}.\n"
        f"- Default year when omitted: {default_year}.\n"
        f"- 'first week of <month>' means days 1-{first_week_days} of that month.\n"
        "- granularity must be one of: day, week, month, quarter, year, range, none.\n"
        "- operation must be one of: sum, avg, max, min, list, compare, none.\n"
        "- Never compute financial numbers. If query is ambiguous or non-temporal, return date_start=null, date_end=null, granularity='none'."
    )
    generation_config = {
        "temperature": 0.0,
        "top_p": active_policy.top_p,
        "max_output_tokens": active_policy.max_output_tokens or 256,
    }
    max_attempts = max(1, min(10, int(active_policy.max_retries)))
    registry = breaker or get_circuit_breaker_registry()

    def _call(target_model: str, attempts_limit: int) -> tuple[str, TokenUsageMetrics]:
        # Reuse existing retry + circuit-breaker invocation helper.
        raw_out, usage_out, _ = _invoke_with_transient_retries(
            adapter=_SchemaOverrideAdapter(resolved_adapter, _GEMINI_TEMPORAL_SCHEMA),
            model_name=target_model,
            system_prompt=system_instruction,
            user_query=query,
            max_attempts=attempts_limit,
            initial_backoff=active_policy.initial_backoff_seconds,
            max_backoff=active_policy.max_backoff_seconds,
            generation_config=generation_config,
            breaker=registry,
            failure_threshold=active_policy.circuit_breaker_failure_threshold,
            recovery_timeout_seconds=active_policy.circuit_breaker_recovery_seconds,
        )
        return raw_out, usage_out

    raw_json: str
    usage: TokenUsageMetrics
    try:
        raw_json, usage = _call(model_name, max_attempts)
    except (GeminiTimeoutError, GeminiServiceUnavailableError):
        fb_model = active_policy.fallback_model.strip()
        if not _can_use_fallback_model(
            adapter=resolved_adapter,
            fallback_model=fb_model,
            primary_model=model_name,
            fallback_enabled=active_policy.fallback_enabled,
        ):
            raise
        raw_json, usage = _call(fb_model, 1)

    if not raw_json.strip():
        return None

    try:
        payload = _GeminiTemporalPayload.model_validate_json(raw_json)
    except ValidationError as exc:
        logger.warning("Gemini temporal fallback produced invalid JSON: %s", exc)
        return None

    resolved_year = (
        payload.date_end.year
        if payload.date_end is not None
        else (payload.date_start.year if payload.date_start is not None else default_year)
    )
    return TemporalParseResult(
        date_start=payload.date_start,
        date_end=payload.date_end,
        granularity=payload.granularity,
        metric=payload.metric,
        operation=payload.operation,
        confidence=payload.confidence,
        parser_source="gemini",
        resolved_year=resolved_year,
        needs_clarification=payload.needs_clarification,
        clarification_question=payload.clarification_question,
        usage=usage,
    )


class _SchemaOverrideAdapter:
    """Adapter wrapper ensuring _invoke_with_transient_retries sends temporal JSON schema."""

    def __init__(
        self, inner: InteractionsAdapterProtocol, schema: dict[str, Any]
    ) -> None:
        self._inner = inner
        self._schema = schema

    def parse_structured(
        self,
        *,
        model: str,
        system_instruction: str,
        user_query: str,
        json_schema: dict[str, Any],
        generation_config: dict[str, Any] | None = None,
    ) -> tuple[str, TokenUsageMetrics]:
        kwargs: dict[str, Any] = {
            "model": model,
            "system_instruction": system_instruction,
            "user_query": user_query,
            "json_schema": self._schema,
        }
        if generation_config is not None:
            try:
                return self._inner.parse_structured(**kwargs, generation_config=generation_config)
            except TypeError:
                return self._inner.parse_structured(**kwargs)
        return self._inner.parse_structured(**kwargs)


def parse_temporal_query(
    query: str,
    *,
    today: date,
    latest_data_year: int | None = None,
    available_years: Sequence[int] | None = None,
    default_year_behavior: DefaultYearBehavior = "latest_data_year",
    first_week_days: int = 7,
    use_llm_fallback: bool = True,
    settings: Settings | None = None,
    adapter: InteractionsAdapterProtocol | None = None,
    policy: LLMExecutionPolicy | None = None,
    breaker: CircuitBreakerRegistry | None = None,
) -> TemporalParseResult:
    """Parse temporal intent & date range with deterministic rules first and Gemini fallback."""
    cleaned = query.strip()
    default_year = resolve_default_year(
        today=today,
        latest_data_year=latest_data_year,
        available_years=available_years,
        default_year_behavior=default_year_behavior,
    )

    if not cleaned:
        return TemporalParseResult(
            granularity="none",
            metric="profit",
            operation="none",
            confidence=0.0,
            parser_source="none",
            resolved_year=default_year,
            needs_clarification=True,
            clarification_question="Please enter a query.",
        )

    rule_result = _try_deterministic_rules(
        cleaned,
        today=today,
        default_year=default_year,
        first_week_days=first_week_days,
    )
    if rule_result is not None:
        return rule_result

    if use_llm_fallback:
        cfg = settings or get_settings()
        try:
            llm_result = _parse_with_gemini_fallback(
                cleaned,
                today=today,
                default_year=default_year,
                first_week_days=first_week_days,
                settings=cfg,
                adapter=adapter,
                policy=policy,
                breaker=breaker,
            )
            if llm_result is not None:
                return llm_result
        except (
            GeminiConfigurationError,
            GeminiTimeoutError,
            GeminiServiceUnavailableError,
            GeminiQueryParseError,
        ) as exc:
            logger.warning("Temporal LLM fallback skipped/failed: %s", exc)

    return TemporalParseResult(
        date_start=None,
        date_end=None,
        granularity="none",
        metric=_detect_metric(cleaned),
        operation=_detect_operation(cleaned, has_temporal=False),
        confidence=0.3,
        parser_source="rules",
        resolved_year=default_year,
        needs_clarification=True,
        clarification_question="Could not unambiguously determine the requested date range.",
    )

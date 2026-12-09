"""Intelligent query router separating deterministic SQL, RAG+Gemini, cache, and clarification."""

from __future__ import annotations

from datetime import date
import re
from typing import Literal

from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database.models import DailyProfit
from app.query_understanding.temporal import TemporalParseResult

ExecutionMode = Literal["deterministic_sql", "rag_gemini", "cache", "clarification"]
DateBoundaryKind = Literal["earliest", "latest", "both"]

_SEMANTIC_RAG_RE = re.compile(
    r"\b(?:why|explain|explanation|summarize|summary|insight|insights|reason|trend|trends|"
    r"notes?|comment|comments|details?|sheet|region|category|describe|overview|narrative|"
    r"interpret|meaning|how\s+does|what\s+happened)\b",
    re.IGNORECASE,
)

_EARLIEST_DATE_RE = re.compile(
    r"\b(?:earliest|first|oldest|start(?:ing)?)\s+(?:date|day|record|entry|file)\b",
    re.IGNORECASE,
)
_LATEST_DATE_RE = re.compile(
    r"\b(?:latest|last|newest|most\s+recent|end(?:ing)?)\s+(?:date|day|record|entry|file)\b",
    re.IGNORECASE,
)
_DATE_COVERAGE_RE = re.compile(
    r"\b(?:date\s+range|date\s+coverage|what\s+dates|available\s+dates)\b",
    re.IGNORECASE,
)

_SQL_CALC_WORDS_RE = re.compile(
    r"\b(?:total|sum|average|avg|mean|min|minimum|lowest|worst|max|maximum|highest|peak|best|count|how\s+many|missing)\b",
    re.IGNORECASE,
)


class QueryRouteDecision(BaseModel):
    """Routing decision produced before invoking retrieval or Gemini."""

    execution_mode: ExecutionMode
    reason: str
    date_boundary_query: DateBoundaryKind | None = None
    requires_gemini_reasoning: bool = False


class DateBoundarySummary(BaseModel):
    """Deterministic SQL summary for earliest/latest date and coverage queries."""

    earliest_date: date | None
    latest_date: date | None
    total_active_records: int
    answer_text: str


def detect_date_boundary_query(query: str) -> DateBoundaryKind | None:
    """Detect queries asking for earliest/latest available date in PostgreSQL."""
    cleaned = query.strip()
    has_earliest = bool(_EARLIEST_DATE_RE.search(cleaned))
    has_latest = bool(_LATEST_DATE_RE.search(cleaned))
    if has_earliest and has_latest or _DATE_COVERAGE_RE.search(cleaned):
        return "both"
    if has_earliest:
        return "earliest"
    if has_latest:
        return "latest"
    return None


def resolve_date_boundary_sql(
    session: Session,
    kind: DateBoundaryKind,
) -> DateBoundarySummary:
    """Compute earliest/latest active record dates strictly in PostgreSQL."""
    row = session.execute(
        select(
            func.min(DailyProfit.date).label("min_d"),
            func.max(DailyProfit.date).label("max_d"),
            func.count(DailyProfit.id).label("cnt"),
        ).where(DailyProfit.is_active.is_(True))
    ).one()

    earliest: date | None = row.min_d
    latest: date | None = row.max_d
    count = int(row.cnt or 0)

    if count == 0 or earliest is None or latest is None:
        return DateBoundarySummary(
            earliest_date=None,
            latest_date=None,
            total_active_records=0,
            answer_text="No active daily profit records are currently indexed in PostgreSQL.",
        )

    if kind == "earliest":
        answer = (
            f"The earliest indexed profit record date is {earliest.isoformat()} "
            f"(out of {count} active daily record(s))."
        )
    elif kind == "latest":
        answer = (
            f"The latest indexed profit record date is {latest.isoformat()} "
            f"(out of {count} active daily record(s))."
        )
    else:
        answer = (
            f"Indexed active profit records span from {earliest.isoformat()} to "
            f"{latest.isoformat()} ({count} daily record(s))."
        )

    return DateBoundarySummary(
        earliest_date=earliest,
        latest_date=latest,
        total_active_records=count,
        answer_text=answer,
    )


def classify_query_route(
    query: str,
    temporal: TemporalParseResult,
) -> QueryRouteDecision:
    """Route query deterministically to SQL, RAG+Gemini, or Clarification."""
    cleaned = query.strip()

    # 1. Earliest / latest date boundary queries -> deterministic SQL (0 Gemini calls)
    boundary_kind = detect_date_boundary_query(cleaned)
    if boundary_kind is not None:
        return QueryRouteDecision(
            execution_mode="deterministic_sql",
            reason=f"Date boundary query ({boundary_kind}) resolved in PostgreSQL.",
            date_boundary_query=boundary_kind,
            requires_gemini_reasoning=False,
        )

    # 2. Genuine ambiguity flagged by temporal parser
    if temporal.needs_clarification:
        return QueryRouteDecision(
            execution_mode="clarification",
            reason=temporal.clarification_question or "Ambiguous temporal expression.",
            requires_gemini_reasoning=False,
        )

    # 3. Semantic / explanation / summary / multi-sheet text queries -> RAG + Gemini
    is_semantic = bool(_SEMANTIC_RAG_RE.search(cleaned))
    has_explicit_sql_math = bool(_SQL_CALC_WORDS_RE.search(cleaned))

    if is_semantic and not has_explicit_sql_math:
        return QueryRouteDecision(
            execution_mode="rag_gemini",
            reason="Semantic/explanation/summary intent routed to RAG + Gemini.",
            requires_gemini_reasoning=True,
        )

    # 4. Resolved temporal date range with numeric/list/extrema intent -> deterministic SQL
    if temporal.date_start is not None and temporal.date_end is not None:
        if is_semantic and temporal.operation == "none":
            return QueryRouteDecision(
                execution_mode="rag_gemini",
                reason="Temporal scope with narrative/summary intent routed to filtered RAG + Gemini.",
                requires_gemini_reasoning=True,
            )
        return QueryRouteDecision(
            execution_mode="deterministic_sql",
            reason=(
                f"Resolved date range {temporal.date_start.isoformat()}.."
                f"{temporal.date_end.isoformat()} with operation={temporal.operation}."
            ),
            requires_gemini_reasoning=False,
        )

    # 5. Non-temporal query without semantic cues: if it asks for calculation without date, clarify; else RAG
    if has_explicit_sql_math:
        return QueryRouteDecision(
            execution_mode="clarification",
            reason="Financial calculation requested without a clear date or range.",
            requires_gemini_reasoning=False,
        )

    return QueryRouteDecision(
        execution_mode="rag_gemini",
        reason="Open-ended semantic query routed to RAG + Gemini.",
        requires_gemini_reasoning=True,
    )

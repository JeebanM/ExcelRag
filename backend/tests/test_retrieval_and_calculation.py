"""Tests for date-based SQL retrieval, boundary handling, and deterministic calculations."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from app.calculation.calculator import calculate_financial_metric
from app.database.init_db import init_db
from app.database.models import DailyProfit
from app.database.session import db_transaction, get_session_factory
from app.ingestion.sync_service import sync_local_directory
from app.retrieval.date_retriever import (
    RetrievalResult,
    RetrievalValidationError,
    RetrievedRecord,
    retrieve_records_by_date_range,
)


@pytest.fixture(scope="module")
def seeded_365_days():
    init_db()
    with db_transaction() as session:
        session.query(DailyProfit).delete()
    sync_local_directory()
    yield
    with db_transaction() as session:
        session.query(DailyProfit).delete()


def test_benchmark_totals_and_all_aggregations(seeded_365_days):
    session_factory = get_session_factory()
    with session_factory() as session:
        # 1. First 7 days of January = Rs. 28
        r_week1 = retrieve_records_by_date_range(
            session,
            start_date=date(2026, 1, 1),
            end_date=date(2026, 1, 7),
            aggregation_type="SUM",
        )
        assert r_week1.retrieved_days == 7
        assert [rec.profit for rec in r_week1.records] == [
            Decimal(str(i)) for i in range(1, 8)
        ]
        assert r_week1.is_range_complete is True
        c_week1 = calculate_financial_metric(r_week1)
        assert c_week1.result_value == Decimal("28.00")
        assert c_week1.formatted_result == "Rs. 28"

        # 2. First 10 days of January = Rs. 55
        r_ten = retrieve_records_by_date_range(
            session,
            start_date=date(2026, 1, 1),
            end_date=date(2026, 1, 10),
            aggregation_type="SUM",
        )
        assert calculate_financial_metric(r_ten).result_value == Decimal("55.00")

        # 3. Entire January = Rs. 496
        r_jan = retrieve_records_by_date_range(
            session,
            start_date=date(2026, 1, 1),
            end_date=date(2026, 1, 31),
            aggregation_type="SUM",
        )
        assert r_jan.retrieved_days == 31
        assert calculate_financial_metric(r_jan).result_value == Decimal("496.00")

        # 4. Entire 2026 year = Rs. 66,795
        r_year = retrieve_records_by_date_range(
            session,
            start_date=date(2026, 1, 1),
            end_date=date(2026, 12, 31),
            aggregation_type="SUM",
        )
        assert r_year.retrieved_days == 365
        c_year = calculate_financial_metric(r_year)
        assert c_year.result_value == Decimal("66795.00")
        assert c_year.formatted_result == "Rs. 66,795"

        # 5. AVG, MIN, MAX, COUNT checks
        r_june_last10 = retrieve_records_by_date_range(
            session,
            start_date=date(2026, 6, 21),
            end_date=date(2026, 6, 30),
            aggregation_type="AVG",
        )
        c_avg = calculate_financial_metric(r_june_last10)
        expected_avg = sum(r.profit for r in r_june_last10.records) / Decimal(10)
        assert c_avg.result_value == expected_avg.quantize(Decimal("0.01"))

        r_max = retrieve_records_by_date_range(
            session,
            start_date=date(2026, 1, 1),
            end_date=date(2026, 12, 31),
            aggregation_type="MAX",
        )
        c_max = calculate_financial_metric(r_max)
        assert c_max.result_value == Decimal("365.00")
        assert c_max.extremum_dates == ["2026-12-31"]

        r_min = retrieve_records_by_date_range(
            session,
            start_date=date(2026, 3, 1),
            end_date=date(2026, 3, 15),
            aggregation_type="MIN",
        )
        c_min = calculate_financial_metric(r_min)
        assert c_min.result_value == Decimal("60.00")
        assert c_min.extremum_dates == ["2026-03-01"]

        r_cnt = retrieve_records_by_date_range(
            session,
            start_date=date(2026, 2, 1),
            end_date=date(2026, 2, 28),
            aggregation_type="COUNT",
        )
        c_cnt = calculate_financial_metric(r_cnt)
        assert c_cnt.result_value == Decimal("28")


def test_month_and_year_boundaries(seeded_365_days):
    session_factory = get_session_factory()
    with session_factory() as session:
        # Cross-month Jan 30 -> Feb 2 (4 days: 30, 31, 32, 33 = 126)
        cross = retrieve_records_by_date_range(
            session,
            start_date=date(2026, 1, 30),
            end_date=date(2026, 2, 2),
            aggregation_type="SUM",
        )
        assert [r.date.isoformat() for r in cross.records] == [
            "2026-01-30",
            "2026-01-31",
            "2026-02-01",
            "2026-02-02",
        ]
        assert calculate_financial_metric(cross).result_value == Decimal("126.00")

        # Year-boundary rejection
        with pytest.raises(RetrievalValidationError, match="outside expected 2026 bounds"):
            retrieve_records_by_date_range(
                session,
                start_date=date(2025, 12, 31),
                end_date=date(2026, 1, 2),
                aggregation_type="SUM",
            )

        with pytest.raises(RetrievalValidationError, match="outside expected 2026 bounds"):
            retrieve_records_by_date_range(
                session,
                start_date=date(2026, 12, 30),
                end_date=date(2027, 1, 1),
                aggregation_type="SUM",
            )


def test_missing_dates_emit_warning_and_never_substitute_zero():
    with db_transaction() as session:
        session.query(DailyProfit).delete()
        now = datetime.now(timezone.utc)
        session.add_all(
            [
                DailyProfit(
                    date=date(2026, 1, 1),
                    profit=Decimal("10.00"),
                    drive_file_id="f1",
                    file_name="2026-01-01.xlsx",
                    source_type="local",
                    last_synced_at=now,
                ),
                DailyProfit(
                    date=date(2026, 1, 3),
                    profit=Decimal("30.00"),
                    drive_file_id="f3",
                    file_name="2026-01-03.xlsx",
                    source_type="local",
                    last_synced_at=now,
                ),
            ]
        )

    session_factory = get_session_factory()
    with session_factory() as session:
        partial = retrieve_records_by_date_range(
            session,
            start_date=date(2026, 1, 1),
            end_date=date(2026, 1, 3),
            aggregation_type="AVG",
        )
        assert partial.is_range_complete is False
        assert partial.missing_dates == ["2026-01-02"]
        assert len(partial.warnings) >= 1

        calc = calculate_financial_metric(partial)
        # Average of [10, 30] is 20 (NOT (10+0+30)/3 = 13.33!)
        assert calc.result_value == Decimal("20.00")
        assert calc.is_range_complete is False
        assert "not replaced with zero" in calc.answer_text

        # Empty dataset check
        empty = retrieve_records_by_date_range(
            session,
            start_date=date(2026, 5, 1),
            end_date=date(2026, 5, 5),
            aggregation_type="SUM",
        )
        empty_calc = calculate_financial_metric(empty)
        assert empty_calc.has_data is False
        assert empty_calc.result_value is None
        assert empty_calc.formatted_result == "No data"


def test_duplicate_detection_flag_preserved_in_retrieval_and_calculation():
    now = datetime.now(timezone.utc)
    dup_retrieval = RetrievalResult(
        start_date=date(2026, 1, 1),
        end_date=date(2026, 1, 1),
        aggregation_type="SUM",
        expected_days=1,
        retrieved_days=2,
        is_range_complete=False,
        missing_dates=[],
        duplicate_dates=["2026-01-01"],
        warnings=["Duplicate dates detected in retrieval: 2026-01-01."],
        records=[
            RetrievedRecord(
                date=date(2026, 1, 1),
                profit=Decimal("1"),
                drive_file_id="f1",
                file_name="f1.xlsx",
                source_type="local",
                last_synced_at=now,
            ),
            RetrievedRecord(
                date=date(2026, 1, 1),
                profit=Decimal("1"),
                drive_file_id="f2",
                file_name="f2.xlsx",
                source_type="local",
                last_synced_at=now,
            ),
        ],
    )
    calc = calculate_financial_metric(dup_retrieval)
    assert calc.is_range_complete is False
    assert calc.duplicate_dates == ["2026-01-01"]
    assert any("Duplicate" in w for w in calc.warnings)

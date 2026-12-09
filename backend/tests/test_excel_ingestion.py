"""Unit tests for 365-day Excel generation and 3-layer .xlsx/.xls extraction."""

from __future__ import annotations

import struct
from datetime import date
from decimal import Decimal
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest

from app.ingestion.excel_generator import generate_daily_profit_excels
from app.ingestion.excel_processor import (
    ExcelValidationError,
    parse_excel_bytes,
    parse_excel_file,
    process_excel_directory,
)


def _make_xlsx_bytes(rows: list[dict[str, object]]) -> bytes:
    buf = BytesIO()
    pd.DataFrame(rows).to_excel(buf, index=False, engine="openpyxl")
    return buf.getvalue()


def _make_xls_bytes(date_str: str, profit: float) -> bytes:
    """Build a minimal valid BIFF5 .xls stream readable by xlrd."""

    def rec(rtype: int, data: bytes = b"") -> bytes:
        return struct.pack("<HH", rtype, len(data)) + data

    def label(r: int, c: int, value: str) -> bytes:
        encoded = value.encode("latin1")
        return rec(0x0204, struct.pack("<HHHH", r, c, 0, len(encoded)) + encoded)

    def number(r: int, c: int, value: float) -> bytes:
        return rec(0x0203, struct.pack("<HHHd", r, c, 0, float(value)))

    bof_globals = rec(0x0809, struct.pack("<HHHH", 0x0500, 0x0005, 0, 0))
    eof = rec(0x000A)
    bof_sheet = rec(0x0809, struct.pack("<HHHH", 0x0500, 0x0010, 0, 0))
    sheet = (
        bof_sheet
        + label(0, 0, "Date")
        + label(0, 1, "Profit")
        + label(1, 0, date_str)
        + number(1, 1, profit)
        + eof
    )
    bs_dummy = rec(0x0085, struct.pack("<IHBB", 0, 0, 0, 6) + b"Sheet1")
    offset = len(bof_globals) + len(bs_dummy) + len(eof)
    boundsheet = rec(0x0085, struct.pack("<IHBB", offset, 0, 0, 6) + b"Sheet1")
    return bof_globals + boundsheet + eof + sheet


def test_generate_and_process_365_files(tmp_path: Path):
    gen = generate_daily_profit_excels(output_dir=tmp_path, year=2026)
    assert gen.files_created == 365
    assert gen.start_date == date(2026, 1, 1)
    assert gen.end_date == date(2026, 12, 31)
    assert gen.expected_total_profit == Decimal("66795")

    summary = process_excel_directory(tmp_path, expected_year=2026)
    assert summary.files_scanned == 365
    assert summary.files_succeeded == 365
    assert summary.files_failed == 0
    assert summary.duplicate_dates_rejected == 0
    assert summary.completeness is not None
    assert summary.completeness.expected_dates == 365
    assert summary.completeness.indexed_unique_dates == 365
    assert summary.completeness.is_complete_2026 is True
    assert summary.completeness.missing_dates_2026 == []
    assert sum(r.profit for r in summary.records) == Decimal("66795.00")


def test_external_xlsx_and_xls_with_generic_mime():
    xlsx_bytes = _make_xlsx_bytes([{"date": "2026-03-15", "daily_profit": 250.5}])
    rec_xlsx = parse_excel_bytes(
        xlsx_bytes,
        file_name="external_march.xlsx",
        mime_type="application/octet-stream",
    )
    assert rec_xlsx.record_date == date(2026, 3, 15)
    assert rec_xlsx.profit == Decimal("250.50")

    xls_bytes = _make_xls_bytes("2026-04-15", 105.0)
    rec_xls = parse_excel_bytes(
        xls_bytes,
        file_name="legacy_april.xls",
        mime_type="application/vnd.ms-excel",
    )
    assert rec_xls.record_date == date(2026, 4, 15)
    assert rec_xls.profit == Decimal("105.00")

    rec_xls_generic = parse_excel_bytes(
        xls_bytes,
        file_name="legacy_april.xls",
        mime_type="application/octet-stream",
    )
    assert rec_xls_generic.record_date == date(2026, 4, 15)


def test_rejects_extension_mime_and_content_mismatches():
    xlsx_bytes = _make_xlsx_bytes([{"Date": "2026-01-01", "Profit": 1}])
    xls_bytes = _make_xls_bytes("2026-01-02", 2)

    with pytest.raises(ExcelValidationError, match="Unsupported file extension"):
        parse_excel_bytes(b"Date,Profit\n2026-01-01,1", file_name="data.csv")

    with pytest.raises(ExcelValidationError, match="MIME type"):
        parse_excel_bytes(
            xlsx_bytes,
            file_name="bad_mime.xlsx",
            mime_type="application/vnd.ms-excel",
        )

    with pytest.raises(ExcelValidationError, match="MIME type"):
        parse_excel_bytes(
            xlsx_bytes,
            file_name="google_sheet.xlsx",
            mime_type="application/vnd.google-apps.spreadsheet",
        )

    # .xls content disguised with .xlsx extension
    with pytest.raises(ExcelValidationError, match="could not be parsed"):
        parse_excel_bytes(xls_bytes, file_name="disguised.xlsx")

    # .xlsx content disguised with .xls extension
    with pytest.raises(ExcelValidationError, match="could not be parsed"):
        parse_excel_bytes(xlsx_bytes, file_name="disguised.xls")


def test_rejects_invalid_dates_profits_and_multi_row_files():
    # Out-of-2026 date
    with pytest.raises(ExcelValidationError, match="outside the expected 2026 range"):
        parse_excel_bytes(
            _make_xlsx_bytes([{"Date": "2025-12-31", "Profit": 10}]),
            file_name="wrong_year.xlsx",
        )

    # Missing date
    with pytest.raises(ExcelValidationError, match="Missing date"):
        parse_excel_bytes(
            _make_xlsx_bytes([{"Date": None, "Profit": 10}]),
            file_name="missing_date.xlsx",
        )

    # Non-numeric profit
    with pytest.raises(ExcelValidationError, match="non-numeric profit"):
        parse_excel_bytes(
            _make_xlsx_bytes([{"Date": "2026-02-01", "Profit": "not-a-number"}]),
            file_name="bad_profit.xlsx",
        )

    # Multi-row file violates one-record-per-file rule
    with pytest.raises(ExcelValidationError, match="exactly 1 daily record"):
        parse_excel_bytes(
            _make_xlsx_bytes(
                [
                    {"Date": "2026-02-01", "Profit": 10},
                    {"Date": "2026-02-02", "Profit": 11},
                ]
            ),
            file_name="multi_row.xlsx",
        )


def test_directory_ingestion_flags_duplicate_dates_across_files(tmp_path: Path):
    (tmp_path / "a.xlsx").write_bytes(
        _make_xlsx_bytes([{"Date": "2026-01-01", "Profit": 1}])
    )
    (tmp_path / "b.xlsx").write_bytes(
        _make_xlsx_bytes([{"Date": "2026-01-01", "Profit": 99}])
    )
    (tmp_path / "c.xlsx").write_bytes(
        _make_xlsx_bytes([{"Date": "2026-01-02", "Profit": 2}])
    )

    summary = process_excel_directory(tmp_path, expected_year=2026)
    assert summary.files_scanned == 3
    assert summary.files_succeeded == 2
    assert summary.files_failed == 1
    assert summary.duplicate_dates_rejected == 1
    assert summary.completeness is not None
    assert summary.completeness.indexed_unique_dates == 2
    assert summary.completeness.is_complete_2026 is False
    assert len(summary.completeness.missing_dates_2026) == 363
    assert "Duplicate date 2026-01-01" in summary.errors[0].reason

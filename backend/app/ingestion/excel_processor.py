"""Reusable Excel validation and extraction pipeline supporting .xlsx and .xls."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from io import BytesIO
from pathlib import Path
import re
from typing import Any, Iterable, Sequence

import pandas as pd
from pydantic import BaseModel

SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".xlsx": "openpyxl",
    ".xlsm": "openpyxl",
    ".xls": "xlrd",
}

EXPECTED_MIMES_BY_EXT: dict[str, set[str]] = {
    ".xlsx": {
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/octet-stream",
        "application/zip",
    },
    ".xlsm": {
        "application/vnd.ms-excel.sheet.macroenabled.12",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/octet-stream",
        "application/zip",
    },
    ".xls": {
        "application/vnd.ms-excel",
        "application/octet-stream",
        "application/x-ole-storage",
        "application/cdfv2",
    },
}

DATE_COLUMN_ALIASES = {"date", "record_date", "profit_date", "day"}
PROFIT_COLUMN_ALIASES = {"profit", "daily_profit", "amount", "profit_inr", "revenue"}


class ExcelValidationError(ValueError):
    """Raised when an Excel file fails extension, MIME, schema, or value validation."""


class DatasetCompleteness(BaseModel):
    """Standardized 2026 365-day dataset completeness contract."""

    expected_dates: int = 365
    indexed_unique_dates: int
    is_complete_2026: bool
    missing_dates_2026: list[str]


@dataclass(frozen=True)
class ExtractedDailyRecord:
    """Single validated daily profit record extracted from an Excel file."""

    record_date: date
    profit: Decimal
    file_name: str
    source_id: str


@dataclass(frozen=True)
class ExtractedSheetRow:
    """Structured row extracted from any sheet of an Excel workbook."""

    sheet_name: str
    row_number: int
    column_names: tuple[str, ...]
    record_date: date | None
    metric: str
    profit: Decimal | None
    values_by_column: dict[str, Any]


@dataclass(frozen=True)
class ExtractedWorkbook:
    """Full workbook extraction preserving sheet, row, column, date, and metric metadata."""

    file_name: str
    source_id: str
    sheet_names: tuple[str, ...]
    primary_record: ExtractedDailyRecord
    rows: list[ExtractedSheetRow]


@dataclass(frozen=True)
class IngestionErrorItem:
    """Structured error entry for a rejected or duplicate Excel file."""

    file_name: str
    source_id: str
    reason: str


@dataclass
class IngestionSummary:
    """Aggregated outcome of processing a batch or folder of Excel files."""

    files_scanned: int = 0
    files_succeeded: int = 0
    files_failed: int = 0
    duplicate_dates_rejected: int = 0
    records: list[ExtractedDailyRecord] = field(default_factory=list)
    errors: list[IngestionErrorItem] = field(default_factory=list)
    completeness: DatasetCompleteness | None = None


def compute_year_completeness(
    present_dates: Iterable[date],
    expected_year: int = 2026,
) -> DatasetCompleteness:
    """Compute missing dates and completeness status across Jan 1 - Dec 31 of expected_year."""
    start = date(expected_year, 1, 1)
    end = date(expected_year, 12, 31)
    expected_days = (end - start).days + 1
    expected_set = {start + timedelta(days=offset) for offset in range(expected_days)}
    present_in_year = {d for d in present_dates if d in expected_set}
    missing = sorted(d.isoformat() for d in (expected_set - present_in_year))
    return DatasetCompleteness(
        expected_dates=expected_days,
        indexed_unique_dates=len(present_in_year),
        is_complete_2026=(len(present_in_year) == expected_days and len(missing) == 0),
        missing_dates_2026=missing,
    )


def validate_extension_and_mime(
    file_name: str,
    mime_type: str | None = None,
) -> tuple[str, str]:
    """Validate file extension and MIME type, returning (extension, pandas_engine)."""
    ext = Path(file_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ExcelValidationError(
            f"Unsupported file extension '{ext or 'none'}' for '{file_name}'. "
            "Only .xlsx, .xlsm, and .xls files are supported."
        )

    if mime_type is not None:
        normalized_mime = mime_type.split(";")[0].strip().lower()
        allowed = EXPECTED_MIMES_BY_EXT[ext]
        if normalized_mime not in allowed:
            raise ExcelValidationError(
                f"MIME type '{mime_type}' is not valid for '{ext}' file '{file_name}'."
            )

    return ext, SUPPORTED_EXTENSIONS[ext]


def _resolve_column(columns: Sequence[object], aliases: set[str], label: str) -> object:
    """Match a column case-insensitively against accepted aliases."""
    normalized_map: dict[str, object] = {}
    for col in columns:
        key = str(col).strip().lower().replace(" ", "_")
        normalized_map[key] = col

    for alias in aliases:
        if alias in normalized_map:
            return normalized_map[alias]

    raise ExcelValidationError(
        f"Missing required '{label}' column. Found columns: {[str(c) for c in columns]}"
    )


def _parse_excel_date(
    raw_value: object,
    expected_year: int | None = 2026,
    allowed_years: Sequence[int] | None = None,
) -> date:
    """Strictly parse a cell value into a calendar date within allowed/expected years."""
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)) or pd.isna(raw_value):
        raise ExcelValidationError("Missing date value in Excel row.")

    if isinstance(raw_value, pd.Timestamp):
        parsed = raw_value.date()
    elif isinstance(raw_value, datetime):
        parsed = raw_value.date()
    elif isinstance(raw_value, date):
        parsed = raw_value
    elif isinstance(raw_value, str):
        text = raw_value.strip()
        if not text:
            raise ExcelValidationError("Blank date string in Excel row.")
        parsed = None
        for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d"):
            try:
                parsed = datetime.strptime(text, fmt).date()
                break
            except ValueError:
                continue
        if parsed is None:
            try:
                parsed = pd.to_datetime(text, errors="raise").date()
            except Exception as exc:
                raise ExcelValidationError(f"Invalid date format '{raw_value}'.") from exc
    else:
        raise ExcelValidationError(f"Unsupported date cell type '{type(raw_value).__name__}'.")

    if allowed_years is not None:
        allowed_set = {int(y) for y in allowed_years}
        if parsed.year not in allowed_set:
            raise ExcelValidationError(
                f"Date {parsed.isoformat()} is outside allowed years {sorted(allowed_set)}."
            )
    elif expected_year is not None:
        start_bound = date(expected_year, 1, 1)
        end_bound = date(expected_year, 12, 31)
        if not (start_bound <= parsed <= end_bound):
            raise ExcelValidationError(
                f"Date {parsed.isoformat()} is outside the expected {expected_year} range "
                f"({start_bound.isoformat()} to {end_bound.isoformat()})."
            )
    return parsed


def _parse_excel_profit(raw_value: object) -> Decimal:
    """Validate and convert a cell value into a finite Decimal profit amount."""
    if raw_value is None or pd.isna(raw_value):
        raise ExcelValidationError("Missing profit value in Excel row.")

    if isinstance(raw_value, bool):
        raise ExcelValidationError(f"Invalid boolean profit value '{raw_value}'.")

    try:
        dec = Decimal(str(raw_value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ExcelValidationError(f"Invalid non-numeric profit value '{raw_value}'.") from exc

    if not dec.is_finite():
        raise ExcelValidationError(f"Non-finite profit value '{raw_value}'.")

    if dec < Decimal("0"):
        raise ExcelValidationError(f"Negative profit value '{dec}' is not allowed.")

    return dec.quantize(Decimal("0.01"))


def _json_safe_cell(val: object) -> Any:
    if val is None or pd.isna(val):
        return None
    if isinstance(val, (pd.Timestamp, datetime)):
        return val.date().isoformat()
    if isinstance(val, date):
        return val.isoformat()
    if isinstance(val, Decimal):
        return float(val)
    if isinstance(val, (int, float, bool, str)):
        return val
    return str(val)


def _extract_date_from_filename(file_name: str) -> date | None:
    m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", file_name or "")
    if not m:
        return None
    try:
        return date.fromisoformat(m.group(1))
    except ValueError:
        return None


def extract_workbook_contents(
    content: bytes,
    file_name: str,
    source_id: str | None = None,
    mime_type: str | None = None,
    expected_year: int | None = 2026,
    strict_single_record: bool = True,
    allowed_years: Sequence[int] | None = None,
) -> ExtractedWorkbook:
    """Validate Excel file and extract primary record plus all sheets/rows/columns."""
    if not content:
        raise ExcelValidationError(f"Excel file '{file_name}' is empty (0 bytes).")

    ext, engine = validate_extension_and_mime(file_name=file_name, mime_type=mime_type)
    resolved_source = source_id or file_name

    try:
        excel_file = pd.ExcelFile(BytesIO(content), engine=engine)
        sheet_names = list(excel_file.sheet_names)
        sheets_df: dict[str, pd.DataFrame] = {
            sh: excel_file.parse(sheet_name=sh).dropna(how="all")
            for sh in sheet_names
        }
    except Exception as exc:
        raise ExcelValidationError(
            f"File '{file_name}' could not be parsed as '{ext}' using {engine}: {exc}"
        ) from exc

    non_empty_sheets = [(sh, df) for sh, df in sheets_df.items() if not df.empty]
    if not non_empty_sheets:
        raise ExcelValidationError(f"Excel file '{file_name}' contains no data rows.")

    primary_sheet_name, primary_df = non_empty_sheets[0]
    if strict_single_record and len(primary_df) != 1:
        raise ExcelValidationError(
            f"Excel file '{file_name}' must contain exactly 1 daily record, found {len(primary_df)} rows."
        )

    date_col = _resolve_column(primary_df.columns, DATE_COLUMN_ALIASES, "Date")
    profit_col = _resolve_column(primary_df.columns, PROFIT_COLUMN_ALIASES, "Profit")

    first_row = primary_df.iloc[0]
    parsed_date = _parse_excel_date(
        first_row[date_col], expected_year=expected_year, allowed_years=allowed_years
    )
    parsed_profit = _parse_excel_profit(first_row[profit_col])
    primary_record = ExtractedDailyRecord(
        record_date=parsed_date,
        profit=parsed_profit,
        file_name=file_name,
        source_id=resolved_source,
    )

    fallback_file_date = _extract_date_from_filename(file_name) or parsed_date
    extracted_rows: list[ExtractedSheetRow] = []

    for sheet_name, df in non_empty_sheets:
        col_names = tuple(str(c) for c in df.columns)
        try:
            sh_date_col = _resolve_column(df.columns, DATE_COLUMN_ALIASES, "Date")
        except ExcelValidationError:
            sh_date_col = None
        try:
            sh_profit_col = _resolve_column(df.columns, PROFIT_COLUMN_ALIASES, "Profit")
        except ExcelValidationError:
            sh_profit_col = None

        metric_label = (
            str(sh_profit_col).strip().lower().replace(" ", "_")
            if sh_profit_col is not None
            else "profit"
        )
        if metric_label in {"daily_profit", "profit_inr"}:
            metric_label = "profit"

        for row_offset, (_, row_series) in enumerate(df.iterrows()):
            excel_row_num = row_offset + 2
            row_date = fallback_file_date
            if sh_date_col is not None:
                try:
                    row_date = _parse_excel_date(
                        row_series[sh_date_col],
                        expected_year=expected_year,
                        allowed_years=allowed_years,
                    )
                except ExcelValidationError:
                    if sheet_name == primary_sheet_name and row_offset == 0:
                        raise
            row_profit: Decimal | None = None
            if sh_profit_col is not None:
                try:
                    row_profit = _parse_excel_profit(row_series[sh_profit_col])
                except ExcelValidationError:
                    if sheet_name == primary_sheet_name and row_offset == 0:
                        raise
            values = {str(col): _json_safe_cell(row_series[col]) for col in df.columns}
            extracted_rows.append(
                ExtractedSheetRow(
                    sheet_name=sheet_name,
                    row_number=excel_row_num,
                    column_names=col_names,
                    record_date=row_date,
                    metric=metric_label,
                    profit=row_profit,
                    values_by_column=values,
                )
            )

    return ExtractedWorkbook(
        file_name=file_name,
        source_id=resolved_source,
        sheet_names=tuple(sheet_names),
        primary_record=primary_record,
        rows=extracted_rows,
    )


def parse_excel_bytes(
    content: bytes,
    file_name: str,
    source_id: str | None = None,
    mime_type: str | None = None,
    expected_year: int | None = 2026,
    strict_single_record: bool = True,
    allowed_years: Sequence[int] | None = None,
) -> ExtractedDailyRecord:
    """Validate extension, MIME, and content bytes, and extract one daily profit record."""
    return extract_workbook_contents(
        content=content,
        file_name=file_name,
        source_id=source_id,
        mime_type=mime_type,
        expected_year=expected_year,
        strict_single_record=strict_single_record,
        allowed_years=allowed_years,
    ).primary_record


def parse_excel_file(
    file_path: Path | str,
    source_id: str | None = None,
    mime_type: str | None = None,
    expected_year: int | None = 2026,
    allowed_years: Sequence[int] | None = None,
) -> ExtractedDailyRecord:
    """Read an Excel file from disk and extract a validated daily profit record."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise ExcelValidationError(f"Excel file not found: {path}")

    return parse_excel_bytes(
        content=path.read_bytes(),
        file_name=path.name,
        source_id=source_id or str(path.resolve()),
        mime_type=mime_type,
        expected_year=expected_year,
        allowed_years=allowed_years,
    )


def process_excel_directory(
    directory: Path | str,
    expected_year: int = 2026,
    allowed_years: Sequence[int] | None = None,
) -> IngestionSummary:
    """Scan a directory of .xlsx/.xls files, enforce unique dates across files, and summarize."""
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        raise FileNotFoundError(f"Excel directory does not exist: {dir_path}")

    summary = IngestionSummary()
    seen_dates: dict[date, str] = {}

    candidate_files = sorted(
        p for p in dir_path.iterdir()
        if p.is_file() and not p.name.startswith("~$")
    )

    for file_path in candidate_files:
        summary.files_scanned += 1
        try:
            record = parse_excel_file(
                file_path,
                expected_year=expected_year,
                allowed_years=allowed_years,
            )
        except ExcelValidationError as exc:
            summary.files_failed += 1
            summary.errors.append(
                IngestionErrorItem(
                    file_name=file_path.name,
                    source_id=str(file_path),
                    reason=str(exc),
                )
            )
            continue

        if record.record_date in seen_dates:
            summary.files_failed += 1
            summary.duplicate_dates_rejected += 1
            summary.errors.append(
                IngestionErrorItem(
                    file_name=file_path.name,
                    source_id=record.source_id,
                    reason=(
                        f"Duplicate date {record.record_date.isoformat()} already provided by "
                        f"'{seen_dates[record.record_date]}'."
                    ),
                )
            )
            continue

        seen_dates[record.record_date] = file_path.name
        summary.records.append(record)
        summary.files_succeeded += 1

    summary.completeness = compute_year_completeness(
        (r.record_date for r in summary.records),
        expected_year=expected_year,
    )
    return summary

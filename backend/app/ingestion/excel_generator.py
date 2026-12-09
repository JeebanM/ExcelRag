"""Generate 365 daily profit Excel (.xlsx) files for a non-leap calendar year."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pandas as pd

from app.config import get_settings


@dataclass(frozen=True)
class GenerationResult:
    """Summary returned after generating daily Excel files."""

    output_dir: Path
    year: int
    files_created: int
    start_date: date
    end_date: date
    expected_total_profit: Decimal


def generate_daily_profit_excels(
    output_dir: Path | str | None = None,
    year: int = 2026,
    overwrite: bool = True,
) -> GenerationResult:
    """Create 365 individual .xlsx files with Date and sequential Profit (1..365)."""
    if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0):
        raise ValueError(f"Year {year} is a leap year; expected a 365-day non-leap year.")

    settings = get_settings()
    target_dir = Path(output_dir) if output_dir is not None else settings.resolved_local_excel_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    start = date(year, 1, 1)
    end = date(year, 12, 31)
    total_days = (end - start).days + 1
    assert total_days == 365

    created_count = 0
    total_profit = Decimal("0")

    for day_index in range(total_days):
        current_date = start + timedelta(days=day_index)
        profit_value = day_index + 1
        file_path = target_dir / f"profit_{current_date.isoformat()}.xlsx"

        if file_path.exists() and not overwrite:
            created_count += 1
            total_profit += Decimal(profit_value)
            continue

        df = pd.DataFrame(
            {
                "Date": [current_date.isoformat()],
                "Profit": [profit_value],
            }
        )
        df.to_excel(file_path, index=False, engine="openpyxl")
        created_count += 1
        total_profit += Decimal(profit_value)

    return GenerationResult(
        output_dir=target_dir,
        year=year,
        files_created=created_count,
        start_date=start,
        end_date=end,
        expected_total_profit=total_profit,
    )


if __name__ == "__main__":
    summary = generate_daily_profit_excels()
    print(
        f"Generated {summary.files_created} files in {summary.output_dir} "
        f"({summary.start_date} to {summary.end_date}, sum={summary.expected_total_profit})"
    )

"""Idempotent backfill script for record_date and metric on document_chunks."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import re
import sys

from sqlalchemy import select
from sqlalchemy.orm import Session

if __name__ == "__main__":
    backend_root = Path(__file__).resolve().parents[1]
    if str(backend_root) not in sys.path:
        sys.path.insert(0, str(backend_root))

from app.database.init_db import init_db
from app.database.models import DocumentChunk
from app.database.session import db_transaction

_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


def extract_date_from_chunk_fields(
    file_name: str,
    content: str,
    metadata_json: dict | None,
) -> date | None:
    """Resolve calendar date from metadata_json, filename, or chunk content."""
    meta = metadata_json or {}
    raw_meta_date = meta.get("record_date")
    if isinstance(raw_meta_date, str):
        try:
            return date.fromisoformat(raw_meta_date[:10])
        except ValueError:
            pass

    for text_src in (file_name, content):
        match = _ISO_DATE_RE.search(text_src or "")
        if match:
            try:
                return date.fromisoformat(match.group(1))
            except ValueError:
                continue
    return None


def backfill_document_chunks(session: Session) -> dict[str, int]:
    """Backfill missing record_date and metric values on existing DocumentChunk rows."""
    rows = list(session.scalars(select(DocumentChunk)).all())
    dates_updated = 0
    metrics_updated = 0

    for row in rows:
        meta = dict(row.metadata_json or {})
        if row.record_date is None:
            parsed = extract_date_from_chunk_fields(row.file_name, row.content, meta)
            if parsed is not None:
                row.record_date = parsed
                meta.setdefault("record_date", parsed.isoformat())
                row.metadata_json = meta
                dates_updated += 1

        meta_metric = str(meta.get("metric") or "").strip().lower()
        target_metric = meta_metric or "profit"
        if not row.metric or row.metric != target_metric:
            row.metric = target_metric
            if "metric" not in meta:
                meta["metric"] = target_metric
                row.metadata_json = meta
            metrics_updated += 1

    session.flush()
    return {
        "total_scanned": len(rows),
        "dates_updated": dates_updated,
        "metrics_updated": metrics_updated,
    }


def main() -> None:
    init_db()
    with db_transaction() as session:
        summary = backfill_document_chunks(session)
    print(f"Backfill complete: {summary}")


if __name__ == "__main__":
    main()

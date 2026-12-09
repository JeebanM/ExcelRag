"""Configurable Excel-aware document chunker with preview and metadata tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import hashlib
import re
from typing import Any, Sequence

from pydantic import BaseModel, Field

from app.pipeline.config_schema import ChunkingConfig, TokenizerType


@dataclass(frozen=True)
class ChunkSourceRow:
    """Normalized Excel daily profit record input for chunking."""

    record_date: date
    profit: float
    source_file_id: str
    file_name: str
    source_type: str
    sheet_name: str = "Sheet1"
    row_number: int = 2
    metric: str = "profit"
    column_names: tuple[str, ...] = ("Date", "Profit")
    file_checksum: str | None = None
    drive_revision_id: str | None = None
    extra_values: dict[str, Any] | None = None


class GeneratedChunk(BaseModel):
    """Chunk produced by the chunker with token counts and source metadata."""

    chunk_id: str
    source_file_id: str
    file_name: str
    sheet_name: str
    row_number: int
    record_date: date | None = None
    column_names: list[str] = Field(default_factory=list)
    file_checksum: str | None = None
    drive_revision_id: str | None = None
    content: str
    token_count: int
    metadata: dict[str, Any]


def count_tokens(text: str, tokenizer: TokenizerType = "whitespace") -> int:
    """Estimate token count using configured tokenizer mode."""
    stripped = text.strip()
    if not stripped:
        return 0
    if tokenizer == "whitespace":
        return len(stripped.split())
    # tiktoken_approx: splits words + punctuation roughly matching BPE subwords
    return len(re.findall(r"\w+|[^\w\s]", stripped))


def _format_row_text(row: ChunkSourceRow, cfg: ChunkingConfig) -> str:
    """Format a single Excel row according to chunking structure/metadata flags."""
    parts: list[str] = []
    if cfg.include_workbook_metadata:
        parts.append(f"Workbook: {row.file_name} (ID: {row.source_file_id})")
    if cfg.include_sheet_name:
        parts.append(f"Sheet: {row.sheet_name}")
    if cfg.include_row_numbers:
        parts.append(f"Row: {row.row_number}")

    date_iso = row.record_date.isoformat()
    month_label = row.record_date.strftime("%B %Y")
    profit_str = (
        f"{int(row.profit)}"
        if abs(row.profit - round(row.profit)) < 1e-6
        else f"{row.profit:.2f}"
    )

    if cfg.preserve_table_structure:
        col_headers = " | ".join(row.column_names) if row.column_names else "Date | Profit (Rs.)"
        if cfg.preserve_headers and cfg.include_column_names:
            parts.append(f"| Date | Month | Profit (Rs.) | Columns: {col_headers} |")
            parts.append("|---|---|---|")
        if cfg.include_column_names:
            parts.append(f"| {date_iso} | {month_label} | Rs. {profit_str} |")
        else:
            parts.append(f"| {date_iso} | {month_label} | {profit_str} |")
    else:
        if cfg.include_column_names:
            parts.append(f"Date: {date_iso}, Month: {month_label}, Profit: Rs. {profit_str}")
        else:
            parts.append(f"{date_iso} {month_label} Rs. {profit_str}")

    if row.extra_values:
        extra_bits = [
            f"{k}={v}"
            for k, v in row.extra_values.items()
            if v is not None and str(k).strip().lower() not in {"date", "profit", "daily_profit"}
        ]
        if extra_bits:
            parts.append("Fields: " + ", ".join(extra_bits))

    return "\n".join(parts)


def _split_fixed_size(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    step = max(1, size - overlap)
    chunks: list[str] = []
    start = 0
    while start < len(text):
        piece = text[start : start + size].strip()
        if piece:
            chunks.append(piece)
        if start + size >= len(text):
            break
        start += step
    return chunks


def _split_recursive(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    separators = ["\n\n", "\n", ". ", " ", ""]
    pieces: list[str] = [text]
    for sep in separators:
        if all(len(p) <= size for p in pieces):
            break
        next_pieces: list[str] = []
        for p in pieces:
            if len(p) <= size:
                next_pieces.append(p)
            elif sep == "":
                next_pieces.extend(_split_fixed_size(p, size, overlap))
            else:
                parts = [s for s in p.split(sep) if s]
                buf = ""
                for part in parts:
                    candidate = f"{buf}{sep}{part}" if buf else part
                    if len(candidate) <= size:
                        buf = candidate
                    else:
                        if buf:
                            next_pieces.append(buf)
                        if len(part) > size:
                            next_pieces.extend(_split_fixed_size(part, size, overlap))
                            buf = ""
                        else:
                            buf = part
                if buf:
                    next_pieces.append(buf)
        pieces = next_pieces

    if overlap <= 0 or len(pieces) <= 1:
        return pieces

    overlapped: list[str] = [pieces[0]]
    for idx in range(1, len(pieces)):
        tail = pieces[idx - 1][-overlap:].strip()
        combined = f"{tail} {pieces[idx]}".strip() if tail else pieces[idx]
        overlapped.append(combined[: size + overlap])
    return overlapped


def _split_sentences(text: str, size: int, overlap: int) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    if not sentences:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for sent in sentences:
        add_len = len(sent) + (1 if current else 0)
        if current and current_len + add_len > size:
            chunks.append(" ".join(current))
            # Retain trailing sentence(s) fitting overlap budget
            kept: list[str] = []
            kept_len = 0
            for prev in reversed(current):
                if kept_len + len(prev) <= overlap:
                    kept.insert(0, prev)
                    kept_len += len(prev) + 1
                else:
                    break
            current = kept + [sent]
            current_len = sum(len(x) for x in current) + max(0, len(current) - 1)
        else:
            current.append(sent)
            current_len += add_len
    if current:
        chunks.append(" ".join(current))
    return chunks


def _split_tokens(text: str, size: int, overlap: int, tokenizer: TokenizerType) -> list[str]:
    tokens = (
        text.split()
        if tokenizer == "whitespace"
        else re.findall(r"\w+|[^\w\s]", text)
    )
    if not tokens:
        return []
    # Treat chunk_size as token budget bounded cleanly
    step = max(1, size - overlap)
    if len(tokens) <= size:
        return [text]
    out: list[str] = []
    idx = 0
    while idx < len(tokens):
        window = tokens[idx : idx + size]
        out.append(" ".join(window))
        if idx + size >= len(tokens):
            break
        idx += step
    return out


def _make_chunk_id(source_file_id: str, row_num: int, seq: int, content: str) -> str:
    digest = hashlib.sha1(f"{source_file_id}:{row_num}:{seq}:{content}".encode("utf-8")).hexdigest()[:12]
    return f"chk_{digest}"


def chunk_excel_rows(
    rows: Sequence[ChunkSourceRow],
    config: ChunkingConfig,
) -> list[GeneratedChunk]:
    """Chunk normalized Excel records according to the active ChunkingConfig."""
    if not rows:
        return []

    generated: list[GeneratedChunk] = []

    if config.strategy == "excel_row":
        for row in rows:
            text = _format_row_text(row, config)
            pieces = (
                _split_fixed_size(text, config.max_chunk_size, config.chunk_overlap)
                if len(text) > config.max_chunk_size
                else [text]
            )
            for seq, piece in enumerate(pieces):
                meta = {
                    "strategy": config.strategy,
                    "file_name": row.file_name,
                    "source_file_id": row.source_file_id,
                    "sheet_name": row.sheet_name,
                    "row_number": row.row_number,
                    "columns": list(row.column_names),
                    "record_date": row.record_date.isoformat(),
                    "metric": row.metric,
                    "profit": row.profit,
                    "file_checksum": row.file_checksum,
                    "drive_revision_id": row.drive_revision_id,
                    "month": row.record_date.strftime("%Y-%m"),
                    "source_type": row.source_type,
                }
                generated.append(
                    GeneratedChunk(
                        chunk_id=_make_chunk_id(row.source_file_id, row.row_number, seq, piece),
                        source_file_id=row.source_file_id,
                        file_name=row.file_name,
                        sheet_name=row.sheet_name,
                        row_number=row.row_number,
                        record_date=row.record_date,
                        column_names=list(row.column_names),
                        file_checksum=row.file_checksum,
                        drive_revision_id=row.drive_revision_id,
                        content=piece,
                        token_count=count_tokens(piece, config.tokenizer),
                        metadata=meta,
                    )
                )
        return generated

    if config.strategy == "excel_sheet":
        # Group chronologically by month/sheet and split to chunk_size/overlap
        by_month: dict[str, list[ChunkSourceRow]] = {}
        for row in rows:
            by_month.setdefault(row.record_date.strftime("%Y-%m"), []).append(row)

        for month_key, group in by_month.items():
            header = "| Date | Profit (Rs.) |\n|---|---|\n" if config.preserve_headers else ""
            lines = [
                f"| {r.record_date.isoformat()} | Rs. {r.profit:.2f} |"
                if config.preserve_table_structure
                else f"{r.record_date.isoformat()}: Rs. {r.profit:.2f}"
                for r in group
            ]
            full_sheet_text = f"Sheet: {month_key}\n{header}" + "\n".join(lines)
            pieces = _split_recursive(full_sheet_text, config.chunk_size, config.chunk_overlap)
            first_row = group[0]
            for seq, piece in enumerate(pieces):
                generated.append(
                    GeneratedChunk(
                        chunk_id=_make_chunk_id(f"sheet:{month_key}", first_row.row_number, seq, piece),
                        source_file_id=first_row.source_file_id,
                        file_name=f"sheet_{month_key}",
                        sheet_name=month_key,
                        row_number=first_row.row_number,
                        record_date=first_row.record_date,
                        content=piece,
                        token_count=count_tokens(piece, config.tokenizer),
                        metadata={
                            "strategy": config.strategy,
                            "month": month_key,
                            "sheet_name": month_key,
                            "metric": first_row.metric,
                            "row_count": len(group),
                            "start_date": group[0].record_date.isoformat(),
                            "end_date": group[-1].record_date.isoformat(),
                        },
                    )
                )
        return generated

    # Text-level strategies (fixed_size, recursive_character, sentence, token_based)
    # Build combined structured document blocks per row or combined batch so chunk_size & overlap visibly apply
    combined_blocks = [_format_row_text(r, config) for r in rows]
    full_doc = "\n\n".join(combined_blocks)

    if config.strategy == "fixed_size":
        pieces = _split_fixed_size(full_doc, config.chunk_size, config.chunk_overlap)
    elif config.strategy == "recursive_character":
        pieces = _split_recursive(full_doc, config.chunk_size, config.chunk_overlap)
    elif config.strategy == "sentence":
        pieces = _split_sentences(full_doc, config.chunk_size, config.chunk_overlap)
    else:  # token_based
        pieces = _split_tokens(
            full_doc, config.chunk_size, config.chunk_overlap, config.tokenizer
        )

    for seq, piece in enumerate(pieces):
        if len(piece) < config.min_chunk_size and len(pieces) > 1:
            continue
        matched_date = None
        m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", piece)
        if m:
            try:
                matched_date = date.fromisoformat(m.group(1))
            except ValueError:
                matched_date = None
        anchor = next(
            (r for r in rows if matched_date and r.record_date == matched_date),
            rows[min(seq, len(rows) - 1)],
        )
        generated.append(
            GeneratedChunk(
                chunk_id=_make_chunk_id(anchor.source_file_id, seq + 1, seq, piece),
                source_file_id=anchor.source_file_id,
                file_name=anchor.file_name,
                sheet_name=anchor.sheet_name,
                row_number=seq + 1,
                record_date=matched_date or anchor.record_date,
                column_names=list(anchor.column_names),
                file_checksum=anchor.file_checksum,
                drive_revision_id=anchor.drive_revision_id,
                content=piece,
                token_count=count_tokens(piece, config.tokenizer),
                metadata={
                    "strategy": config.strategy,
                    "chunk_index": seq,
                    "file_name": anchor.file_name,
                    "sheet_name": anchor.sheet_name,
                    "columns": list(anchor.column_names),
                    "record_date": (matched_date or anchor.record_date).isoformat(),
                    "metric": anchor.metric,
                    "file_checksum": anchor.file_checksum,
                    "drive_revision_id": anchor.drive_revision_id,
                    "month": (matched_date or anchor.record_date).strftime("%Y-%m"),
                },
            )
        )
    return generated

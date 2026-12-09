"""PostgreSQL vector and chunk storage with atomic re-indexing."""

from __future__ import annotations

from datetime import date
import time
from typing import Sequence
from pydantic import BaseModel
from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.models import ChunkIndexState, DailyProfit, DocumentChunk
from app.pipeline.config_schema import PipelineConfig
from app.rag.chunker import ChunkSourceRow, chunk_excel_rows
from app.rag.embeddings import embed_texts


class ReindexResult(BaseModel):
    """Outcome of atomic document chunking and embedding re-indexing."""

    index_version: int
    total_source_records: int
    total_chunks: int
    embedding_provider: str
    embedding_model: str
    embedding_dimensions: int
    chunk_strategy: str
    chunk_size: int
    chunk_overlap: int
    latency_ms: float


def load_source_rows_from_db(session: Session) -> list[ChunkSourceRow]:
    """Load active normalized DailyProfit records chronologically for RAG chunking."""
    rows = list(
        session.scalars(
            select(DailyProfit)
            .where(DailyProfit.is_active.is_(True))
            .order_by(DailyProfit.date.asc())
        ).all()
    )
    return [
        ChunkSourceRow(
            record_date=r.date,
            profit=float(r.profit),
            source_file_id=r.drive_file_id,
            file_name=r.file_name,
            source_type=r.source_type,
            sheet_name="Sheet1",
            row_number=2,
            file_checksum=r.md5_checksum or r.sha256_checksum,
            drive_revision_id=r.drive_revision_id,
        )
        for r in rows
    ]


def reindex_all_documents(
    session: Session,
    config: PipelineConfig,
    *,
    settings: Settings | None = None,
) -> ReindexResult:
    """Chunk, embed, validate, and atomically swap active document chunks in PostgreSQL."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()

    source_rows = load_source_rows_from_db(session)
    chunks = chunk_excel_rows(source_rows, config.chunking)
    if len(chunks) > config.advanced.max_chunks_per_reindex:
        chunks = chunks[: config.advanced.max_chunks_per_reindex]

    if chunks:
        embed_res = embed_texts(
            [c.content for c in chunks],
            config.embedding,
            settings=cfg,
        )
        vectors = embed_res.vectors
        actual_dims = embed_res.dimensions
    else:
        vectors = []
        actual_dims = config.embedding.dimensions

    if len(vectors) != len(chunks):
        raise RuntimeError("Embedding count mismatch during re-indexing; preserving existing index.")

    state = session.get(ChunkIndexState, 1)
    next_version = (state.active_index_version + 1) if state is not None else 1

    # Stage new chunks before touching existing active chunks; rollback preserves old index on error.
    new_records: list[DocumentChunk] = []
    for seq, (chunk, vec) in enumerate(zip(chunks, vectors)):
        new_records.append(
            DocumentChunk(
                chunk_id=f"v{next_version}_{seq}_{chunk.chunk_id}",
                source_file_id=chunk.source_file_id,
                file_name=chunk.file_name,
                sheet_name=chunk.sheet_name,
                row_number=chunk.row_number,
                record_date=chunk.record_date,
                metric=str(chunk.metadata.get("metric") or "profit").strip().lower(),
                file_checksum=chunk.file_checksum,
                drive_revision_id=chunk.drive_revision_id,
                column_names_json=chunk.column_names or None,
                content=chunk.content,
                token_count=chunk.token_count,
                metadata_json=chunk.metadata,
                embedding_json=vec,
                embedding_model=config.embedding.model,
                embedding_dimensions=actual_dims,
                chunk_strategy=config.chunking.strategy,
                chunk_size=config.chunking.chunk_size,
                chunk_overlap=config.chunking.chunk_overlap,
                index_version=next_version,
                is_active=True,
            )
        )

    # Atomic swap inside transaction: deactivate/remove prior versions and persist new active state
    session.execute(update(DocumentChunk).values(is_active=False))
    if new_records:
        session.add_all(new_records)
    session.flush()

    # Prune older inactive versions so table stays compact once new index validated & flushed
    session.execute(
        delete(DocumentChunk).where(DocumentChunk.index_version < next_version)
    )

    if state is None:
        state = ChunkIndexState(
            id=1,
            active_index_version=next_version,
            embedding_provider=config.embedding.provider,
            embedding_model=config.embedding.model,
            embedding_dimensions=actual_dims,
            chunk_strategy=config.chunking.strategy,
            chunk_size=config.chunking.chunk_size,
            chunk_overlap=config.chunking.chunk_overlap,
            total_chunks=len(new_records),
        )
        session.add(state)
    else:
        state.active_index_version = next_version
        state.embedding_provider = config.embedding.provider
        state.embedding_model = config.embedding.model
        state.embedding_dimensions = actual_dims
        state.chunk_strategy = config.chunking.strategy
        state.chunk_size = config.chunking.chunk_size
        state.chunk_overlap = config.chunking.chunk_overlap
        state.total_chunks = len(new_records)

    session.commit()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return ReindexResult(
        index_version=next_version,
        total_source_records=len(source_rows),
        total_chunks=len(new_records),
        embedding_provider=config.embedding.provider,
        embedding_model=config.embedding.model,
        embedding_dimensions=actual_dims,
        chunk_strategy=config.chunking.strategy,
        chunk_size=config.chunking.chunk_size,
        chunk_overlap=config.chunking.chunk_overlap,
        latency_ms=elapsed_ms,
    )


def get_active_chunks(
    session: Session,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    metric: str | None = None,
    limit: int | None = None,
) -> list[DocumentChunk]:
    """Load active indexed chunks from PostgreSQL with optional SQL date/metric pre-filters."""
    stmt = select(DocumentChunk).where(DocumentChunk.is_active.is_(True))
    if start_date is not None:
        stmt = stmt.where(DocumentChunk.record_date >= start_date)
    if end_date is not None:
        stmt = stmt.where(DocumentChunk.record_date <= end_date)
    if metric:
        stmt = stmt.where(DocumentChunk.metric == metric.strip().lower())
    stmt = stmt.order_by(DocumentChunk.record_date.asc().nullslast(), DocumentChunk.id.asc())
    if limit is not None:
        stmt = stmt.limit(limit)
    return list(session.scalars(stmt).all())


def has_indexed_chunks_for_file(
    session: Session,
    source_file_id: str,
    *,
    file_checksum: str | None = None,
) -> bool:
    """Return True if active chunks already exist for source_file_id (and matching checksum if supplied)."""
    stmt = (
        select(DocumentChunk.id)
        .where(DocumentChunk.source_file_id == source_file_id)
        .where(DocumentChunk.is_active.is_(True))
    )
    if file_checksum:
        stmt = stmt.where(DocumentChunk.file_checksum == file_checksum)
    return session.scalar(stmt.limit(1)) is not None


def upsert_chunks_for_files(
    session: Session,
    *,
    changed_rows_by_file: dict[str, Sequence[ChunkSourceRow]],
    deleted_source_file_ids: Sequence[str] = (),
    renamed_files: dict[str, str] | None = None,
    config: PipelineConfig,
    settings: Settings | None = None,
) -> dict[str, int]:
    """Incrementally re-index only changed files and deactivate deleted files' chunks."""
    cfg = settings or get_settings()
    state = session.get(ChunkIndexState, 1)
    index_version = state.active_index_version if state and state.active_index_version > 0 else 1

    # Skip incremental embedding when google_gemini index isn't active yet unless index already uses it
    target_emb_cfg = config.embedding
    if state is not None and state.embedding_provider != config.embedding.provider:
        # Match active vector dimensions/model so incremental chunks stay compatible with existing index
        target_emb_cfg = config.embedding.model_copy(
            update={
                "provider": state.embedding_provider,
                "model": state.embedding_model,
                "dimensions": state.embedding_dimensions,
            }
        )

    deactivated_ids = list(set(changed_rows_by_file.keys()) | set(deleted_source_file_ids))
    if deactivated_ids:
        session.execute(
            update(DocumentChunk)
            .where(DocumentChunk.source_file_id.in_(deactivated_ids))
            .where(DocumentChunk.is_active.is_(True))
            .values(is_active=False)
        )

    renamed_count = 0
    if renamed_files:
        for fid, new_name in renamed_files.items():
            if fid in deactivated_ids:
                continue
            res = session.execute(
                update(DocumentChunk)
                .where(DocumentChunk.source_file_id == fid)
                .where(DocumentChunk.is_active.is_(True))
                .values(file_name=new_name)
            )
            renamed_count += int(getattr(res, "rowcount", 0) or 0)

    all_new_chunks: list[DocumentChunk] = []
    files_reindexed = 0
    for source_file_id, file_rows in changed_rows_by_file.items():
        if not file_rows:
            continue
        chunks = chunk_excel_rows(list(file_rows), config.chunking)
        if not chunks:
            continue
        embed_res = embed_texts(
            [c.content for c in chunks],
            target_emb_cfg,
            settings=cfg,
        )
        if len(embed_res.vectors) != len(chunks):
            raise RuntimeError(
                f"Embedding count mismatch for {source_file_id}; aborting chunk update."
            )
        files_reindexed += 1
        for seq, (chunk, vec) in enumerate(zip(chunks, embed_res.vectors)):
            all_new_chunks.append(
                DocumentChunk(
                    chunk_id=f"inc_v{index_version}_{int(time.time() * 1000)}_{files_reindexed}_{seq}_{chunk.chunk_id}",
                    source_file_id=chunk.source_file_id,
                    file_name=chunk.file_name,
                    sheet_name=chunk.sheet_name,
                    row_number=chunk.row_number,
                    record_date=chunk.record_date,
                    metric=str(chunk.metadata.get("metric") or "profit").strip().lower(),
                    file_checksum=chunk.file_checksum,
                    drive_revision_id=chunk.drive_revision_id,
                    column_names_json=chunk.column_names or None,
                    content=chunk.content,
                    token_count=chunk.token_count,
                    metadata_json=chunk.metadata,
                    embedding_json=vec,
                    embedding_model=target_emb_cfg.model,
                    embedding_dimensions=embed_res.dimensions,
                    chunk_strategy=config.chunking.strategy,
                    chunk_size=config.chunking.chunk_size,
                    chunk_overlap=config.chunking.chunk_overlap,
                    index_version=index_version,
                    is_active=True,
                )
            )

    if all_new_chunks:
        session.add_all(all_new_chunks)
    session.flush()

    active_total = int(
        session.scalar(
            select(func.count(DocumentChunk.id)).where(DocumentChunk.is_active.is_(True))
        )
        or 0
    )
    if state is None:
        state = ChunkIndexState(
            id=1,
            active_index_version=index_version,
            embedding_provider=target_emb_cfg.provider,
            embedding_model=target_emb_cfg.model,
            embedding_dimensions=target_emb_cfg.dimensions,
            chunk_strategy=config.chunking.strategy,
            chunk_size=config.chunking.chunk_size,
            chunk_overlap=config.chunking.chunk_overlap,
            total_chunks=active_total,
        )
        session.add(state)
    else:
        state.total_chunks = active_total
    session.flush()

    return {
        "files_reindexed": files_reindexed,
        "chunks_added": len(all_new_chunks),
        "files_deactivated": len(deactivated_ids),
        "chunks_renamed": renamed_count,
        "total_active_chunks": active_total,
    }

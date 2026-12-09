"""Centralized DB-backed configuration service with versioning, caching, and compatibility checks."""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Any

from pydantic import BaseModel
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.models import ChunkIndexState, PipelineConfigRecord
from app.database.session import get_session_factory
from app.pipeline.config_schema import (
    PipelineConfig,
    ProfileMode,
    apply_profile_preset,
    build_default_pipeline_config,
)

_config_lock = threading.Lock()
_cached_active_config: PipelineConfig | None = None
_cached_active_version: int = 0


class IndexCompatibilityReport(BaseModel):
    """Compatibility assessment between a candidate PipelineConfig and active vector index."""

    index_exists: bool
    active_index_version: int
    total_chunks: int
    reindex_required: bool
    reasons: list[str]
    indexed_embedding_provider: str | None = None
    indexed_embedding_model: str | None = None
    indexed_embedding_dimensions: int | None = None
    indexed_chunk_strategy: str | None = None
    indexed_chunk_size: int | None = None
    indexed_chunk_overlap: int | None = None


class ConfigVersionEntry(BaseModel):
    id: int
    version: int
    profile_name: str
    is_active: bool
    note: str | None = None
    created_at: datetime
    config: PipelineConfig


class ConfigUpdateBlockedError(ValueError):
    """Raised when an embedding/chunking change requires explicit re-index confirmation."""

    def __init__(self, message: str, compatibility: IndexCompatibilityReport) -> None:
        super().__init__(message)
        self.compatibility = compatibility


def clear_config_cache() -> None:
    """Clear in-process cached pipeline config (used in tests or reload)."""
    global _cached_active_config, _cached_active_version
    with _config_lock:
        _cached_active_config = None
        _cached_active_version = 0


def check_index_compatibility(
    session: Session, config: PipelineConfig
) -> IndexCompatibilityReport:
    """Verify whether config is compatible with the existing PostgreSQL chunk/vector index."""
    state = session.get(ChunkIndexState, 1)
    if state is None or state.total_chunks == 0:
        return IndexCompatibilityReport(
            index_exists=False,
            active_index_version=0,
            total_chunks=0,
            reindex_required=False,
            reasons=[],
        )

    reasons: list[str] = []
    if state.embedding_provider != config.embedding.provider:
        reasons.append(
            f"Embedding provider changed ({state.embedding_provider} -> {config.embedding.provider})."
        )
    if state.embedding_model != config.embedding.model:
        reasons.append(
            f"Embedding model changed ({state.embedding_model} -> {config.embedding.model})."
        )
    if state.embedding_dimensions != config.embedding.dimensions:
        reasons.append(
            f"Embedding dimensions changed ({state.embedding_dimensions} -> {config.embedding.dimensions})."
        )
    if state.chunk_strategy != config.chunking.strategy:
        reasons.append(
            f"Chunking strategy changed ({state.chunk_strategy} -> {config.chunking.strategy})."
        )
    if state.chunk_size != config.chunking.chunk_size:
        reasons.append(
            f"Chunk size changed ({state.chunk_size} -> {config.chunking.chunk_size})."
        )
    if state.chunk_overlap != config.chunking.chunk_overlap:
        reasons.append(
            f"Chunk overlap changed ({state.chunk_overlap} -> {config.chunking.chunk_overlap})."
        )

    return IndexCompatibilityReport(
        index_exists=True,
        active_index_version=state.active_index_version,
        total_chunks=state.total_chunks,
        reindex_required=len(reasons) > 0,
        reasons=reasons,
        indexed_embedding_provider=state.embedding_provider,
        indexed_embedding_model=state.embedding_model,
        indexed_embedding_dimensions=state.embedding_dimensions,
        indexed_chunk_strategy=state.chunk_strategy,
        indexed_chunk_size=state.chunk_size,
        indexed_chunk_overlap=state.chunk_overlap,
    )


def _ensure_initial_config(
    session: Session, settings: Settings | None = None
) -> tuple[PipelineConfig, int]:
    """Load active config from PostgreSQL or seed version 1 if empty."""
    row = session.scalar(
        select(PipelineConfigRecord)
        .where(PipelineConfigRecord.is_active.is_(True))
        .order_by(PipelineConfigRecord.version.desc())
        .limit(1)
    )
    if row is not None:
        return PipelineConfig.model_validate(row.config_json), row.version

    default_cfg = build_default_pipeline_config(settings)
    new_row = PipelineConfigRecord(
        version=1,
        profile_name=default_cfg.profile,
        config_json=default_cfg.model_dump(mode="json"),
        is_active=True,
        note="Initial default configuration",
    )
    session.add(new_row)
    session.commit()
    return default_cfg, 1


def get_active_pipeline_config(
    session: Session | None = None,
    *,
    settings: Settings | None = None,
) -> tuple[PipelineConfig, int]:
    """Return active (PipelineConfig, version), using fast cache and persisting across restarts."""
    global _cached_active_config, _cached_active_version
    with _config_lock:
        if _cached_active_config is not None:
            return _cached_active_config.model_copy(deep=True), _cached_active_version

    if session is not None:
        cfg, ver = _ensure_initial_config(session, settings)
    else:
        with get_session_factory()() as db:
            cfg, ver = _ensure_initial_config(db, settings)

    with _config_lock:
        _cached_active_config = cfg.model_copy(deep=True)
        _cached_active_version = ver
    return cfg, ver


def save_pipeline_config(
    session: Session,
    config: PipelineConfig,
    *,
    note: str | None = None,
    confirm_reindex: bool = False,
) -> tuple[PipelineConfig, int, IndexCompatibilityReport]:
    """Validate and atomically persist a new active pipeline configuration version."""
    global _cached_active_config, _cached_active_version
    validated = PipelineConfig.model_validate(config.model_dump())
    compatibility = check_index_compatibility(session, validated)
    if compatibility.reindex_required and not confirm_reindex:
        raise ConfigUpdateBlockedError(
            "Configuration changes affect the existing vector/chunk index. "
            "Explicit confirmation is required before saving.",
            compatibility,
        )

    latest_ver = session.scalar(
        select(PipelineConfigRecord.version)
        .order_by(PipelineConfigRecord.version.desc())
        .limit(1)
    )
    next_ver = int(latest_ver or 0) + 1

    session.execute(
        update(PipelineConfigRecord).values(is_active=False)
    )
    record = PipelineConfigRecord(
        version=next_ver,
        profile_name=validated.profile,
        config_json=validated.model_dump(mode="json"),
        is_active=True,
        note=note or f"Saved {validated.profile} profile",
    )
    session.add(record)
    session.commit()

    with _config_lock:
        _cached_active_config = validated.model_copy(deep=True)
        _cached_active_version = next_ver

    return validated, next_ver, compatibility


def reset_pipeline_config(
    session: Session,
    *,
    profile: ProfileMode = "balanced",
    settings: Settings | None = None,
) -> tuple[PipelineConfig, int, IndexCompatibilityReport]:
    """Reset active configuration to defaults (or requested profile preset)."""
    default_cfg = apply_profile_preset(
        profile, build_default_pipeline_config(settings), settings
    )
    return save_pipeline_config(
        session,
        default_cfg,
        note=f"Reset to {profile} defaults",
        confirm_reindex=True,
    )


def activate_config_version(
    session: Session,
    version: int,
    *,
    confirm_reindex: bool = False,
) -> tuple[PipelineConfig, int, IndexCompatibilityReport]:
    """Activate a historical configuration version cleanly."""
    global _cached_active_config, _cached_active_version
    row = session.scalar(
        select(PipelineConfigRecord).where(PipelineConfigRecord.version == version)
    )
    if row is None:
        raise ValueError(f"Configuration version v{version} not found.")
    cfg = PipelineConfig.model_validate(row.config_json)
    compatibility = check_index_compatibility(session, cfg)
    if compatibility.reindex_required and not confirm_reindex:
        raise ConfigUpdateBlockedError(
            "Activating this historical version changes embedding/chunking settings and requires re-index confirmation.",
            compatibility,
        )

    session.execute(update(PipelineConfigRecord).values(is_active=False))
    row.is_active = True
    session.commit()

    with _config_lock:
        _cached_active_config = cfg.model_copy(deep=True)
        _cached_active_version = row.version

    return cfg, row.version, compatibility


def list_config_history(
    session: Session, *, limit: int = 30
) -> list[ConfigVersionEntry]:
    """Return versioned configuration history newest-first."""
    rows = list(
        session.scalars(
            select(PipelineConfigRecord)
            .order_by(PipelineConfigRecord.version.desc())
            .limit(limit)
        ).all()
    )
    return [
        ConfigVersionEntry(
            id=r.id,
            version=r.version,
            profile_name=r.profile_name,
            is_active=r.is_active,
            note=r.note,
            created_at=r.created_at,
            config=PipelineConfig.model_validate(r.config_json),
        )
        for r in rows
    ]

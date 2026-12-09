"""Context management: deduplication, ordering, compression, budget enforcement, and prompt rendering."""

from __future__ import annotations

import re
import time
from typing import Sequence

from pydantic import BaseModel

from app.pipeline.config_schema import ContextManagementConfig
from app.rag.chunker import count_tokens
from app.rag.retriever import RetrievedChunkCandidate


class ContextBuildOutcome(BaseModel):
    retrieved_count: int
    included_count: int
    removed_count: int
    deduplicated_count: int
    total_context_tokens: int
    max_context_tokens: int
    context_utilization_pct: float
    formatted_context: str
    rendered_prompt: str
    latency_ms: float
    included_chunks: list[RetrievedChunkCandidate]


def _compress_chunk_text(text: str) -> str:
    """Compact markdown table dividers and repeated whitespace while preserving facts."""
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not re.match(r"^\|[-|\s]+\|$", line.strip())
    ]
    return " ; ".join(lines)


def build_rag_context(
    query: str,
    candidates: Sequence[RetrievedChunkCandidate],
    config: ContextManagementConfig,
    *,
    expected_year: int = 2026,
) -> ContextBuildOutcome:
    """Construct bounded, ordered, optionally deduplicated/compressed context for LLM."""
    t0 = time.perf_counter()
    retrieved_count = len(candidates)
    working = list(candidates)

    deduplicated_count = 0
    if config.deduplication_enabled and len(working) > 1:
        seen_signatures: set[str] = set()
        deduped: list[RetrievedChunkCandidate] = []
        for cand in working:
            sig = re.sub(r"\s+", " ", cand.content.strip().lower())
            if sig in seen_signatures:
                deduplicated_count += 1
                continue
            seen_signatures.add(sig)
            deduped.append(cand)
        working = deduped

    if config.ordering == "chronological":
        working.sort(key=lambda c: (c.record_date or "9999-99-99", c.rank))
    elif config.ordering == "reverse":
        working.reverse()
    else:  # relevance_desc
        working.sort(key=lambda c: c.score, reverse=True)

    working = working[: config.max_chunks]

    formatted_parts: list[str] = []
    included_chunks: list[RetrievedChunkCandidate] = []
    used_tokens = 0

    for cand in working:
        body = _compress_chunk_text(cand.content) if config.compression_enabled else cand.content
        header_bits: list[str] = []
        if config.include_citations:
            header_bits.append(f"[{cand.chunk_id}]")
        if config.include_source_metadata:
            header_bits.append(
                f"(file={cand.file_name}, sheet={cand.sheet_name}, row={cand.row_number}, date={cand.record_date or 'n/a'})"
            )
        block = f"{' '.join(header_bits)}\n{body}".strip() if header_bits else body
        block_tokens = count_tokens(block, "whitespace")

        if used_tokens + block_tokens > config.max_context_tokens:
            if config.truncation_strategy == "truncate_chunk" and used_tokens < config.max_context_tokens:
                remaining_tokens = config.max_context_tokens - used_tokens
                words = block.split()[:remaining_tokens]
                if words:
                    truncated_block = " ".join(words)
                    formatted_parts.append(truncated_block)
                    included_chunks.append(cand)
                    used_tokens += len(words)
            break

        formatted_parts.append(block)
        included_chunks.append(cand)
        used_tokens += block_tokens

    formatted_context = "\n\n".join(formatted_parts)
    try:
        rendered_prompt = config.prompt_template.format(
            query=query,
            context=formatted_context,
            expected_year=expected_year,
        )
    except Exception:
        rendered_prompt = f"Question: {query}\nContext:\n{formatted_context}"

    utilization = (
        round((used_tokens / max(1, config.max_context_tokens)) * 100.0, 2)
        if config.max_context_tokens > 0
        else 0.0
    )

    return ContextBuildOutcome(
        retrieved_count=retrieved_count,
        included_count=len(included_chunks),
        removed_count=max(0, retrieved_count - len(included_chunks)),
        deduplicated_count=deduplicated_count,
        total_context_tokens=used_tokens,
        max_context_tokens=config.max_context_tokens,
        context_utilization_pct=utilization,
        formatted_context=formatted_context,
        rendered_prompt=rendered_prompt,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        included_chunks=included_chunks,
    )

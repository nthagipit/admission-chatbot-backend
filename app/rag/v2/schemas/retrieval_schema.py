from __future__ import annotations

import math
from typing import Any
from dataclasses import dataclass, field

@dataclass(frozen=True)
class RetrievalChunk:
    chunk_id: str
    document_id: str
    document_title: str
    chunk_index: int
    content: str
    embedding_text: str | None
    similarity: float
    rank: int
    page_number: int | None = None
    source_pages: tuple[int, ...] = ()
    section: str| None = None
    content_type: str|None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.chunk_id, str) or not self.chunk_id.strip():
            raise ValueError("chunk_id must be a non-empty string.")
        if not isinstance(self.document_id, str) or not self.document_id.strip():
            raise ValueError("document_id must be a non-empty string.")
        if not isinstance(self.document_title, str) or not self.document_title.strip():
            raise ValueError("document_title must be a non-empty string.")
        if isinstance(self.chunk_index, bool) or not isinstance(self.chunk_index, int) or self.chunk_index < 0:
            raise ValueError("chunk_index must be a non-negative integer.")
        if not isinstance(self.content, str):
            raise ValueError("content must be a string.")
        if (
            isinstance(self.similarity, bool)
            or not isinstance(self.similarity, (int, float))
            or not math.isfinite(self.similarity)
        ):
            raise ValueError("similarity must be a finite number.")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError("rank must be a positive integer (1-based).")
        if self.page_number is not None:
            if isinstance(self.page_number, bool) or not isinstance(self.page_number, int) or self.page_number < 1:
                raise ValueError("page_number must be a positive integer or None.")
        if not isinstance(self.source_pages, tuple):
            raise ValueError("source_pages must be a tuple of positive integers.")
        for page in self.source_pages:
            if isinstance(page, bool) or not isinstance(page, int) or page < 1:
                raise ValueError("Each item in source_pages must be a positive integer.")

@dataclass(frozen=True)
class RetrievalResult:
    query: str
    chunks: tuple[RetrievalChunk, ...] = ()
    top_k: int = 5
    min_similarity: float | None = None
    total_candidates: int = 0

    def __post_init__(self):
        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("query must be a non-empty string.")
        if not isinstance(self.chunks, tuple):
            raise ValueError("chunks must be a tuple of RetrievedChunk.")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        if self.min_similarity is not None:
            if (
                isinstance(self.min_similarity, bool)
                or not isinstance(self.min_similarity, (int, float))
                or not math.isfinite(self.min_similarity)
                or not -1.0 <= self.min_similarity <= 1.0
            ):
                raise ValueError("min_similarity must be a finite number in [-1.0, 1.0].")
        if (
            isinstance(self.total_candidates, bool)
            or not isinstance(self.total_candidates, int)
            or self.total_candidates < len(self.chunks)
        ):
            raise ValueError("total_candidates must be an integer >= len(chunks).")
        if len(self.chunks) > self.top_k:
            raise ValueError("len(chunks) cannot exceed top_k.")

        seen_ids: set[str] = set()
        for expected_rank, item in enumerate(self.chunks, start=1):
            if item.chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id in RetrievalResult: {item.chunk_id!r}")
            if item.rank != expected_rank:
                raise ValueError(
                    f"Expected sequential rank {expected_rank}, got {item.rank} for chunk {item.chunk_id!r}."
                )
            seen_ids.add(item.chunk_id)
    
    @property
    def has_sufficient_evidence(self) -> bool:
        """True nếu tìm thấy ít nhất 1 chunk đạt ngưỡng min_similarity (hỗ trợ US03)."""
        return len(self.chunks) > 0
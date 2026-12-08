from __future__ import annotations
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.rag.v2.schemas.chunk_schema import ChunkRecord

@dataclass(frozen=True)
class ChunkEmbedding:
    chunk_id: str
    chunk_index: int
    vector: tuple[float,...]

    def __post_init__(self) -> None:
        if not isinstance(self.chunk_id, str) or not self.chunk_id.strip():
            raise ValueError("chunk_id must be a non-empty string.")
        
        if isinstance(self.chunk_index, bool)  or not isinstance(self.chunk_index, int) or self.chunk_index < 0:
            raise ValueError("chunk_index must be a non-negative integer.")
        if not isinstance(self.vector, tuple) or not self.vector:
            raise ValueError("vector must be a non-empty tuple of floats.")
        for idx, val in enumerate(self.vector):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"vector[{idx}] must be a finite number.")

@dataclass(frozen=True)
class EmbeddingResult:
    document_id: str | None
    embeddings: tuple[ChunkEmbedding, ...] = ()
    model: str = "models/gemini-embedding-001"
    dimensions: int = 768
    task_type: str = "RETRIEVAL_DOCUMENT"
    total_embedded: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string.")
        if isinstance(self.dimensions, bool) or not isinstance(self.dimensions, int) or self.dimensions <= 0:
            raise ValueError("dimensions must be a positive integer.")
        if not isinstance(self.task_type, str) or not self.task_type.strip():
            raise ValueError("task_type must be a non-empty string.")
        if not isinstance(self.embeddings, tuple):
            raise ValueError("embeddings must be a tuple.")
        if isinstance(self.total_embedded, bool) or not isinstance(self.total_embedded, int) or self.total_embedded != len(self.embeddings):            raise ValueError(
                f"total_embedded ({self.total_embedded}) must equal len(embeddings) ({len(self.embeddings)})."
            )
        
        seen_ids : set[str] = set()
        seen_indices : set[int] = set()

        for item in self.embeddings:
            if len(item.vector) != self.dimensions:
                raise ValueError(
                    f"Chunk {item.chunk_id!r} vector length ({len(item.vector)}) "
                    f"does not match dimensions ({self.dimensions})."
                )
            
            if item.chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id in EmbeddingResult: {item.chunk_id!r}" )
            
            if item.chunk_index in seen_indices:
                raise ValueError(f"Duplicate chunk_index in EmbeddingResult: {item.chunk_index}")
            seen_ids.add(item.chunk_id)
            seen_indices.add(item.chunk_index)

    def to_vectors(self) -> list[list[float]]:
        """Trả về list vector theo đúng thứ tự để truyền vào ChunkPersistenceAdapter."""
        return [list(item.vector) for item in self.embeddings]

    def to_vectors_for(self, chunks: Sequence[ChunkRecord]) -> list[list[float]]:
        """Xác minh khớp 1-1 (chunk_id & chunk_index) với danh sách ChunkRecord trước khi lưu DB."""
        if len(chunks) != len(self.embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(self.embeddings)})."
            )
        vectors: list[list[float]] = []
        for chunk, emb in zip(chunks, self.embeddings):
            if chunk.chunk_id != emb.chunk_id or chunk.chunk_index != emb.chunk_index:
                raise ValueError(
                    f"Alignment mismatch: chunk=({chunk.chunk_id}, {chunk.chunk_index}) "
                    f"!= embedding=({emb.chunk_id}, {emb.chunk_index})."
                )
            vectors.append(list(emb.vector))
        return vectors
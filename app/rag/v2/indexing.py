from __future__ import annotations
from app.rag.v2.adapters.chunk_persistence_adapter import ChunkPersistenceAdapter
from app.rag.v2.embedding import V2EmbeddingService
from app.rag.v2.schemas.chunk_schema import ChunkingResult
from sqlalchemy.orm import Session
from dataclasses import dataclass
from app.rag.v2.schemas.embedding_schema import EmbeddingResult

@dataclass(frozen=True)
class V2IndexingResult:
    """Kết quả sau khi embed và ghi toàn bộ chunks V2 của một tài liệu vào DB"""
    document_id: str
    total_chunks: int
    persisted_chunk_ids: tuple[str,...]
    model: str
    dimensions: int
    embedding_result: EmbeddingResult

def index_v2_chunks(
    db: Session,
    *,
    document_id: str,
    chunking_result: ChunkingResult,
    embedding_service: V2EmbeddingService,
    persistence_adapter: ChunkPersistenceAdapter | None = None
) -> V2IndexingResult:
    """
    Điều phối lưu kết quả chunking V2 vào PostgreSQL/pgvector:
        ChunkingResult -> V2EmbeddingService -> to_vectors_for() -> ChunkPersistenceAdapter

    Lưu ý ranh giới transaction:
    - Toàn bộ bước gọi Embedding (Phase 2) chạy trước khi thực thi SQL nào trên DB.
    - Hàm này KHÔNG tự gọi db.commit() hay db.rollback(); caller sở hữu transaction.
    """
    # Phase 1: Validation
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be a non-empty string.")

    if not isinstance(chunking_result, ChunkingResult):
        raise ValueError("chunking_result must be a ChunkingResult instance.")

    if not chunking_result.chunks:
        raise ValueError("chunking_result.chunks must not be empty.")

    if (
        chunking_result.document_id is not None
        and chunking_result.document_id != document_id
    ):
        raise ValueError(
            f"ChunkingResult.document_id ({chunking_result.document_id!r}) "
            f"does not match document_id ({document_id!r})."
        )
    
    adapter = persistence_adapter or ChunkPersistenceAdapter (
        expected_embedding_dim=embedding_service.config.dimensions
    )
    if adapter.expected_embedding_dim != embedding_service.config.dimensions:
        raise ValueError(
            f"Dimension mismatch: embedding_service uses {embedding_service.config.dimensions}, "
            f"but persistence_adapter expects {adapter.expected_embedding_dim}."
        )

    # Phase 2: Compute embeddings (ngoài DB)
    embedding_result = embedding_service.embed_chunks(chunking_result)
    vectors = embedding_result.to_vectors_for(chunking_result.chunks)

    # Phas2 3: Persist chunks + vectors in transaction của caller
    orm_chunks = adapter.replace_document_chunks(db, document_id=document_id, chunks=chunking_result, embeddings=vectors)

    return V2IndexingResult(
        document_id=document_id,
        total_chunks=len(orm_chunks),
        persisted_chunk_ids=tuple(str(row.id) for row in orm_chunks),
        model=embedding_result.model,
        dimensions=embedding_result.dimensions,
        embedding_result=embedding_result
    )
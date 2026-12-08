from __future__ import annotations

import math
from app.enums.status_document_enum import StatusDocumentEnum
from app.models.knowledge_document_model import KnowledgeDocument
from app.models.document_chunk_model import DocumentChunk
from app.rag.v2.schemas.retrieval_schema import RetrievalResult, RetrievalChunk
from sqlalchemy.orm import Session
from app.rag.v2.config import RetrievalConfig
from app.rag.v2.embedding import V2EmbeddingService
from typing import Any

def _extract_page_metadata(metadata: dict[str, Any]) -> tuple[int| None, tuple[int,...]]:
    """Trích page_number và source_pages từ chunk_metadata mà không tự bịa nếu thiếu."""
    raw_page = metadata.get("page_number")
    if raw_page is None:
        raw_page = metadata.get("page_start")
    if raw_page  is None:
        raw_page = metadata.get("page")
    
    page_number = (
        raw_page 
        if not isinstance(raw_page, bool) and isinstance(raw_page, int) and raw_page >= 1
        else None
    )

    raw_pages = metadata.get("source_pages")
    valid_pages: list[int] = []

    if isinstance(raw_pages, (list, tuple)):
        for p in raw_pages:
            if not isinstance(p, bool) and isinstance(p, int) and p >= 1:
                if p not in valid_pages:
                    valid_pages.append(p)

    if not valid_pages and page_number is not None:
        valid_pages = [page_number]

    return page_number, tuple(valid_pages)

class V2VectorRetriever:
    """Vector Retrieval Baseline cho RAG V2 trên PostgreSQL/pgvector."""

    def __init__(self, embedding_service: V2EmbeddingService, config: RetrievalConfig | None = None):
        self._embedding_service = embedding_service
        self.config = config or RetrievalConfig()

    def retrieve(
        self, 
        db: Session, 
        query: str, 
        *, 
        top_k: int | None = None, 
        document_id: str | None = None,
        min_similarity: float | None = None
    ) -> RetrievalResult:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        
        effective_top_k = self.config.top_k if top_k is None else top_k

        if isinstance(effective_top_k, bool) or not isinstance(effective_top_k, int) or effective_top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        
        effective_min_similarity = (
            self.config.min_similarity if min_similarity is None else min_similarity
        )

        if effective_min_similarity is not None:
             if (
                isinstance(effective_min_similarity, bool)
                or not isinstance(effective_min_similarity, (int, float))
                or not math.isfinite(effective_min_similarity)
                or not -1.0 <= effective_min_similarity <= 1.0
            ):
                raise ValueError("min_similarity must be a finite number in [-1.0, 1.0].")

        if document_id is not None:
            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError("document_id must be a non-empty string or None.")
        
        # 1. Embed query with task_type=RETRIEVAL_QUERY
        query_vector = self._embedding_service.embed_query(query)

        # 2. Retrieve in pgvector(COMPLETED + enabled=True)
        distance_col = DocumentChunk.embedding.cosine_distance(query_vector)
        stmt = (
            db.query(
                DocumentChunk,
                KnowledgeDocument.title,
                distance_col.label("distance")
            )
            .join(KnowledgeDocument, DocumentChunk.document_id == KnowledgeDocument.id)
            .filter(KnowledgeDocument.status == StatusDocumentEnum.COMPLETED)
            .filter(KnowledgeDocument.enabled.is_(True))
        )

        if document_id is not None:
            stmt = stmt.filter(DocumentChunk.document_id == document_id)
        
        if self.config.pipeline_version is not None:
            stmt = stmt.filter(
                DocumentChunk.chunk_metadata["pipeline_version"].astext == self.config.pipeline_version
            )
        
        rows = (
            stmt.order_by(distance_col.asc(), DocumentChunk.chunk_index.asc())
            .limit(effective_top_k)
            .all()
        )

        # 3. Normalize output + choose min_similarity threshold
        retrieved: list[RetrievalChunk] = []
        for chunk, doc_title, distance in rows:
            similarity = 1.0 - float(distance)
            if (
                effective_min_similarity is not None
                and similarity < effective_min_similarity
            ): 
                continue

            metadata = dict(chunk.chunk_metadata or {})
            page_number, source_pages = _extract_page_metadata(metadata)
            retrieved.append(RetrievalChunk(
                chunk_id=str(chunk.id),
                document_id=str(chunk.document_id),
                document_title=str(doc_title),
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                embedding_text=chunk.embedding_text,
                similarity=similarity,
                rank=len(retrieved) + 1,
                page_number=page_number,
                source_pages=source_pages,
                section=metadata.get("section"),
                content_type=metadata.get("content_type"),
                metadata=metadata
            ))
        
        return RetrievalResult(
            query=query,
            chunks=tuple(retrieved),
            top_k=effective_top_k,
            min_similarity=effective_min_similarity,
            total_candidates=len(rows)
        )
from __future__ import annotations

import hashlib
import math
import uuid
import pytest
from sqlalchemy.orm import Session, sessionmaker

from app.enums.status_document_enum import StatusDocumentEnum
from app.models.document_chunk_model import DocumentChunk
from app.models.knowledge_document_model import KnowledgeDocument
from app.models.user_model import User
from app.rag.v2.config import EmbeddingConfig
from app.rag.v2.embedding import V2EmbeddingService
from app.rag.v2.indexing import index_v2_chunks
from app.rag.v2.schemas.chunk_schema import ChunkMetadata, ChunkRecord, ChunkingResult


class Deterministic768EmbeddingClient:
    """Fake client tạo vector 768 chiều xác định theo nội dung text (không gọi Gemini)."""

    def __init__(self, dimensions: int = 768) -> None:
        self.dimensions = dimensions
        self.doc_calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls.append(list(texts))
        vectors: list[list[float]] = []
        for idx, text in enumerate(texts):
            # Tạo vector 768 chiều khác biệt và có norm > 0
            seed = float((sum(ord(ch) for ch in text) % 97) + idx + 1)
            vec = [0.0] * self.dimensions
            vec[0] = seed
            vec[1] = seed * 0.5
            vec[2] = 1.0
            vectors.append(vec)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def _create_test_user_and_doc(
    session_factory: sessionmaker[Session],
    tag: str,
) -> tuple[str, str]:
    user_id = str(uuid.uuid4())
    doc_id = str(uuid.uuid4())
    payload = f"%PDF-1.4\n% v2-indexing-pg-test-{tag}\n%%EOF\n".encode("utf-8")

    user = User(
        id=user_id,
        email=f"pg-v2-idx-{tag}-{uuid.uuid4().hex[:8]}@test.local",
        password_hash=None,
        full_name="PG V2 Indexing Test User",
        auth_provider="local",
        role="admin",
    )
    doc = KnowledgeDocument(
        id=doc_id,
        uploaded_by=user_id,
        title=f"V2 Indexing Test Doc {tag}",
        file_path=f"https://example.supabase.co/storage/v1/object/public/docs/{doc_id}.pdf",
        status=StatusDocumentEnum.PROCESSING,
        file_hash=hashlib.sha256(payload).hexdigest(),
        enabled=True,
        file_size=len(payload),
        total_pages=2,
        error_message=None,
    )

    db = session_factory()
    try:
        db.add(user)
        db.flush()
        db.add(doc)
        db.commit()
    finally:
        db.close()

    return user_id, doc_id


def _cleanup_test_entities(
    session_factory: sessionmaker[Session],
    *,
    user_id: str,
    doc_id: str,
) -> None:
    db = session_factory()
    try:
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).delete(
            synchronize_session=False
        )
        db.query(KnowledgeDocument).filter(KnowledgeDocument.id == doc_id).delete(
            synchronize_session=False
        )
        db.query(User).filter(User.id == user_id).delete(synchronize_session=False)
        db.commit()
    finally:
        db.close()


def _build_chunking_result(
    document_id: str,
    *,
    prefix: str,
    count: int,
) -> ChunkingResult:
    chunks = [
        ChunkRecord(
            chunk_id=str(uuid.uuid4()),
            document_id=document_id,
            chunk_index=idx,
            chunk_type="table" if idx % 2 == 1 else "text",
            content=f"{prefix} raw content #{idx}",
            embedding_text=f"Tai lieu tuyen sinh > Muc {idx} | {prefix} contextual text #{idx}",
            metadata=ChunkMetadata(
                document_id=document_id,
                section=f"Muc {idx}",
                page_start=idx + 1,
                page_end=idx + 1,
                source_pages=[idx + 1],
            ),
        )
        for idx in range(count)
    ]
    return ChunkingResult(
        document_id=document_id,
        chunks=chunks,
        total_chunks=len(chunks),
        text_chunks=sum(1 for c in chunks if c.chunk_type == "text"),
        table_chunks=sum(1 for c in chunks if c.chunk_type == "table"),
        warnings=[],
    )


def test_pg_v2_index_chunks_inserts_replaces_and_respects_rollback(
    pg_test_session_factory: sessionmaker[Session],
):
    user_id, doc_id = _create_test_user_and_doc(pg_test_session_factory, "e2e")
    client = Deterministic768EmbeddingClient(dimensions=768)
    service = V2EmbeddingService(
        config=EmbeddingConfig(
            dimensions=768,
            batch_size=2,
            inter_batch_delay=0.0,
            normalize=True,
        ),
        client=client,
        sleep_fn=lambda _: None,
    )

    try:
        # ------------------------------------------------------------------
        # 1. Insert lần đầu (3 chunks -> 2 batches) & commit
        # ------------------------------------------------------------------
        initial_chunking = _build_chunking_result(doc_id, prefix="v2-run1", count=3)
        db = pg_test_session_factory()
        try:
            res1 = index_v2_chunks(
                db,
                document_id=doc_id,
                chunking_result=initial_chunking,
                embedding_service=service,
            )
            db.commit()
        finally:
            db.close()

        assert res1.total_chunks == 3
        assert res1.dimensions == 768
        assert res1.persisted_chunk_ids == tuple(c.chunk_id for c in initial_chunking.chunks)

        # Đọc lại từ PostgreSQL thật bằng session mới
        db = pg_test_session_factory()
        try:
            rows = (
                db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == doc_id)
                .order_by(DocumentChunk.chunk_index.asc())
                .all()
            )
            assert len(rows) == 3
            for expected_chunk, row in zip(initial_chunking.chunks, rows):
                assert str(row.id) == expected_chunk.chunk_id
                assert row.chunk_index == expected_chunk.chunk_index
                assert row.content == expected_chunk.content
                assert row.embedding_text == expected_chunk.embedding_text
                assert row.chunk_metadata["pipeline_version"] == "v2"
                assert row.chunk_metadata["page_number"] == expected_chunk.metadata.page_start
                assert row.chunk_metadata["content_type"] == expected_chunk.chunk_type

                stored_vec = list(row.embedding)
                assert len(stored_vec) == 768
                norm = math.sqrt(sum(float(v) * float(v) for v in stored_vec))
                assert norm == pytest.approx(1.0, abs=1e-4)
        finally:
            db.close()

        # ------------------------------------------------------------------
        # 2. Replace idempotent (2 chunks mới thay sạch 3 chunks cũ)
        # ------------------------------------------------------------------
        replaced_chunking = _build_chunking_result(doc_id, prefix="v2-run2", count=2)
        db = pg_test_session_factory()
        try:
            res2 = index_v2_chunks(
                db,
                document_id=doc_id,
                chunking_result=replaced_chunking,
                embedding_service=service,
            )
            db.commit()
        finally:
            db.close()

        assert res2.total_chunks == 2
        assert res2.persisted_chunk_ids == tuple(c.chunk_id for c in replaced_chunking.chunks)

        db = pg_test_session_factory()
        try:
            rows = (
                db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == doc_id)
                .order_by(DocumentChunk.chunk_index.asc())
                .all()
            )
            assert len(rows) == 2
            assert [str(r.id) for r in rows] == [c.chunk_id for c in replaced_chunking.chunks]
            assert all("v2-run2" in r.content for r in rows)
        finally:
            db.close()

        # ------------------------------------------------------------------
        # 3. Rollback safety: index rồi rollback -> 2 chunks của run2 còn nguyên
        # ------------------------------------------------------------------
        rolled_back_chunking = _build_chunking_result(doc_id, prefix="v2-run3-rollback", count=4)
        db = pg_test_session_factory()
        try:
            index_v2_chunks(
                db,
                document_id=doc_id,
                chunking_result=rolled_back_chunking,
                embedding_service=service,
            )
            db.rollback()
        finally:
            db.close()

        db = pg_test_session_factory()
        try:
            rows = (
                db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == doc_id)
                .order_by(DocumentChunk.chunk_index.asc())
                .all()
            )
            assert len(rows) == 2
            assert [str(r.id) for r in rows] == [c.chunk_id for c in replaced_chunking.chunks]
        finally:
            db.close()

    finally:
        _cleanup_test_entities(pg_test_session_factory, user_id=user_id, doc_id=doc_id)

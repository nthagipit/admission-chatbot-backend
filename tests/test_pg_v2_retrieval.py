from __future__ import annotations

import hashlib
import uuid
import pytest
from sqlalchemy.orm import Session, sessionmaker

from app.enums.status_document_enum import StatusDocumentEnum
from app.models.document_chunk_model import DocumentChunk
from app.models.knowledge_document_model import KnowledgeDocument
from app.models.user_model import User
from app.rag.v2.config import EmbeddingConfig, RetrievalConfig
from app.rag.v2.embedding import V2EmbeddingService
from app.rag.v2.indexing import index_v2_chunks
from app.rag.v2.retrieval import V2VectorRetriever
from app.rag.v2.schemas.chunk_schema import ChunkMetadata, ChunkRecord, ChunkingResult


class TopicBasis768EmbeddingClient:
    """
    Fake client ánh xạ các từ khóa chủ đề sang các trục trực giao trong không gian 768 chiều
    để kiểm chứng chính xác phép cosine_distance của pgvector trên PostgreSQL thật.
    """

    def __init__(self, dimensions: int = 768) -> None:
        self.dimensions = dimensions

    def _encode(self, text: str) -> list[float]:
        lower = text.lower()
        vec = [0.0] * self.dimensions
        if "hoc phi" in lower:
            vec[0] = 1.0
        if "diem chuan" in lower:
            vec[1] = 1.0
        if "phuong thuc" in lower:
            vec[2] = 1.0
        if "v1_only" in lower:
            vec[0] = 1.0
        # Đảm bảo norm > 0 cho mọi text khác
        if sum(v * v for v in vec) == 0.0:
            vec[10] = 1.0
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


def _create_user_and_doc(
    db: Session,
    *,
    user_id: str,
    title: str,
    status: str,
    enabled: bool,
    tag: str,
) -> str:
    doc_id = str(uuid.uuid4())
    payload = f"%PDF-1.4\n% pg-v2-ret-{tag}-{doc_id}\n%%EOF\n".encode("utf-8")
    doc = KnowledgeDocument(
        id=doc_id,
        uploaded_by=user_id,
        title=title,
        file_path=f"https://example.supabase.co/storage/v1/object/public/docs/{doc_id}.pdf",
        status=status,
        file_hash=hashlib.sha256(payload).hexdigest(),
        enabled=enabled,
        file_size=len(payload),
        total_pages=3,
        error_message=None,
    )
    db.add(doc)
    db.flush()
    return doc_id


def _make_v2_chunking(doc_id: str, items: list[tuple[int, str, str, int]]) -> ChunkingResult:
    chunks = [
        ChunkRecord(
            chunk_id=str(uuid.uuid4()),
            document_id=doc_id,
            chunk_index=idx,
            chunk_type="text",
            content=content,
            embedding_text=embed_text,
            metadata=ChunkMetadata(
                document_id=doc_id,
                section=f"Section {idx}",
                page_start=page,
                page_end=page,
                source_pages=[page],
            ),
        )
        for idx, content, embed_text, page in items
    ]
    return ChunkingResult(
        document_id=doc_id,
        chunks=chunks,
        total_chunks=len(chunks),
        text_chunks=len(chunks),
        table_chunks=0,
        warnings=[],
    )


def test_pg_v2_vector_retriever_filters_and_ranks_on_real_pgvector(
    pg_test_session_factory: sessionmaker[Session],
):
    user_id = str(uuid.uuid4())
    doc_ids: list[str] = []

    client = TopicBasis768EmbeddingClient(dimensions=768)
    emb_service = V2EmbeddingService(
        config=EmbeddingConfig(dimensions=768, inter_batch_delay=0.0, normalize=True),
        client=client,
        sleep_fn=lambda _: None,
    )

    try:
        db = pg_test_session_factory()
        try:
            user = User(
                id=user_id,
                email=f"pg-v2-ret-{uuid.uuid4().hex[:8]}@test.local",
                password_hash=None,
                full_name="PG V2 Retrieval Test User",
                auth_provider="local",
                role="admin",
            )
            db.add(user)
            db.flush()

            # 1. Tài liệu V2 hợp lệ (COMPLETED + enabled=True)
            doc_active = _create_user_and_doc(
                db,
                user_id=user_id,
                title="De an tuyen sinh 2026 (V2 Active)",
                status=StatusDocumentEnum.COMPLETED,
                enabled=True,
                tag="active",
            )
            doc_ids.append(doc_active)
            index_v2_chunks(
                db,
                document_id=doc_active,
                chunking_result=_make_v2_chunking(
                    doc_active,
                    [
                        (0, "Muc thu hoc phi 2026 la 15 trieu", "hoc phi CNTT 2026", 4),
                        (1, "Diem chuan CNTT la 26.5", "diem chuan CNTT 2026", 7),
                        (2, "Phuong thuc xet tuyen hoc ba", "phuong thuc xet tuyen", 2),
                    ],
                ),
                embedding_service=emb_service,
            )

            # 2. Tài liệu đã bị disable (COMPLETED + enabled=False) -> phải bị loại
            doc_disabled = _create_user_and_doc(
                db,
                user_id=user_id,
                title="Tai lieu da tat",
                status=StatusDocumentEnum.COMPLETED,
                enabled=False,
                tag="disabled",
            )
            doc_ids.append(doc_disabled)
            index_v2_chunks(
                db,
                document_id=doc_disabled,
                chunking_result=_make_v2_chunking(
                    doc_disabled,
                    [(0, "Hoc phi cu da vo hieu", "hoc phi cu", 1)],
                ),
                embedding_service=emb_service,
            )

            # 3. Tài liệu đang PROCESSING -> phải bị loại
            doc_processing = _create_user_and_doc(
                db,
                user_id=user_id,
                title="Tai lieu dang xu ly",
                status=StatusDocumentEnum.PROCESSING,
                enabled=True,
                tag="processing",
            )
            doc_ids.append(doc_processing)
            index_v2_chunks(
                db,
                document_id=doc_processing,
                chunking_result=_make_v2_chunking(
                    doc_processing,
                    [(0, "Hoc phi dang index", "hoc phi dang index", 1)],
                ),
                embedding_service=emb_service,
            )

            # 4. Tài liệu V1 (COMPLETED + enabled=True nhưng KHÔNG có pipeline_version="v2")
            doc_v1 = _create_user_and_doc(
                db,
                user_id=user_id,
                title="Tai lieu V1 legacy",
                status=StatusDocumentEnum.COMPLETED,
                enabled=True,
                tag="v1",
            )
            doc_ids.append(doc_v1)
            db.add(
                DocumentChunk(
                    id=str(uuid.uuid4()),
                    document_id=doc_v1,
                    chunk_index=0,
                    content="Chunk V1 ve hoc phi",
                    embedding_text=None,
                    embedding=emb_service.embed_query("v1_only hoc phi"),
                    chunk_metadata={"page_number": 9, "section": "V1 Hoc phi"},
                )
            )

            db.commit()
        finally:
            db.close()

        # ------------------------------------------------------------------
        # Kiểm chứng 1: Mặc định pipeline_version="v2" chỉ trả chunk V2 active
        # ------------------------------------------------------------------
        retriever_v2 = V2VectorRetriever(
            embedding_service=emb_service,
            config=RetrievalConfig(top_k=5, min_similarity=None, pipeline_version="v2"),
        )
        db = pg_test_session_factory()
        try:
            res = retriever_v2.retrieve(db, "Cho toi hoi hoc phi?")
            assert res.has_sufficient_evidence is True
            assert len(res.chunks) == 3
            assert all(c.document_id == doc_active for c in res.chunks)

            # Chunk khớp trục "hoc phi" phải đứng rank #1 với similarity ~ 1.0
            top = res.chunks[0]
            assert top.rank == 1
            assert "hoc phi" in top.content.lower()
            assert top.similarity == pytest.approx(1.0, abs=1e-4)
            assert top.page_number == 4
            assert top.source_pages == (4,)
            assert top.document_title == "De an tuyen sinh 2026 (V2 Active)"

            # ------------------------------------------------------------------
            # Kiểm chứng 2: Áp ngưỡng min_similarity=0.8 chỉ giữ đúng chunk "hoc phi"
            # ------------------------------------------------------------------
            res_threshold = retriever_v2.retrieve(db, "Cho toi hoi hoc phi?", min_similarity=0.8)
            assert res_threshold.total_candidates == 3
            assert len(res_threshold.chunks) == 1
            assert res_threshold.chunks[0].chunk_id == top.chunk_id

            # ------------------------------------------------------------------
            # Kiểm chứng 3: Câu hỏi ngoài phạm vi với min_similarity=0.8 -> rỗng (US03)
            # ------------------------------------------------------------------
            res_unmatched = retriever_v2.retrieve(db, "Thoi tiet Ha Noi hom nay?", min_similarity=0.8)
            assert res_unmatched.chunks == ()
            assert res_unmatched.has_sufficient_evidence is False

            # ------------------------------------------------------------------
            # Kiểm chứng 4: pipeline_version=None tìm được cả V1 lẫn V2 active
            # ------------------------------------------------------------------
            retriever_all = V2VectorRetriever(
                embedding_service=emb_service,
                config=RetrievalConfig(top_k=10, min_similarity=0.8, pipeline_version=None),
            )
            res_all = retriever_all.retrieve(db, "hoc phi")
            returned_doc_ids = {c.document_id for c in res_all.chunks}
            assert returned_doc_ids == {doc_active, doc_v1}
        finally:
            db.close()

    finally:
        db = pg_test_session_factory()
        try:
            if doc_ids:
                db.query(DocumentChunk).filter(DocumentChunk.document_id.in_(doc_ids)).delete(
                    synchronize_session=False
                )
                db.query(KnowledgeDocument).filter(KnowledgeDocument.id.in_(doc_ids)).delete(
                    synchronize_session=False
                )
            db.query(User).filter(User.id == user_id).delete(synchronize_session=False)
            db.commit()
        finally:
            db.close()

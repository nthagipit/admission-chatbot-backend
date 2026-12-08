from __future__ import annotations

import uuid
from unittest.mock import MagicMock
import pytest

from app.rag.v2.adapters.chunk_persistence_adapter import ChunkPersistenceAdapter
from app.rag.v2.config import EmbeddingConfig
from app.rag.v2.embedding import V2EmbeddingService
from app.rag.v2.indexing import V2IndexingResult, index_v2_chunks
from app.rag.v2.schemas.chunk_schema import ChunkMetadata, ChunkRecord, ChunkingResult
from app.rag.v2.schemas.embedding_schema import ChunkEmbedding, EmbeddingResult


class FakeEmbeddingClient:
    def __init__(self, dimensions: int = 4, fail_with: Exception | None = None) -> None:
        self.dimensions = dimensions
        self.fail_with = fail_with
        self.doc_calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls.append(list(texts))
        if self.fail_with is not None:
            raise self.fail_with
        return [[3.0, 4.0] + [0.0] * (self.dimensions - 2) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [3.0, 4.0] + [0.0] * (self.dimensions - 2)


def _make_chunk(
    chunk_index: int,
    *,
    document_id: str | None = "doc-1",
    chunk_id: str | None = None,
    content: str = "Noi dung goc",
    embedding_text: str = "Noi dung contextual de embed",
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id or str(uuid.uuid4()),
        document_id=document_id,
        chunk_index=chunk_index,
        chunk_type="text",
        content=content,
        embedding_text=embedding_text,
        metadata=ChunkMetadata(document_id=document_id, page_start=1, page_end=1),
    )


def _make_chunking_result(
    chunks: list[ChunkRecord],
    *,
    document_id: str | None = "doc-1",
) -> ChunkingResult:
    return ChunkingResult(
        document_id=document_id,
        chunks=chunks,
        total_chunks=len(chunks),
        text_chunks=len(chunks),
        table_chunks=0,
        warnings=[],
    )


# ---------------------------------------------------------------------------
# 1. Phase 1: Pre-flight fail-fast (0 API calls, 0 DB calls)
# ---------------------------------------------------------------------------
def test_index_v2_chunks_rejects_empty_document_id_before_api_or_db():
    db = MagicMock()
    client = FakeEmbeddingClient(dimensions=4)
    service = V2EmbeddingService(
        config=EmbeddingConfig(dimensions=4, inter_batch_delay=0.0),
        client=client,
        sleep_fn=lambda _: None,
    )
    chunking_result = _make_chunking_result([_make_chunk(0)])

    with pytest.raises(ValueError, match="document_id"):
        index_v2_chunks(
            db,
            document_id="   ",
            chunking_result=chunking_result,
            embedding_service=service,
        )

    assert client.doc_calls == []
    db.query.assert_not_called()
    db.add_all.assert_not_called()


def test_index_v2_chunks_rejects_empty_chunks_before_api_or_db():
    db = MagicMock()
    client = FakeEmbeddingClient(dimensions=4)
    service = V2EmbeddingService(
        config=EmbeddingConfig(dimensions=4, inter_batch_delay=0.0),
        client=client,
        sleep_fn=lambda _: None,
    )
    empty_result = _make_chunking_result([], document_id="doc-1")

    with pytest.raises(ValueError, match="must not be empty"):
        index_v2_chunks(
            db,
            document_id="doc-1",
            chunking_result=empty_result,
            embedding_service=service,
        )

    assert client.doc_calls == []
    db.query.assert_not_called()


def test_index_v2_chunks_rejects_mismatched_document_id_before_api_or_db():
    db = MagicMock()
    client = FakeEmbeddingClient(dimensions=4)
    service = V2EmbeddingService(
        config=EmbeddingConfig(dimensions=4, inter_batch_delay=0.0),
        client=client,
        sleep_fn=lambda _: None,
    )
    chunking_result = _make_chunking_result([_make_chunk(0, document_id="doc-A")], document_id="doc-A")

    with pytest.raises(ValueError, match="does not match document_id"):
        index_v2_chunks(
            db,
            document_id="doc-B",
            chunking_result=chunking_result,
            embedding_service=service,
        )

    assert client.doc_calls == []
    db.query.assert_not_called()


def test_index_v2_chunks_rejects_dimension_mismatch_before_api_or_db():
    db = MagicMock()
    client = FakeEmbeddingClient(dimensions=4)
    service = V2EmbeddingService(
        config=EmbeddingConfig(dimensions=4, inter_batch_delay=0.0),
        client=client,
        sleep_fn=lambda _: None,
    )
    adapter = ChunkPersistenceAdapter(expected_embedding_dim=768)
    chunking_result = _make_chunking_result([_make_chunk(0)])

    with pytest.raises(ValueError, match="Dimension mismatch"):
        index_v2_chunks(
            db,
            document_id="doc-1",
            chunking_result=chunking_result,
            embedding_service=service,
            persistence_adapter=adapter,
        )

    assert client.doc_calls == []
    db.query.assert_not_called()


# ---------------------------------------------------------------------------
# 2. Phase 2 failure & alignment safety (DB untouched on failure)
# ---------------------------------------------------------------------------
def test_index_v2_chunks_does_not_touch_db_when_embedding_fails():
    db = MagicMock()
    client = FakeEmbeddingClient(
        dimensions=4,
        fail_with=RuntimeError("403 PERMISSION_DENIED"),
    )
    service = V2EmbeddingService(
        config=EmbeddingConfig(dimensions=4, max_retries=0, inter_batch_delay=0.0),
        client=client,
        sleep_fn=lambda _: None,
    )
    chunking_result = _make_chunking_result([_make_chunk(0)])

    with pytest.raises(RuntimeError, match="403"):
        index_v2_chunks(
            db,
            document_id="doc-1",
            chunking_result=chunking_result,
            embedding_service=service,
        )

    assert len(client.doc_calls) == 1
    db.query.assert_not_called()
    db.add_all.assert_not_called()
    db.commit.assert_not_called()


def test_index_v2_chunks_rejects_misaligned_embedding_result_before_db():
    db = MagicMock()
    c0 = _make_chunk(0)
    c1 = _make_chunk(1)
    chunking_result = _make_chunking_result([c0, c1])

    # Giả lập EmbeddingService trả về thứ tự bị đảo ngược -> to_vectors_for() phải chặn!
    misaligned_result = EmbeddingResult(
        document_id="doc-1",
        embeddings=(
            ChunkEmbedding(chunk_id=c1.chunk_id, chunk_index=1, vector=(0.6, 0.8, 0.0, 0.0)),
            ChunkEmbedding(chunk_id=c0.chunk_id, chunk_index=0, vector=(0.6, 0.8, 0.0, 0.0)),
        ),
        dimensions=4,
        total_embedded=2,
    )
    fake_service = MagicMock(spec=V2EmbeddingService)
    fake_service.config = EmbeddingConfig(dimensions=4)
    fake_service.embed_chunks.return_value = misaligned_result

    with pytest.raises(ValueError, match="Alignment mismatch"):
        index_v2_chunks(
            db,
            document_id="doc-1",
            chunking_result=chunking_result,
            embedding_service=fake_service,
        )

    db.query.assert_not_called()
    db.add_all.assert_not_called()


# ---------------------------------------------------------------------------
# 3. Happy path (no auto-commit, caller owns transaction)
# ---------------------------------------------------------------------------
def test_index_v2_chunks_happy_path_persists_aligned_chunks_without_committing():
    db = MagicMock()
    c0 = _make_chunk(0, embedding_text="Embed chunk 0")
    c1 = _make_chunk(1, embedding_text="Embed chunk 1")
    chunking_result = _make_chunking_result([c0, c1], document_id="doc-1")

    client = FakeEmbeddingClient(dimensions=4)
    service = V2EmbeddingService(
        config=EmbeddingConfig(dimensions=4, batch_size=10, inter_batch_delay=0.0),
        client=client,
        sleep_fn=lambda _: None,
    )

    result = index_v2_chunks(
        db,
        document_id="doc-1",
        chunking_result=chunking_result,
        embedding_service=service,
    )

    assert isinstance(result, V2IndexingResult)
    assert result.document_id == "doc-1"
    assert result.total_chunks == 2
    assert result.persisted_chunk_ids == (c0.chunk_id, c1.chunk_id)
    assert result.dimensions == 4
    assert result.model == "models/gemini-embedding-001"
    assert client.doc_calls == [["Embed chunk 0", "Embed chunk 1"]]

    # Adapter gọi delete + flush + add_all + flush, KHÔNG gọi commit/rollback
    db.add_all.assert_called_once()
    assert db.flush.call_count == 2
    db.commit.assert_not_called()
    db.rollback.assert_not_called()

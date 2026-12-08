from __future__ import annotations

from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest

from app.rag.v2.config import EmbeddingConfig, RetrievalConfig
from app.rag.v2.embedding import V2EmbeddingService
from app.rag.v2.retrieval import V2VectorRetriever
from app.rag.v2.retrieval.vector_retriever import _extract_page_metadata
from app.rag.v2.schemas.retrieval_schema import RetrievalChunk, RetrievalResult


class FakeEmbeddingClient:
    def __init__(self, dimensions: int = 4) -> None:
        self.dimensions = dimensions
        self.query_calls: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * (self.dimensions - 1) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return [1.0] + [0.0] * (self.dimensions - 1)


def _make_fake_db_returning(rows: list[tuple]) -> MagicMock:
    db = MagicMock()
    q = db.query.return_value
    q.join.return_value = q
    q.filter.return_value = q
    q.order_by.return_value = q
    q.limit.return_value = q
    q.all.return_value = rows
    return db


def _make_fake_orm_chunk(
    chunk_id: str,
    doc_id: str,
    chunk_index: int,
    *,
    content: str = "Noi dung chunk",
    metadata: dict | None = None,
):
    return SimpleNamespace(
        id=chunk_id,
        document_id=doc_id,
        chunk_index=chunk_index,
        content=content,
        embedding_text=f"Context | {content}",
        chunk_metadata=metadata if metadata is not None else {"page_number": 2, "section": "Hoc phi", "content_type": "text"},
    )


# ---------------------------------------------------------------------------
# 1. RetrievalConfig
# ---------------------------------------------------------------------------
def test_retrieval_config_defaults_and_immutability():
    cfg = RetrievalConfig()
    assert cfg.top_k == 5
    assert cfg.min_similarity is None
    assert cfg.pipeline_version == "v2"

    with pytest.raises(FrozenInstanceError):
        cfg.top_k = 10  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"top_k": 0},
        {"top_k": -1},
        {"top_k": True},
        {"min_similarity": -1.1},
        {"min_similarity": 1.1},
        {"min_similarity": float("nan")},
        {"min_similarity": float("inf")},
        {"min_similarity": True},
        {"pipeline_version": ""},
        {"pipeline_version": "   "},
    ],
)
def test_retrieval_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        RetrievalConfig(**kwargs)


# ---------------------------------------------------------------------------
# 2. RetrievalChunk & RetrievalResult
# ---------------------------------------------------------------------------
def test_retrieval_chunk_and_result_validation():
    c1 = RetrievalChunk(
        chunk_id="c-1",
        document_id="doc-1",
        document_title="De an tuyen sinh",
        chunk_index=0,
        content="Hoc phi 15 trieu",
        embedding_text="Context | Hoc phi 15 trieu",
        similarity=0.88,
        rank=1,
        page_number=3,
        source_pages=(3,),
        section="Hoc phi",
        content_type="text",
    )
    res = RetrievalResult(
        query="Hoc phi bao nhieu?",
        chunks=(c1,),
        top_k=5,
        min_similarity=0.5,
        total_candidates=3,
    )
    assert res.has_sufficient_evidence is True
    assert res.total_candidates == 3

    empty_res = RetrievalResult(query="Cau hoi ngoai pham vi", chunks=(), top_k=5, min_similarity=0.7, total_candidates=2)
    assert empty_res.has_sufficient_evidence is False


def test_retrieval_result_rejects_non_sequential_rank_or_duplicate_id():
    c1 = RetrievalChunk(
        chunk_id="c-1",
        document_id="doc-1",
        document_title="Doc",
        chunk_index=0,
        content="A",
        embedding_text=None,
        similarity=0.9,
        rank=2,  # phải bắt đầu từ 1
    )
    with pytest.raises(ValueError, match="Expected sequential rank"):
        RetrievalResult(query="q", chunks=(c1,), top_k=5, total_candidates=1)

    c_dup1 = RetrievalChunk(
        chunk_id="c-1",
        document_id="doc-1",
        document_title="Doc",
        chunk_index=0,
        content="A",
        embedding_text=None,
        similarity=0.9,
        rank=1,
    )
    c_dup2 = RetrievalChunk(
        chunk_id="c-1",
        document_id="doc-1",
        document_title="Doc",
        chunk_index=1,
        content="B",
        embedding_text=None,
        similarity=0.8,
        rank=2,
    )
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        RetrievalResult(query="q", chunks=(c_dup1, c_dup2), top_k=5, total_candidates=2)


# ---------------------------------------------------------------------------
# 3. _extract_page_metadata (không tự bịa trang khi thiếu - US04)
# ---------------------------------------------------------------------------
def test_extract_page_metadata_handles_present_and_missing_values():
    assert _extract_page_metadata({"page_number": 4, "source_pages": [4, 5, 4]}) == (4, (4, 5))
    assert _extract_page_metadata({"page_start": 2}) == (2, (2,))
    assert _extract_page_metadata({}) == (None, ())
    assert _extract_page_metadata({"page_number": True, "source_pages": [0, -1, True]}) == (None, ())


# ---------------------------------------------------------------------------
# 4. V2VectorRetriever offline behavior
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs",
    [
        {"query": "   "},
        {"query": "Hoc phi?", "top_k": 0},
        {"query": "Hoc phi?", "top_k": True},
        {"query": "Hoc phi?", "min_similarity": float("nan")},
        {"query": "Hoc phi?", "min_similarity": 1.5},
        {"query": "Hoc phi?", "document_id": "   "},
    ],
)
def test_vector_retriever_validates_inputs_before_calling_embedding_or_db(kwargs):
    client = FakeEmbeddingClient(dimensions=4)
    emb_service = V2EmbeddingService(config=EmbeddingConfig(dimensions=4), client=client)
    retriever = V2VectorRetriever(embedding_service=emb_service)
    db = MagicMock()

    with pytest.raises(ValueError):
        retriever.retrieve(db, **kwargs)

    assert client.query_calls == []
    db.query.assert_not_called()


def test_vector_retriever_filters_by_min_similarity_and_tracks_candidates():
    client = FakeEmbeddingClient(dimensions=4)
    emb_service = V2EmbeddingService(config=EmbeddingConfig(dimensions=4), client=client)
    retriever = V2VectorRetriever(
        embedding_service=emb_service,
        config=RetrievalConfig(top_k=5, min_similarity=0.6),
    )

    rows = [
        (_make_fake_orm_chunk("c-1", "doc-1", 0, content="Top 1"), "Tuyen sinh 2026", 0.10),  # sim = 0.90 (pass)
        (_make_fake_orm_chunk("c-2", "doc-1", 1, content="Top 2"), "Tuyen sinh 2026", 0.35),  # sim = 0.65 (pass)
        (_make_fake_orm_chunk("c-3", "doc-1", 2, content="Weak"), "Tuyen sinh 2026", 0.70),   # sim = 0.30 (filtered)
    ]
    db = _make_fake_db_returning(rows)

    result = retriever.retrieve(db, "Hoc phi nganh CNTT?")

    assert client.query_calls == ["Hoc phi nganh CNTT?"]
    assert result.total_candidates == 3
    assert len(result.chunks) == 2
    assert result.has_sufficient_evidence is True
    assert [c.chunk_id for c in result.chunks] == ["c-1", "c-2"]
    assert [c.rank for c in result.chunks] == [1, 2]
    assert result.chunks[0].similarity == pytest.approx(0.90)
    assert result.chunks[1].similarity == pytest.approx(0.65)


def test_vector_retriever_returns_insufficient_evidence_when_all_below_threshold():
    client = FakeEmbeddingClient(dimensions=4)
    emb_service = V2EmbeddingService(config=EmbeddingConfig(dimensions=4), client=client)
    retriever = V2VectorRetriever(embedding_service=emb_service)

    rows = [
        (_make_fake_orm_chunk("c-1", "doc-1", 0), "Doc", 0.80),  # sim = 0.20
    ]
    db = _make_fake_db_returning(rows)

    result = retriever.retrieve(db, "Thoi tiet hom nay?", min_similarity=0.75)

    assert result.total_candidates == 1
    assert result.chunks == ()
    assert result.has_sufficient_evidence is False

from __future__ import annotations

from dataclasses import FrozenInstanceError
import pytest

from app.rag.v2.config import EmbeddingConfig
from app.rag.v2.schemas.chunk_schema import ChunkMetadata, ChunkRecord
from app.rag.v2.schemas.embedding_schema import ChunkEmbedding, EmbeddingResult


def _make_chunk(chunk_id: str, chunk_index: int) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        document_id="doc-1",
        chunk_index=chunk_index,
        chunk_type="text",
        content="Noi dung goc",
        embedding_text="Noi dung de embed",
        metadata=ChunkMetadata(document_id="doc-1", page_start=1, page_end=1),
    )


# ---------------------------------------------------------------------------
# 1. EmbeddingConfig
# ---------------------------------------------------------------------------
def test_embedding_config_defaults():
    cfg = EmbeddingConfig()
    assert cfg.model == "models/gemini-embedding-001"
    assert cfg.dimensions == 768
    assert cfg.task_type == "RETRIEVAL_DOCUMENT"
    assert cfg.normalize is True
    assert cfg.batch_size == 10
    assert cfg.max_retries == 5
    assert cfg.initial_retry_delay == 2.0
    assert cfg.max_retry_delay == 60.0
    assert cfg.inter_batch_delay == 1.0


def test_embedding_config_allows_query_task_and_zero_retries():
    cfg = EmbeddingConfig(
        task_type="RETRIEVAL_QUERY",
        max_retries=0,
        initial_retry_delay=0.0,
        max_retry_delay=0.0,
        inter_batch_delay=0.0,
    )
    assert cfg.task_type == "RETRIEVAL_QUERY"
    assert cfg.max_retries == 0
    assert cfg.inter_batch_delay == 0.0


def test_embedding_config_is_immutable():
    cfg = EmbeddingConfig()
    with pytest.raises(FrozenInstanceError):
        cfg.batch_size = 20  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": ""},
        {"model": "   "},
        {"dimensions": 0},
        {"dimensions": -768},
        {"dimensions": True},
        {"task_type": "SEMANTIC_SIMILARITY"},
        {"normalize": 1},
        {"batch_size": 0},
        {"batch_size": -5},
        {"batch_size": False},
        {"max_retries": -1},
        {"max_retries": True},
        {"initial_retry_delay": -0.1},
        {"initial_retry_delay": float("nan")},
        {"initial_retry_delay": float("inf")},
        {"initial_retry_delay": True},
        {"initial_retry_delay": 5.0, "max_retry_delay": 2.0},
        {"max_retry_delay": float("nan")},
        {"max_retry_delay": float("inf")},
        {"max_retry_delay": False},
        {"inter_batch_delay": -1.0},
        {"inter_batch_delay": float("nan")},
        {"inter_batch_delay": float("inf")},
        {"inter_batch_delay": True},
    ],
)
def test_embedding_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        EmbeddingConfig(**kwargs)


# ---------------------------------------------------------------------------
# 2. ChunkEmbedding
# ---------------------------------------------------------------------------
def test_chunk_embedding_valid_and_immutable():
    emb = ChunkEmbedding(chunk_id="c-0", chunk_index=0, vector=(0.1, 0.2, 0.3))
    assert emb.chunk_id == "c-0"
    assert emb.chunk_index == 0
    assert emb.vector == (0.1, 0.2, 0.3)

    with pytest.raises(FrozenInstanceError):
        emb.chunk_id = "c-999"  # type: ignore[misc]

    with pytest.raises(TypeError):
        emb.vector[0] = 999.0  # type: ignore[index]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_id": "", "chunk_index": 0, "vector": (0.1,)},
        {"chunk_id": "   ", "chunk_index": 0, "vector": (0.1,)},
        {"chunk_id": "c-0", "chunk_index": -1, "vector": (0.1,)},
        {"chunk_id": "c-0", "chunk_index": True, "vector": (0.1,)},
        {"chunk_id": "c-0", "chunk_index": 0, "vector": [0.1, 0.2]},
        {"chunk_id": "c-0", "chunk_index": 0, "vector": ()},
        {"chunk_id": "c-0", "chunk_index": 0, "vector": (0.1, float("nan"))},
        {"chunk_id": "c-0", "chunk_index": 0, "vector": (0.1, float("inf"))},
        {"chunk_id": "c-0", "chunk_index": 0, "vector": (0.1, float("-inf"))},
        {"chunk_id": "c-0", "chunk_index": 0, "vector": (0.1, True)},
    ],
)
def test_chunk_embedding_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        ChunkEmbedding(**kwargs)


# ---------------------------------------------------------------------------
# 3. EmbeddingResult
# ---------------------------------------------------------------------------
def test_embedding_result_empty_is_valid():
    res = EmbeddingResult(document_id=None)
    assert res.document_id is None
    assert res.embeddings == ()
    assert res.total_embedded == 0
    assert res.to_vectors() == []
    assert res.to_vectors_for([]) == []


def test_embedding_result_is_immutable():
    item = ChunkEmbedding(chunk_id="c-0", chunk_index=0, vector=(0.1, 0.2))
    res = EmbeddingResult(
        document_id="doc-1",
        embeddings=(item,),
        dimensions=2,
        total_embedded=1,
    )
    with pytest.raises(FrozenInstanceError):
        res.total_embedded = 99  # type: ignore[misc]


def test_embedding_result_rejects_invalid_metadata_or_container():
    item = ChunkEmbedding(chunk_id="c-0", chunk_index=0, vector=(0.1, 0.2))

    with pytest.raises(ValueError):
        EmbeddingResult(document_id="doc-1", model="   ")
    with pytest.raises(ValueError):
        EmbeddingResult(document_id="doc-1", dimensions=0)
    with pytest.raises(ValueError):
        EmbeddingResult(document_id="doc-1", dimensions=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EmbeddingResult(document_id="doc-1", task_type="  ")
    with pytest.raises(ValueError):
        EmbeddingResult(
            document_id="doc-1",
            embeddings=[item],  # type: ignore[arg-type]
            dimensions=2,
            total_embedded=1,
        )


def test_embedding_result_rejects_mismatched_total_or_bool():
    item = ChunkEmbedding(chunk_id="c-0", chunk_index=0, vector=(0.1, 0.2))
    with pytest.raises(ValueError):
        EmbeddingResult(
            document_id="doc-1",
            embeddings=(item,),
            dimensions=2,
            total_embedded=0,
        )
    with pytest.raises(ValueError):
        EmbeddingResult(
            document_id="doc-1",
            embeddings=(item,),
            dimensions=2,
            total_embedded=True,  # type: ignore[arg-type]
        )


def test_embedding_result_rejects_wrong_dimension():
    item = ChunkEmbedding(chunk_id="c-0", chunk_index=0, vector=(0.1, 0.2, 0.3))
    with pytest.raises(ValueError, match="does not match dimensions"):
        EmbeddingResult(
            document_id="doc-1",
            embeddings=(item,),
            dimensions=2,
            total_embedded=1,
        )


def test_embedding_result_rejects_duplicate_chunk_id():
    e1 = ChunkEmbedding(chunk_id="c-0", chunk_index=0, vector=(0.1, 0.2))
    e2 = ChunkEmbedding(chunk_id="c-0", chunk_index=1, vector=(0.3, 0.4))
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        EmbeddingResult(
            document_id="doc-1",
            embeddings=(e1, e2),
            dimensions=2,
            total_embedded=2,
        )


def test_embedding_result_rejects_duplicate_chunk_index():
    e1 = ChunkEmbedding(chunk_id="c-0", chunk_index=0, vector=(0.1, 0.2))
    e2 = ChunkEmbedding(chunk_id="c-1", chunk_index=0, vector=(0.3, 0.4))
    with pytest.raises(ValueError, match="Duplicate chunk_index"):
        EmbeddingResult(
            document_id="doc-1",
            embeddings=(e1, e2),
            dimensions=2,
            total_embedded=2,
        )


# ---------------------------------------------------------------------------
# 4. to_vectors() & to_vectors_for()
# ---------------------------------------------------------------------------
def test_to_vectors_returns_independent_list_of_lists():
    e1 = ChunkEmbedding(chunk_id="c-0", chunk_index=0, vector=(0.1, 0.2))
    e2 = ChunkEmbedding(chunk_id="c-1", chunk_index=1, vector=(0.3, 0.4))
    res = EmbeddingResult(
        document_id="doc-1",
        embeddings=(e1, e2),
        dimensions=2,
        total_embedded=2,
    )

    vectors = res.to_vectors()
    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert isinstance(vectors, list) and isinstance(vectors[0], list)

    # Mutating returned list must not affect EmbeddingResult
    vectors[0][0] = 999.0
    assert res.embeddings[0].vector == (0.1, 0.2)


def test_to_vectors_for_aligned_chunks_succeeds():
    chunks = [_make_chunk("c-0", 0), _make_chunk("c-1", 1)]
    e1 = ChunkEmbedding(chunk_id="c-0", chunk_index=0, vector=(0.1, 0.2))
    e2 = ChunkEmbedding(chunk_id="c-1", chunk_index=1, vector=(0.3, 0.4))
    res = EmbeddingResult(
        document_id="doc-1",
        embeddings=(e1, e2),
        dimensions=2,
        total_embedded=2,
    )

    assert res.to_vectors_for(chunks) == [[0.1, 0.2], [0.3, 0.4]]


def test_to_vectors_for_rejects_count_order_or_index_mismatch():
    c0, c1 = _make_chunk("c-0", 0), _make_chunk("c-1", 1)
    c0_wrong_idx = _make_chunk("c-0", 9)

    e0 = ChunkEmbedding(chunk_id="c-0", chunk_index=0, vector=(0.1, 0.2))
    e1 = ChunkEmbedding(chunk_id="c-1", chunk_index=1, vector=(0.3, 0.4))
    res = EmbeddingResult(
        document_id="doc-1",
        embeddings=(e0, e1),
        dimensions=2,
        total_embedded=2,
    )

    # Lệch số lượng
    with pytest.raises(ValueError, match="does not match embedding count"):
        res.to_vectors_for([c0])

    # Đảo thứ tự
    with pytest.raises(ValueError, match="Alignment mismatch"):
        res.to_vectors_for([c1, c0])

    # Cùng chunk_id nhưng lệch chunk_index
    with pytest.raises(ValueError, match="Alignment mismatch"):
        res.to_vectors_for([c0_wrong_idx, c1])

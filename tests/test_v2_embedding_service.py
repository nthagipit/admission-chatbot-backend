from __future__ import annotations

import math
from typing import Callable
import pytest

from app.rag.v2.config import EmbeddingConfig
from app.rag.v2.embedding.client import GeminiEmbeddingClient
from app.rag.v2.embedding.embedding_service import (
    V2EmbeddingService,
    _is_retryable_error,
    _parse_retry_delay,
)
from app.rag.v2.schemas.chunk_schema import ChunkMetadata, ChunkRecord, ChunkingResult


class FakeEmbeddingClient:
    """Fake EmbeddingClient cho unit test offline (không gọi Gemini)."""

    def __init__(
        self,
        doc_handler: Callable[[list[str]], list[list[float]]] | None = None,
        query_handler: Callable[[str], list[float]] | None = None,
        dimensions: int = 4,
    ) -> None:
        self.dimensions = dimensions
        self.doc_handler = doc_handler
        self.query_handler = query_handler
        self.doc_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls.append(list(texts))
        if self.doc_handler is not None:
            return self.doc_handler(texts)
        return [[3.0, 4.0] + [0.0] * (self.dimensions - 2) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        if self.query_handler is not None:
            return self.query_handler(text)
        return [3.0, 4.0] + [0.0] * (self.dimensions - 2)


def _make_chunk(
    chunk_id: str,
    chunk_index: int,
    *,
    content: str = "raw content",
    embedding_text: str = "contextual embedding text",
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        document_id="doc-1",
        chunk_index=chunk_index,
        chunk_type="text",
        content=content,
        embedding_text=embedding_text,
        metadata=ChunkMetadata(document_id="doc-1", page_start=1, page_end=1),
    )


def _make_chunking_result(chunks: list[ChunkRecord], document_id: str | None = "doc-1") -> ChunkingResult:
    return ChunkingResult(
        document_id=document_id,
        chunks=chunks,
        total_chunks=len(chunks),
        text_chunks=len(chunks),
        table_chunks=0,
        warnings=[],
    )


# ---------------------------------------------------------------------------
# 1. Helper unit tests (_parse_retry_delay & _is_retryable_error)
# ---------------------------------------------------------------------------
def test_parse_retry_delay_formats():
    assert _parse_retry_delay("Quota exceeded. Please retry in 28.9s.") == pytest.approx(28.9)
    assert _parse_retry_delay("{'retryDelay': '12s'}") == pytest.approx(12.0)
    assert _parse_retry_delay("{'retryDelay': '4.25s'}") == pytest.approx(4.25)
    assert _parse_retry_delay("Generic server error without hint") is None


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("429 RESOURCE_EXHAUSTED"),
        RuntimeError("500 INTERNAL server error"),
        RuntimeError("502 BAD_GATEWAY"),
        RuntimeError("503 UNAVAILABLE"),
        RuntimeError("504 DEADLINE_EXCEEDED"),
        TimeoutError("request timed out"),
        ConnectionError("connection reset"),
    ],
)
def test_is_retryable_error_true(exc):
    assert _is_retryable_error(exc) is True


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("invalid dimension"),
        RuntimeError("400 INVALID_ARGUMENT"),
        RuntimeError("401 UNAUTHENTICATED"),
        RuntimeError("403 PERMISSION_DENIED"),
        RuntimeError("404 NOT_FOUND"),
        RuntimeError("unexpected unknown bug"),
    ],
)
def test_is_retryable_error_false(exc):
    assert _is_retryable_error(exc) is False


# ---------------------------------------------------------------------------
# 2. Empty input & fail-fast validation
# ---------------------------------------------------------------------------
def test_embed_chunks_empty_returns_empty_result_without_calling_client():
    client = FakeEmbeddingClient(dimensions=4)
    sleeps: list[float] = []
    cfg = EmbeddingConfig(dimensions=4, inter_batch_delay=1.0)
    service = V2EmbeddingService(config=cfg, client=client, sleep_fn=sleeps.append)

    res = service.embed_chunks(_make_chunking_result([], document_id="doc-empty"))

    assert res.document_id == "doc-empty"
    assert res.embeddings == ()
    assert res.total_embedded == 0
    assert res.dimensions == 4
    assert res.task_type == "RETRIEVAL_DOCUMENT"
    assert client.doc_calls == []
    assert sleeps == []


def test_embed_chunks_rejects_empty_embedding_text_without_fallback_to_content():
    client = FakeEmbeddingClient(dimensions=4)
    service = V2EmbeddingService(
        config=EmbeddingConfig(dimensions=4),
        client=client,
        sleep_fn=lambda _: None,
    )
    chunks = [
        _make_chunk("c-0", 0, content="valid content", embedding_text="valid embed text"),
        _make_chunk("c-1", 1, content="valid content", embedding_text="   "),
    ]

    with pytest.raises(ValueError, match="empty embedding_text"):
        service.embed_chunks(_make_chunking_result(chunks))

    # Fail-fast: không gọi API dù chunk đầu tiên hợp lệ
    assert client.doc_calls == []


def test_embed_chunks_rejects_duplicate_chunk_id_or_index_before_api_call():
    client = FakeEmbeddingClient(dimensions=4)
    service = V2EmbeddingService(
        config=EmbeddingConfig(dimensions=4),
        client=client,
        sleep_fn=lambda _: None,
    )

    dup_id = [_make_chunk("c-0", 0), _make_chunk("c-0", 1)]
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        service.embed_chunks(_make_chunking_result(dup_id))

    dup_idx = [_make_chunk("c-0", 0), _make_chunk("c-1", 0)]
    with pytest.raises(ValueError, match="Duplicate chunk_index"):
        service.embed_chunks(_make_chunking_result(dup_idx))

    assert client.doc_calls == []


# ---------------------------------------------------------------------------
# 3. Sequential batching, embedding_text usage, normalization & alignment
# ---------------------------------------------------------------------------
def test_embed_chunks_uses_embedding_text_batches_sequentially_and_normalizes():
    client = FakeEmbeddingClient(dimensions=4)
    sleeps: list[float] = []
    cfg = EmbeddingConfig(dimensions=4, batch_size=2, inter_batch_delay=1.5, normalize=True)
    service = V2EmbeddingService(config=cfg, client=client, sleep_fn=sleeps.append)

    chunks = [
        _make_chunk(f"c-{i}", i, content=f"RAW-{i}", embedding_text=f"EMBED-{i}")
        for i in range(5)
    ]

    res = service.embed_chunks(_make_chunking_result(chunks, document_id="doc-5"))

    # 5 chunks với batch_size=2 => 3 batches: [2, 2, 1]
    assert client.doc_calls == [
        ["EMBED-0", "EMBED-1"],
        ["EMBED-2", "EMBED-3"],
        ["EMBED-4"],
    ]
    # Chỉ sleep giữa các batch (2 lần, không sleep sau batch cuối)
    assert sleeps == [1.5, 1.5]

    assert res.total_embedded == 5
    assert res.document_id == "doc-5"
    # [3, 4, 0, 0] sau khi L2 normalize => [0.6, 0.8, 0.0, 0.0]
    for emb in res.embeddings:
        norm = math.sqrt(sum(v * v for v in emb.vector))
        assert norm == pytest.approx(1.0)
        assert emb.vector[0] == pytest.approx(0.6)
        assert emb.vector[1] == pytest.approx(0.8)

    # Khớp 1-1 với ChunkRecord
    vectors = res.to_vectors_for(chunks)
    assert len(vectors) == 5


def test_embed_chunks_without_normalization_preserves_raw_values():
    client = FakeEmbeddingClient(dimensions=4)
    cfg = EmbeddingConfig(dimensions=4, normalize=False, inter_batch_delay=0.0)
    service = V2EmbeddingService(config=cfg, client=client, sleep_fn=lambda _: None)

    chunks = [_make_chunk("c-0", 0)]
    res = service.embed_chunks(_make_chunking_result(chunks))

    assert res.embeddings[0].vector == (3.0, 4.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# 4. Vector validation from API responses (no retry on invalid vectors)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_vectors",
    [
        [[0.1, 0.2, 0.3]],  # sai dimension (3 != 4)
        [[0.0, 0.0, 0.0, 0.0]],  # zero vector không normalize được
        [[0.1, float("nan"), 0.2, 0.3]],  # NaN
        [[0.1, True, 0.2, 0.3]],  # bool
        [],  # lệch số lượng vector trả về
    ],
)
def test_embed_chunks_rejects_bad_vectors_from_client_without_retry(bad_vectors):
    client = FakeEmbeddingClient(doc_handler=lambda _: bad_vectors, dimensions=4)
    sleeps: list[float] = []
    cfg = EmbeddingConfig(dimensions=4, max_retries=3, inter_batch_delay=0.0)
    service = V2EmbeddingService(config=cfg, client=client, sleep_fn=sleeps.append)

    with pytest.raises(ValueError):
        service.embed_chunks(_make_chunking_result([_make_chunk("c-0", 0)]))

    assert len(client.doc_calls) == 1
    assert sleeps == []


# ---------------------------------------------------------------------------
# 5. Retry logic (transient vs non-retryable, Retry-After cap, max_retries)
# ---------------------------------------------------------------------------
def test_embed_chunks_retries_transient_error_and_succeeds():
    attempts = {"count": 0}

    def flaky_handler(texts: list[str]) -> list[list[float]]:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: Please retry in 10.0s")
        if attempts["count"] == 2:
            raise RuntimeError("503 UNAVAILABLE")
        return [[3.0, 4.0, 0.0, 0.0] for _ in texts]

    client = FakeEmbeddingClient(doc_handler=flaky_handler, dimensions=4)
    sleeps: list[float] = []
    cfg = EmbeddingConfig(
        dimensions=4,
        max_retries=3,
        initial_retry_delay=2.0,
        max_retry_delay=12.0,
        inter_batch_delay=0.0,
    )
    service = V2EmbeddingService(config=cfg, client=client, sleep_fn=sleeps.append)

    res = service.embed_chunks(_make_chunking_result([_make_chunk("c-0", 0)]))

    assert res.total_embedded == 1
    assert attempts["count"] == 3
    assert len(sleeps) == 2
    # Lần 1 có retry hint 10.0s (+ jitter <= 1.0, không vượt max_retry_delay=12.0)
    assert 10.0 <= sleeps[0] <= 11.0
    # Lần 2 không có hint: initial_retry_delay * 2^1 = 4.0 (+ jitter <= 1.0)
    assert 4.0 <= sleeps[1] <= 5.0


def test_retry_delay_is_capped_by_max_retry_delay():
    attempts = {"count": 0}

    def flaky_handler(texts: list[str]) -> list[list[float]]:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: Please retry in 999.0s")
        return [[3.0, 4.0, 0.0, 0.0] for _ in texts]

    client = FakeEmbeddingClient(doc_handler=flaky_handler, dimensions=4)
    sleeps: list[float] = []
    cfg = EmbeddingConfig(
        dimensions=4,
        max_retries=2,
        initial_retry_delay=2.0,
        max_retry_delay=15.0,
        inter_batch_delay=0.0,
    )
    service = V2EmbeddingService(config=cfg, client=client, sleep_fn=sleeps.append)

    service.embed_chunks(_make_chunking_result([_make_chunk("c-0", 0)]))

    assert sleeps == [15.0]


def test_embed_chunks_exhausts_max_retries_and_raises():
    def always_429(_: list[str]) -> list[list[float]]:
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    client = FakeEmbeddingClient(doc_handler=always_429, dimensions=4)
    sleeps: list[float] = []
    cfg = EmbeddingConfig(
        dimensions=4,
        max_retries=2,
        initial_retry_delay=1.0,
        max_retry_delay=10.0,
        inter_batch_delay=0.0,
    )
    service = V2EmbeddingService(config=cfg, client=client, sleep_fn=sleeps.append)

    with pytest.raises(RuntimeError, match="429"):
        service.embed_chunks(_make_chunking_result([_make_chunk("c-0", 0)]))

    # max_retries=2 => 1 lần đầu + 2 lần retry = 3 lần gọi, 2 lần sleep
    assert len(client.doc_calls) == 3
    assert len(sleeps) == 2


def test_embed_chunks_max_retries_zero_does_not_retry():
    def always_503(_: list[str]) -> list[list[float]]:
        raise RuntimeError("503 UNAVAILABLE")

    client = FakeEmbeddingClient(doc_handler=always_503, dimensions=4)
    sleeps: list[float] = []
    cfg = EmbeddingConfig(dimensions=4, max_retries=0, inter_batch_delay=0.0)
    service = V2EmbeddingService(config=cfg, client=client, sleep_fn=sleeps.append)

    with pytest.raises(RuntimeError, match="503"):
        service.embed_chunks(_make_chunking_result([_make_chunk("c-0", 0)]))

    assert len(client.doc_calls) == 1
    assert sleeps == []


def test_embed_chunks_does_not_retry_auth_error():
    def auth_error(_: list[str]) -> list[list[float]]:
        raise RuntimeError("403 PERMISSION_DENIED: invalid API key")

    client = FakeEmbeddingClient(doc_handler=auth_error, dimensions=4)
    sleeps: list[float] = []
    cfg = EmbeddingConfig(dimensions=4, max_retries=5, inter_batch_delay=0.0)
    service = V2EmbeddingService(config=cfg, client=client, sleep_fn=sleeps.append)

    with pytest.raises(RuntimeError, match="403"):
        service.embed_chunks(_make_chunking_result([_make_chunk("c-0", 0)]))

    assert len(client.doc_calls) == 1
    assert sleeps == []


# ---------------------------------------------------------------------------
# 6. embed_query() & GeminiEmbeddingClient validation
# ---------------------------------------------------------------------------
def test_embed_query_validates_normalizes_and_retries():
    attempts = {"count": 0}

    def flaky_query(_: str) -> list[float]:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise TimeoutError("timed out")
        return [3.0, 4.0, 0.0, 0.0]

    client = FakeEmbeddingClient(query_handler=flaky_query, dimensions=4)
    sleeps: list[float] = []
    cfg = EmbeddingConfig(dimensions=4, max_retries=2, initial_retry_delay=1.0, max_retry_delay=5.0)
    service = V2EmbeddingService(config=cfg, client=client, sleep_fn=sleeps.append)

    vec = service.embed_query("Học phí ngành CNTT là bao nhiêu?")

    assert isinstance(vec, list)
    assert len(vec) == 4
    assert vec[0] == pytest.approx(0.6)
    assert vec[1] == pytest.approx(0.8)
    assert attempts["count"] == 2
    assert len(sleeps) == 1


def test_embed_query_rejects_empty_text():
    client = FakeEmbeddingClient(dimensions=4)
    service = V2EmbeddingService(config=EmbeddingConfig(dimensions=4), client=client)

    with pytest.raises(ValueError, match="non-empty"):
        service.embed_query("   ")

    assert client.query_calls == []


def test_gemini_client_rejects_explicit_empty_api_key():
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiEmbeddingClient(config=EmbeddingConfig(), api_key="   ")

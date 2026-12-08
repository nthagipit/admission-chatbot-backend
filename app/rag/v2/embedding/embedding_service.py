from __future__ import annotations
from app.rag.v2.schemas.embedding_schema import EmbeddingResult, ChunkEmbedding
from app.rag.v2.schemas.chunk_schema import ChunkingResult
import random
import math
from collections.abc import Callable, Sequence
from app.rag.v2.embedding.client import EmbeddingClient, GeminiEmbeddingClient
from app.rag.v2.config import EmbeddingConfig
import re
import time
from typing import TypeVar
import logging

logger = logging.getLogger(__name__)

T = TypeVar("T")

_NON_RETRYABLE_MARKERS = (
    "400",
    "INVALID_ARGUMENT",
    "401",
    "UNAUTHENTICATED",
    "403",
    "PERMISSION_DENIED",
    "404",
    "NOT_FOUND",
)

_RETRYABLE_MARKERS = (
    "429",
    "RESOURCE_EXHAUSTED",
    "500",
    "INTERNAL",
    "502",
    "BAD_GATEWAY",
    "503",
    "UNAVAILABLE",
    "504",
    "DEADLINE_EXCEEDED",
    "TIMEOUT",
    "TIMED OUT",
)

def _parse_retry_delay(error_message: str) -> float |None:
    """Đọc thời gian chờ Gemini API gợi ý (nếu có) từ error message."""
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", error_message, re.IGNORECASE)
    if match:
        return float(match.group(1))

    match = re.search(r"'retryDelay':\s*'(\d+(?:\.\d+)?)s'", error_message)
    if match:
        return float(match.group(1))

    return None

def _is_retryable_error(exc: Exception) -> bool:
    """Phân loại lỗi tạm thời (nên retry) vs lỗi dữ liệu/quyền (fail-fast)."""
    if isinstance(exc, ValueError):
        return False
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    
    upper_msg = str(exc).upper()
    if any(marker in upper_msg for marker in _NON_RETRYABLE_MARKERS):
        return False
    
    return any(marker in upper_msg for marker in _RETRYABLE_MARKERS)

class V2EmbeddingService:

    def __init__(
        self, 
        config: EmbeddingConfig | None = None, 
        client: EmbeddingClient | None = None, 
        api_key: str | None = None,
        sleep_fn: Callable[[float], None] = time.sleep
    ) -> None:
        self.config = config or EmbeddingConfig()
        self._client: EmbeddingClient = (
            client
            if client is not None
            else GeminiEmbeddingClient(config=self.config, api_key=api_key)
        )
        self._sleep = sleep_fn

    def _validate_and_prepare_vector(self, vector: Sequence[float]) -> list[float]:
        if len(vector) != self.config.dimensions:
            raise ValueError(
                f"Embedding vector length ({len(vector)}) does not match "
                f"configured dimensions ({self.config.dimensions})."
            )

        cleaned: list[float] = []

        for idx, value in enumerate(vector):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Embedding vector {idx} must be a finite number")
            cleaned.append(float(value))

        if not self.config.normalize:
            return cleaned

        norm = math.sqrt(sum(v * v for v in cleaned))
        if not math.isfinite(norm) or norm == 0.0:
            raise ValueError("Cannot L2-normalize a zero or non-finite embedding vector.")
        
        return [v/ norm for v in cleaned]
    
    def _compute_retry_delay(self, exc: Exception, retry_index: int) -> float:
        suggested = _parse_retry_delay(str(exc))
        if suggested is not None:
            base_delay = suggested
        else:
            base_delay = self.config.initial_retry_delay * (2 ** retry_index)

        capped = min(base_delay, self.config.max_retry_delay)
        remaining_headroom = self.config.max_retry_delay - capped
        jitter = random.uniform(0.0, min(1.0, remaining_headroom)) if remaining_headroom > 0 else 0.0
        return capped + jitter

    def _execute_with_retry(self, operation: Callable[[], T], operation_name: str) -> T:
        # max_retries=0 => chạy 1 lần (attempt=0); max_retries=5 => tối đa 6 lần
        for attempt in range(self.config.max_retries + 1):
            try:
                return operation()
            except Exception as exc:
                if not _is_retryable_error(exc) or attempt >= self.config.max_retries:
                    raise

                delay = self._compute_retry_delay(exc, attempt)
                logger.warning(
                    "%s failed (attempt %d/%d): %s. Retrying in %.2fs",
                    operation_name,
                    attempt + 1,
                    self.config.max_retries + 1,
                    exc,
                    delay,
                )
                if delay > 0:
                    self._sleep(delay)

        raise RuntimeError(f"{operation_name} exited retry loop unexpectedly.")

    def embed_chunks(self, chunking_result: ChunkingResult) -> EmbeddingResult:
        chunks = chunking_result.chunks
        if not chunks:
            return EmbeddingResult(
                document_id=chunking_result.document_id,
                embeddings=(),
                model=self.config.model,
                dimensions=self.config.dimensions,
                task_type="RETRIEVAL_DOCUMENT",
                total_embedded=0,
            )
        
        texts: list[str] = []
        seen_ids: set[str] = set()
        seen_indices: set[int] = set()

        for chunk in chunks:
            if not isinstance(chunk.embedding_text, str) or not chunk.embedding_text.strip():
                raise ValueError(f"Chunk {chunk.chunk_id!r} (index={chunk.chunk_index}) has empty embedding_text.")

            if chunk.chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id in ChunkResult: {chunk.chunk_id!r}")
            if chunk.chunk_index in seen_indices:
                raise ValueError(f"Duplicate chunk_index in ChunkingResult: {chunk.chunk_index}")
            seen_ids.add(chunk.chunk_id)
            seen_indices.add(chunk.chunk_index)
            texts.append(chunk.embedding_text)

        batch_size = self.config.batch_size
        total_batches = (len(texts) + batch_size - 1) // batch_size
        all_vectors: list[list[float]] = []

        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            batch_num = start // batch_size + 1

            logger.info(
                "V2 embedding batch %d/%d (%d chunks)",
                batch_num,
                total_batches,
                len(batch_texts),
            )

            raw_vectors = self._execute_with_retry(
                lambda b=batch_texts: self._client.embed_documents(b),
                f"embed_batch {batch_num}/{total_batches}",
            )

            if len(raw_vectors) != len(batch_texts):
                raise ValueError(
                    f"Batch {batch_num}/{total_batches} returned {len(raw_vectors)} vectors "
                    f"for {len(batch_texts)} chunks."
                )

            all_vectors.extend(
                self._validate_and_prepare_vector(vec) for vec in raw_vectors
            )

            # Chỉ sleep giữa các batch (không sleep sau batch cuối cùng)
            if self.config.inter_batch_delay > 0 and start + batch_size < len(texts):
                self._sleep(self.config.inter_batch_delay)

        chunk_embeddings = tuple(
            ChunkEmbedding(
                chunk_id=chunk.chunk_id,
                chunk_index=chunk.chunk_index,
                vector=tuple(vec)
            )
            for chunk, vec in zip(chunks, all_vectors)
        )

        return EmbeddingResult(
            document_id=chunking_result.document_id,
            embeddings=chunk_embeddings,
            model=self.config.model,
            dimensions=self.config.dimensions,
            task_type="RETRIEVAL_DOCUMENT",
            total_embedded=len(chunk_embeddings),
        )
        
    def embed_query(self, query: str) -> list[float]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query text must be a non-empty string.")

        raw_vector = self._execute_with_retry(
            lambda: self._client.embed_query(query),
            "embed_query",
        )
        return self._validate_and_prepare_vector(raw_vector)
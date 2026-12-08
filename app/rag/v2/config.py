from __future__ import annotations
import math
from dataclasses import dataclass

ALLOWED_EMBEDDING_TASK_TYPES = frozenset(
    {"RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"}
)


@dataclass(frozen=True)
class ChunkingConfig:
    text_chunk_size: int = 1200
    text_chunk_overlap: int = 200
    table_max_rows: int = 12
    table_max_chars: int = 2500
    min_text_chunk_size: int = 150

    def __post_init__(self):
        if self.text_chunk_size <= 0:
            raise ValueError("text_chunk_size must be positive")
        if not 0 <= self.text_chunk_overlap < self.text_chunk_size:
            raise ValueError("text_chunk_overlap must be smaller than text_chunk_size")
        if self.table_max_rows <= 0 or self.table_max_chars <= 0:
            raise ValueError("table chunk limits must be positive")



@dataclass(frozen=True)
class EmbeddingConfig:
    # --- Model configuration ---
    model: str = "models/gemini-embedding-001"
    dimensions: int = 768
    task_type: str = "RETRIEVAL_DOCUMENT"
    normalize: bool = True

    # --- Operational configuration (batching / retry / rate-limit) ---
    batch_size: int = 10
    max_retries: int = 5
    initial_retry_delay: float = 2.0
    max_retry_delay: float = 60.0
    inter_batch_delay: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string.")
        if isinstance(self.dimensions, bool) or not isinstance(self.dimensions, int) or self.dimensions <= 0:
            raise ValueError("dimensions must be a positive integer.")
        if self.task_type not in ALLOWED_EMBEDDING_TASK_TYPES:
            raise ValueError(f"task_type must be one of {sorted(ALLOWED_EMBEDDING_TASK_TYPES)}.")
        if not isinstance(self.normalize, bool):
            raise ValueError("normalize must be a boolean.")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if isinstance(self.max_retries, bool) or not isinstance(self.max_retries, int) or self.max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if isinstance(self.initial_retry_delay, bool) or not isinstance(self.initial_retry_delay, (int, float)) or not math.isfinite(self.initial_retry_delay) or self.initial_retry_delay < 0:
            raise ValueError("initial_retry_delay must be a finite number >= 0.")
        if isinstance(self.max_retry_delay, bool) or not isinstance(self.max_retry_delay, (int, float)) or not math.isfinite(self.max_retry_delay) or self.max_retry_delay < self.initial_retry_delay:
            raise ValueError("max_retry_delay must be a finite number >= initial_retry_delay.")
        if isinstance(self.inter_batch_delay, bool) or not isinstance(self.inter_batch_delay, (int, float)) or not math.isfinite(self.inter_batch_delay) or self.inter_batch_delay < 0:
            raise ValueError("inter_batch_delay must be a finite number >= 0.")

@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int = 5
    min_similarity: float | None = None
    pipeline_version: str | None = "v2"

    def __post_init__(self) -> None:
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        if self.min_similarity is not None:
            if (
                isinstance(self.min_similarity, bool)
                or not isinstance(self.min_similarity, (int, float))
                or not math.isfinite(self.min_similarity)
                or not -1.0 <= self.min_similarity <= 1.0
            ):
                raise ValueError("min_similarity must be a finite number in [-1.0, 1.0].")
        if self.pipeline_version is not None:
            if not isinstance(self.pipeline_version, str) or not self.pipeline_version.strip():
                raise ValueError("pipeline_version must be a non-empty string or None.")

@dataclass(frozen=True)
class GenerationConfig:
    model: str = "gemini-3.5-flash-lite"
    temperature: float = 0.2
    thinking_level: str | None = "minimal"
    timeout: float = 30.0
    max_retries: int = 1
    max_context_chunks: int = 6
    max_excerpt_chars: int = 200

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string.")
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or not 0.0 <= self.temperature <= 2.0
        ):
            raise ValueError("temperature must be a finite number in [0.0, 2.0].")
        if self.thinking_level is not None:
            if not isinstance(self.thinking_level, str) or not self.thinking_level.strip():
                raise ValueError("thinking_level must be a non-empty string or None.")
        if (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, (int, float))
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise ValueError("timeout must be a finite number > 0.")
        if isinstance(self.max_retries, bool) or not isinstance(self.max_retries, int) or self.max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer.")
        if (
            isinstance(self.max_context_chunks, bool)
            or not isinstance(self.max_context_chunks, int)
            or self.max_context_chunks < 1
        ):
            raise ValueError("max_context_chunks must be a positive integer.")
        if (
            isinstance(self.max_excerpt_chars, bool)
            or not isinstance(self.max_excerpt_chars, int)
            or self.max_excerpt_chars < 20
        ):
            raise ValueError("max_excerpt_chars must be an integer >= 20.")
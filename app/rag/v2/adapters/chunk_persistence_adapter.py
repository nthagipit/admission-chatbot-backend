from __future__ import annotations

import json
import math
import numbers
from collections.abc import Sequence
from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session

from app.models.document_chunk_model import DocumentChunk
from app.rag.v2.schemas.chunk_schema import ChunkMetadata, ChunkRecord, ChunkingResult


class ChunkPersistenceAdapter:
    """
    Adapt V2 chunking outputs (ChunkRecord + externally computed embeddings)
    into SQLAlchemy DocumentChunk ORM objects and replace a document's chunks
    within a caller-managed database transaction.

    Boundaries:
    - Does NOT call Gemini or generate embeddings.
    - Does NOT extract or chunk PDFs.
    - Does NOT modify KnowledgeDocument.status.
    - Does NOT call db.commit() or db.rollback().
    """

    def __init__(
        self,
        *,
        expected_embedding_dim: int = 768,
        pipeline_version: str = "v2",
    ) -> None:
        if (
            isinstance(expected_embedding_dim, bool)
            or not isinstance(expected_embedding_dim, int)
            or expected_embedding_dim <= 0
        ):
            raise ValueError("expected_embedding_dim must be a positive integer.")
        if not isinstance(pipeline_version, str) or not pipeline_version.strip():
            raise ValueError("pipeline_version must be a non-empty string.")

        self.expected_embedding_dim = expected_embedding_dim
        self.pipeline_version = pipeline_version

    @staticmethod
    def _validate_document_id(document_id: Any) -> str:
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must be a non-empty string.")
        return document_id

    @staticmethod
    def _validate_chunk_id(chunk_id: Any) -> str:
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("chunk_id must be a valid UUID string.")
        try:
            UUID(chunk_id)
        except (ValueError, AttributeError, TypeError) as exc:
            raise ValueError(f"Invalid chunk_id UUID: {chunk_id!r}") from exc
        if len(chunk_id) > 36:
            raise ValueError(f"chunk_id exceeds 36 characters: {chunk_id!r}")
        return chunk_id

    @staticmethod
    def _resolve_page_number(metadata: dict[str, Any]) -> int | None:
        page_start = metadata.get("page_start")
        if (
            not isinstance(page_start, bool)
            and isinstance(page_start, int)
            and page_start > 0
        ):
            return page_start

        source_pages = metadata.get("source_pages")
        if isinstance(source_pages, list):
            for page in source_pages:
                if (
                    not isinstance(page, bool)
                    and isinstance(page, int)
                    and page > 0
                ):
                    return page

        return None

    def _validate_and_normalize_vector(
        self,
        vector: Any,
        *,
        position: int,
    ) -> list[float]:
        if vector is None or isinstance(vector, (str, bytes, bytearray, dict)):
            raise ValueError(
                f"Embedding at index {position} must be a numeric sequence."
            )

        if hasattr(vector, "tolist") and callable(vector.tolist):
            raw_values = vector.tolist()
        elif isinstance(vector, Sequence):
            raw_values = list(vector)
        else:
            raise ValueError(
                f"Embedding at index {position} must be a numeric sequence."
            )

        if not isinstance(raw_values, list):
            raise ValueError(
                f"Embedding at index {position} must be a 1D numeric sequence."
            )

        if len(raw_values) != self.expected_embedding_dim:
            raise ValueError(
                f"Embedding at index {position} has dimension {len(raw_values)}, "
                f"expected {self.expected_embedding_dim}."
            )

        normalized: list[float] = []
        for dim_idx, value in enumerate(raw_values):
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise ValueError(
                    f"Embedding at index {position}, dim {dim_idx} has invalid type "
                    f"{type(value).__name__}."
                )
            fval = float(value)
            if not math.isfinite(fval):
                raise ValueError(
                    f"Embedding at index {position}, dim {dim_idx} contains "
                    f"non-finite value: {value!r}."
                )
            normalized.append(fval)

        return normalized

    @staticmethod
    def _extract_chunk_list(
        chunks: ChunkingResult | Sequence[ChunkRecord],
        document_id: str,
    ) -> list[ChunkRecord]:
        if isinstance(chunks, ChunkingResult):
            if chunks.document_id is not None and chunks.document_id != document_id:
                raise ValueError(
                    f"ChunkingResult.document_id ({chunks.document_id!r}) "
                    f"does not match document_id ({document_id!r})."
                )
            chunk_list = list(chunks.chunks)
        elif isinstance(chunks, Sequence) and not isinstance(chunks, (str, bytes)):
            chunk_list = list(chunks)
        else:
            raise ValueError(
                "chunks must be a ChunkingResult or a sequence of ChunkRecord."
            )

        if not chunk_list:
            raise ValueError("chunks must not be empty.")

        for idx, record in enumerate(chunk_list):
            if not isinstance(record, ChunkRecord):
                raise ValueError(
                    f"Item at index {idx} is not a ChunkRecord "
                    f"(got {type(record).__name__})."
                )

        return chunk_list

    @staticmethod
    def _extract_embedding_list(
        embeddings: Sequence[Sequence[float]],
    ) -> list[Any]:
        if embeddings is None or isinstance(embeddings, (str, bytes, bytearray, dict)):
            raise ValueError("embeddings must be a non-empty sequence of vectors.")

        if hasattr(embeddings, "tolist") and callable(embeddings.tolist):
            embedding_list = embeddings.tolist()
        elif isinstance(embeddings, Sequence):
            embedding_list = list(embeddings)
        else:
            raise ValueError("embeddings must be a non-empty sequence of vectors.")

        if not isinstance(embedding_list, list) or not embedding_list:
            raise ValueError("embeddings must not be empty.")

        return embedding_list

    @staticmethod
    def _assert_no_non_finite_floats(value: Any, *, path: str = "metadata") -> None:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(
                f"Metadata contains non-finite float at {path}: {value!r} (not valid JSON)."
            )
        if isinstance(value, dict):
            for k, v in value.items():
                ChunkPersistenceAdapter._assert_no_non_finite_floats(v, path=f"{path}.{k}")
        elif isinstance(value, (list, tuple)):
            for i, v in enumerate(value):
                ChunkPersistenceAdapter._assert_no_non_finite_floats(v, path=f"{path}[{i}]")

    def build_metadata(
        self,
        record: ChunkRecord,
        document_id: str,
    ) -> dict[str, Any]:
        """
        Serialize ChunkMetadata preserving all standard and extra fields,
        then attach backward-compatible aliases without mutating the input
        record or overwriting existing non-None keys.

        Backward-compatible aliases (added only when missing or None):
        - page_number: page_start, fallback to first positive int in source_pages
        - content_type: record.chunk_type
        - chunk_id: record.chunk_id
        - pipeline_version: self.pipeline_version

        If an alias key already exists with a non-None value, the original
        metadata value is preserved as-is.
        """
        self._validate_document_id(document_id)
        if not isinstance(record, ChunkRecord):
            raise ValueError("record must be a ChunkRecord.")
        if not isinstance(record.metadata, ChunkMetadata):
            raise ValueError("record.metadata must be a ChunkMetadata instance.")

        if record.document_id is not None and record.document_id != document_id:
            raise ValueError(
                f"ChunkRecord.document_id ({record.document_id!r}) "
                f"does not match document_id ({document_id!r})."
            )
        if (
            record.metadata.document_id is not None
            and record.metadata.document_id != document_id
        ):
            raise ValueError(
                f"ChunkMetadata.document_id ({record.metadata.document_id!r}) "
                f"does not match document_id ({document_id!r})."
            )

        raw_metadata = record.metadata.model_dump(mode="python")
        self._assert_no_non_finite_floats(raw_metadata)

        try:
            serialized = record.metadata.model_dump(mode="json")
        except Exception as exc:
            raise ValueError(
                f"Metadata for chunk {record.chunk_id!r} is not JSON-serializable: {exc}"
            ) from exc

        metadata: dict[str, Any] = dict(serialized)

        if metadata.get("document_id") is None:
            metadata["document_id"] = document_id

        if metadata.get("page_number") is None:
            metadata["page_number"] = self._resolve_page_number(metadata)

        if metadata.get("content_type") is None:
            metadata["content_type"] = record.chunk_type

        if metadata.get("chunk_id") is None:
            metadata["chunk_id"] = record.chunk_id

        if metadata.get("pipeline_version") is None:
            metadata["pipeline_version"] = self.pipeline_version

        try:
            json.dumps(metadata, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Metadata for chunk {record.chunk_id!r} failed JSON validation: {exc}"
            ) from exc

        return metadata

    def build_orm_chunks(
        self,
        *,
        document_id: str,
        chunks: ChunkingResult | Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]],
    ) -> list[DocumentChunk]:
        """
        Fail-fast validate all inputs and build DocumentChunk ORM instances
        in memory without touching the database.
        """
        self._validate_document_id(document_id)
        chunk_list = self._extract_chunk_list(chunks, document_id)
        embedding_list = self._extract_embedding_list(embeddings)

        if len(embedding_list) != len(chunk_list):
            raise ValueError(
                f"Embedding count ({len(embedding_list)}) does not match "
                f"chunk count ({len(chunk_list)})."
            )

        seen_indices: set[int] = set()
        seen_ids: set[str] = set()
        orm_chunks: list[DocumentChunk] = []

        for position in range(len(chunk_list)):
            record = chunk_list[position]
            raw_vector = embedding_list[position]

            chunk_id = self._validate_chunk_id(record.chunk_id)
            canonical_chunk_id = str(UUID(chunk_id))
            if canonical_chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id detected: {chunk_id!r}")
            seen_ids.add(canonical_chunk_id)

            if (
                isinstance(record.chunk_index, bool)
                or not isinstance(record.chunk_index, int)
                or record.chunk_index < 0
            ):
                raise ValueError(
                    f"Invalid chunk_index at position {position}: {record.chunk_index!r}"
                )
            if record.chunk_index in seen_indices:
                raise ValueError(
                    f"Duplicate chunk_index detected: {record.chunk_index}"
                )
            seen_indices.add(record.chunk_index)

            if not isinstance(record.content, str) or not record.content.strip():
                raise ValueError(
                    f"Chunk {chunk_id!r} has empty content."
                )

            if (
                not isinstance(record.embedding_text, str)
                or not record.embedding_text.strip()
            ):
                raise ValueError(
                    f"Chunk {chunk_id!r} has empty embedding_text."
                )

            metadata = self.build_metadata(record, document_id)
            vector = self._validate_and_normalize_vector(
                raw_vector,
                position=position,
            )

            orm_chunks.append(
                DocumentChunk(
                    id=chunk_id,
                    document_id=document_id,
                    chunk_index=record.chunk_index,
                    content=record.content,
                    embedding_text=record.embedding_text,
                    embedding=vector,
                    chunk_metadata=metadata,
                )
            )

        return orm_chunks

    def replace_document_chunks(
        self,
        db: Session,
        *,
        document_id: str,
        chunks: ChunkingResult | Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]],
    ) -> list[DocumentChunk]:
        """
        Replace all existing DocumentChunk rows for document_id within the
        caller's active transaction.

        Execution order:
        1. Fail-fast build_orm_chunks() before any DB operation.
        2. DELETE existing chunks for document_id.
        3. db.flush() so DELETE executes before INSERT.
        4. db.add_all(orm_chunks).
        5. db.flush() to surface constraint/FK errors immediately.

        Never calls db.commit() or db.rollback(); caller owns the transaction.
        """
        orm_chunks = self.build_orm_chunks(
            document_id=document_id,
            chunks=chunks,
            embeddings=embeddings,
        )

        db.query(DocumentChunk).filter(
            DocumentChunk.document_id == document_id
        ).delete(synchronize_session=False)
        db.flush()

        db.add_all(orm_chunks)
        db.flush()

        return orm_chunks

from __future__ import annotations

from typing import Any
from dataclasses import dataclass


@dataclass(frozen=True)
class Citation:
    document_id: str
    document_title: str
    chunk_id: str
    page_number: int | None = None
    source_pages: tuple[int, ...] = ()
    section: str | None = None
    excerpt: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, str) or not self.document_id.strip():
            raise ValueError("document_id must be a non-empty string.")
        if not isinstance(self.document_title, str) or not self.document_title.strip():
            raise ValueError("document_title must be a non-empty string.")
        if not isinstance(self.chunk_id, str) or not self.chunk_id.strip():
            raise ValueError("chunk_id must be a non-empty string.")
        if self.page_number is not None:
            if isinstance(self.page_number, bool) or not isinstance(self.page_number, int) or self.page_number < 1:
                raise ValueError("page_number must be a positive integer or None.")
        if not isinstance(self.source_pages, tuple):
            raise ValueError("source_pages must be a tuple of positive integers.")
        for p in self.source_pages:
            if isinstance(p, bool) or not isinstance(p, int) or p < 1:
                raise ValueError("Each item in source_pages must be a positive integer.")
        if not isinstance(self.excerpt, str):
            raise ValueError("excerpt must be a string.")
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "document_title": self.document_title,
            "chunk_id": self.chunk_id,
            "page_number": self.page_number,
            "source_pages": list(self.source_pages),
            "section": self.section,
            "excerpt": self.excerpt,
        }

@dataclass(frozen=True)
class GenerationResult:
    answer: str
    citations: tuple[Citation, ...] = ()
    is_fallback: bool = False
    model: str = "gemini-3.5-flash-lite"
    used_chunk_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.answer, str) or not self.answer.strip():
            raise ValueError("answer must be a non-empty string.")
        if not isinstance(self.citations, tuple):
            raise ValueError("citations must be a tuple of Citation.")
        if not isinstance(self.is_fallback, bool):
            raise ValueError("is_fallback must be a boolean.")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string.")
        if not isinstance(self.used_chunk_ids, tuple):
            raise ValueError("used_chunk_ids must be a tuple of chunk IDs.")

    def to_response_dict(self) -> dict[str, Any]:
        """Định dạng tương thích trực tiếp với response_message() trong conversation_service."""
        return {
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "is_fallback": self.is_fallback,
            "model": self.model,
        }
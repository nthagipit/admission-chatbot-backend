from __future__ import annotations

from app.rag.v2.generation.prompts import (
    FALLBACK_ERROR_ANSWER,
    FALLBACK_NO_INFO_ANSWER,
    NO_INFO_SIGNAL_PHRASE,
    build_v2_prompt,
    format_chat_history,
)
from app.rag.v2.schemas.generation_schema import Citation, GenerationResult
from collections.abc import Sequence, Iterator
from app.rag.v2.generation.llm_client import LLMClient, GeminiLLMClient
from app.rag.v2.config import GenerationConfig
from app.rag.v2.schemas.retrieval_schema import RetrievalChunk, RetrievalResult
import logging

logger = logging.getLogger(__name__)

def _format_page_display(chunk: RetrievalChunk) -> str:
    if chunk.source_pages:
        return ", ".join(str(p) for p in chunk.source_pages)
    if chunk.page_number is not None:
        return str(chunk.page_number)
    return "Không rõ trang"

def _make_excerpt(content: str, max_chars: int) -> str:
    cleaned = " ".join(content.split())
    if len(cleaned) <= max_chars:
        return cleaned

    return cleaned[: max_chars - 3].rstrip() + "..."

class V2GeneratorService:
    
    def __init__(
        self, 
        config: GenerationConfig | None = None, 
        client : LLMClient | None = None, 
        api_key: str| None = None
    ) -> None:
        self.config = config or GenerationConfig()
        self._client: LLMClient = (client if client is not None else GeminiLLMClient(config=self.config, api_key=api_key))

    def format_context(self, chunks: Sequence[RetrievalChunk]) -> str:
        if not chunks:
            return "Không tìm thấy đoạn tài liệu phù hợp."
        
        parts: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            pages_str = _format_page_display(chunk)
            section_part = f", Mục: {chunk.section}" if chunk.section else ""
            parts.append(
                f"--- Đoạn {idx} (Tài liệu: {chunk.document_title}, Trang: {pages_str}{section_part}) ---\n"
                f"{chunk.content.strip()}"
            )
        return "\n\n".join(parts)

    def extract_citations(self, chunks: Sequence[RetrievalChunk]) -> tuple[Citation, ...]:
        citations: list[Citation] = []
        seen: set[tuple[str, tuple[int, ...], str | None]] = set()

        for chunk in chunks:
            pages_key = chunk.source_pages if chunk.source_pages else (
                (chunk.page_number,) if chunk.page_number is not None else ()
            )
            dedup_key = (chunk.document_id, pages_key, chunk.section)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            citations.append(
                Citation(
                    document_id=chunk.document_id,
                    document_title=chunk.document_title,
                    chunk_id=chunk.chunk_id,
                    page_number=chunk.page_number,
                    source_pages=chunk.source_pages,
                    section=chunk.section,
                    excerpt=_make_excerpt(chunk.content, self.config.max_excerpt_chars),
                )
            )
        return tuple(citations)
    
    def generate(
        self,
        retrieval_result: RetrievalResult,
        *,
        chat_history: Sequence[dict[str, str]] | None = None,
        user_query: str | None = None,
    ) -> GenerationResult:
        if not retrieval_result.has_sufficient_evidence:
            return GenerationResult(
                answer=FALLBACK_NO_INFO_ANSWER,
                citations=(),
                is_fallback=True,
                model=self.config.model,
                used_chunk_ids=(),
            )

        selected = retrieval_result.chunks[: self.config.max_context_chunks]
        context = self.format_context(selected)
        history_text = format_chat_history(chat_history)
        effective_query = user_query if (isinstance(user_query, str) and user_query.strip()) else retrieval_result.query
        prompt = build_v2_prompt(query=effective_query, context=context, chat_history=history_text)

        try:
            raw_answer = self._client.invoke(prompt).strip()
        except Exception as exc:
            logger.error("V2 LLM invoke failed: %s", exc, exc_info=True)
            return GenerationResult(
                answer=FALLBACK_ERROR_ANSWER,
                citations=(),
                is_fallback=True,
                model=self.config.model,
                used_chunk_ids=tuple(c.chunk_id for c in selected),
            )

        if not raw_answer or NO_INFO_SIGNAL_PHRASE in raw_answer:
            return GenerationResult(
                answer=raw_answer if raw_answer else FALLBACK_NO_INFO_ANSWER,
                citations=(),
                is_fallback=True,
                model=self.config.model,
                used_chunk_ids=tuple(c.chunk_id for c in selected),
            )

        return GenerationResult(
            answer=raw_answer,
            citations=self.extract_citations(selected),
            is_fallback=False,
            model=self.config.model,
            used_chunk_ids=tuple(c.chunk_id for c in selected),
        )

    def generate_stream(
        self,
        retrieval_result: RetrievalResult,
        *,
        chat_history: Sequence[dict[str, str]] | None = None,
        user_query: str | None = None,
    ) -> Iterator[str]:
        if not retrieval_result.has_sufficient_evidence:
            yield FALLBACK_NO_INFO_ANSWER
            return

        selected = retrieval_result.chunks[: self.config.max_context_chunks]
        context = self.format_context(selected)
        history_text = format_chat_history(chat_history)
        effective_query = user_query if (isinstance(user_query, str) and user_query.strip()) else retrieval_result.query
        prompt = build_v2_prompt(query=effective_query, context=context, chat_history=history_text)

        try:
            yielded_any = False
            for token in self._client.stream(prompt):
                if token:
                    yielded_any = True
                    yield token
            if not yielded_any:
                yield FALLBACK_NO_INFO_ANSWER
        except Exception as exc:
            logger.error("V2 LLM stream failed: %s", exc, exc_info=True)
            yield FALLBACK_ERROR_ANSWER
import re
from app.rag.v2.adapters.chunk_persistence_adapter import ChunkPersistenceAdapter
from app.rag.v2.pipeline import run_v2_pipeline
from app.models.document_chunk_model import DocumentChunk
from collections.abc import Iterator, Sequence
from typing import Any
from sqlalchemy.orm import Session
from app.rag.v2.config import EmbeddingConfig, RetrievalConfig, GenerationConfig
from app.rag.v2.embedding import V2EmbeddingService
from app.rag.v2.generation import V2GeneratorService
from app.rag.v2.retrieval import V2VectorRetriever
from functools import lru_cache


@lru_cache
def _get_v2_components() -> tuple[V2VectorRetriever, V2GeneratorService]:
    embedding_service = V2EmbeddingService(config=EmbeddingConfig())
    retriever = V2VectorRetriever(
        embedding_service=embedding_service,
        config=RetrievalConfig(top_k=6, min_similarity=None, pipeline_version="v2")
    )
    generator = V2GeneratorService(config=GenerationConfig())
    return retriever, generator

_FOLLOW_UP_MARKERS: tuple[str, ...] = (
    "ngành đó",
    "ngành này",
    "chương trình đó",
    "chương trình này",
    "trường đó",
    "phương thức đó",
    "phương thức này",
    "năm đó",
    "thì sao",
    "còn ",
    "thế còn",
    "vậy còn",
    "như vậy",
    "ở trên",
    "vừa nêu",
    "vừa rồi",
)
_PRONOUN_RE = re.compile(r"\b(nó|đó|này|kia|ấy)\b", re.IGNORECASE)


def _is_follow_up_query(cleaned: str) -> bool:
    lower = cleaned.lower()
    word_count = len(cleaned.split())
    return (
        any(marker in lower for marker in _FOLLOW_UP_MARKERS)
        or bool(_PRONOUN_RE.search(lower))
        or word_count <= 5
    )


def build_contextual_retrieval_query(
    query_text: str,
    chat_history: Sequence[dict[str, str]] | None = None,
) -> str:
    """
    Chỉ bổ sung ngữ cảnh câu hỏi trước đó khi câu hiện tại mang tính nối tiếp
    (có đại từ/từ nối tiếp hoặc quá ngắn). Câu hỏi độc lập giữ nguyên không rewrite.
    Với chuỗi nhiều lượt nối tiếp (Lượt 1 -> Lượt 2 -> Lượt 3), lùi tối đa tới câu hỏi
    gốc (anchor) trong cửa sổ lịch sử để không mất tên ngành/chủ thể chính.
    """
    cleaned = query_text.strip()
    if not cleaned or not chat_history:
        return query_text

    if not _is_follow_up_query(cleaned):
        return query_text

    prior_user_queries: list[str] = []
    for msg in reversed(chat_history):
        if isinstance(msg, dict) and str(msg.get("role", "")).strip().lower() == "user":
            content = " ".join(str(msg.get("content", "")).split())
            if content:
                prior_user_queries.append(content)
                # Dừng ngay khi chạm câu hỏi gốc (không phải follow-up)
                if not _is_follow_up_query(content):
                    break

    if not prior_user_queries:
        return query_text

    prior_context = "\n".join(reversed(prior_user_queries))
    return f"{prior_context}\nCâu hỏi nối tiếp: {cleaned}"


def answer_with_v2(
    query_text: str,
    db: Session,
    top_k: int = 6,
    chat_history: Sequence[dict[str, str]] | None = None,
) -> dict[str, Any]:
    retriever, generator = _get_v2_components()
    retrieval_query = build_contextual_retrieval_query(query_text, chat_history)
    retrieval_result = retriever.retrieve(db, retrieval_query, top_k=top_k)
    gen_result = generator.generate(
        retrieval_result,
        chat_history=chat_history,
        user_query=query_text,
    )
    return {
        "answer": gen_result.answer,
        "citations": [c.to_dict() for c in gen_result.citations]
    }

def stream_answer_with_v2(
    query_text: str,
    db: Session,
    top_k: int = 6,
    chat_history: Sequence[dict[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], Iterator[str]]:
    retriever, generator = _get_v2_components()
    retrieval_query = build_contextual_retrieval_query(query_text, chat_history)
    retrieval_result = retriever.retrieve(db, retrieval_query, top_k=top_k)
    selected = retrieval_result.chunks[: generator.config.max_context_chunks]
    citations = (
        [c.to_dict() for c in generator.extract_citations(selected)]
        if retrieval_result.has_sufficient_evidence
        else []
    )
    return citations, generator.generate_stream(
        retrieval_result,
        chat_history=chat_history,
        user_query=query_text,
    )

def build_v2_orm_chunks_from_pdf(
    pdf_path: str,
    *,
    document_id: str,
    document_title: str,
) -> tuple[list[DocumentChunk], int]:
    """
    Chạy Phase 2 (pure compute + Gemini embedding, KHÔNG mở DB session) cho Admin ingestion V2:
        PDF -> run_v2_pipeline() -> V2EmbeddingService -> to_vectors_for() -> build_orm_chunks()
    Trả về (list[DocumentChunk], total_pages) để Session B finalize atomically.
    """
    pipeline_result = run_v2_pipeline(pdf_path,document_id=document_id,document_title=document_title)

    if not pipeline_result.chunks:
        raise ValueError("No chunk is created from this PDF.")

    embedding_service = V2EmbeddingService(config=EmbeddingConfig())
    embedding_result = embedding_service.embed_chunks(pipeline_result.chunking_result)
    vectors = embedding_result.to_vectors_for(pipeline_result.chunks)

    adapter = ChunkPersistenceAdapter(expected_embedding_dim=embedding_service.config.dimensions)

    chunk_objects = adapter.build_orm_chunks(
        document_id=document_id,
        chunks=pipeline_result.chunking_result,
        embeddings=vectors
    )

    return chunk_objects, pipeline_result.total_pages
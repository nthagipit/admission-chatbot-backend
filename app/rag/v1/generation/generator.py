import logging
from typing import Any
from app.rag.v1.generation.prompts import CONTEXT_PROMPT
from app.rag.v1.generation.llm_builder import llm_builder, llm_fast_builder

logger = logging.getLogger(__name__)

FALLBACK_NO_INFO_ANSWER = (
    "Thông tin này hiện chưa có trong tài liệu tuyển sinh được cung cấp. "
    "Bạn vui lòng liên hệ phòng tuyển sinh để được giải đáp chi tiết."
)

FALLBACK_ERROR_ANSWER = (
    "Hệ thống đang gặp sự cố tạm thời khi kết nối với mô hình AI. "
    "Bạn vui lòng thử lại sau giây lát hoặc liên hệ phòng tuyển sinh."
)


def _format_page_display(chunk: dict[str, Any]) -> str:
    """Định dạng chuỗi hiển thị trang (hỗ trợ nhiều trang nguồn liên tiếp)."""
    source_pages = chunk.get("source_pages")
    if source_pages and isinstance(source_pages, list):
        valid_pages = [str(p) for p in source_pages if p is not None]
        if valid_pages:
            return ", ".join(valid_pages)
    page = chunk.get("page_number")
    if page is not None:
        return str(page)
    return "Không rõ trang"


def format_context(chunks: list[dict[str, Any]]) -> str:
    """
    Gộp nội dung các chunk thành chuỗi ngữ cảnh đưa vào prompt.
    Bao gồm tên tài liệu, trang (hỗ trợ đa trang) và mục (section).
    """
    if not chunks:
        return "Không tìm thấy tài liệu phù hợp."

    formatted_chunks = []
    for idx, chunk in enumerate(chunks, 1):
        pages_str = _format_page_display(chunk)
        doc_title = chunk.get("document_title") or "Tài liệu tuyển sinh"
        section = chunk.get("section")
        section_info = f", Mục: {section}" if section else ""
        content = chunk.get("content", "").strip()

        formatted_chunks.append(
            f"--- Đoạn {idx} (Tài liệu: {doc_title}, Trang: {pages_str}{section_info}) ---\n{content}"
        )
    return "\n\n".join(formatted_chunks)


def extract_citations(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Trích xuất danh sách nguồn không trùng lặp (document_title, page_number, source_pages, section).
    Hỗ trợ merged citations từ quá trình cross-document deduplication trong retriever.
    """
    citations = []
    seen = set()

    for chunk in chunks:
        # Nếu chunk đã được gom merged citations từ các tài liệu trùng lặp
        chunk_cits = chunk.get("citations")
        if chunk_cits and isinstance(chunk_cits, list):
            target_cits = chunk_cits
        else:
            doc_title = chunk.get("document_title") or "Tài liệu tuyển sinh"
            doc_id = chunk.get("document_id")
            page_num = chunk.get("page_number")
            source_pages = chunk.get("source_pages") or ([page_num] if page_num is not None else [])
            section = chunk.get("section")
            target_cits = [{
                "document_id": doc_id,
                "document_title": doc_title,
                "page_number": page_num,
                "source_pages": source_pages,
                "section": section,
            }]

        for cit in target_cits:
            doc_title = cit.get("document_title") or "Tài liệu tuyển sinh"
            doc_id = cit.get("document_id")
            page_num = cit.get("page_number")
            source_pages = cit.get("source_pages") or ([page_num] if page_num is not None else [])
            section = cit.get("section")
            key = (doc_title, tuple(source_pages) if source_pages else page_num)
            if key not in seen:
                seen.add(key)
                citations.append({
                    "document_id": doc_id,
                    "document_title": doc_title,
                    "page_number": page_num,
                    "source_pages": source_pages,
                    "section": section,
                })
    return citations


def _extract_text(content: Any) -> str:
    """
    Trích xuất plain text từ response.content.
    - Nếu là string → trả về trực tiếp.
    - Nếu là list of dicts → ghép các block type='text' (format Gemini content blocks).
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "text" and "text" in block
        ]
        return "\n".join(parts)
    return str(content)


def generate_answer(query: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Nhận query và retrieved chunks, gọi LLM và trả về answer + citations.
    - Nếu chunks rỗng: trả về thông báo chuẩn ngay lập tức (US03), không tốn quota LLM.
    - Bọc xử lý lỗi API/mạng an toàn, không làm gián đoạn luồng trò chuyện.
    """
    # 1. Fallback sớm khi không có tài liệu phù hợp
    if not chunks:
        return {
            "answer": FALLBACK_NO_INFO_ANSWER,
            "citations": [],
        }

    # 2. Tạo prompt và gọi LLM
    try:
        context = format_context(chunks)
        
        formatted_prompt = CONTEXT_PROMPT.format(context=context, query=query)

        print("\nContext:", context)

        response = llm_fast_builder.invoke(formatted_prompt)
        raw_answer = _extract_text(response.content).strip()

        answer = raw_answer if raw_answer else FALLBACK_NO_INFO_ANSWER
        return {
            "answer": answer,
            "citations": extract_citations(chunks),
        }
    except Exception as e:
        logger.error("Erroring when calling to model LLM AI: %s", e, exc_info=True)
        return {
            "answer": FALLBACK_ERROR_ANSWER,
            "citations": extract_citations(chunks),
        }

def generate_answer_stream(query: str, chunks: list[str, Any]):
    """
    Generator yield từng token từ LLM dưới dạng stream.
    """
    if not chunks:
        yield FALLBACK_NO_INFO_ANSWER
        return 
    
    try:
        context = format_context(chunks)
        formatted_prompt = CONTEXT_PROMPT.format(context=context, query=query)

        for chunk in llm_fast_builder.stream(formatted_prompt):
            content = _extract_text(chunk.content)
            if content:
                yield content
        
    except Exception as e:
        logger.error("Erroring when LLM generates the answer: %s", e, exc_info=True)
        yield FALLBACK_ERROR_ANSWER
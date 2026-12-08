from __future__ import annotations


class ContextBuilder:
    """Build retrieval context for embeddings without polluting chunk content."""

    def build(self, *, document_title: str | None, section: str | None,
              subsection: str | None = None, table_title: str | None = None,
              academic_year: str | None = None, headers: list[str] | None = None) -> str:
        parts = []
        if document_title:
            parts.append(f"Tài liệu: {document_title}")
        if section:
            parts.append(f"Mục: {section}")
        if subsection:
            parts.append(f"Tiểu mục: {subsection}")
        if table_title:
            parts.append(f"Bảng: {table_title}")
        if academic_year:
            parts.append(f"Năm tuyển sinh: {academic_year}")
        if headers:
            labels = [h.strip() for h in headers if h and h.strip()]
            if labels:
                parts.append("Các cột: " + " | ".join(labels))
        return "\n".join(parts)

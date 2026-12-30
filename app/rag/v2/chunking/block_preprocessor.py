from __future__ import annotations

from typing import Any


class ChunkingPreprocessor:
    """
    Preserve original block order and section headings.
    Filter standalone page-number text noise and coalesce consecutive text blocks
    within the same  non-empty section while preserving per-segment page provenance.
    """

    @staticmethod
    def _is_standalone_page_number(block: dict[str, Any]) -> bool:
        content = str(block.get("content") or "").strip()
        page = block.get("page")
        if not content or not isinstance(page, int) or isinstance(page, bool):
            return False
        return content.isdigit() and len(content) <= 3 and int(content) == page

    @staticmethod
    def _flush_text_buffer(buffer: list[dict[str, Any]]) -> dict[str, Any]:
        first = buffer[0]
        segments: list[tuple[str, int | None]] = []
        pages: list[int] = []

        for item in buffer:
            text = str(item.get("content") or "").strip()
            if not text:
                continue
            page = item.get("page")
            valid_page = page if isinstance(page, int)  and not isinstance(page, bool) else None
            segments.append((text,valid_page))
            if valid_page is not None and valid_page not in pages:
                pages.append(valid_page)

        merged_content = "\n".join(text for text, _ in segments)
        sorted_pages = sorted(pages)

        merged = dict(first)
        merged["content"] = merged_content
        merged["text_segments"] = segments
        if sorted_pages:
            merged["page"] = sorted_pages[0]
            merged["page_start"] = sorted_pages[0]
            merged["page_end"] = sorted_pages[-1]
            merged["source_pages"] = sorted_pages
        return merged

    def process(self, blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        prepared : list[dict[str, Any]] = []
        text_buffer: list[dict[str, Any]] = []
        buffer_section: str | None = None
        current_section: str | None = None

        def flush() -> None:
            nonlocal text_buffer, buffer_section
            if text_buffer:
                prepared.append(self._flush_text_buffer(text_buffer))
                text_buffer = []
                buffer_section = None
        
        for block in blocks:
            kind = block.get("type")

            if kind == "heading":
                flush()
                current_section = str(block.get("content") or "").strip() or current_section
                prepared.append({
                    **block,
                    "section": block.get("section") or current_section,
                    "is_context_heading": True

                })
                continue

            copied = dict(block)
            section = copied.get("section")  or current_section
            copied["section"] = section

            if kind == "text":
                if self._is_standalone_page_number(copied):
                    continue

                content = str(copied.get("content") or "").strip()
                if not content:
                    continue

                if not isinstance(section, str) or not section.strip():
                    flush()
                    prepared.append(copied)
                    continue

                if text_buffer and buffer_section == section:
                    text_buffer.append(copied)
                else:
                    flush()
                    text_buffer = [copied]
                    buffer_section = section
                continue

            flush()
            prepared.append(copied)
    
        flush()
        return prepared



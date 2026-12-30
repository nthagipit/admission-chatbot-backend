from __future__ import annotations

import re
from typing import Any
from uuid import uuid4

from app.rag.v2.schemas.chunk_schema import ChunkMetadata, ChunkRecord
from app.rag.v2.config import ChunkingConfig
from .context_builder import ContextBuilder


class TextChunker:
    def __init__(self, config: ChunkingConfig, context_builder: ContextBuilder):
        self.config = config
        self.context_builder = context_builder

    def _split(self, text: str) -> list[str]:
        text = re.sub(r"\n{3,}", "\n\n", text.strip())
        limit = self.config.text_chunk_size
        overlap = self.config.text_chunk_overlap
        if len(text) <= limit:
            return [text] if text else []

        units = re.split(r"(?<=[.!?。])\s+|\n{2,}", text)
        chunks: list[str] = []
        current = ""

        def flush(value: str) -> str:
            if value:
                chunks.append(value)
            return value[-overlap:] if overlap else ""

        for unit in units:
            unit = unit.strip()
            if not unit:
                continue

            # Hard split oversized paragraphs while guaranteeing the limit.
            while len(unit) > limit:
                if current:
                    current = flush(current)
                take = limit
                chunks.append(unit[:take])
                unit = unit[take:]
                current = unit[:overlap] if overlap and unit else ""

            candidate = f"{current}\n{unit}".strip() if current else unit
            if len(candidate) <= limit:
                current = candidate
            else:
                current = flush(current)
                candidate = f"{current}\n{unit}".strip() if current else unit
                if len(candidate) <= limit:
                    current = candidate
                else:
                    # A single unit can be longer than the remaining room.
                    chunks.append(candidate[:limit])
                    current = candidate[limit:]

        if current:
            chunks.append(current)

        # Defensive postcondition: no emitted chunk exceeds configured size.
        result = []
        for chunk in chunks:
            if len(chunk) <= limit:
                result.append(chunk)
            else:
                result.extend(
                    chunk[i:i + limit]
                    for i in range(0, len(chunk), limit)
                )
        return [item for item in result if item.strip()]

    def _split_with_spans(self, text: str) -> list[tuple[str, int, int]]:
        """Split text into chunks while preserving (start, end) character offsets in `text`."""
        limit = self.config.text_chunk_size
        overlap = self.config.text_chunk_overlap
        if not text.strip():
            return []
        if len(text) <= limit:
            return [(text.strip(), 0, len(text))]

        # Tách unit theo câu hoặc xuống dòng, giữ nguyên vị trí [start, end] trong `text`
        unit_spans: list[tuple[int, int]] = []
        cursor = 0
        for match in re.finditer(r"(?<=[.!?。])\s+|\n+", text):
            if match.start() > cursor:
                unit_spans.append((cursor, match.start()))
            cursor = match.end()
        if cursor < len(text):
            unit_spans.append((cursor, len(text)))

        results: list[tuple[str, int, int]] = []
        chunk_start : int | None = None
        chunk_end: int | None = None

        def emit(start: int, end: int) -> None:
            piece = text[start:end].strip()
            if piece:
                results.append((piece, start, end))
        for u_start, u_end in unit_spans:
            if not text[u_start:u_end].strip():
                continue

            # Nếu 1 unit đơn lẻ vượt quá limit -> cắt cứng theo limit và giữ overlap
            while (u_end - u_start) > limit:
                if chunk_start is not None and chunk_end is not None:
                    emit(chunk_start, chunk_end)
                    chunk_start = None
                    chunk_end = None
                slice_end = u_start +  limit
                emit(u_start, slice_end)
                step = limit - overlap if overlap > 0 else limit
                u_start += step
            
            if chunk_start is None:
                chunk_start, chunk_end = u_start, u_end
                continue

            if (u_end - chunk_start) <= limit:
                chunk_end = u_end
            else:
                emit(chunk_start, chunk_end)
                # Bắt đầu chunk mới có overlap từ cuối chunk trước
                next_start = max(chunk_start, chunk_end - overlap) if overlap > 0 else u_start
                if (u_end - next_start) <= limit:
                    chunk_start, chunk_end = next_start, u_end
                else:
                    chunk_start, chunk_end = u_start, u_end
            
        if chunk_start is not None and chunk_end is not None:
            emit(chunk_start, chunk_end)

        return results
    
    @staticmethod
    def _build_text_and_page_pans(block: dict[str, Any]) ->  tuple[str, list[tuple[int, int, int]]]:
        segments = block.get("text_segments")
        if segments:
            parts: list[str] = []
            spans: list[tuple[int, int, int]] = []
            pos = 0
            for seg_text, seg_page in segments:
                clean = str(seg_text or "").strip()
                if not clean:
                    continue
                if parts:
                    pos += 1
                start= pos
                end = start + len(clean)
                parts.append(clean)
                if isinstance(seg_page, int) and not isinstance(seg_page, bool):
                    spans.append((start, end, seg_page))
                pos = end
            return "\n".join(parts), spans
        text = str(block.get("content") or "").strip()
        page = block.get("page")
        spans = []
        if text and isinstance(page, int) and not isinstance(page, bool):
            spans.append((0, len(text), page))
        return text, spans
    
    @staticmethod
    def _pages_for_span(
        chunk_start: int,
        chunk_end: int,
        page_spans: list[tuple[int, int, int]],
    ) -> list[int]:
        return sorted({
            page
            for seg_start, seg_end, page in page_spans
            if seg_start < chunk_end and seg_end > chunk_start
        })

    def chunk_block(
        self, 
        block: dict[str, Any], 
        *, 
        document_id: str | None,
        document_title: str | None, 
        chunk_index_start: int = 0
    ) -> list[ChunkRecord]:
        text, page_spans = self._build_text_and_page_pans(block)
        piece_spans = self._split_with_spans(text)
        section = block.get("section")
        context = self.context_builder.build(document_title=document_title, section=section)
        records = []
        for i, (piece, c_start, c_end) in enumerate(piece_spans):
            pages = self._pages_for_span(c_start, c_end, page_spans)
            page_start = pages[0] if pages else None
            page_end = pages[-1] if pages else None 
            metadata = ChunkMetadata(
                document_id=document_id,
                section=section,
                page_start=page_start,
                page_end=page_end,
                source_pages=pages,
            )
            records.append(ChunkRecord(
                chunk_id=str(uuid4()),
                document_id=document_id,
                chunk_index=chunk_index_start + i,
                chunk_type="text",
                content=piece,
                embedding_text=f"{context}\n\n{piece}".strip(),
                metadata=metadata,
            ))
        return records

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

    def chunk_block(self, block: dict[str, Any], *, document_id: str | None,
                    document_title: str | None, chunk_index_start: int = 0) -> list[ChunkRecord]:
        text = str(block.get("content") or "").strip()
        pieces = self._split(text)
        section = block.get("section")
        context = self.context_builder.build(document_title=document_title, section=section)
        records = []
        for i, piece in enumerate(pieces):
            page = block.get("page")
            metadata = ChunkMetadata(
                document_id=document_id,
                section=section,
                page_start=page,
                page_end=page,
                source_pages=[page] if isinstance(page, int) else [],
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

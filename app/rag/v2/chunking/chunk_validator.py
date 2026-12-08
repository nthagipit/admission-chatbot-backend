from __future__ import annotations

from app.rag.v2.schemas.chunk_schema import ChunkRecord


class ChunkValidator:
    def __init__(self, max_content_chars: int = 10000):
        self.max_content_chars = max_content_chars

    def validate(self, chunks: list[ChunkRecord]) -> list[str]:
        errors = []
        seen_indices = set()

        for chunk in chunks:
            if not chunk.content.strip():
                errors.append(f"{chunk.chunk_id}: empty content")
            if not chunk.embedding_text.strip():
                errors.append(f"{chunk.chunk_id}: empty embedding_text")
            if len(chunk.content) > self.max_content_chars:
                errors.append(f"{chunk.chunk_id}: content exceeds validator limit")
            if chunk.chunk_index in seen_indices:
                errors.append(f"duplicate chunk_index: {chunk.chunk_index}")
            seen_indices.add(chunk.chunk_index)

            pages = chunk.metadata.source_pages
            if pages and chunk.metadata.page_start is not None:
                if min(pages) < chunk.metadata.page_start:
                    errors.append(f"{chunk.chunk_id}: source page before page_start")
                if max(pages) > (chunk.metadata.page_end or chunk.metadata.page_start):
                    errors.append(f"{chunk.chunk_id}: source page after page_end")

        return errors

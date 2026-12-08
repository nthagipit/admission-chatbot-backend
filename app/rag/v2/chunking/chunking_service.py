from __future__ import annotations

from typing import Any

from app.rag.v2.schemas.chunk_schema import ChunkingResult
from app.rag.v2.config import ChunkingConfig
from .context_builder import ContextBuilder
from .text_chunker import TextChunker
from .table_chunker import TableChunker
from .chunk_validator import ChunkValidator
from .block_preprocessor import ChunkingPreprocessor


class ChunkingService:
    def __init__(self, config: ChunkingConfig | None = None):
        self.config = config or ChunkingConfig()
        context_builder = ContextBuilder()
        self.preprocessor = ChunkingPreprocessor()
        self.text_chunker = TextChunker(self.config, context_builder)
        self.table_chunker = TableChunker(self.config, context_builder)
        self.validator = ChunkValidator()

    def chunk_document(self, extraction_result: dict[str, Any], *,
                       document_id: str | None = None,
                       document_title: str | None = None) -> ChunkingResult:
        blocks = self.preprocessor.process(extraction_result.get("blocks", []))
        chunks = []
        warnings = []

        for block in blocks:
            kind = block.get("type")
            if kind == "heading":
                # Heading is retained as context for following blocks.
                continue

            if kind == "table":
                generated = self.table_chunker.chunk_table(
                    block,
                    document_id=document_id,
                    document_title=document_title or extraction_result.get("source_file"),
                    chunk_index_start=len(chunks),
                )
            elif kind == "text":
                generated = self.text_chunker.chunk_block(
                    block,
                    document_id=document_id,
                    document_title=document_title or extraction_result.get("source_file"),
                    chunk_index_start=len(chunks),
                )
            else:
                continue

            chunks.extend(generated)

        errors = self.validator.validate(chunks)
        warnings.extend(errors)

        return ChunkingResult(
            document_id=document_id,
            chunks=chunks,
            total_chunks=len(chunks),
            text_chunks=sum(c.chunk_type == "text" for c in chunks),
            table_chunks=sum(c.chunk_type == "table" for c in chunks),
            warnings=warnings,
        )

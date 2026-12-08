from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ChunkMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    document_id: str | None = None
    section: str | None = None
    subsection: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    source_pages: list[int] = Field(default_factory=list)
    table_id: str | None = None
    source_table_ids: list[str] = Field(default_factory=list)
    row_start: int | None = None
    row_end: int | None = None
    academic_year: str | None = None
    parent_id: str | None = None
    header_row_indices: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_ranges(self):
        if self.page_start is not None and self.page_end is not None:
            if self.page_end < self.page_start:
                raise ValueError("page_end must be >= page_start")
        if self.row_start is not None and self.row_end is not None:
            if self.row_end < self.row_start:
                raise ValueError("row_end must be >= row_start")
        return self


class ChunkRecord(BaseModel):
    model_config = ConfigDict(extra="allow")

    chunk_id: str
    document_id: str | None = None
    chunk_index: int
    chunk_type: Literal["text", "table"]
    content: str
    embedding_text: str
    metadata: ChunkMetadata


class ChunkingResult(BaseModel):
    document_id: str | None = None
    chunks: list[ChunkRecord] = Field(default_factory=list)
    total_chunks: int = 0
    text_chunks: int = 0
    table_chunks: int = 0
    warnings: list[str] = Field(default_factory=list)

from enum import unique
from typing import TYPE_CHECKING
from sqlalchemy import ForeignKey, String, Boolean, Integer, Text
from sqlalchemy.orm import mapped_column,relationship, Mapped
from app.models.base_model import BaseModel

if TYPE_CHECKING:
    from app.models.user_model import User
    from app.models.document_chunk_model import DocumentChunk

class KnowledgeDocument(BaseModel):
    __tablename__ = 'knowledge_documents'
    
    uploaded_by: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete='CASCADE'), nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(String(50), nullable=False)
    file_hash: Mapped[str| None] = mapped_column(String(64), unique=True, nullable=True, index=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    file_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_pages: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    user: Mapped["User"] = relationship(back_populates = 'knowledge_documents')

    chunks: Mapped[list["DocumentChunk"]] = relationship(
        back_populates = 'document',
        cascade = "all, delete-orphan",
    )
    
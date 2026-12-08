
from __future__ import annotations
from langchain_google_genai import  GoogleGenerativeAIEmbeddings
from app.core.config import settings
from app.rag.v2.config import EmbeddingConfig
from typing import Protocol

class EmbeddingClient(Protocol):
    """Giao diện trừu tượng cho backend tạo embedding (dễ mock khi test)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class GeminiEmbeddingClient:
    def __init__(self, config: EmbeddingConfig | None = None, api_key: str| None = None) -> None:

        self.config = config or EmbeddingConfig()
        resolved_key = api_key if api_key is not None else settings.GEMINI_API_KEY

        if not isinstance(resolved_key, str) or not resolved_key.strip():
            raise ValueError("GEMINI_API_KEY is required to initialize GeminiEmbeddingClient.")
        
        common_config = {
            "model": self.config.model,
            "output_dimensionality": self.config.dimensions,
            "google_api_key": resolved_key
        }

        self._document_client = GoogleGenerativeAIEmbeddings(
            **common_config,
            task_type="RETRIEVAL_DOCUMENT"
        )

        self._query_client = GoogleGenerativeAIEmbeddings(
            **common_config,
            task_type="RETRIEVAL_QUERY",
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._document_client.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._query_client.embed_query(text)

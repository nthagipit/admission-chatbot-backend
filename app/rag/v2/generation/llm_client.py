from __future__ import annotations

from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from app.core.config import settings
from app.rag.v2.config import GenerationConfig
from collections.abc import Iterator
from typing import Any, Protocol
def extract_llm_text(content: Any) -> str:
    """Chuẩn hóa nội dung trả về từ LangChain/Gemini (str hoặc list content blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "text" and "text" in block
        ]
        return "\n".join(parts)
    return str(content) if content is not None else ""

class LLMClient(Protocol):
    """Giao diện trừu tượng gọi LLM (dễ mock trong unit test offline)."""

    def invoke(self, prompt: str) -> str: ...

    def stream(self, prompt: str) -> Iterator[str]: ...

class GeminiLLMClient:

    def __init__(self, config: GenerationConfig | None = None, api_key: str | None = None):
        self.config = config or GenerationConfig()
        resolved_key = api_key if api_key is not None else settings.GEMINI_API_KEY
        if not isinstance(resolved_key, str) or not resolved_key.strip():
            raise ValueError("GEMINI_API_KEY is required to initialize GeminiLLMClient")

        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "google_api_key": resolved_key,
            "temperature": self.config.temperature,
            "max_retries": self.config.max_retries,
            "timeout": self.config.timeout,
        }
        if self.config.thinking_level is not None:
            kwargs["thinking_level"] = self.config.thinking_level

        self._llm = ChatGoogleGenerativeAI(**kwargs)
    
    def invoke(self, prompt: str) -> str:
        response = self._llm.invoke(prompt)
        return extract_llm_text(getattr(response, "content", response))

    def stream(self, prompt: str) -> Iterator[str]:
        for chunk in self._llm.stream(prompt):
            text = extract_llm_text(getattr(chunk, "content", chunk))
            if text:
                yield text
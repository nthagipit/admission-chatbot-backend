from __future__ import annotations

from collections.abc import Iterator
from dataclasses import FrozenInstanceError
import pytest

from app.rag.v2.config import GenerationConfig
from app.rag.v2.generation import (
    FALLBACK_ERROR_ANSWER,
    FALLBACK_NO_INFO_ANSWER,
    GeminiLLMClient,
    V2GeneratorService,
)
from app.rag.v2.generation.llm_client import extract_llm_text
from app.rag.v2.schemas.generation_schema import Citation, GenerationResult
from app.rag.v2.schemas.retrieval_schema import RetrievalChunk, RetrievalResult


class FakeLLMClient:
    def __init__(
        self,
        *,
        answer: str = "Học phí ngành CNTT là 753.900 đồng/tín chỉ.",
        stream_tokens: list[str] | None = None,
        fail_with: Exception | None = None,
    ) -> None:
        self.answer = answer
        self.stream_tokens = stream_tokens if stream_tokens is not None else ["Học phí ", "là 753.900 đồng."]
        self.fail_with = fail_with
        self.invoke_prompts: list[str] = []
        self.stream_prompts: list[str] = []

    def invoke(self, prompt: str) -> str:
        self.invoke_prompts.append(prompt)
        if self.fail_with is not None:
            raise self.fail_with
        return self.answer

    def stream(self, prompt: str) -> Iterator[str]:
        self.stream_prompts.append(prompt)
        if self.fail_with is not None:
            raise self.fail_with
        for tok in self.stream_tokens:
            yield tok


def _make_chunk(
    chunk_id: str,
    rank: int,
    *,
    doc_id: str = "doc-v2",
    page_number: int | None = 28,
    source_pages: tuple[int, ...] = (28,),
    section: str | None = "10.1. Thông tin về học phí",
    content: str = "Ngành Công nghệ thông tin thuộc nhóm ngành 2, học phí 753.900 đồng/tín chỉ.",
) -> RetrievalChunk:
    return RetrievalChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        document_title="Thông tin tuyển sinh 2026 (V2)",
        chunk_index=rank - 1,
        content=content,
        embedding_text=f"Context | {content}",
        similarity=0.85 - rank * 0.02,
        rank=rank,
        page_number=page_number,
        source_pages=source_pages,
        section=section,
        content_type="table",
    )


# ---------------------------------------------------------------------------
# 1. GenerationConfig & Schemas
# ---------------------------------------------------------------------------
def test_generation_config_defaults_and_validation():
    cfg = GenerationConfig()
    assert cfg.model == "gemini-3.5-flash-lite"
    assert cfg.temperature == 0.2
    assert cfg.thinking_level == "minimal"
    assert cfg.max_context_chunks == 6

    with pytest.raises(FrozenInstanceError):
        cfg.temperature = 0.5  # type: ignore[misc]

    for bad_kwargs in [
        {"model": "   "},
        {"temperature": -0.1},
        {"temperature": 2.1},
        {"temperature": float("nan")},
        {"temperature": True},
        {"thinking_level": "  "},
        {"timeout": 0},
        {"timeout": float("inf")},
        {"max_retries": -1},
        {"max_context_chunks": 0},
        {"max_excerpt_chars": 10},
    ]:
        with pytest.raises(ValueError):
            GenerationConfig(**bad_kwargs)


def test_citation_and_generation_result_to_dict():
    cit = Citation(
        document_id="doc-1",
        document_title="Đề án tuyển sinh 2026",
        chunk_id="c-1",
        page_number=28,
        source_pages=(28, 29),
        section="10.1. Học phí",
        excerpt="753.900 đồng/tín chỉ",
    )
    assert cit.to_dict() == {
        "document_id": "doc-1",
        "document_title": "Đề án tuyển sinh 2026",
        "chunk_id": "c-1",
        "page_number": 28,
        "source_pages": [28, 29],
        "section": "10.1. Học phí",
        "excerpt": "753.900 đồng/tín chỉ",
    }

    res = GenerationResult(
        answer="Học phí là 753.900 đồng/tín chỉ.",
        citations=(cit,),
        is_fallback=False,
        model="gemini-3.5-flash-lite",
        used_chunk_ids=("c-1",),
    )
    resp = res.to_response_dict()
    assert resp["answer"] == res.answer
    assert len(resp["citations"]) == 1
    assert resp["is_fallback"] is False


def test_extract_llm_text_and_empty_api_key():
    assert extract_llm_text("plain text") == "plain text"
    assert extract_llm_text([{"type": "text", "text": "A"}, {"type": "other"}, {"type": "text", "text": "B"}]) == "A\nB"
    assert extract_llm_text(None) == ""

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiLLMClient(config=GenerationConfig(), api_key="   ")


# ---------------------------------------------------------------------------
# 2. V2GeneratorService — US03 Safe Fallback (0 chunks -> 0 LLM calls)
# ---------------------------------------------------------------------------
def test_generate_and_stream_short_circuit_when_no_evidence():
    client = FakeLLMClient()
    service = V2GeneratorService(config=GenerationConfig(), client=client)
    empty_ret = RetrievalResult(query="Học phí ngành AI?", chunks=(), top_k=5, total_candidates=0)

    res = service.generate(empty_ret)
    assert res.answer == FALLBACK_NO_INFO_ANSWER
    assert res.citations == ()
    assert res.is_fallback is True
    assert res.used_chunk_ids == ()
    assert client.invoke_prompts == []

    streamed = list(service.generate_stream(empty_ret))
    assert streamed == [FALLBACK_NO_INFO_ANSWER]
    assert client.stream_prompts == []


# ---------------------------------------------------------------------------
# 3. V2GeneratorService — Grounded Answer, Context Cap, Citation Dedup (US01 & US04)
# ---------------------------------------------------------------------------
def test_generate_grounded_answer_caps_context_and_deduplicates_citations():
    client = FakeLLMClient(answer="Học phí ngành CNTT năm 2026 là 753.900 đồng/tín chỉ.")
    cfg = GenerationConfig(max_context_chunks=3, max_excerpt_chars=40)
    service = V2GeneratorService(config=cfg, client=client)

    chunks = (
        _make_chunk("c-1", 1, page_number=28, source_pages=(28,), section="10.1"),
        # Trùng (doc_id, source_pages, section) với c-1 -> phải dedup
        _make_chunk("c-2", 2, page_number=28, source_pages=(28,), section="10.1"),
        # Không có trang -> page_number=None, không bịa trang
        _make_chunk("c-3", 3, page_number=None, source_pages=(), section="Ghi chú"),
        # Chunk thứ 4 vượt max_context_chunks=3 -> không đưa vào prompt/citations
        _make_chunk("c-4", 4, page_number=50, source_pages=(50,), section="Mục khác"),
    )
    ret = RetrievalResult(query="Học phí CNTT?", chunks=chunks, top_k=5, total_candidates=4)

    res = service.generate(ret)

    assert res.is_fallback is False
    assert res.used_chunk_ids == ("c-1", "c-2", "c-3")
    assert len(client.invoke_prompts) == 1
    assert "<retrieved_context>" in client.invoke_prompts[0]
    assert "Mục khác" not in client.invoke_prompts[0]

    # Chỉ còn 2 citations sau khi dedup c-1 & c-2
    assert len(res.citations) == 2
    assert res.citations[0].chunk_id == "c-1"
    assert len(res.citations[0].excerpt) <= 40
    assert res.citations[0].excerpt.endswith("...")
    assert res.citations[1].chunk_id == "c-3"
    assert res.citations[1].page_number is None


# ---------------------------------------------------------------------------
# 4. LLM Self-Abstain & Upstream Error Handling
# ---------------------------------------------------------------------------
def test_generate_clears_citations_when_llm_abstains_or_fails():
    ret = RetrievalResult(query="Ngành Kỹ thuật phần mềm?", chunks=(_make_chunk("c-1", 1),), top_k=5, total_candidates=1)

    # LLM trả về câu abstain chuẩn -> is_fallback=True, citations=()
    abstain_client = FakeLLMClient(answer=FALLBACK_NO_INFO_ANSWER)
    res_abstain = V2GeneratorService(client=abstain_client).generate(ret)
    assert res_abstain.is_fallback is True
    assert res_abstain.citations == ()

    # LLM bị lỗi mạng/API -> trả FALLBACK_ERROR_ANSWER, không lộ stack trace, citations=()
    err_client = FakeLLMClient(fail_with=RuntimeError("503 Service Unavailable"))
    res_err = V2GeneratorService(client=err_client).generate(ret)
    assert res_err.answer == FALLBACK_ERROR_ANSWER
    assert res_err.is_fallback is True
    assert res_err.citations == ()


def test_generate_stream_tokens_empty_and_error():
    ret = RetrievalResult(query="Học phí?", chunks=(_make_chunk("c-1", 1),), top_k=5, total_candidates=1)

    ok_tokens = list(V2GeneratorService(client=FakeLLMClient(stream_tokens=["753.900 ", "đồng"])).generate_stream(ret))
    assert ok_tokens == ["753.900 ", "đồng"]

    empty_tokens = list(V2GeneratorService(client=FakeLLMClient(stream_tokens=[])).generate_stream(ret))
    assert empty_tokens == [FALLBACK_NO_INFO_ANSWER]

    err_tokens = list(V2GeneratorService(client=FakeLLMClient(fail_with=RuntimeError("timeout"))).generate_stream(ret))
    assert err_tokens == [FALLBACK_ERROR_ANSWER]

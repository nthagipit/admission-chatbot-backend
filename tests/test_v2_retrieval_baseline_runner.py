from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest

from app.enums.status_document_enum import StatusDocumentEnum
from app.rag.v2.config import EmbeddingConfig, RetrievalConfig
from app.rag.v2.embedding import V2EmbeddingService
from app.rag.v2.retrieval import V2VectorRetriever
from eval.v2.run_retrieval_baseline import (
    atomic_write_json,
    load_and_validate_dataset,
    preflight_check_v2_document,
    run_retrieval_baseline,
    sanitize_error_message,
)


class FakeEmbeddingClient:
    def __init__(self, *, fail_on_query: str | None = None, fail_exc: Exception | None = None) -> None:
        self.fail_on_query = fail_on_query
        self.fail_exc = fail_exc
        self.query_calls: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        if self.fail_on_query is not None and text == self.fail_on_query:
            raise self.fail_exc or RuntimeError("Simulated API error")
        return [1.0, 0.0, 0.0, 0.0]


def _write_dataset(path: Path, count: int, *, duplicate_id: bool = False) -> Path:
    questions = []
    for i in range(1, count + 1):
        qid = "Q001" if (duplicate_id and i == 2) else f"Q{i:03d}"
        questions.append(
            {
                "question_id": qid,
                "category": "Học phí",
                "question": f"Câu hỏi tuyển sinh số {i}?",
                "expected_answer": "Đáp án mẫu",
                "answerability": "insufficient_evidence" if i % 4 == 0 else "answerable",
                "source_document": "PDF 2026",
                "source_pages": "28–29",
                "source_pages_parsed": [28, 29],
                "expected_keywords": "học phí",
                "expected_keywords_parsed": ["học phí"],
                "expected_chunk_ids": None,
                "notes": "",
            }
        )
    payload = {"schema_version": "v2.eval.dataset.1", "total_questions": len(questions), "questions": questions}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


class TrackingSessionFactory:
    """Mock SQLAlchemy session factory theo dõi chính xác số lần mở/đóng session."""

    def __init__(
        self,
        *,
        doc_exists: bool = True,
        doc_status: str = StatusDocumentEnum.COMPLETED,
        doc_enabled: bool = True,
        v2_chunk_count: int = 375,
        doc_id: str = "doc-v2-test",
    ) -> None:
        self.doc_exists = doc_exists
        self.doc_status = doc_status
        self.doc_enabled = doc_enabled
        self.v2_chunk_count = v2_chunk_count
        self.doc_id = doc_id
        self.sessions: list[MagicMock] = []

    def __call__(self) -> MagicMock:
        db = MagicMock()

        def query_side_effect(*args):
            q = MagicMock()
            q.join.return_value = q
            q.filter.return_value = q
            q.order_by.return_value = q
            q.limit.return_value = q

            # Pre-flight query KnowledgeDocument
            if len(args) == 1 and getattr(args[0], "__name__", "") == "KnowledgeDocument":
                if self.doc_exists:
                    q.one_or_none.return_value = SimpleNamespace(
                        id=self.doc_id,
                        title="V2 Test Doc",
                        status=self.doc_status,
                        enabled=self.doc_enabled,
                    )
                else:
                    q.one_or_none.return_value = None
                return q

            # Pre-flight count DocumentChunk
            if len(args) == 1 and getattr(args[0], "__name__", "") == "DocumentChunk":
                q.count.return_value = self.v2_chunk_count
                return q

            # Retrieval query (DocumentChunk, KnowledgeDocument.title, distance)
            chunk = SimpleNamespace(
                id="chunk-uuid-1",
                document_id=self.doc_id,
                chunk_index=0,
                content="Hoc phi 753.900 dong/tin chi",
                embedding_text="Context | Hoc phi 753.900 dong/tin chi",
                chunk_metadata={
                    "page_number": 28,
                    "source_pages": [28, 29],
                    "section": "Hoc phi",
                    "content_type": "table",
                    "pipeline_version": "v2",
                },
            )
            q.all.return_value = [(chunk, "V2 Test Doc", 0.123456789)]
            return q

        db.query.side_effect = query_side_effect
        self.sessions.append(db)
        return db


# ---------------------------------------------------------------------------
# 1, 2, 3. Dataset validation (valid, missing questions, duplicate ID)
# ---------------------------------------------------------------------------
def test_load_and_validate_dataset_valid_100(tmp_path: Path):
    ds = _write_dataset(tmp_path / "ds.json", 100)
    questions = load_and_validate_dataset(ds, expected_count=100)
    assert len(questions) == 100
    assert questions[0]["question_id"] == "Q001"
    assert questions[-1]["question_id"] == "Q100"


def test_load_and_validate_dataset_rejects_missing_questions(tmp_path: Path):
    ds = _write_dataset(tmp_path / "ds_99.json", 99)
    with pytest.raises(ValueError, match="Expected exactly 100"):
        load_and_validate_dataset(ds, expected_count=100)


def test_load_and_validate_dataset_rejects_duplicate_question_id(tmp_path: Path):
    ds = _write_dataset(tmp_path / "ds_dup.json", 100, duplicate_id=True)
    with pytest.raises(ValueError, match="Duplicate question_id"):
        load_and_validate_dataset(ds, expected_count=100)


# ---------------------------------------------------------------------------
# 4. Pre-flight failure prevents calling Gemini
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "factory_kwargs,err_match",
    [
        ({"doc_exists": False}, "not found"),
        ({"doc_status": StatusDocumentEnum.PROCESSING}, "expected 'COMPLETED'"),
        ({"doc_enabled": False}, "disabled"),
        ({"v2_chunk_count": 0}, "0 chunks"),
    ],
)
def test_preflight_failure_stops_before_calling_embedding_api(
    tmp_path: Path, factory_kwargs: dict, err_match: str
):
    ds = _write_dataset(tmp_path / "ds.json", 100)
    factory = TrackingSessionFactory(**factory_kwargs)
    client = FakeEmbeddingClient()
    emb = V2EmbeddingService(config=EmbeddingConfig(dimensions=4), client=client)
    retriever = V2VectorRetriever(embedding_service=emb, config=RetrievalConfig(top_k=10))

    with pytest.raises(RuntimeError, match=err_match):
        run_retrieval_baseline(
            dataset_path=ds,
            document_id="doc-v2-test",
            output_path=tmp_path / "out.json",
            session_factory=factory,
            retriever=retriever,
            inter_query_delay=0.0,
        )

    assert client.query_calls == []
    assert not (tmp_path / "out.json").exists()
    assert all(s.close.call_count == 1 for s in factory.sessions)


# ---------------------------------------------------------------------------
# 5, 7, 8, 9, 12. Full 100-question success, session close, JSON, dataset untouched
# ---------------------------------------------------------------------------
def test_run_retrieval_baseline_100_questions_and_preserves_original_dataset(tmp_path: Path):
    ds = _write_dataset(tmp_path / "ds.json", 100)
    original_bytes = ds.read_bytes()
    out_file = tmp_path / "runs" / "baseline_out.json"

    factory = TrackingSessionFactory(doc_id="doc-v2-test")
    client = FakeEmbeddingClient()
    emb = V2EmbeddingService(config=EmbeddingConfig(dimensions=4), client=client)
    retriever = V2VectorRetriever(embedding_service=emb, config=RetrievalConfig(top_k=10))
    sleeps: list[float] = []

    payload, written = run_retrieval_baseline(
        dataset_path=ds,
        document_id="doc-v2-test",
        output_path=out_file,
        top_k=10,
        inter_query_delay=0.65,
        session_factory=factory,
        retriever=retriever,
        sleep_fn=sleeps.append,
    )

    assert written == out_file
    assert out_file.exists()
    assert len(payload["results"]) == 100
    assert payload["execution_summary"]["succeeded"] == 100
    assert payload["execution_summary"]["failed"] == 0
    assert len(sleeps) == 99  # không sleep sau câu cuối cùng

    # Mỗi câu + 1 pre-flight = 101 sessions, tất cả đều được close() đúng 1 lần
    assert len(factory.sessions) == 101
    assert all(s.close.call_count == 1 for s in factory.sessions)

    # JSON đọc lại được & không làm tròn similarity
    reloaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(reloaded["results"]) == 100
    first_chunk = reloaded["results"][0]["retrieved_chunks"][0]
    assert first_chunk["similarity"] == 1.0 - 0.123456789
    assert first_chunk["source_pages"] == [28, 29]
    assert first_chunk["metadata"]["pipeline_version"] == "v2"

    # File dataset gốc không bị thay đổi 1 byte nào
    assert ds.read_bytes() == original_bytes


# ---------------------------------------------------------------------------
# 6 & 11. Single question error does not stop runner & credentials scrubbed from logs/JSON
# ---------------------------------------------------------------------------
def test_single_question_error_continues_and_scrubs_credentials(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    ds = _write_dataset(tmp_path / "ds_3.json", 3)
    out_file = tmp_path / "out.json"
    factory = TrackingSessionFactory(doc_id="doc-v2-test")
    secret_err = RuntimeError(
        "403 PERMISSION_DENIED using postgresql+psycopg2://admin:SuperSecretPass99@ep-test.neon.tech/neondb "
        "and key=AIzaSyDummySecretKey123456789012345"
    )
    client = FakeEmbeddingClient(
        fail_on_query="Câu hỏi tuyển sinh số 2?",
        fail_exc=secret_err,
    )
    emb = V2EmbeddingService(
        config=EmbeddingConfig(dimensions=4, max_retries=0),
        client=client,
        sleep_fn=lambda _: None,
    )
    retriever = V2VectorRetriever(embedding_service=emb, config=RetrievalConfig(top_k=10))

    with caplog.at_level(logging.INFO):
        payload, _ = run_retrieval_baseline(
            dataset_path=ds,
            document_id="doc-v2-test",
            output_path=out_file,
            expected_question_count=3,
            inter_query_delay=0.0,
            session_factory=factory,
            retriever=retriever,
        )

    assert payload["execution_summary"]["succeeded"] == 2
    assert payload["execution_summary"]["failed"] == 1
    assert payload["results"][0]["status"] == "ok"
    assert payload["results"][1]["status"] == "error"
    assert payload["results"][1]["retrieved_chunks"] == []
    assert payload["results"][2]["status"] == "ok"

    # Tuyệt đối không có password hay API key trong JSON hoặc log
    raw_json_text = out_file.read_text(encoding="utf-8")
    assert "SuperSecretPass99" not in raw_json_text
    assert "AIzaSyDummySecretKey123456789012345" not in raw_json_text
    assert "SuperSecretPass99" not in caplog.text
    assert "AIzaSyDummySecretKey123456789012345" not in caplog.text
    assert all(s.close.call_count == 1 for s in factory.sessions)


# ---------------------------------------------------------------------------
# 10. Atomic write leaves no partial output on serialization failure
# ---------------------------------------------------------------------------
def test_atomic_write_leaves_no_partial_file_on_error(tmp_path: Path):
    target = tmp_path / "atomic_test.json"
    bad_payload = {"bad_float": float("nan")}

    with pytest.raises(ValueError):
        atomic_write_json(bad_payload, target)

    assert not target.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_sanitize_error_message_scrubs_secrets():
    msg = "Failed postgresql://user:mySecret123@host.neon.tech/db api_key=abc12345 AIzaSy1234567890123456789012345"
    cleaned = sanitize_error_message(msg)
    assert "mySecret123" not in cleaned
    assert "abc12345" not in cleaned
    assert "AIzaSy1234567890123456789012345" not in cleaned

from __future__ import annotations

from unittest.mock import MagicMock

from app.models.document_chunk_model import DocumentChunk
from app.services import knowledge_document_service as kds


def test_process_ingestion_uses_v2_when_rag_version_is_v2(monkeypatch, tmp_path):
    pdf_file = tmp_path / "dummy.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n%%EOF\n")

    snapshot = kds._IngestionDocumentSnapshot(
        document_id="doc-v2-1",
        title="Đề án tuyển sinh 2026",
        status="PROCESSING",
        file_hash="abc123",
        file_path="https://example.com/dummy.pdf",
    )
    fake_chunk = DocumentChunk(
        id="00000000-0000-0000-0000-000000000001",
        document_id="doc-v2-1",
        chunk_index=0,
        content="Hoc phi 753.900",
        embedding_text="Context | Hoc phi 753.900",
        chunk_metadata={"pipeline_version": "v2", "page_number": 28},
        embedding=[0.0] * 768,
    )

    v2_builder = MagicMock(return_value=([fake_chunk], 58))
    v1_extract = MagicMock()
    finalize_mock = MagicMock(return_value=True)
    fail_mock = MagicMock()

    monkeypatch.setattr(kds.settings, "RAG_VERSION", "v2")
    monkeypatch.setattr(kds, "_load_ingestion_snapshot", lambda doc_id: snapshot)
    monkeypatch.setattr(kds, "build_v2_orm_chunks_from_pdf", v2_builder)
    monkeypatch.setattr(kds, "extract_pdf", v1_extract)
    monkeypatch.setattr(kds, "_finalize_document_ingestion", finalize_mock)
    monkeypatch.setattr(kds, "_mark_document_ingestion_failed", fail_mock)

    kds.process_knowledge_document_ingestion("doc-v2-1", str(pdf_file))

    v2_builder.assert_called_once_with(
        str(pdf_file),
        document_id="doc-v2-1",
        document_title="Đề án tuyển sinh 2026",
    )
    v1_extract.assert_not_called()
    finalize_mock.assert_called_once_with(
        snapshot=snapshot,
        chunk_objects=[fake_chunk],
        total_pages=58,
    )
    fail_mock.assert_not_called()
    # Temp file cleaned up in finally
    assert not pdf_file.exists()


def test_process_ingestion_marks_failed_when_v2_compute_raises(monkeypatch, tmp_path):
    pdf_file = tmp_path / "bad.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n%%EOF\n")

    snapshot = kds._IngestionDocumentSnapshot(
        document_id="doc-v2-2",
        title="Broken PDF",
        status="PROCESSING",
        file_hash="def456",
        file_path="https://example.com/bad.pdf",
    )

    finalize_mock = MagicMock()
    fail_mock = MagicMock(return_value=True)

    monkeypatch.setattr(kds.settings, "RAG_VERSION", "v2")
    monkeypatch.setattr(kds, "_load_ingestion_snapshot", lambda doc_id: snapshot)
    monkeypatch.setattr(
        kds,
        "build_v2_orm_chunks_from_pdf",
        MagicMock(side_effect=ValueError("No chunk is created from this PDF.")),
    )
    monkeypatch.setattr(kds, "_finalize_document_ingestion", finalize_mock)
    monkeypatch.setattr(kds, "_mark_document_ingestion_failed", fail_mock)

    kds.process_knowledge_document_ingestion("doc-v2-2", str(pdf_file))

    finalize_mock.assert_not_called()
    fail_mock.assert_called_once_with(
        snapshot=snapshot,
        error_message="Không thể trích xuất nội dung hợp lệ từ file PDF.",
    )
    assert not pdf_file.exists()

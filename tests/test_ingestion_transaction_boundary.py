from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy.exc import IntegrityError, OperationalError

from app.core.exception import AppException
from app.enums.status_document_enum import StatusDocumentEnum
from app.models.document_chunk_model import DocumentChunk
from app.services import knowledge_document_service
from app.services.knowledge_document_service import (
    MAX_INGESTION_ERROR_MESSAGE_LENGTH,
    _IngestionDocumentSnapshot,
    _finalize_document_ingestion,
    _load_ingestion_snapshot,
    _mark_document_ingestion_failed,
    _sanitize_ingestion_error_message,
)


@pytest.fixture(autouse=True)
def _force_v1_for_legacy_ingestion_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cô lập bộ test transaction boundary V1 khỏi giá trị RAG_VERSION trong .env."""
    monkeypatch.setattr(knowledge_document_service.settings, "RAG_VERSION", "v1")


def _make_doc(
    *,
    doc_id: str = "doc-ing-1",
    title: str = "Đề án tuyển sinh 2026",
    status: str = StatusDocumentEnum.PROCESSING,
    file_hash: str | None = "a" * 64,
    file_path: str = "https://proj.supabase.co/storage/v1/object/public/bucket/key1.pdf",
) -> SimpleNamespace:
    return SimpleNamespace(
        id=doc_id,
        title=title,
        status=status,
        file_hash=file_hash,
        file_path=file_path,
        total_pages=None,
        error_message=None,
    )


def _make_snapshot(
    *,
    doc_id: str = "doc-ing-1",
    title: str = "Đề án tuyển sinh 2026",
    status: str = StatusDocumentEnum.PROCESSING,
    file_hash: str | None = "a" * 64,
    file_path: str = "https://proj.supabase.co/storage/v1/object/public/bucket/key1.pdf",
) -> _IngestionDocumentSnapshot:
    return _IngestionDocumentSnapshot(
        document_id=doc_id,
        title=title,
        status=status,
        file_hash=file_hash,
        file_path=file_path,
    )


def _make_locked_session(locked_doc: SimpleNamespace | None) -> MagicMock:
    session = MagicMock()
    session.query.return_value.filter.return_value.populate_existing.return_value.with_for_update.return_value.first.return_value = (
        locked_doc
    )
    return session


# ---------------------------------------------------------------------------
# Group A — Session A lifecycle (_load_ingestion_snapshot)
# ---------------------------------------------------------------------------


def test_group_a_load_snapshot_processing_returns_plain_frozen_data_and_closes_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = _make_doc()
    session_a = MagicMock()
    session_a.query.return_value.filter.return_value.first.return_value = doc
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: session_a)

    snapshot = _load_ingestion_snapshot(doc.id)

    assert isinstance(snapshot, _IngestionDocumentSnapshot)
    assert snapshot.document_id == doc.id
    assert snapshot.title == doc.title
    assert snapshot.status == StatusDocumentEnum.PROCESSING
    assert snapshot.file_hash == doc.file_hash
    assert snapshot.file_path == doc.file_path
    # Plain immutable data — mutating original ORM mock does not affect snapshot
    doc.title = "Mutated"
    doc.status = StatusDocumentEnum.FAILED
    assert snapshot.title == "Đề án tuyển sinh 2026"
    assert snapshot.status == StatusDocumentEnum.PROCESSING
    with pytest.raises(AttributeError):
        snapshot.status = StatusDocumentEnum.COMPLETED  # type: ignore[misc]
    session_a.close.assert_called_once()


def test_group_a_load_snapshot_missing_document_returns_none_and_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_a = MagicMock()
    session_a.query.return_value.filter.return_value.first.return_value = None
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: session_a)

    assert _load_ingestion_snapshot("missing-doc") is None
    session_a.close.assert_called_once()


@pytest.mark.parametrize(
    "status", [StatusDocumentEnum.COMPLETED, StatusDocumentEnum.FAILED]
)
def test_group_a_load_snapshot_non_processing_returns_none_and_closes(
    monkeypatch: pytest.MonkeyPatch,
    status: str,
) -> None:
    session_a = MagicMock()
    session_a.query.return_value.filter.return_value.first.return_value = _make_doc(
        status=status
    )
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: session_a)

    assert _load_ingestion_snapshot("doc-ing-1") is None
    session_a.close.assert_called_once()


def test_group_a_load_snapshot_query_exception_always_closes_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_a = MagicMock()
    session_a.query.side_effect = RuntimeError("db read boom")
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: session_a)

    with pytest.raises(RuntimeError, match="db read boom"):
        _load_ingestion_snapshot("doc-ing-1")

    session_a.close.assert_called_once()


# ---------------------------------------------------------------------------
# Group B — Phase 2 holds NO open DB Session
# ---------------------------------------------------------------------------


def test_group_b_phase2_runs_only_after_session_a_closed_and_before_session_b_created(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    temp_pdf = tmp_path / "phase2.pdf"
    temp_pdf.write_bytes(b"%PDF-1.4\nphase2\n%%EOF")

    doc = _make_doc()
    session_a = MagicMock(name="session_a")
    session_a.query.return_value.filter.return_value.first.return_value = doc
    session_b = _make_locked_session(_make_doc())

    session_a_closed = False
    sessions_created: list[str] = []

    def _close_a() -> None:
        nonlocal session_a_closed
        session_a_closed = True

    session_a.close.side_effect = _close_a

    def _session_factory():
        if not sessions_created:
            sessions_created.append("A")
            return session_a
        sessions_created.append("B")
        return session_b

    observed_during_phase2: list[tuple[str, bool, list[str]]] = []

    def _fake_extract(path: str):
        observed_during_phase2.append(("extract_pdf", session_a_closed, list(sessions_created)))
        return {"blocks": [{"text": "hello"}], "total_pages": 3}

    def _fake_blocks_to_docs(blocks):
        observed_during_phase2.append(("blocks_to_docs", session_a_closed, list(sessions_created)))
        return blocks

    def _fake_chunk_documents(docs):
        observed_during_phase2.append(("chunk_documents", session_a_closed, list(sessions_created)))
        return [{"chunk_index": 0, "content": "hello", "metadata": {"page": 1}}]

    def _fake_embed(texts):
        observed_during_phase2.append(("embed_start", session_a_closed, list(sessions_created)))
        vectors = [[0.1] * 768 for _ in texts]
        observed_during_phase2.append(("embed_end", session_a_closed, list(sessions_created)))
        return vectors

    monkeypatch.setattr(knowledge_document_service, "SessionLocal", _session_factory)
    monkeypatch.setattr(knowledge_document_service, "extract_pdf", _fake_extract)
    monkeypatch.setattr(knowledge_document_service, "blocks_to_docs", _fake_blocks_to_docs)
    monkeypatch.setattr(knowledge_document_service, "chunk_documents", _fake_chunk_documents)
    monkeypatch.setattr(
        knowledge_document_service.embedder,
        "embed_documents",
        _fake_embed,
    )

    knowledge_document_service.process_knowledge_document_ingestion(
        doc.id, str(temp_pdf)
    )

    # Every single Phase 2 callback observed Session A already closed and NO Session B yet
    assert len(observed_during_phase2) == 5
    for step_name, was_a_closed, created_so_far in observed_during_phase2:
        assert was_a_closed is True, f"Session A still open during {step_name}"
        assert created_so_far == ["A"], f"Unexpected DB session created during {step_name}: {created_so_far}"

    assert sessions_created == ["A", "B"]
    session_b.commit.assert_called_once()
    session_b.close.assert_called_once()
    assert not temp_pdf.exists()


# ---------------------------------------------------------------------------
# Group C — Session B happy path exact order
# ---------------------------------------------------------------------------


def test_group_c_session_b_happy_path_exact_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    locked_doc = _make_doc()
    snapshot = _make_snapshot()
    session_b = MagicMock()

    pop_mock = MagicMock()
    for_update_mock = MagicMock()
    for_update_mock.first.return_value = locked_doc

    def _on_populate_existing():
        events.append("populate_existing")
        return pop_mock

    def _on_with_for_update():
        events.append("with_for_update")
        return for_update_mock

    pop_mock.with_for_update.side_effect = _on_with_for_update

    def _on_delete(synchronize_session=False):
        events.append("delete_old_chunks")
        return 2

    query_filter = session_b.query.return_value.filter.return_value
    query_filter.populate_existing.side_effect = _on_populate_existing
    query_filter.delete.side_effect = _on_delete

    flush_count = 0

    def _on_flush():
        nonlocal flush_count
        flush_count += 1
        events.append(f"flush_{flush_count}")

    session_b.flush.side_effect = _on_flush
    session_b.add_all.side_effect = lambda objs: events.append(f"add_all:{len(objs)}")
    session_b.commit.side_effect = lambda: events.append("commit")
    session_b.close.side_effect = lambda: events.append("close")

    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: session_b)

    new_chunks = [
        DocumentChunk(
            document_id=snapshot.document_id,
            chunk_index=0,
            content="new chunk 0",
            chunk_metadata={"page": 1},
            embedding=[0.0] * 768,
        )
    ]

    ok = _finalize_document_ingestion(
        snapshot=snapshot,
        chunk_objects=new_chunks,
        total_pages=7,
    )

    assert ok is True
    assert locked_doc.status == StatusDocumentEnum.COMPLETED
    assert locked_doc.total_pages == 7
    assert locked_doc.error_message is None
    assert events == [
        "populate_existing",
        "with_for_update",
        "delete_old_chunks",
        "flush_1",
        "add_all:1",
        "flush_2",
        "commit",
        "close",
    ]


# ---------------------------------------------------------------------------
# Group D — Session B guard aborts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case_name", "locked_doc", "expected_reason"),
    [
        ("document_deleted", None, "reason=document_deleted"),
        (
            "status_changed",
            _make_doc(status=StatusDocumentEnum.COMPLETED),
            "reason=status_changed",
        ),
        (
            "file_hash_changed",
            _make_doc(file_hash="b" * 64),
            "reason=snapshot_mismatch",
        ),
        (
            "file_path_changed",
            _make_doc(
                file_path="https://proj.supabase.co/storage/v1/object/public/bucket/key2.pdf"
            ),
            "reason=snapshot_mismatch",
        ),
    ],
)
def test_group_d_session_b_guard_abort_rolls_back_and_does_not_write(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case_name: str,
    locked_doc: SimpleNamespace | None,
    expected_reason: str,
) -> None:
    snapshot = _make_snapshot()
    session_b = _make_locked_session(locked_doc)
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: session_b)

    with caplog.at_level(
        logging.WARNING, logger="app.services.knowledge_document_service"
    ):
        ok = _finalize_document_ingestion(
            snapshot=snapshot,
            chunk_objects=[],
            total_pages=5,
        )

    assert ok is False, f"Guard should abort for {case_name}"
    session_b.rollback.assert_called_once()
    session_b.commit.assert_not_called()
    session_b.query.return_value.filter.return_value.delete.assert_not_called()
    session_b.add_all.assert_not_called()
    session_b.close.assert_called_once()
    assert any(expected_reason in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# Group E — Session B failures trigger rollback, Session C, and temp cleanup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fail_point", ["delete_flush", "insert_flush", "commit"])
def test_group_e_session_b_failure_rolls_back_invokes_session_c_and_cleans_temp(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fail_point: str,
) -> None:
    temp_pdf = tmp_path / f"fail_{fail_point}.pdf"
    temp_pdf.write_bytes(b"%PDF-1.4\nfail\n%%EOF")

    doc_a = _make_doc()
    session_a = MagicMock(name="session_a")
    session_a.query.return_value.filter.return_value.first.return_value = doc_a

    doc_b = _make_doc()
    session_b = _make_locked_session(doc_b)

    doc_c = _make_doc()
    session_c = _make_locked_session(doc_c)

    if fail_point == "delete_flush":
        session_b.flush.side_effect = OperationalError("DELETE ...", {}, Exception("deadlock"))
    elif fail_point == "insert_flush":
        session_b.flush.side_effect = [
            None,
            IntegrityError("INSERT ...", {}, Exception("uq_document_chunk_index")),
        ]
    elif fail_point == "commit":
        session_b.commit.side_effect = OperationalError("COMMIT", {}, Exception("conn lost"))

    sessions = iter([session_a, session_b, session_c])
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: next(sessions))
    monkeypatch.setattr(
        knowledge_document_service,
        "extract_pdf",
        lambda _p: {"blocks": [{"text": "x"}], "total_pages": 2},
    )
    monkeypatch.setattr(knowledge_document_service, "blocks_to_docs", lambda b: b)
    monkeypatch.setattr(
        knowledge_document_service,
        "chunk_documents",
        lambda _d: [{"chunk_index": 0, "content": "x", "metadata": {"page": 1}}],
    )
    monkeypatch.setattr(
        knowledge_document_service.embedder,
        "embed_documents",
        lambda texts: [[0.1] * 768 for _ in texts],
    )

    knowledge_document_service.process_knowledge_document_ingestion(
        doc_a.id, str(temp_pdf)
    )

    session_b.rollback.assert_called_once()
    session_b.close.assert_called_once()
    # Session C ran with snapshot and marked FAILED with sanitized SQLAlchemyError message
    assert doc_c.status == StatusDocumentEnum.FAILED
    assert doc_c.error_message == "Lỗi cơ sở dữ liệu khi lưu kết quả xử lý tài liệu."
    session_c.commit.assert_called_once()
    session_c.close.assert_called_once()
    assert not temp_pdf.exists()


# ---------------------------------------------------------------------------
# Group F — Session C failure marking
# ---------------------------------------------------------------------------


def test_group_f_session_c_valid_guard_marks_failed_and_commits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    locked_doc = _make_doc()
    session_c = _make_locked_session(locked_doc)
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: session_c)

    ok = _mark_document_ingestion_failed(
        snapshot=_make_snapshot(),
        error_message="Safe failure message",
    )

    assert ok is True
    assert locked_doc.status == StatusDocumentEnum.FAILED
    assert locked_doc.error_message == "Safe failure message"
    session_c.commit.assert_called_once()
    session_c.close.assert_called_once()


@pytest.mark.parametrize(
    "locked_doc",
    [
        None,
        _make_doc(status=StatusDocumentEnum.COMPLETED),
        _make_doc(file_hash="c" * 64),
        _make_doc(
            file_path="https://proj.supabase.co/storage/v1/object/public/bucket/other.pdf"
        ),
    ],
)
def test_group_f_session_c_guard_abort_does_not_overwrite(
    monkeypatch: pytest.MonkeyPatch,
    locked_doc: SimpleNamespace | None,
) -> None:
    orig_status = locked_doc.status if locked_doc is not None else None
    session_c = _make_locked_session(locked_doc)
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: session_c)

    ok = _mark_document_ingestion_failed(
        snapshot=_make_snapshot(),
        error_message="Should not be written",
    )

    assert ok is False
    if locked_doc is not None:
        assert locked_doc.status == orig_status
        assert locked_doc.error_message is None
    session_c.rollback.assert_called_once()
    session_c.commit.assert_not_called()
    session_c.close.assert_called_once()


def test_group_f_session_c_commit_error_rolls_back_and_does_not_raise(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    locked_doc = _make_doc()
    session_c = _make_locked_session(locked_doc)
    session_c.commit.side_effect = RuntimeError("fail db down")
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: session_c)

    with caplog.at_level(
        logging.ERROR, logger="app.services.knowledge_document_service"
    ):
        ok = _mark_document_ingestion_failed(
            snapshot=_make_snapshot(),
            error_message="Safe msg",
        )

    assert ok is False
    session_c.rollback.assert_called_once()
    session_c.close.assert_called_once()
    assert any("Failed to mark document FAILED" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# Group G — Error sanitization
# ---------------------------------------------------------------------------


def test_group_g_error_sanitization_mapping_and_bounds() -> None:
    long_user_msg = "Lỗi nghiệp vụ: " + ("A" * 400)
    app_msg = _sanitize_ingestion_error_message(
        AppException(status_code=400, message=long_user_msg)
    )
    assert len(app_msg) == MAX_INGESTION_ERROR_MESSAGE_LENGTH
    assert app_msg.startswith("Lỗi nghiệp vụ:")

    val_msg = _sanitize_ingestion_error_message(
        ValueError("No chunk is created from this PDF.")
    )
    assert val_msg == "Không thể trích xuất nội dung hợp lệ từ file PDF."

    sql_exc = OperationalError(
        "SELECT * FROM secret_table",
        {},
        Exception("postgresql://user:supersecret@neon.tech/prod"),
    )
    sql_msg = _sanitize_ingestion_error_message(sql_exc)
    assert sql_msg == "Lỗi cơ sở dữ liệu khi lưu kết quả xử lý tài liệu."
    assert "supersecret" not in sql_msg
    assert "neon.tech" not in sql_msg
    assert "SELECT" not in sql_msg

    os_exc = FileNotFoundError(r"C:\Users\Admin\AppData\Local\Temp\secret.pdf")
    os_msg = _sanitize_ingestion_error_message(os_exc)
    assert os_msg == "Không thể đọc file tạm trong quá trình xử lý tài liệu."
    assert "AppData" not in os_msg
    assert "secret.pdf" not in os_msg

    rt_exc = RuntimeError("Bearer sk-secret-token-12345 failed at /internal/path")
    rt_msg = _sanitize_ingestion_error_message(rt_exc)
    assert "RuntimeError" in rt_msg
    assert "sk-secret-token-12345" not in rt_msg
    assert "/internal/path" not in rt_msg
    assert len(rt_msg) <= MAX_INGESTION_ERROR_MESSAGE_LENGTH


def test_group_g_sanitizer_internal_error_falls_back_safely() -> None:
    class _BrokenStrError(ValueError):
        def __str__(self) -> str:
            raise RuntimeError("str failed")

    msg = _sanitize_ingestion_error_message(_BrokenStrError())
    assert msg == "Xử lý tài liệu thất bại. Vui lòng thử lại sau."
    assert len(msg) <= MAX_INGESTION_ERROR_MESSAGE_LENGTH


# ---------------------------------------------------------------------------
# Group H — Temp file cleanup across all branches
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "branch",
    [
        "snapshot_missing",
        "snapshot_invalid_status",
        "snapshot_query_error",
        "phase2_error",
        "session_b_guard_abort",
        "session_c_commit_error",
    ],
)
def test_group_h_temp_file_cleaned_up_in_all_branches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    branch: str,
) -> None:
    temp_pdf = tmp_path / f"cleanup_{branch}.pdf"
    temp_pdf.write_bytes(b"%PDF-1.4\ncleanup\n%%EOF")

    session_a = MagicMock()
    session_b = _make_locked_session(_make_doc())
    session_c = _make_locked_session(_make_doc())

    if branch == "snapshot_missing":
        session_a.query.return_value.filter.return_value.first.return_value = None
        sessions = iter([session_a])
    elif branch == "snapshot_invalid_status":
        session_a.query.return_value.filter.return_value.first.return_value = _make_doc(
            status=StatusDocumentEnum.COMPLETED
        )
        sessions = iter([session_a])
    elif branch == "snapshot_query_error":
        session_a.query.side_effect = RuntimeError("snapshot read error")
        sessions = iter([session_a])
    elif branch == "phase2_error":
        session_a.query.return_value.filter.return_value.first.return_value = _make_doc()
        sessions = iter([session_a, session_c])
        monkeypatch.setattr(
            knowledge_document_service,
            "extract_pdf",
            MagicMock(side_effect=RuntimeError("pdf broken")),
        )
    elif branch == "session_b_guard_abort":
        session_a.query.return_value.filter.return_value.first.return_value = _make_doc()
        session_b = _make_locked_session(None)
        sessions = iter([session_a, session_b])
        monkeypatch.setattr(
            knowledge_document_service,
            "extract_pdf",
            lambda _p: {"blocks": [{"text": "ok"}], "total_pages": 1},
        )
        monkeypatch.setattr(knowledge_document_service, "blocks_to_docs", lambda b: b)
        monkeypatch.setattr(
            knowledge_document_service,
            "chunk_documents",
            lambda _d: [{"chunk_index": 0, "content": "ok", "metadata": {"page": 1}}],
        )
        monkeypatch.setattr(
            knowledge_document_service.embedder,
            "embed_documents",
            lambda texts: [[0.1] * 768 for _ in texts],
        )
    elif branch == "session_c_commit_error":
        session_a.query.return_value.filter.return_value.first.return_value = _make_doc()
        session_c.commit.side_effect = RuntimeError("session c boom")
        sessions = iter([session_a, session_c])
        monkeypatch.setattr(
            knowledge_document_service,
            "extract_pdf",
            MagicMock(side_effect=RuntimeError("embed fail")),
        )

    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: next(sessions))

    knowledge_document_service.process_knowledge_document_ingestion(
        "doc-ing-1", str(temp_pdf)
    )

    assert not temp_pdf.exists(), f"Temp PDF was not cleaned up for branch={branch}"


def test_group_h_cleanup_exception_does_not_escape_or_mask(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    temp_pdf = tmp_path / "locked_temp.pdf"
    temp_pdf.write_bytes(b"%PDF-1.4\nlocked\n%%EOF")

    session_a = MagicMock()
    session_a.query.return_value.filter.return_value.first.return_value = None
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: session_a)
    monkeypatch.setattr(
        knowledge_document_service.os,
        "remove",
        MagicMock(side_effect=PermissionError("file in use")),
    )

    with caplog.at_level(
        logging.WARNING, logger="app.services.knowledge_document_service"
    ):
        # Must not raise even if temp file cleanup fails
        knowledge_document_service.process_knowledge_document_ingestion(
            "doc-ing-1", str(temp_pdf)
        )

    assert any("Temp file cleanup failed" in rec.message for rec in caplog.records)

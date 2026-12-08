from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.core.config import settings
from app.core.exception import AppException
from app.enums.status_document_enum import StatusDocumentEnum
from app.services import knowledge_document_service

BASE_URL = "https://proj123.supabase.co"
BUCKET = "admissions-documents"
KEY_STD = "33333333333333333333333333333333.pdf"
URL_STD = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{KEY_STD}"


@pytest.fixture(autouse=True)
def _patch_env(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setattr(settings, "SUPABASE_URL", BASE_URL)
    monkeypatch.setattr(settings, "SUPABASE_BUCKET_NAME", BUCKET)
    monkeypatch.setattr(
        "app.utils.upload_validation.tempfile.gettempdir",
        lambda: str(tmp_path),
    )


def _make_doc(
    *,
    doc_id: str = "doc-reproc-conc-1",
    file_path: str = URL_STD,
    status: str = StatusDocumentEnum.COMPLETED,
    error_message: str | None = None,
) -> SimpleNamespace:
    now = datetime.now(timezone.utc)
    return SimpleNamespace(
        id=doc_id,
        title="Đề án tuyển sinh 2026",
        file_path=file_path,
        file_size=2048,
        status=status,
        enabled=True,
        total_pages=10,
        error_message=error_message,
        created_at=now,
        updated_at=now,
    )


def _make_mock_db(doc: SimpleNamespace | None) -> MagicMock:
    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = doc
    mock_db.query.return_value.filter.return_value.first.return_value = doc
    mock_db.query.return_value.filter.return_value.count.return_value = 4
    return mock_db


# ---------------------------------------------------------------------------
# R01 & R08 — Document not found when SELECT FOR UPDATE -> HTTP 404, no download/enqueue
# ---------------------------------------------------------------------------

def test_r01_r08_missing_document_raises_404_without_download_or_enqueue(
    monkeypatch: pytest.MonkeyPatch,
):
    mock_db = _make_mock_db(None)
    mock_bg = MagicMock()
    mock_dl = MagicMock()
    monkeypatch.setattr(knowledge_document_service, "download_file_from_supabase", mock_dl)

    with pytest.raises(AppException) as exc_info:
        knowledge_document_service.reprocess_document("missing-doc", mock_bg, mock_db)

    assert exc_info.value.status_code == 404
    mock_db.rollback.assert_called_once()
    mock_db.commit.assert_not_called()
    mock_dl.assert_not_called()
    mock_bg.add_task.assert_not_called()


# ---------------------------------------------------------------------------
# R02 & R07 + Conflict Event Trace — Document already PROCESSING -> HTTP 409
# ---------------------------------------------------------------------------

def test_r02_r07_processing_document_raises_409_with_exact_conflict_trace(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    doc = _make_doc(status=StatusDocumentEnum.PROCESSING)
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()
    mock_dl = MagicMock()

    def _on_for_update():
        events.append("select_for_update")
        res = MagicMock()
        res.first.return_value = doc
        return res

    mock_db.query.return_value.filter.return_value.with_for_update.side_effect = _on_for_update
    mock_db.rollback.side_effect = lambda: events.append("rollback")
    monkeypatch.setattr(knowledge_document_service, "download_file_from_supabase", mock_dl)

    with pytest.raises(AppException) as exc_info:
        knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)
    events.append(f"raise_{exc_info.value.status_code}")

    assert exc_info.value.status_code == 409
    assert exc_info.value.message == "Tài liệu đang được xử lý, vui lòng thử lại sau."
    mock_db.commit.assert_not_called()
    mock_dl.assert_not_called()
    mock_bg.add_task.assert_not_called()
    assert events == [
        "select_for_update",
        "rollback",
        "raise_409",
    ]


# ---------------------------------------------------------------------------
# R03, R05, R06, R18, R22 + Happy Event Trace (commit PROCESSING BEFORE download)
# ---------------------------------------------------------------------------

def test_r03_r05_r06_r18_r22_completed_claim_commits_processing_before_download(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    doc = _make_doc(status=StatusDocumentEnum.COMPLETED)
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()

    def _on_for_update():
        events.append("select_for_update")
        res = MagicMock()
        res.first.return_value = doc
        return res

    real_extract = knowledge_document_service.extract_storage_key_from_path

    def _tracking_extract(path, bucket=None):
        events.append("validate_storage_key")
        return real_extract(path, bucket)

    def _on_commit():
        assert doc.status == StatusDocumentEnum.PROCESSING
        events.append("commit_claim")

    def _fake_download(key: str) -> bytes:
        events.append("storage_download")
        return b"%PDF-1.7\nreprocess-data"

    real_gen_temp = knowledge_document_service.generate_safe_temp_path

    def _tracking_gen_temp():
        events.append("generate_safe_temp_path")
        return real_gen_temp()

    real_open = open

    def _tracking_open(path, mode="r", *args, **kwargs):
        if mode == "wb":
            events.append("write_temp")
        return real_open(path, mode, *args, **kwargs)

    mock_db.query.return_value.filter.return_value.with_for_update.side_effect = _on_for_update
    mock_db.commit.side_effect = _on_commit
    mock_bg.add_task.side_effect = lambda *a, **kw: events.append("enqueue_background_task")

    monkeypatch.setattr(knowledge_document_service, "extract_storage_key_from_path", _tracking_extract)
    monkeypatch.setattr(knowledge_document_service, "download_file_from_supabase", _fake_download)
    monkeypatch.setattr(knowledge_document_service, "generate_safe_temp_path", _tracking_gen_temp)
    monkeypatch.setattr("builtins.open", _tracking_open)

    res = knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)

    assert res.id == doc.id
    assert doc.status == StatusDocumentEnum.PROCESSING
    assert mock_bg.add_task.call_count == 1
    temp_path = mock_bg.add_task.call_args.args[2]
    assert os.path.exists(temp_path)
    assert events == [
        "select_for_update",
        "validate_storage_key",
        "commit_claim",
        "storage_download",
        "generate_safe_temp_path",
        "write_temp",
        "enqueue_background_task",
    ]


# ---------------------------------------------------------------------------
# R04 — FAILED document can be claimed & reprocessed
# ---------------------------------------------------------------------------

def test_r04_failed_document_claims_successfully(monkeypatch: pytest.MonkeyPatch):
    doc = _make_doc(status=StatusDocumentEnum.FAILED, error_message="previous error")
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()
    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        lambda key: b"%PDF-1.7\nok",
    )

    res = knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)

    assert res.id == doc.id
    assert doc.status == StatusDocumentEnum.PROCESSING
    assert doc.error_message is None
    mock_db.commit.assert_called_once()
    mock_bg.add_task.assert_called_once()


# ---------------------------------------------------------------------------
# R09 — Local CLI path or invalid Storage URL -> HTTP 400, no download, no commit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_path", ["data/local.pdf", "https://evil.com/x.pdf", ""])
def test_r09_invalid_storage_url_raises_400_without_download_or_commit(
    monkeypatch: pytest.MonkeyPatch,
    bad_path: str,
):
    doc = _make_doc(file_path=bad_path, status=StatusDocumentEnum.COMPLETED)
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()
    mock_dl = MagicMock()
    monkeypatch.setattr(knowledge_document_service, "download_file_from_supabase", mock_dl)

    with pytest.raises(AppException) as exc_info:
        knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)

    assert exc_info.value.status_code == 400
    assert doc.status == StatusDocumentEnum.COMPLETED
    mock_db.rollback.assert_called_once()
    mock_db.commit.assert_not_called()
    mock_dl.assert_not_called()
    mock_bg.add_task.assert_not_called()


# ---------------------------------------------------------------------------
# R10 — Two competing requests (unit simulation): only first claims; second gets 409
# ---------------------------------------------------------------------------

def test_r10_two_competing_requests_only_first_claims_second_gets_409(
    monkeypatch: pytest.MonkeyPatch,
):
    shared_doc = _make_doc(status=StatusDocumentEnum.COMPLETED)
    db_a = _make_mock_db(shared_doc)
    db_b = _make_mock_db(shared_doc)
    bg_a, bg_b = MagicMock(), MagicMock()
    download_calls: list[str] = []

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        lambda key: download_calls.append(key) or b"%PDF-1.7\nok",
    )

    # Request A claims and commits PROCESSING
    res_a = knowledge_document_service.reprocess_document(shared_doc.id, bg_a, db_a)
    assert res_a.id == shared_doc.id
    assert shared_doc.status == StatusDocumentEnum.PROCESSING

    # Request B now reads latest status == PROCESSING -> HTTP 409
    with pytest.raises(AppException) as exc_b:
        knowledge_document_service.reprocess_document(shared_doc.id, bg_b, db_b)

    assert exc_b.value.status_code == 409
    assert len(download_calls) == 1
    bg_a.add_task.assert_called_once()
    bg_b.add_task.assert_not_called()


# ---------------------------------------------------------------------------
# R11 & R12 + Download Failure Event Trace -> restores previous_status safely
# ---------------------------------------------------------------------------

def test_r11_r12_download_failure_restores_previous_status_and_no_enqueue(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    doc = _make_doc(status=StatusDocumentEnum.COMPLETED, error_message=None)
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()

    mock_db.commit.side_effect = lambda: events.append("commit_claim")

    def _fail_download(key: str):
        events.append("storage_download_failure")
        raise AppException(status_code=500, message="Supabase download failed")

    restore_doc = _make_doc(status=StatusDocumentEnum.PROCESSING, error_message=None)
    restore_db = MagicMock()
    restore_db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = (
        restore_doc
    )
    restore_db.commit.side_effect = lambda: events.append("restore_previous_status")

    monkeypatch.setattr(knowledge_document_service, "download_file_from_supabase", _fail_download)
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: restore_db)

    with pytest.raises(AppException) as exc_info:
        knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)

    assert exc_info.value.status_code == 500
    assert restore_doc.status == StatusDocumentEnum.COMPLETED
    mock_bg.add_task.assert_not_called()
    restore_db.close.assert_called_once()
    assert events == [
        "commit_claim",
        "storage_download_failure",
        "restore_previous_status",
    ]


# ---------------------------------------------------------------------------
# R13 & R14 — Temp write failure -> cleanup partial temp, restore previous_status, no enqueue
# ---------------------------------------------------------------------------

def test_r13_r14_temp_write_failure_cleans_temp_and_restores_status(
    monkeypatch: pytest.MonkeyPatch,
):
    doc = _make_doc(status=StatusDocumentEnum.FAILED, error_message="old err")
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()
    cleaned_paths: list[str] = []

    restore_doc = _make_doc(status=StatusDocumentEnum.PROCESSING, error_message=None)
    restore_db = MagicMock()
    restore_db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = (
        restore_doc
    )

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        lambda key: b"%PDF-1.7\nok",
    )
    monkeypatch.setattr("builtins.open", MagicMock(side_effect=OSError("disk full")))
    monkeypatch.setattr(
        knowledge_document_service,
        "_cleanup_temp_file",
        lambda path: cleaned_paths.append(path),
    )
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: restore_db)

    with pytest.raises(OSError, match="disk full"):
        knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)

    assert len(cleaned_paths) == 1
    assert restore_doc.status == StatusDocumentEnum.FAILED
    assert restore_doc.error_message == "old err"
    restore_db.commit.assert_called_once()
    restore_db.close.assert_called_once()
    mock_bg.add_task.assert_not_called()


# ---------------------------------------------------------------------------
# R15 — Status restore does NOT overwrite status changed by another workflow
# ---------------------------------------------------------------------------

def test_r15_status_restore_skips_when_status_changed_by_another_workflow(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    doc = _make_doc(status=StatusDocumentEnum.COMPLETED)
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()

    # Meanwhile another workflow already set document to FAILED
    changed_doc = _make_doc(status=StatusDocumentEnum.FAILED, error_message="other workflow")
    restore_db = MagicMock()
    restore_db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = (
        changed_doc
    )

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        MagicMock(side_effect=RuntimeError("download err")),
    )
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: restore_db)

    with caplog.at_level(logging.WARNING, logger="app.services.knowledge_document_service"):
        with pytest.raises(RuntimeError, match="download err"):
            knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)

    assert changed_doc.status == StatusDocumentEnum.FAILED
    assert changed_doc.error_message == "other workflow"
    restore_db.commit.assert_not_called()
    restore_db.rollback.assert_called_once()
    restore_db.close.assert_called_once()
    assert any("status already changed" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# R16 — Document deleted during download -> skips restore cleanly
# ---------------------------------------------------------------------------

def test_r16_document_deleted_during_download_skips_restore(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    doc = _make_doc(status=StatusDocumentEnum.COMPLETED)
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()

    restore_db = MagicMock()
    restore_db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = None

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        MagicMock(side_effect=RuntimeError("download err")),
    )
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: restore_db)

    with caplog.at_level(logging.WARNING, logger="app.services.knowledge_document_service"):
        with pytest.raises(RuntimeError, match="download err"):
            knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)

    restore_db.commit.assert_not_called()
    restore_db.rollback.assert_called_once()
    restore_db.close.assert_called_once()
    assert any("document no longer exists" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# R17 — Status restore itself fails -> rollback & log, never mask original error
# ---------------------------------------------------------------------------

def test_r17_status_restore_failure_does_not_mask_original_download_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    doc = _make_doc(status=StatusDocumentEnum.COMPLETED)
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()

    restore_doc = _make_doc(status=StatusDocumentEnum.PROCESSING)
    restore_db = MagicMock()
    restore_db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = (
        restore_doc
    )
    restore_db.commit.side_effect = RuntimeError("restore db down")

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        MagicMock(side_effect=RuntimeError("original download error")),
    )
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: restore_db)

    with caplog.at_level(logging.ERROR, logger="app.services.knowledge_document_service"):
        with pytest.raises(RuntimeError, match="original download error"):
            knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)

    restore_db.rollback.assert_called_once()
    restore_db.close.assert_called_once()
    assert any("Failed to restore document status" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# R19, R20 + Enqueue Failure Event Trace
# ---------------------------------------------------------------------------

def test_r19_r20_enqueue_failure_cleans_temp_marks_failed_with_exact_trace(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    doc = _make_doc(status=StatusDocumentEnum.COMPLETED)
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()
    written_paths: list[str] = []

    mock_db.commit.side_effect = lambda: events.append("commit_claim")

    def _fake_download(key: str) -> bytes:
        events.append("storage_download")
        return b"%PDF-1.7\nok"

    real_open = open

    def _tracking_open(path, mode="r", *args, **kwargs):
        if mode == "wb":
            written_paths.append(path)
            events.append("write_temp")
        return real_open(path, mode, *args, **kwargs)

    real_remove = os.remove

    def _tracking_remove(path):
        events.append("cleanup_temp")
        return real_remove(path)

    def _fail_enqueue(*a, **kw):
        events.append("enqueue_failure")
        raise RuntimeError("enqueue boom")

    mock_bg.add_task.side_effect = _fail_enqueue

    separate_db = MagicMock()
    separate_db.query.return_value.filter.return_value.update.side_effect = (
        lambda payload: events.append(f"mark_failed_separate_session:{payload['status']}")
    )

    monkeypatch.setattr(knowledge_document_service, "download_file_from_supabase", _fake_download)
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: separate_db)
    monkeypatch.setattr("builtins.open", _tracking_open)
    monkeypatch.setattr(knowledge_document_service.os, "remove", _tracking_remove)

    with pytest.raises(RuntimeError, match="enqueue boom"):
        knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)

    assert not os.path.exists(written_paths[0])
    separate_db.commit.assert_called_once()
    separate_db.close.assert_called_once()
    assert events == [
        "commit_claim",
        "storage_download",
        "write_temp",
        "enqueue_failure",
        "cleanup_temp",
        f"mark_failed_separate_session:{StatusDocumentEnum.FAILED}",
    ]


# ---------------------------------------------------------------------------
# R21 — Marking FAILED after enqueue error fails -> never masks enqueue exception
# ---------------------------------------------------------------------------

def test_r21_mark_failed_error_does_not_mask_enqueue_exception(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    doc = _make_doc(status=StatusDocumentEnum.COMPLETED)
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()
    mock_bg.add_task.side_effect = RuntimeError("original enqueue error")

    separate_db = MagicMock()
    separate_db.commit.side_effect = RuntimeError("separate db error")

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        lambda key: b"%PDF-1.7\nok",
    )
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: separate_db)

    with caplog.at_level(logging.ERROR, logger="app.services.knowledge_document_service"):
        with pytest.raises(RuntimeError, match="original enqueue error"):
            knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)

    separate_db.rollback.assert_called_once()
    separate_db.close.assert_called_once()
    assert any("reprocess_status_update" in r.message for r in caplog.records)

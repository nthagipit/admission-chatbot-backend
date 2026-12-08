from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.core.config import settings
from app.core.exception import AppException
from app.enums.status_document_enum import StatusDocumentEnum
from app.services import knowledge_document_service

BASE_URL = "https://proj123.supabase.co"
BUCKET = "admissions-documents"
KEY_STD = "22222222222222222222222222222222.pdf"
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
    file_path: str | None = URL_STD,
    status: str = StatusDocumentEnum.COMPLETED,
    doc_id: str = "doc-reproc-1",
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
        error_message=None,
        created_at=now,
        updated_at=now,
    )


def _make_mock_db(doc: SimpleNamespace | None) -> MagicMock:
    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = doc
    mock_db.query.return_value.filter.return_value.first.return_value = doc
    mock_db.query.return_value.filter.return_value.count.return_value = 5
    return mock_db


# ---------------------------------------------------------------------------
# R01 — Document not found -> preserves HTTP 404
# ---------------------------------------------------------------------------

def test_r01_document_not_found_raises_404(monkeypatch: pytest.MonkeyPatch):
    mock_db = _make_mock_db(None)
    mock_bg = MagicMock()
    mock_dl = MagicMock()
    monkeypatch.setattr(knowledge_document_service, "download_file_from_supabase", mock_dl)

    with pytest.raises(AppException) as exc_info:
        knowledge_document_service.reprocess_document("missing-id", mock_bg, mock_db)

    assert exc_info.value.status_code == 404
    mock_dl.assert_not_called()
    mock_bg.add_task.assert_not_called()


# ---------------------------------------------------------------------------
# R02 & R09 — Valid Storage URL: exact event trace & temp file kept for BG task
# ---------------------------------------------------------------------------

def test_r02_r09_valid_url_reprocess_exact_order_and_keeps_temp_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    events: list[str] = []
    doc = _make_doc()
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()

    mock_db.query.return_value.filter.return_value.first.side_effect = [
        # 1st call: check_existing_document in reprocess_document
        doc,
        # 2nd call: check_existing_document in get_document_by_id
        doc,
    ]
    real_extract = knowledge_document_service.extract_storage_key_from_path

    def _tracking_extract(path, bucket=None):
        events.append("extract_storage_key")
        return real_extract(path, bucket)

    def _fake_download(key: str) -> bytes:
        events.append(f"storage_download:{key}")
        return b"%PDF-1.7\nreprocess-bytes"

    real_open = open

    def _tracking_open(path, mode="r", *args, **kwargs):
        if mode == "wb":
            events.append("write_temp")
        return real_open(path, mode, *args, **kwargs)

    mock_db.commit.side_effect = lambda: events.append("db_commit")
    mock_bg.add_task.side_effect = lambda *a, **kw: events.append("enqueue_background_task")

    monkeypatch.setattr(knowledge_document_service, "extract_storage_key_from_path", _tracking_extract)
    monkeypatch.setattr(knowledge_document_service, "download_file_from_supabase", _fake_download)
    monkeypatch.setattr("builtins.open", _tracking_open)

    result = knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)

    assert result.id == doc.id
    assert doc.status == StatusDocumentEnum.PROCESSING
    assert events == [
        "extract_storage_key",
        "db_commit",
        f"storage_download:{KEY_STD}",
        "write_temp",
        "enqueue_background_task",
    ]

    # R09: temp file exists and uses safe UUID filename inside tmp_path
    _fn, doc_id, temp_path = mock_bg.add_task.call_args.args
    assert doc_id == doc.id
    assert os.path.dirname(temp_path) == str(tmp_path)
    assert re.fullmatch(r"[0-9a-f]{32}\.pdf", os.path.basename(temp_path))
    assert os.path.exists(temp_path)
    with open(temp_path, "rb") as f:
        assert f.read() == b"%PDF-1.7\nreprocess-bytes"


# ---------------------------------------------------------------------------
# R03 — URL with query/fragment -> strips query & fragment from key
# ---------------------------------------------------------------------------

def test_r03_url_with_query_and_fragment_strips_them(monkeypatch: pytest.MonkeyPatch):
    doc = _make_doc(file_path=f"{BASE_URL}/storage/v1/object/sign/{BUCKET}/{KEY_STD}?token=abc#page=3")
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()
    downloaded_keys: list[str] = []

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        lambda key: downloaded_keys.append(key) or b"%PDF-1.7\nok",
    )

    knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)
    assert downloaded_keys == [KEY_STD]


# ---------------------------------------------------------------------------
# R04 — Storage key with subfolder -> downloads full subfolder key
# ---------------------------------------------------------------------------

def test_r04_subfolder_storage_key_preserved(monkeypatch: pytest.MonkeyPatch):
    doc = _make_doc(file_path=f"{BASE_URL}/storage/v1/object/public/{BUCKET}/2026/ute/de_an.pdf")
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()
    downloaded_keys: list[str] = []

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        lambda key: downloaded_keys.append(key) or b"%PDF-1.7\nok",
    )

    knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)
    assert downloaded_keys == ["2026/ute/de_an.pdf"]


# ---------------------------------------------------------------------------
# R05 — URL-encoded storage key -> downloads decoded key
# ---------------------------------------------------------------------------

def test_r05_url_encoded_storage_key_decoded(monkeypatch: pytest.MonkeyPatch):
    doc = _make_doc(
        file_path=f"{BASE_URL}/storage/v1/object/public/{BUCKET}/2026/%C4%90%E1%BB%81%20%C3%A1n%202026.pdf"
    )
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()
    downloaded_keys: list[str] = []

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        lambda key: downloaded_keys.append(key) or b"%PDF-1.7\nok",
    )

    knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)
    assert downloaded_keys == ["2026/Đề án 2026.pdf"]


# ---------------------------------------------------------------------------
# R06 — Local CLI path -> rejected cleanly, never downloads from Supabase
# ---------------------------------------------------------------------------

def test_r06_local_cli_path_rejected_without_calling_supabase(
    monkeypatch: pytest.MonkeyPatch,
):
    doc = _make_doc(file_path="data/dsk-thong-tin-tuyen-sinh-2026.pdf")
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()
    mock_dl = MagicMock()
    monkeypatch.setattr(knowledge_document_service, "download_file_from_supabase", mock_dl)

    with pytest.raises(AppException) as exc_info:
        knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)

    assert exc_info.value.status_code == 400
    assert doc.status == StatusDocumentEnum.COMPLETED
    mock_dl.assert_not_called()
    mock_db.commit.assert_not_called()
    mock_bg.add_task.assert_not_called()


# ---------------------------------------------------------------------------
# R07 — Storage download fails -> no enqueue, no temp file, status unchanged
# ---------------------------------------------------------------------------

def test_r07_storage_download_failure_does_not_enqueue_or_change_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    doc = _make_doc(status=StatusDocumentEnum.FAILED)
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()
    restore_db = MagicMock()
    restore_db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = doc

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        MagicMock(side_effect=AppException(status_code=500, message="Download failed")),
    )
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: restore_db)

    with pytest.raises(AppException) as exc_info:
        knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)

    assert exc_info.value.status_code == 500
    assert doc.status == StatusDocumentEnum.FAILED
    assert doc.file_path == URL_STD
    assert list(tmp_path.iterdir()) == []
    mock_db.commit.assert_called_once()
    restore_db.commit.assert_called_once()
    mock_bg.add_task.assert_not_called()


# ---------------------------------------------------------------------------
# R08 — Write temp file fails -> no enqueue, cleanup partial temp, status restored
# ---------------------------------------------------------------------------

def test_r08_write_temp_file_failure_cleans_up_and_does_not_enqueue(
    monkeypatch: pytest.MonkeyPatch,
):
    doc = _make_doc()
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()
    cleanup_calls: list[str] = []
    restore_db = MagicMock()
    restore_db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = doc

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        lambda key: b"%PDF-1.7\ndata",
    )
    monkeypatch.setattr("builtins.open", MagicMock(side_effect=OSError("no space left")))
    monkeypatch.setattr(
        knowledge_document_service,
        "_cleanup_temp_file",
        lambda path: cleanup_calls.append(path),
    )
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: restore_db)

    with pytest.raises(OSError, match="no space left"):
        knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)

    assert len(cleanup_calls) == 1
    assert doc.status == StatusDocumentEnum.COMPLETED
    mock_db.commit.assert_called_once()
    restore_db.commit.assert_called_once()
    mock_bg.add_task.assert_not_called()


# ---------------------------------------------------------------------------
# R10 — Enqueue fails -> cleanup temp, mark FAILED in separate session, exact event trace
# ---------------------------------------------------------------------------

def test_r10_enqueue_failure_cleans_temp_and_marks_failed_in_separate_session(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    doc = _make_doc()
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()
    written_paths: list[str] = []

    def _fake_download(key: str) -> bytes:
        events.append("storage_download")
        return b"%PDF-1.7\ndata"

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

    mock_db.commit.side_effect = lambda: events.append("db_commit")

    def _fail_enqueue(*a, **kw):
        events.append("enqueue_failure")
        raise RuntimeError("enqueue error")

    mock_bg.add_task.side_effect = _fail_enqueue

    separate_db = MagicMock()
    separate_db.query.return_value.filter.return_value.update.side_effect = (
        lambda payload: events.append(f"separate_update:{payload['status']}")
    )
    separate_db.commit.side_effect = lambda: events.append("separate_commit")

    monkeypatch.setattr(knowledge_document_service, "download_file_from_supabase", _fake_download)
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: separate_db)
    monkeypatch.setattr("builtins.open", _tracking_open)
    monkeypatch.setattr(knowledge_document_service.os, "remove", _tracking_remove)

    with pytest.raises(RuntimeError, match="enqueue error"):
        knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)

    assert not os.path.exists(written_paths[0])
    assert events == [
        "db_commit",
        "storage_download",
        "write_temp",
        "enqueue_failure",
        "cleanup_temp",
        f"separate_update:{StatusDocumentEnum.FAILED}",
        "separate_commit",
    ]
    separate_db.close.assert_called_once()


# ---------------------------------------------------------------------------
# R11 — Marking FAILED after enqueue error also fails -> rollback separate session, log, preserve original error
# ---------------------------------------------------------------------------

def test_r11_failed_status_update_failure_does_not_mask_enqueue_exception(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    doc = _make_doc()
    mock_db = _make_mock_db(doc)
    mock_bg = MagicMock()
    mock_bg.add_task.side_effect = RuntimeError("original reprocess enqueue failure")

    separate_db = MagicMock()
    separate_db.commit.side_effect = RuntimeError("separate db commit boom")

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        lambda key: b"%PDF-1.7\ndata",
    )
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: separate_db)

    with caplog.at_level(logging.ERROR, logger="app.services.knowledge_document_service"):
        with pytest.raises(RuntimeError, match="original reprocess enqueue failure"):
            knowledge_document_service.reprocess_document(doc.id, mock_bg, mock_db)

    separate_db.rollback.assert_called_once()
    separate_db.close.assert_called_once()
    assert any("reprocess_status_update" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# R12 — Two reprocess calls generate distinct temp file paths
# ---------------------------------------------------------------------------

def test_r12_two_reprocess_calls_produce_distinct_temp_paths(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        lambda key: b"%PDF-1.7\ndata",
    )

    doc1 = _make_doc(doc_id="doc-1")
    doc2 = _make_doc(doc_id="doc-2")
    bg1, bg2 = MagicMock(), MagicMock()

    knowledge_document_service.reprocess_document(doc1.id, bg1, _make_mock_db(doc1))
    knowledge_document_service.reprocess_document(doc2.id, bg2, _make_mock_db(doc2))

    path1 = bg1.add_task.call_args.args[2]
    path2 = bg2.add_task.call_args.args[2]
    assert path1 != path2
    assert os.path.exists(path1)
    assert os.path.exists(path2)

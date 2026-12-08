from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy.exc import IntegrityError

from app.core.config import settings
from app.core.exception import AppException
from app.enums.status_document_enum import StatusDocumentEnum
from app.services import knowledge_document_service

BASE_URL = "https://proj123.supabase.co"
BUCKET = "admissions-documents"
STALE_OLD_KEY = "11111111111111111111111111111111.pdf"
LATEST_OLD_KEY = "22222222222222222222222222222222.pdf"
STALE_OLD_URL = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{STALE_OLD_KEY}"
LATEST_OLD_URL = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{LATEST_OLD_KEY}"


class _FakeUploadFile:
    def __init__(
        self,
        data: bytes = b"%PDF-1.7\noverwrite-content",
        filename: str = "de_an_2026.pdf",
        content_type: str = "application/pdf",
    ) -> None:
        self._data = data
        self._pos = 0
        self.filename = filename
        self.content_type = content_type

    async def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            chunk = self._data[self._pos :]
            self._pos = len(self._data)
        else:
            chunk = self._data[self._pos : self._pos + size]
            self._pos += len(chunk)
        return chunk


def _run(coro):
    return asyncio.run(coro)


def _make_doc(
    *,
    doc_id: str = "doc-conc-1",
    file_path: str = STALE_OLD_URL,
    status: str = StatusDocumentEnum.COMPLETED,
) -> SimpleNamespace:
    now = datetime.now(timezone.utc)
    return SimpleNamespace(
        id=doc_id,
        title="Đề án tuyển sinh 2026",
        file_path=file_path,
        file_hash="old-hash",
        file_size=1024,
        status=status,
        enabled=True,
        total_pages=10,
        error_message=None,
        uploaded_by="admin-old",
        created_at=now,
        updated_at=now,
    )


def _make_mock_db(
    *,
    pre_lock_doc: SimpleNamespace | None,
    locked_doc: SimpleNamespace | None,
) -> MagicMock:
    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.first.side_effect = [
        pre_lock_doc,
        None,
    ]
    mock_db.query.return_value.filter.return_value.populate_existing.return_value.with_for_update.return_value.first.return_value = (
        locked_doc
    )
    return mock_db


def _make_integrity_error(constraint_name: str | None) -> IntegrityError:
    if constraint_name is None:
        orig = Exception("integrity error without diag")
    else:
        orig = SimpleNamespace(
            pgcode="23505",
            diag=SimpleNamespace(constraint_name=constraint_name),
        )
    return IntegrityError("UPDATE knowledge_documents ...", {}, orig)


@pytest.fixture(autouse=True)
def _patch_env(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setattr(settings, "SUPABASE_URL", BASE_URL)
    monkeypatch.setattr(settings, "SUPABASE_BUCKET_NAME", BUCKET)
    monkeypatch.setattr(
        "app.utils.upload_validation.tempfile.gettempdir",
        lambda: str(tmp_path),
    )


# ---------------------------------------------------------------------------
# O01, O02, O05, O06, O14 + Happy Event Trace
# ---------------------------------------------------------------------------

def test_o01_o02_o05_o06_o14_select_for_update_reads_latest_file_path_and_exact_trace(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    # Pre-lock snapshot has STALE_OLD_URL; locked row has LATEST_OLD_URL
    pre_lock_doc = _make_doc(file_path=STALE_OLD_URL, status=StatusDocumentEnum.COMPLETED)
    locked_doc = _make_doc(file_path=LATEST_OLD_URL, status=StatusDocumentEnum.COMPLETED)
    mock_db = _make_mock_db(pre_lock_doc=pre_lock_doc, locked_doc=locked_doc)
    mock_bg = MagicMock()
    uploaded_keys: list[str] = []
    deleted_keys: list[str] = []

    def _fake_upload(file_bytes, file_name, content_type="application/pdf"):
        uploaded_keys.append(file_name)
        events.append("upload_new_storage")
        return f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}"

    def _fake_delete(file_name):
        deleted_keys.append(file_name)
        events.append("cleanup_old_storage")
        return True

    real_open = open

    def _tracking_open(path, mode="r", *args, **kwargs):
        if mode == "wb":
            events.append("write_temp")
        return real_open(path, mode, *args, **kwargs)

    real_extract = knowledge_document_service.extract_storage_key_from_path

    def _tracking_extract(path, bucket=None):
        events.append("read_latest_old_storage_key")
        return real_extract(path, bucket)

    def _on_for_update():
        events.append("select_for_update")
        res = MagicMock()
        res.first.return_value = locked_doc
        return res

    mock_db.query.return_value.filter.return_value.populate_existing.return_value.with_for_update.side_effect = _on_for_update
    mock_db.commit.side_effect = lambda: events.append("commit")
    mock_bg.add_task.side_effect = lambda *a, **kw: events.append("enqueue_background_task")

    monkeypatch.setattr(knowledge_document_service, "upload_file_to_supabase", _fake_upload)
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", _fake_delete)
    monkeypatch.setattr(knowledge_document_service, "extract_storage_key_from_path", _tracking_extract)
    monkeypatch.setattr("builtins.open", _tracking_open)

    response = _run(
        knowledge_document_service.upload_document(
            file=_FakeUploadFile(),
            title="Đề án tuyển sinh 2026",
            current_user=SimpleNamespace(id="admin-2"),
            background_tasks=mock_bg,
            db=mock_db,
        )
    )

    assert response.id == locked_doc.id
    # O02 & O06: Deletes LATEST_OLD_KEY read inside lock, NOT STALE_OLD_KEY
    assert deleted_keys == [LATEST_OLD_KEY]
    assert STALE_OLD_KEY not in deleted_keys
    # O05: Locked doc updated & committed
    assert locked_doc.file_path == f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{uploaded_keys[0]}"
    assert locked_doc.status == StatusDocumentEnum.PROCESSING
    # O14: Exactly one BackgroundTask enqueued
    assert mock_bg.add_task.call_count == 1
    # Exact event trace
    assert events == [
        "upload_new_storage",
        "write_temp",
        "select_for_update",
        "read_latest_old_storage_key",
        "commit",
        "cleanup_old_storage",
        "enqueue_background_task",
    ]


# ---------------------------------------------------------------------------
# O03, O13 — Document deleted before acquiring lock -> HTTP 404 + cleanup new resources
# ---------------------------------------------------------------------------

def test_o03_o13_document_deleted_before_lock_raises_404_and_cleans_up_new_resources(
    monkeypatch: pytest.MonkeyPatch,
):
    pre_lock_doc = _make_doc(file_path=STALE_OLD_URL, status=StatusDocumentEnum.COMPLETED)
    mock_db = _make_mock_db(pre_lock_doc=pre_lock_doc, locked_doc=None)
    mock_bg = MagicMock()
    uploaded_keys: list[str] = []
    deleted_keys: list[str] = []
    written_paths: list[str] = []

    def _fake_upload(file_bytes, file_name, content_type="application/pdf"):
        uploaded_keys.append(file_name)
        return f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}"

    real_open = open

    def _tracking_open(path, mode="r", *args, **kwargs):
        if mode == "wb":
            written_paths.append(path)
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(knowledge_document_service, "upload_file_to_supabase", _fake_upload)
    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        lambda key: deleted_keys.append(key) or True,
    )
    monkeypatch.setattr("builtins.open", _tracking_open)

    with pytest.raises(AppException) as exc_info:
        _run(
            knowledge_document_service.upload_document(
                file=_FakeUploadFile(),
                title="Đề án tuyển sinh 2026",
                current_user=SimpleNamespace(id="admin-2"),
                background_tasks=mock_bg,
                db=mock_db,
            )
        )

    assert exc_info.value.status_code == 404
    mock_db.rollback.assert_called_once()
    mock_db.commit.assert_not_called()
    assert deleted_keys == [uploaded_keys[0]]
    assert STALE_OLD_KEY not in deleted_keys
    assert not os.path.exists(written_paths[0])
    mock_bg.add_task.assert_not_called()


# ---------------------------------------------------------------------------
# O04, O12 + PROCESSING Conflict Event Trace
# ---------------------------------------------------------------------------

def test_o04_o12_document_processing_when_locked_raises_409_and_exact_trace(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    pre_lock_doc = _make_doc(file_path=STALE_OLD_URL, status=StatusDocumentEnum.COMPLETED)
    locked_doc = _make_doc(file_path=LATEST_OLD_URL, status=StatusDocumentEnum.PROCESSING)
    mock_db = _make_mock_db(pre_lock_doc=pre_lock_doc, locked_doc=locked_doc)
    mock_bg = MagicMock()
    uploaded_keys: list[str] = []
    deleted_keys: list[str] = []
    written_paths: list[str] = []

    def _fake_upload(file_bytes, file_name, content_type="application/pdf"):
        uploaded_keys.append(file_name)
        events.append("upload_new_storage")
        return f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}"

    def _fake_delete(file_name):
        deleted_keys.append(file_name)
        events.append("cleanup_new_storage")
        return True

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

    def _on_for_update():
        events.append("select_for_update")
        res = MagicMock()
        res.first.return_value = locked_doc
        return res

    mock_db.query.return_value.filter.return_value.populate_existing.return_value.with_for_update.side_effect = _on_for_update
    mock_db.rollback.side_effect = lambda: events.append("rollback")

    monkeypatch.setattr(knowledge_document_service, "upload_file_to_supabase", _fake_upload)
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", _fake_delete)
    monkeypatch.setattr("builtins.open", _tracking_open)
    monkeypatch.setattr(knowledge_document_service.os, "remove", _tracking_remove)

    with pytest.raises(AppException) as exc_info:
        _run(
            knowledge_document_service.upload_document(
                file=_FakeUploadFile(),
                title="Đề án tuyển sinh 2026",
                current_user=SimpleNamespace(id="admin-2"),
                background_tasks=mock_bg,
                db=mock_db,
            )
        )
    events.append(f"raise_{exc_info.value.status_code}")

    assert exc_info.value.status_code == 409
    assert exc_info.value.message == "Tài liệu đang được xử lý, không thể ghi đè lúc này."
    # Locked doc was NOT mutated
    assert locked_doc.file_path == LATEST_OLD_URL
    assert locked_doc.status == StatusDocumentEnum.PROCESSING
    mock_db.commit.assert_not_called()
    # Only new key cleaned up; old keys untouched
    assert deleted_keys == [uploaded_keys[0]]
    assert LATEST_OLD_KEY not in deleted_keys
    assert STALE_OLD_KEY not in deleted_keys
    assert not os.path.exists(written_paths[0])
    mock_bg.add_task.assert_not_called()

    assert events == [
        "upload_new_storage",
        "write_temp",
        "select_for_update",
        "rollback",
        "cleanup_new_storage",
        "cleanup_temp",
        "raise_409",
    ]


# ---------------------------------------------------------------------------
# O07, O08, O09 + Commit Failure Event Trace
# ---------------------------------------------------------------------------

def test_o07_o08_o09_commit_failure_cleans_up_new_and_temp_keeps_old_with_exact_trace(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    pre_lock_doc = _make_doc(file_path=STALE_OLD_URL, status=StatusDocumentEnum.COMPLETED)
    locked_doc = _make_doc(file_path=LATEST_OLD_URL, status=StatusDocumentEnum.COMPLETED)
    mock_db = _make_mock_db(pre_lock_doc=pre_lock_doc, locked_doc=locked_doc)
    mock_bg = MagicMock()
    uploaded_keys: list[str] = []
    deleted_keys: list[str] = []
    written_paths: list[str] = []

    def _fake_upload(file_bytes, file_name, content_type="application/pdf"):
        uploaded_keys.append(file_name)
        events.append("upload_new_storage")
        return f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}"

    def _fake_delete(file_name):
        deleted_keys.append(file_name)
        events.append("cleanup_new_storage")
        return True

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

    def _on_for_update():
        events.append("select_for_update")
        res = MagicMock()
        res.first.return_value = locked_doc
        return res

    def _fail_commit():
        events.append("commit_failure")
        raise RuntimeError("overwrite commit failed")

    mock_db.query.return_value.filter.return_value.populate_existing.return_value.with_for_update.side_effect = _on_for_update
    mock_db.commit.side_effect = _fail_commit
    mock_db.rollback.side_effect = lambda: events.append("rollback")

    monkeypatch.setattr(knowledge_document_service, "upload_file_to_supabase", _fake_upload)
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", _fake_delete)
    monkeypatch.setattr("builtins.open", _tracking_open)
    monkeypatch.setattr(knowledge_document_service.os, "remove", _tracking_remove)

    with pytest.raises(RuntimeError, match="overwrite commit failed"):
        _run(
            knowledge_document_service.upload_document(
                file=_FakeUploadFile(),
                title="Đề án tuyển sinh 2026",
                current_user=SimpleNamespace(id="admin-2"),
                background_tasks=mock_bg,
                db=mock_db,
            )
        )

    assert deleted_keys == [uploaded_keys[0]]
    assert LATEST_OLD_KEY not in deleted_keys
    assert not os.path.exists(written_paths[0])
    mock_bg.add_task.assert_not_called()
    assert events == [
        "upload_new_storage",
        "write_temp",
        "select_for_update",
        "commit_failure",
        "rollback",
        "cleanup_new_storage",
        "cleanup_temp",
    ]


# ---------------------------------------------------------------------------
# O10 & O11 — Delete old storage returns False or raises -> DB stays committed & logs
# ---------------------------------------------------------------------------

def test_o10_delete_old_storage_false_keeps_committed_db_and_logs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    pre_lock_doc = _make_doc(file_path=STALE_OLD_URL)
    locked_doc = _make_doc(file_path=LATEST_OLD_URL)
    mock_db = _make_mock_db(pre_lock_doc=pre_lock_doc, locked_doc=locked_doc)
    mock_bg = MagicMock()

    monkeypatch.setattr(
        knowledge_document_service,
        "upload_file_to_supabase",
        lambda file_bytes, file_name, content_type="application/pdf": f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}",
    )
    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        MagicMock(return_value=False),
    )

    with caplog.at_level(logging.WARNING, logger="app.services.knowledge_document_service"):
        res = _run(
            knowledge_document_service.upload_document(
                file=_FakeUploadFile(),
                title="Đề án tuyển sinh 2026",
                current_user=SimpleNamespace(id="admin-2"),
                background_tasks=mock_bg,
                db=mock_db,
            )
        )

    assert res.id == locked_doc.id
    mock_db.commit.assert_called_once()
    mock_db.rollback.assert_not_called()
    assert any("cleanup_old_storage" in r.message and LATEST_OLD_KEY in r.message for r in caplog.records)


def test_o11_delete_old_storage_exception_keeps_committed_db_and_logs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    pre_lock_doc = _make_doc(file_path=STALE_OLD_URL)
    locked_doc = _make_doc(file_path=LATEST_OLD_URL)
    mock_db = _make_mock_db(pre_lock_doc=pre_lock_doc, locked_doc=locked_doc)
    mock_bg = MagicMock()

    monkeypatch.setattr(
        knowledge_document_service,
        "upload_file_to_supabase",
        lambda file_bytes, file_name, content_type="application/pdf": f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}",
    )
    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        MagicMock(side_effect=RuntimeError("storage delete error")),
    )

    with caplog.at_level(logging.ERROR, logger="app.services.knowledge_document_service"):
        res = _run(
            knowledge_document_service.upload_document(
                file=_FakeUploadFile(),
                title="Đề án tuyển sinh 2026",
                current_user=SimpleNamespace(id="admin-2"),
                background_tasks=mock_bg,
                db=mock_db,
            )
        )

    assert res.id == locked_doc.id
    mock_db.commit.assert_called_once()
    mock_db.rollback.assert_not_called()
    assert any("cleanup_old_storage" in r.message and LATEST_OLD_KEY in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# O15, O17, O18 — D1 regression inside overwrite: duplicate file_hash IntegrityError
# ---------------------------------------------------------------------------

def test_o15_o17_o18_overwrite_duplicate_file_hash_integrity_error_raises_409_and_keeps_old(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    pre_lock_doc = _make_doc(file_path=STALE_OLD_URL)
    locked_doc = _make_doc(file_path=LATEST_OLD_URL)
    mock_db = _make_mock_db(pre_lock_doc=pre_lock_doc, locked_doc=locked_doc)
    mock_bg = MagicMock()
    uploaded_keys: list[str] = []
    deleted_keys: list[str] = []

    def _fake_upload(file_bytes, file_name, content_type="application/pdf"):
        uploaded_keys.append(file_name)
        return f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}"

    def _fake_delete(file_name):
        deleted_keys.append(file_name)
        events.append("cleanup_new_storage")
        return True

    mock_db.commit.side_effect = _make_integrity_error("ix_knowledge_documents_file_hash")
    mock_db.rollback.side_effect = lambda: events.append("rollback")

    monkeypatch.setattr(knowledge_document_service, "upload_file_to_supabase", _fake_upload)
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", _fake_delete)

    with pytest.raises(AppException) as exc_info:
        _run(
            knowledge_document_service.upload_document(
                file=_FakeUploadFile(),
                title="Đề án tuyển sinh 2026",
                current_user=SimpleNamespace(id="admin-2"),
                background_tasks=mock_bg,
                db=mock_db,
            )
        )

    assert exc_info.value.status_code == 409
    assert exc_info.value.message == "Nội dung file này đã tồn tại trong hệ thống."
    assert events == ["rollback", "cleanup_new_storage"]
    assert deleted_keys == [uploaded_keys[0]]
    assert LATEST_OLD_KEY not in deleted_keys
    mock_bg.add_task.assert_not_called()


# ---------------------------------------------------------------------------
# O16 — D1 regression inside overwrite: other constraint IntegrityError not mapped to 409
# ---------------------------------------------------------------------------

def test_o16_overwrite_other_constraint_integrity_error_not_mapped_to_409(
    monkeypatch: pytest.MonkeyPatch,
):
    pre_lock_doc = _make_doc(file_path=STALE_OLD_URL)
    locked_doc = _make_doc(file_path=LATEST_OLD_URL)
    mock_db = _make_mock_db(pre_lock_doc=pre_lock_doc, locked_doc=locked_doc)
    mock_bg = MagicMock()
    uploaded_keys: list[str] = []
    deleted_keys: list[str] = []

    def _fake_upload(file_bytes, file_name, content_type="application/pdf"):
        uploaded_keys.append(file_name)
        return f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}"

    mock_db.commit.side_effect = _make_integrity_error("knowledge_documents_uploaded_by_fkey")

    monkeypatch.setattr(knowledge_document_service, "upload_file_to_supabase", _fake_upload)
    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        lambda key: deleted_keys.append(key) or True,
    )

    with pytest.raises(IntegrityError):
        _run(
            knowledge_document_service.upload_document(
                file=_FakeUploadFile(),
                title="Đề án tuyển sinh 2026",
                current_user=SimpleNamespace(id="admin-2"),
                background_tasks=mock_bg,
                db=mock_db,
            )
        )

    mock_db.rollback.assert_called_once()
    assert deleted_keys == [uploaded_keys[0]]
    assert LATEST_OLD_KEY not in deleted_keys
    mock_bg.add_task.assert_not_called()

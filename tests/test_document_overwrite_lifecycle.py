from __future__ import annotations

import asyncio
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
OLD_KEY = "11111111111111111111111111111111.pdf"
OLD_URL = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{OLD_KEY}"


class _FakeUploadFile:
    def __init__(
        self,
        data: bytes = b"%PDF-1.7\nnew-content",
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


def _make_existing_doc(file_path: str = OLD_URL) -> SimpleNamespace:
    now = datetime.now(timezone.utc)
    return SimpleNamespace(
        id="doc-existing-1",
        title="Đề án tuyển sinh 2026",
        file_path=file_path,
        file_hash="old-hash",
        file_size=1234,
        status=StatusDocumentEnum.COMPLETED,
        enabled=True,
        total_pages=10,
        error_message=None,
        uploaded_by="admin-old",
        created_at=now,
        updated_at=now,
    )


def _make_mock_db(existing_doc: SimpleNamespace | None) -> MagicMock:
    mock_db = MagicMock()
    # 1st query: existing_doc by title; 2nd query: duplicate_doc by file_hash -> None
    mock_db.query.return_value.filter.return_value.first.side_effect = [
        existing_doc,
        None,
    ]
    mock_db.query.return_value.filter.return_value.populate_existing.return_value.with_for_update.return_value.first.return_value = existing_doc

    def _refresh(obj):
        if not getattr(obj, "id", None):
            obj.id = "doc-new-1"
        if not getattr(obj, "created_at", None):
            obj.created_at = datetime.now(timezone.utc)
        if not getattr(obj, "updated_at", None):
            obj.updated_at = datetime.now(timezone.utc)

    mock_db.refresh.side_effect = _refresh
    return mock_db


@pytest.fixture(autouse=True)
def _patch_supabase_settings(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setattr(settings, "SUPABASE_URL", BASE_URL)
    monkeypatch.setattr(settings, "SUPABASE_BUCKET_NAME", BUCKET)
    monkeypatch.setattr(
        "app.utils.upload_validation.tempfile.gettempdir",
        lambda: str(tmp_path),
    )


# ---------------------------------------------------------------------------
# T01 — Upload new Storage fails -> DB & old file untouched
# ---------------------------------------------------------------------------

def test_t01_upload_new_storage_failure_keeps_db_and_old_file_untouched(
    monkeypatch: pytest.MonkeyPatch,
):
    existing_doc = _make_existing_doc()
    mock_db = _make_mock_db(existing_doc)
    mock_bg = MagicMock()
    mock_delete = MagicMock()

    monkeypatch.setattr(
        knowledge_document_service,
        "upload_file_to_supabase",
        MagicMock(side_effect=AppException(status_code=500, message="Supabase upload error")),
    )
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", mock_delete)

    with pytest.raises(AppException):
        _run(
            knowledge_document_service.upload_document(
                file=_FakeUploadFile(),
                title="Đề án tuyển sinh 2026",
                current_user=SimpleNamespace(id="admin-1"),
                background_tasks=mock_bg,
                db=mock_db,
            )
        )

    assert existing_doc.file_path == OLD_URL
    assert existing_doc.status == StatusDocumentEnum.COMPLETED
    mock_db.commit.assert_not_called()
    mock_delete.assert_not_called()
    mock_bg.add_task.assert_not_called()


# ---------------------------------------------------------------------------
# T02 — Write temp file fails -> cleanup new storage; old file untouched
# ---------------------------------------------------------------------------

def test_t02_write_temp_file_failure_cleans_up_new_storage_and_keeps_old_file(
    monkeypatch: pytest.MonkeyPatch,
):
    existing_doc = _make_existing_doc()
    mock_db = _make_mock_db(existing_doc)
    mock_bg = MagicMock()
    uploaded_keys: list[str] = []
    deleted_keys: list[str] = []

    def _fake_upload(file_bytes, file_name, content_type="application/pdf"):
        uploaded_keys.append(file_name)
        return f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}"

    def _fake_delete(file_name):
        deleted_keys.append(file_name)
        return True

    monkeypatch.setattr(knowledge_document_service, "upload_file_to_supabase", _fake_upload)
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", _fake_delete)
    monkeypatch.setattr("builtins.open", MagicMock(side_effect=OSError("disk full")))

    with pytest.raises(OSError, match="disk full"):
        _run(
            knowledge_document_service.upload_document(
                file=_FakeUploadFile(),
                title="Đề án tuyển sinh 2026",
                current_user=SimpleNamespace(id="admin-1"),
                background_tasks=mock_bg,
                db=mock_db,
            )
        )

    assert len(uploaded_keys) == 1
    assert deleted_keys == [uploaded_keys[0]]
    assert OLD_KEY not in deleted_keys
    assert existing_doc.file_path == OLD_URL
    mock_db.commit.assert_not_called()
    mock_bg.add_task.assert_not_called()


# ---------------------------------------------------------------------------
# T03 & T06 & T09 — Happy overwrite: exact order & temp file NOT deleted early
# ---------------------------------------------------------------------------

def test_t03_t06_t09_overwrite_happy_path_exact_order_and_keeps_temp_for_bg_task(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    existing_doc = _make_existing_doc()
    mock_db = _make_mock_db(existing_doc)
    mock_bg = MagicMock()
    uploaded_keys: list[str] = []

    def _fake_upload(file_bytes, file_name, content_type="application/pdf"):
        uploaded_keys.append(file_name)
        events.append("upload_new_storage")
        return f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}"

    def _fake_delete(file_name):
        events.append(f"delete_storage:{file_name}")
        return True

    real_open = open

    def _tracking_open(path, mode="r", *args, **kwargs):
        if mode == "wb":
            events.append("write_temp")
        return real_open(path, mode, *args, **kwargs)

    mock_db.commit.side_effect = lambda: events.append("commit_db")
    mock_bg.add_task.side_effect = lambda *args, **kwargs: events.append("enqueue_bg")

    monkeypatch.setattr(knowledge_document_service, "upload_file_to_supabase", _fake_upload)
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", _fake_delete)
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

    assert len(uploaded_keys) == 1
    new_key = uploaded_keys[0]
    assert existing_doc.file_path == f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{new_key}"
    assert existing_doc.status == StatusDocumentEnum.PROCESSING
    assert response.id == existing_doc.id

    # Exact mandatory order: upload -> write temp -> commit DB -> delete old -> enqueue BG
    assert events == [
        "upload_new_storage",
        "write_temp",
        "commit_db",
        f"delete_storage:{OLD_KEY}",
        "enqueue_bg",
    ]

    # T09: Temp file still exists for background task to read
    _fn, _doc_id, temp_path = mock_bg.add_task.call_args.args
    assert os.path.exists(temp_path)


# ---------------------------------------------------------------------------
# T04 — DB commit fails -> rollback, cleanup new storage & temp, keep old file
# ---------------------------------------------------------------------------

def test_t04_db_commit_failure_order_and_preserves_old_file(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    existing_doc = _make_existing_doc()
    mock_db = _make_mock_db(existing_doc)
    mock_bg = MagicMock()
    uploaded_keys: list[str] = []
    written_temp_paths: list[str] = []

    def _fake_upload(file_bytes, file_name, content_type="application/pdf"):
        uploaded_keys.append(file_name)
        events.append("upload_new_storage")
        return f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}"

    def _fake_delete(file_name):
        events.append(f"cleanup_storage:{file_name}")
        return True

    real_open = open

    def _tracking_open(path, mode="r", *args, **kwargs):
        if mode == "wb":
            written_temp_paths.append(path)
            events.append("write_temp")
        return real_open(path, mode, *args, **kwargs)

    real_remove = os.remove

    def _tracking_remove(path):
        events.append("cleanup_temp")
        return real_remove(path)

    def _fail_commit():
        events.append("commit_failure")
        raise RuntimeError("db commit failed")

    mock_db.commit.side_effect = _fail_commit
    mock_db.rollback.side_effect = lambda: events.append("rollback_db")

    monkeypatch.setattr(knowledge_document_service, "upload_file_to_supabase", _fake_upload)
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", _fake_delete)
    monkeypatch.setattr("builtins.open", _tracking_open)
    monkeypatch.setattr(knowledge_document_service.os, "remove", _tracking_remove)

    with pytest.raises(RuntimeError, match="db commit failed"):
        _run(
            knowledge_document_service.upload_document(
                file=_FakeUploadFile(),
                title="Đề án tuyển sinh 2026",
                current_user=SimpleNamespace(id="admin-2"),
                background_tasks=mock_bg,
                db=mock_db,
            )
        )

    new_key = uploaded_keys[0]
    assert events == [
        "upload_new_storage",
        "write_temp",
        "commit_failure",
        "rollback_db",
        f"cleanup_storage:{new_key}",
        "cleanup_temp",
    ]
    assert not os.path.exists(written_temp_paths[0])
    mock_bg.add_task.assert_not_called()


# ---------------------------------------------------------------------------
# T05 — Cleanup new storage fails after DB commit failure -> preserve original error & log
# ---------------------------------------------------------------------------

def test_t05_cleanup_new_storage_failure_does_not_mask_commit_error_and_logs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    existing_doc = _make_existing_doc()
    mock_db = _make_mock_db(existing_doc)
    mock_bg = MagicMock()

    monkeypatch.setattr(
        knowledge_document_service,
        "upload_file_to_supabase",
        lambda file_bytes, file_name, content_type="application/pdf": f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}",
    )
    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        MagicMock(side_effect=RuntimeError("storage delete boom")),
    )
    mock_db.commit.side_effect = RuntimeError("original commit error")

    with caplog.at_level(logging.WARNING, logger="app.services.knowledge_document_service"):
        with pytest.raises(RuntimeError, match="original commit error"):
            _run(
                knowledge_document_service.upload_document(
                    file=_FakeUploadFile(),
                    title="Đề án tuyển sinh 2026",
                    current_user=SimpleNamespace(id="admin-2"),
                    background_tasks=mock_bg,
                    db=mock_db,
                )
            )

    assert any(
        "cleanup_new_storage" in rec.message and BUCKET in rec.message
        for rec in caplog.records
    )


# ---------------------------------------------------------------------------
# T07 — Cleanup old storage fails after DB commit -> keep new DB state, no rollback, log
# ---------------------------------------------------------------------------

def test_t07_cleanup_old_storage_failure_keeps_committed_db_and_logs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    existing_doc = _make_existing_doc()
    mock_db = _make_mock_db(existing_doc)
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
        response = _run(
            knowledge_document_service.upload_document(
                file=_FakeUploadFile(),
                title="Đề án tuyển sinh 2026",
                current_user=SimpleNamespace(id="admin-2"),
                background_tasks=mock_bg,
                db=mock_db,
            )
        )

    assert response.id == existing_doc.id
    mock_db.commit.assert_called_once()
    mock_db.rollback.assert_not_called()
    mock_bg.add_task.assert_called_once()
    assert any(
        "cleanup_old_storage" in rec.message and OLD_KEY in rec.message
        for rec in caplog.records
    )


# ---------------------------------------------------------------------------
# T08 — Old file_path is local CLI path -> never call Supabase delete with guessed key
# ---------------------------------------------------------------------------

def test_t08_old_local_path_skips_supabase_delete(
    monkeypatch: pytest.MonkeyPatch,
):
    existing_doc = _make_existing_doc(file_path="data/local_admission_2026.pdf")
    mock_db = _make_mock_db(existing_doc)
    mock_bg = MagicMock()
    mock_delete = MagicMock(return_value=True)

    monkeypatch.setattr(
        knowledge_document_service,
        "upload_file_to_supabase",
        lambda file_bytes, file_name, content_type="application/pdf": f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}",
    )
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", mock_delete)

    response = _run(
        knowledge_document_service.upload_document(
            file=_FakeUploadFile(),
            title="Đề án tuyển sinh 2026",
            current_user=SimpleNamespace(id="admin-2"),
            background_tasks=mock_bg,
            db=mock_db,
        )
    )

    assert response.id == existing_doc.id
    mock_delete.assert_not_called()
    mock_db.commit.assert_called_once()
    mock_bg.add_task.assert_called_once()


# ---------------------------------------------------------------------------
# T10 — BackgroundTask enqueue fails -> keep committed DB & new file, cleanup temp, mark FAILED in separate session
# ---------------------------------------------------------------------------

def test_t10_enqueue_failure_marks_failed_in_separate_transaction_and_keeps_new_file(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    existing_doc = _make_existing_doc()
    mock_db = _make_mock_db(existing_doc)
    mock_bg = MagicMock()
    uploaded_keys: list[str] = []
    deleted_keys: list[str] = []
    written_temp_paths: list[str] = []

    def _fake_upload(file_bytes, file_name, content_type="application/pdf"):
        uploaded_keys.append(file_name)
        return f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}"

    def _fake_delete(file_name):
        deleted_keys.append(file_name)
        events.append(f"delete_old:{file_name}")
        return True

    real_open = open

    def _tracking_open(path, mode="r", *args, **kwargs):
        if mode == "wb":
            written_temp_paths.append(path)
        return real_open(path, mode, *args, **kwargs)

    mock_db.commit.side_effect = lambda: events.append("commit_db")

    def _fail_enqueue(*args, **kwargs):
        events.append("enqueue_failure")
        raise RuntimeError("enqueue failed")

    mock_bg.add_task.side_effect = _fail_enqueue

    separate_db = MagicMock()
    separate_db.query.return_value.filter.return_value.update.side_effect = (
        lambda payload: events.append(f"separate_update:{payload['status']}")
    )
    separate_db.commit.side_effect = lambda: events.append("separate_commit")

    monkeypatch.setattr(knowledge_document_service, "upload_file_to_supabase", _fake_upload)
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", _fake_delete)
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: separate_db)
    monkeypatch.setattr("builtins.open", _tracking_open)

    with pytest.raises(RuntimeError, match="enqueue failed"):
        _run(
            knowledge_document_service.upload_document(
                file=_FakeUploadFile(),
                title="Đề án tuyển sinh 2026",
                current_user=SimpleNamespace(id="admin-2"),
                background_tasks=mock_bg,
                db=mock_db,
            )
        )

    # Upload DB transaction was NOT rolled back; new file was NOT deleted
    mock_db.rollback.assert_not_called()
    assert uploaded_keys[0] not in deleted_keys
    assert deleted_keys == [OLD_KEY]
    assert not os.path.exists(written_temp_paths[0])

    # Exact trace: commit -> delete old -> enqueue fail -> separate session update FAILED -> separate commit
    assert events == [
        "commit_db",
        f"delete_old:{OLD_KEY}",
        "enqueue_failure",
        f"separate_update:{StatusDocumentEnum.FAILED}",
        "separate_commit",
    ]
    separate_db.close.assert_called_once()


# ---------------------------------------------------------------------------
# T11 — Updating FAILED after enqueue failure also fails -> log & do not mask enqueue error
# ---------------------------------------------------------------------------

def test_t11_failed_status_update_error_does_not_mask_enqueue_exception(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    existing_doc = _make_existing_doc()
    mock_db = _make_mock_db(existing_doc)
    mock_bg = MagicMock()
    mock_bg.add_task.side_effect = RuntimeError("original enqueue error")

    separate_db = MagicMock()
    separate_db.commit.side_effect = RuntimeError("status db down")

    monkeypatch.setattr(
        knowledge_document_service,
        "upload_file_to_supabase",
        lambda file_bytes, file_name, content_type="application/pdf": f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}",
    )
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", MagicMock(return_value=True))
    monkeypatch.setattr(knowledge_document_service, "SessionLocal", lambda: separate_db)

    with caplog.at_level(logging.ERROR, logger="app.services.knowledge_document_service"):
        with pytest.raises(RuntimeError, match="original enqueue error"):
            _run(
                knowledge_document_service.upload_document(
                    file=_FakeUploadFile(),
                    title="Đề án tuyển sinh 2026",
                    current_user=SimpleNamespace(id="admin-2"),
                    background_tasks=mock_bg,
                    db=mock_db,
                )
            )

    separate_db.rollback.assert_called_once()
    separate_db.close.assert_called_once()
    assert any("Failed to mark document FAILED" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# T12 — Brand-new document (create) -> never calls delete_file_from_supabase
# ---------------------------------------------------------------------------

def test_t12_new_document_create_never_deletes_old_storage(
    monkeypatch: pytest.MonkeyPatch,
):
    mock_db = _make_mock_db(existing_doc=None)
    mock_bg = MagicMock()
    mock_delete = MagicMock()

    monkeypatch.setattr(
        knowledge_document_service,
        "upload_file_to_supabase",
        lambda file_bytes, file_name, content_type="application/pdf": f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}",
    )
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", mock_delete)

    response = _run(
        knowledge_document_service.upload_document(
            file=_FakeUploadFile(),
            title="Tài liệu mới 2026",
            current_user=SimpleNamespace(id="admin-1"),
            background_tasks=mock_bg,
            db=mock_db,
        )
    )

    assert response.id == "doc-new-1"
    mock_db.add.assert_called_once()
    mock_db.commit.assert_called_once()
    mock_delete.assert_not_called()
    mock_bg.add_task.assert_called_once()

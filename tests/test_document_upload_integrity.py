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
WINNER_KEY = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.pdf"
OLD_KEY = "11111111111111111111111111111111.pdf"
OLD_URL = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{OLD_KEY}"


class _FakeUploadFile:
    def __init__(
        self,
        data: bytes = b"%PDF-1.7\nsame-pdf-content",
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


def _make_integrity_error(constraint_name: str | None) -> IntegrityError:
    if constraint_name is None:
        orig = Exception("unique violation without diag")
    else:
        orig = SimpleNamespace(
            pgcode="23505",
            diag=SimpleNamespace(constraint_name=constraint_name),
        )
    return IntegrityError("INSERT INTO knowledge_documents ...", {}, orig)


def _make_mock_db(existing_doc: SimpleNamespace | None = None) -> MagicMock:
    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.first.side_effect = [
        existing_doc,
        None,
    ]
    mock_db.query.return_value.filter.return_value.populate_existing.return_value.with_for_update.return_value.first.return_value = existing_doc

    def _refresh(obj):
        if not getattr(obj, "id", None):
            obj.id = "doc-created-1"
        if not getattr(obj, "created_at", None):
            obj.created_at = datetime.now(timezone.utc)
        if not getattr(obj, "updated_at", None):
            obj.updated_at = datetime.now(timezone.utc)

    mock_db.refresh.side_effect = _refresh
    return mock_db


@pytest.fixture(autouse=True)
def _patch_env(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setattr(settings, "SUPABASE_URL", BASE_URL)
    monkeypatch.setattr(settings, "SUPABASE_BUCKET_NAME", BUCKET)
    monkeypatch.setattr(
        "app.utils.upload_validation.tempfile.gettempdir",
        lambda: str(tmp_path),
    )


# ---------------------------------------------------------------------------
# I01, I02, I03, I04, I05, I09 + Full Event Trace
# ---------------------------------------------------------------------------

def test_i01_to_i05_i09_duplicate_file_hash_integrity_error_event_trace_and_409(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    mock_db = _make_mock_db(existing_doc=None)
    mock_bg = MagicMock()
    uploaded_keys: list[str] = []
    deleted_keys: list[str] = []
    written_temp_paths: list[str] = []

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
            written_temp_paths.append(path)
            events.append("write_temp")
        return real_open(path, mode, *args, **kwargs)

    real_remove = os.remove

    def _tracking_remove(path):
        events.append("cleanup_temp")
        return real_remove(path)

    def _fail_commit():
        events.append("commit_integrity_error")
        raise _make_integrity_error("ix_knowledge_documents_file_hash")

    mock_db.commit.side_effect = _fail_commit
    mock_db.rollback.side_effect = lambda: events.append("rollback_db")

    monkeypatch.setattr(knowledge_document_service, "upload_file_to_supabase", _fake_upload)
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", _fake_delete)
    monkeypatch.setattr("builtins.open", _tracking_open)
    monkeypatch.setattr(knowledge_document_service.os, "remove", _tracking_remove)

    with pytest.raises(AppException) as exc_info:
        _run(
            knowledge_document_service.upload_document(
                file=_FakeUploadFile(),
                title="Đề án 2026",
                current_user=SimpleNamespace(id="admin-1"),
                background_tasks=mock_bg,
                db=mock_db,
            )
        )
    events.append(f"raise_{exc_info.value.status_code}")

    assert exc_info.value.status_code == 409
    assert exc_info.value.message == "Nội dung file này đã tồn tại trong hệ thống."

    # I02, I05: Only losing request's new object cleaned up; winner's key never touched
    assert len(uploaded_keys) == 1
    assert deleted_keys == [uploaded_keys[0]]
    assert WINNER_KEY not in deleted_keys
    assert OLD_KEY not in deleted_keys

    # I03: Temp file cleaned up
    assert not os.path.exists(written_temp_paths[0])

    # I04: BackgroundTask never enqueued; commit called only once (no extra commit after rollback)
    mock_bg.add_task.assert_not_called()
    assert mock_db.commit.call_count == 1

    # Exact mandatory event trace
    assert events == [
        "upload_new_storage",
        "write_temp",
        "commit_integrity_error",
        "rollback_db",
        "cleanup_new_storage",
        "cleanup_temp",
        "raise_409",
    ]


# ---------------------------------------------------------------------------
# I06 — Cleanup new Storage returns False -> still returns HTTP 409 & logs
# ---------------------------------------------------------------------------

def test_i06_cleanup_new_storage_returns_false_still_raises_409_and_logs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    mock_db = _make_mock_db(existing_doc=None)
    mock_db.commit.side_effect = _make_integrity_error("ix_knowledge_documents_file_hash")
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
        with pytest.raises(AppException) as exc_info:
            _run(
                knowledge_document_service.upload_document(
                    file=_FakeUploadFile(),
                    title="Đề án 2026",
                    current_user=SimpleNamespace(id="admin-1"),
                    background_tasks=mock_bg,
                    db=mock_db,
                )
            )

    assert exc_info.value.status_code == 409
    assert any(
        "cleanup_new_storage" in rec.message and BUCKET in rec.message
        for rec in caplog.records
    )


# ---------------------------------------------------------------------------
# I07 — Cleanup new Storage raises exception -> still returns HTTP 409
# ---------------------------------------------------------------------------

def test_i07_cleanup_new_storage_exception_still_raises_409(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    mock_db = _make_mock_db(existing_doc=None)
    mock_db.commit.side_effect = _make_integrity_error("ix_knowledge_documents_file_hash")
    mock_bg = MagicMock()

    monkeypatch.setattr(
        knowledge_document_service,
        "upload_file_to_supabase",
        lambda file_bytes, file_name, content_type="application/pdf": f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}",
    )
    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        MagicMock(side_effect=RuntimeError("supabase delete timeout")),
    )

    with caplog.at_level(logging.ERROR, logger="app.services.knowledge_document_service"):
        with pytest.raises(AppException) as exc_info:
            _run(
                knowledge_document_service.upload_document(
                    file=_FakeUploadFile(),
                    title="Đề án 2026",
                    current_user=SimpleNamespace(id="admin-1"),
                    background_tasks=mock_bg,
                    db=mock_db,
                )
            )

    assert exc_info.value.status_code == 409
    assert any("cleanup_new_storage" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# I08 — Cleanup temp file raises exception -> still returns HTTP 409
# ---------------------------------------------------------------------------

def test_i08_cleanup_temp_file_exception_still_raises_409(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    mock_db = _make_mock_db(existing_doc=None)
    mock_db.commit.side_effect = _make_integrity_error("ix_knowledge_documents_file_hash")
    mock_bg = MagicMock()

    monkeypatch.setattr(
        knowledge_document_service,
        "upload_file_to_supabase",
        lambda file_bytes, file_name, content_type="application/pdf": f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}",
    )
    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        MagicMock(return_value=True),
    )
    monkeypatch.setattr(
        knowledge_document_service.os,
        "remove",
        MagicMock(side_effect=PermissionError("locked file")),
    )

    with caplog.at_level(logging.WARNING, logger="app.services.knowledge_document_service"):
        with pytest.raises(AppException) as exc_info:
            _run(
                knowledge_document_service.upload_document(
                    file=_FakeUploadFile(),
                    title="Đề án 2026",
                    current_user=SimpleNamespace(id="admin-1"),
                    background_tasks=mock_bg,
                    db=mock_db,
                )
            )

    assert exc_info.value.status_code == 409
    assert any("cleanup_temp_file" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# I10 — IntegrityError from another constraint -> NOT mapped to duplicate-file 409
# ---------------------------------------------------------------------------

def test_i10_other_constraint_integrity_error_is_not_mapped_to_409(
    monkeypatch: pytest.MonkeyPatch,
):
    mock_db = _make_mock_db(existing_doc=None)
    mock_db.commit.side_effect = _make_integrity_error("knowledge_documents_uploaded_by_fkey")
    mock_bg = MagicMock()
    deleted_keys: list[str] = []

    monkeypatch.setattr(
        knowledge_document_service,
        "upload_file_to_supabase",
        lambda file_bytes, file_name, content_type="application/pdf": f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}",
    )
    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        lambda key: deleted_keys.append(key) or True,
    )

    with pytest.raises(IntegrityError):
        _run(
            knowledge_document_service.upload_document(
                file=_FakeUploadFile(),
                title="Đề án 2026",
                current_user=SimpleNamespace(id="admin-1"),
                background_tasks=mock_bg,
                db=mock_db,
            )
        )

    mock_db.rollback.assert_called_once()
    assert len(deleted_keys) == 1
    mock_bg.add_task.assert_not_called()


# ---------------------------------------------------------------------------
# I11 — IntegrityError with unknown/missing constraint_name -> NOT mapped to 409
# ---------------------------------------------------------------------------

def test_i11_unknown_constraint_integrity_error_is_not_mapped_to_409(
    monkeypatch: pytest.MonkeyPatch,
):
    mock_db = _make_mock_db(existing_doc=None)
    mock_db.commit.side_effect = _make_integrity_error(None)
    mock_bg = MagicMock()
    deleted_keys: list[str] = []

    monkeypatch.setattr(
        knowledge_document_service,
        "upload_file_to_supabase",
        lambda file_bytes, file_name, content_type="application/pdf": f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}",
    )
    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        lambda key: deleted_keys.append(key) or True,
    )

    with pytest.raises(IntegrityError):
        _run(
            knowledge_document_service.upload_document(
                file=_FakeUploadFile(),
                title="Đề án 2026",
                current_user=SimpleNamespace(id="admin-1"),
                background_tasks=mock_bg,
                db=mock_db,
            )
        )

    mock_db.rollback.assert_called_once()
    assert len(deleted_keys) == 1
    mock_bg.add_task.assert_not_called()


# ---------------------------------------------------------------------------
# I12 — Normal upload without IntegrityError -> unchanged behavior
# ---------------------------------------------------------------------------

def test_i12_normal_upload_unchanged(monkeypatch: pytest.MonkeyPatch):
    mock_db = _make_mock_db(existing_doc=None)
    mock_bg = MagicMock()
    mock_delete = MagicMock()

    monkeypatch.setattr(
        knowledge_document_service,
        "upload_file_to_supabase",
        lambda file_bytes, file_name, content_type="application/pdf": f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}",
    )
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", mock_delete)

    res = _run(
        knowledge_document_service.upload_document(
            file=_FakeUploadFile(),
            title="Tài liệu mới",
            current_user=SimpleNamespace(id="admin-1"),
            background_tasks=mock_bg,
            db=mock_db,
        )
    )

    assert res.id == "doc-created-1"
    mock_db.commit.assert_called_once()
    mock_db.rollback.assert_not_called()
    mock_delete.assert_not_called()
    mock_bg.add_task.assert_called_once()


# ---------------------------------------------------------------------------
# I13 — Overwrite commit succeeds -> P5b.4.3.2b lifecycle unchanged
# ---------------------------------------------------------------------------

def test_i13_overwrite_commit_success_preserves_p5b432b_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
):
    now = datetime.now(timezone.utc)
    existing_doc = SimpleNamespace(
        id="doc-ov-1",
        title="Đề án 2026",
        file_path=OLD_URL,
        file_hash="old-hash",
        file_size=500,
        status=StatusDocumentEnum.COMPLETED,
        enabled=True,
        total_pages=5,
        error_message=None,
        uploaded_by="admin-old",
        created_at=now,
        updated_at=now,
    )
    mock_db = _make_mock_db(existing_doc=existing_doc)
    mock_bg = MagicMock()
    deleted_keys: list[str] = []

    monkeypatch.setattr(
        knowledge_document_service,
        "upload_file_to_supabase",
        lambda file_bytes, file_name, content_type="application/pdf": f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}",
    )
    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        lambda key: deleted_keys.append(key) or True,
    )

    res = _run(
        knowledge_document_service.upload_document(
            file=_FakeUploadFile(),
            title="Đề án 2026",
            current_user=SimpleNamespace(id="admin-2"),
            background_tasks=mock_bg,
            db=mock_db,
        )
    )

    assert res.id == "doc-ov-1"
    mock_db.commit.assert_called_once()
    mock_db.rollback.assert_not_called()
    assert deleted_keys == [OLD_KEY]
    mock_bg.add_task.assert_called_once()

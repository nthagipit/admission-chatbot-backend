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
KEY_STD = "44444444444444444444444444444444.pdf"
URL_STD = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{KEY_STD}"


class _FakeUploadFile:
    def __init__(
        self,
        data: bytes = b"%PDF-1.7\noverwrite-bytes",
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
    doc_id: str = "doc-del-conc-1",
    file_path: str | None = URL_STD,
    status: str = StatusDocumentEnum.COMPLETED,
) -> SimpleNamespace:
    now = datetime.now(timezone.utc)
    return SimpleNamespace(
        id=doc_id,
        title="Đề án tuyển sinh 2026",
        file_path=file_path,
        file_hash="hash-old",
        file_size=1024,
        status=status,
        enabled=True,
        total_pages=10,
        error_message=None,
        uploaded_by="admin-1",
        created_at=now,
        updated_at=now,
    )


def _make_mock_db(doc: SimpleNamespace | None) -> MagicMock:
    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = doc
    mock_db.query.return_value.filter.return_value.first.return_value = doc
    mock_db.query.return_value.filter.return_value.count.return_value = 3
    return mock_db


# ---------------------------------------------------------------------------
# D01 & D07 — Missing document -> HTTP 404, no DB delete, no Storage delete
# ---------------------------------------------------------------------------

def test_d01_d07_missing_document_raises_404_without_db_or_storage_delete(
    monkeypatch: pytest.MonkeyPatch,
):
    mock_db = _make_mock_db(None)
    mock_delete_storage = MagicMock()
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", mock_delete_storage)

    with pytest.raises(AppException) as exc_info:
        knowledge_document_service.delete_document("missing-doc", mock_db)

    assert exc_info.value.status_code == 404
    mock_db.rollback.assert_called_once()
    mock_db.delete.assert_not_called()
    mock_db.commit.assert_not_called()
    mock_delete_storage.assert_not_called()


# ---------------------------------------------------------------------------
# D02 & D06 + PROCESSING Conflict Event Trace
# ---------------------------------------------------------------------------

def test_d02_d06_processing_document_raises_409_with_exact_conflict_trace(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    doc = _make_doc(status=StatusDocumentEnum.PROCESSING)
    mock_db = _make_mock_db(doc)
    mock_delete_storage = MagicMock()

    def _on_for_update():
        events.append("select_for_update")
        res = MagicMock()
        res.first.return_value = doc
        return res

    mock_db.query.return_value.filter.return_value.with_for_update.side_effect = _on_for_update
    mock_db.rollback.side_effect = lambda: events.append("rollback")
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", mock_delete_storage)

    with pytest.raises(AppException) as exc_info:
        knowledge_document_service.delete_document(doc.id, mock_db)
    events.append(f"raise_{exc_info.value.status_code}")

    assert exc_info.value.status_code == 409
    assert exc_info.value.message == "Tài liệu đang được xử lý, không thể xóa lúc này."
    mock_db.delete.assert_not_called()
    mock_db.commit.assert_not_called()
    mock_delete_storage.assert_not_called()
    assert events == [
        "select_for_update",
        "rollback",
        "raise_409",
    ]


# ---------------------------------------------------------------------------
# D03, D05, D08, D14 + Happy Path Event Trace
# ---------------------------------------------------------------------------

def test_d03_d05_d08_d14_completed_delete_uses_for_update_and_commits_before_storage_delete(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    doc = _make_doc(status=StatusDocumentEnum.COMPLETED)
    mock_db = _make_mock_db(doc)
    deleted_keys: list[str] = []

    def _on_for_update():
        events.append("select_for_update")
        res = MagicMock()
        res.first.return_value = doc
        return res

    real_extract = knowledge_document_service.extract_storage_key_from_path

    def _tracking_extract(path, bucket=None):
        events.append("extract_storage_key")
        return real_extract(path, bucket)

    def _fake_storage_delete(key: str) -> bool:
        deleted_keys.append(key)
        events.append("storage_delete")
        return True

    mock_db.query.return_value.filter.return_value.with_for_update.side_effect = _on_for_update
    mock_db.delete.side_effect = lambda obj: events.append("db_delete")
    mock_db.commit.side_effect = lambda: events.append("db_commit")

    monkeypatch.setattr(knowledge_document_service, "extract_storage_key_from_path", _tracking_extract)
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", _fake_storage_delete)

    result = knowledge_document_service.delete_document(doc.id, mock_db)
    events.append("return_success")

    assert result is True
    assert deleted_keys == [KEY_STD]
    assert events == [
        "select_for_update",
        "extract_storage_key",
        "db_delete",
        "db_commit",
        "storage_delete",
        "return_success",
    ]


# ---------------------------------------------------------------------------
# D04 — FAILED document deletes successfully
# ---------------------------------------------------------------------------

def test_d04_failed_document_deletes_successfully(monkeypatch: pytest.MonkeyPatch):
    doc = _make_doc(status=StatusDocumentEnum.FAILED)
    mock_db = _make_mock_db(doc)
    deleted_keys: list[str] = []
    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        lambda key: deleted_keys.append(key) or True,
    )

    assert knowledge_document_service.delete_document(doc.id, mock_db) is True
    mock_db.delete.assert_called_once_with(doc)
    mock_db.commit.assert_called_once()
    assert deleted_keys == [KEY_STD]


# ---------------------------------------------------------------------------
# D09 + DB Commit Failure Event Trace
# ---------------------------------------------------------------------------

def test_d09_db_commit_failure_rolls_back_and_skips_storage_delete_exact_trace(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    doc = _make_doc(status=StatusDocumentEnum.COMPLETED)
    mock_db = _make_mock_db(doc)
    mock_delete_storage = MagicMock()

    def _on_for_update():
        events.append("select_for_update")
        res = MagicMock()
        res.first.return_value = doc
        return res

    def _fail_commit():
        events.append("db_commit_failure")
        raise RuntimeError("db delete commit error")

    mock_db.query.return_value.filter.return_value.with_for_update.side_effect = _on_for_update
    mock_db.delete.side_effect = lambda obj: events.append("db_delete")
    mock_db.commit.side_effect = _fail_commit
    mock_db.rollback.side_effect = lambda: events.append("rollback")
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", mock_delete_storage)

    with pytest.raises(RuntimeError, match="db delete commit error"):
        knowledge_document_service.delete_document(doc.id, mock_db)

    mock_delete_storage.assert_not_called()
    assert events == [
        "select_for_update",
        "db_delete",
        "db_commit_failure",
        "rollback",
    ]


# ---------------------------------------------------------------------------
# D10 & D11 + Storage Cleanup Failure Event Trace
# ---------------------------------------------------------------------------

def test_d10_storage_delete_false_keeps_db_deleted_and_logs_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    events: list[str] = []
    doc = _make_doc()
    mock_db = _make_mock_db(doc)

    mock_db.query.return_value.filter.return_value.with_for_update.side_effect = lambda: (
        events.append("select_for_update") or MagicMock(first=MagicMock(return_value=doc))
    )
    mock_db.delete.side_effect = lambda obj: events.append("db_delete")
    mock_db.commit.side_effect = lambda: events.append("db_commit")

    def _storage_false(key: str) -> bool:
        events.append("storage_delete_failure")
        return False

    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", _storage_false)

    with caplog.at_level(logging.WARNING, logger="app.services.knowledge_document_service"):
        result = knowledge_document_service.delete_document(doc.id, mock_db)
        events.append("return_success")

    assert result is True
    mock_db.rollback.assert_not_called()
    assert any("cleanup_deleted_document_storage" in r.message and KEY_STD in r.message for r in caplog.records)
    assert events == [
        "select_for_update",
        "db_delete",
        "db_commit",
        "storage_delete_failure",
        "return_success",
    ]


def test_d11_storage_delete_exception_keeps_db_deleted_and_logs_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    doc = _make_doc()
    mock_db = _make_mock_db(doc)
    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        MagicMock(side_effect=RuntimeError("supabase down")),
    )

    with caplog.at_level(logging.ERROR, logger="app.services.knowledge_document_service"):
        result = knowledge_document_service.delete_document(doc.id, mock_db)

    assert result is True
    mock_db.commit.assert_called_once()
    mock_db.rollback.assert_not_called()
    assert any("cleanup_deleted_document_storage" in r.message and KEY_STD in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# D12 & D13 — Local CLI path & invalid/unsupported path -> DB delete only, no Storage call
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "non_supabase_path",
    [
        "data/local_2026.pdf",
        "https://evil.supabase.co/storage/v1/object/public/admissions-documents/x.pdf",
        f"{BASE_URL}/storage/v1/object/public/wrong-bucket/x.pdf",
        "",
        None,
    ],
)
def test_d12_d13_local_or_invalid_path_deletes_db_only(
    monkeypatch: pytest.MonkeyPatch,
    non_supabase_path,
):
    doc = _make_doc(file_path=non_supabase_path)
    mock_db = _make_mock_db(doc)
    mock_delete_storage = MagicMock()
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", mock_delete_storage)

    assert knowledge_document_service.delete_document(doc.id, mock_db) is True
    mock_db.delete.assert_called_once_with(doc)
    mock_db.commit.assert_called_once()
    mock_delete_storage.assert_not_called()


# ---------------------------------------------------------------------------
# D15, D16, D17 — Concurrent delete: only winner deletes DB & Storage; loser gets 404
# ---------------------------------------------------------------------------

def test_d15_d16_d17_concurrent_delete_only_winner_deletes_storage_loser_gets_404(
    monkeypatch: pytest.MonkeyPatch,
):
    doc = _make_doc()
    db_a = _make_mock_db(doc)
    # After A commits delete, B acquires lock and sees None
    db_b = _make_mock_db(None)
    deleted_keys: list[str] = []

    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        lambda key: deleted_keys.append(key) or True,
    )

    assert knowledge_document_service.delete_document(doc.id, db_a) is True
    with pytest.raises(AppException) as exc_b:
        knowledge_document_service.delete_document(doc.id, db_b)

    assert exc_b.value.status_code == 404
    assert deleted_keys == [KEY_STD]


# ---------------------------------------------------------------------------
# D18 — First delete fails commit -> Storage untouched -> second delete succeeds cleanly
# ---------------------------------------------------------------------------

def test_d18_first_delete_commit_failure_leaves_storage_intact_for_second_delete(
    monkeypatch: pytest.MonkeyPatch,
):
    doc = _make_doc()
    db_a = _make_mock_db(doc)
    db_a.commit.side_effect = RuntimeError("transient db error")
    db_b = _make_mock_db(doc)
    deleted_keys: list[str] = []

    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        lambda key: deleted_keys.append(key) or True,
    )

    with pytest.raises(RuntimeError, match="transient db error"):
        knowledge_document_service.delete_document(doc.id, db_a)

    assert deleted_keys == []

    # Second delete proceeds cleanly and deletes Storage once
    assert knowledge_document_service.delete_document(doc.id, db_b) is True
    assert deleted_keys == [KEY_STD]


# ---------------------------------------------------------------------------
# D19 — Delete wins lock before Overwrite -> Overwrite gets 404 & cleans up its new resources
# ---------------------------------------------------------------------------

def test_d19_delete_before_overwrite_causes_overwrite_404_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
):
    doc = _make_doc()
    db_delete = _make_mock_db(doc)

    # Overwrite saw doc before lock, then after delete commits, locked_doc is None
    db_overwrite = MagicMock()
    db_overwrite.query.return_value.filter.return_value.first.side_effect = [doc, None]
    db_overwrite.query.return_value.filter.return_value.populate_existing.return_value.with_for_update.return_value.first.return_value = None

    uploaded_keys: list[str] = []
    deleted_keys: list[str] = []
    mock_bg = MagicMock()

    monkeypatch.setattr(
        knowledge_document_service,
        "upload_file_to_supabase",
        lambda file_bytes, file_name, content_type="application/pdf": (
            uploaded_keys.append(file_name) or f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{file_name}"
        ),
    )
    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        lambda key: deleted_keys.append(key) or True,
    )

    # 1. Delete wins lock & commits
    assert knowledge_document_service.delete_document(doc.id, db_delete) is True
    assert deleted_keys == [KEY_STD]

    # 2. Overwrite acquires lock, sees None -> 404, cleans up only its own new key
    with pytest.raises(AppException) as exc_ov:
        _run(
            knowledge_document_service.upload_document(
                file=_FakeUploadFile(),
                title="Đề án tuyển sinh 2026",
                current_user=SimpleNamespace(id="admin-2"),
                background_tasks=mock_bg,
                db=db_overwrite,
            )
        )

    assert exc_ov.value.status_code == 404
    assert deleted_keys == [KEY_STD, uploaded_keys[0]]
    mock_bg.add_task.assert_not_called()


# ---------------------------------------------------------------------------
# D20 — Overwrite commits PROCESSING before Delete -> Delete gets HTTP 409
# ---------------------------------------------------------------------------

def test_d20_overwrite_commits_processing_before_delete_causes_delete_409(
    monkeypatch: pytest.MonkeyPatch,
):
    doc = _make_doc(status=StatusDocumentEnum.COMPLETED)
    db_overwrite = MagicMock()
    db_overwrite.query.return_value.filter.return_value.first.side_effect = [doc, None]
    db_overwrite.query.return_value.filter.return_value.populate_existing.return_value.with_for_update.return_value.first.return_value = doc
    db_delete = _make_mock_db(doc)

    deleted_keys: list[str] = []
    mock_bg = MagicMock()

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

    # 1. Overwrite wins lock and commits PROCESSING (and deletes old key once)
    _run(
        knowledge_document_service.upload_document(
            file=_FakeUploadFile(),
            title="Đề án tuyển sinh 2026",
            current_user=SimpleNamespace(id="admin-2"),
            background_tasks=mock_bg,
            db=db_overwrite,
        )
    )
    assert doc.status == StatusDocumentEnum.PROCESSING
    assert deleted_keys == [KEY_STD]

    # 2. Delete acquires lock, sees PROCESSING -> HTTP 409, no DB/Storage delete
    with pytest.raises(AppException) as exc_del:
        knowledge_document_service.delete_document(doc.id, db_delete)

    assert exc_del.value.status_code == 409
    db_delete.delete.assert_not_called()
    assert deleted_keys == [KEY_STD]


# ---------------------------------------------------------------------------
# D21 — Delete wins lock before Reprocess -> Reprocess gets HTTP 404
# ---------------------------------------------------------------------------

def test_d21_delete_before_reprocess_causes_reprocess_404(
    monkeypatch: pytest.MonkeyPatch,
):
    doc = _make_doc()
    db_delete = _make_mock_db(doc)
    db_reprocess = _make_mock_db(None)
    mock_dl = MagicMock()
    mock_bg = MagicMock()

    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", MagicMock(return_value=True))
    monkeypatch.setattr(knowledge_document_service, "download_file_from_supabase", mock_dl)

    assert knowledge_document_service.delete_document(doc.id, db_delete) is True

    with pytest.raises(AppException) as exc_rep:
        knowledge_document_service.reprocess_document(doc.id, mock_bg, db_reprocess)

    assert exc_rep.value.status_code == 404
    mock_dl.assert_not_called()
    mock_bg.add_task.assert_not_called()


# ---------------------------------------------------------------------------
# D22 — Reprocess commits PROCESSING before Delete -> Delete gets HTTP 409
# ---------------------------------------------------------------------------

def test_d22_reprocess_commits_processing_before_delete_causes_delete_409(
    monkeypatch: pytest.MonkeyPatch,
):
    doc = _make_doc(status=StatusDocumentEnum.COMPLETED)
    db_reprocess = _make_mock_db(doc)
    db_delete = _make_mock_db(doc)
    mock_bg = MagicMock()
    mock_delete_storage = MagicMock()

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        lambda key: b"%PDF-1.7\ndata",
    )
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", mock_delete_storage)

    # 1. Reprocess wins lock and commits PROCESSING
    knowledge_document_service.reprocess_document(doc.id, mock_bg, db_reprocess)
    assert doc.status == StatusDocumentEnum.PROCESSING

    # 2. Delete acquires lock, sees PROCESSING -> HTTP 409, no DB/Storage delete
    with pytest.raises(AppException) as exc_del:
        knowledge_document_service.delete_document(doc.id, db_delete)

    assert exc_del.value.status_code == 409
    db_delete.delete.assert_not_called()
    mock_delete_storage.assert_not_called()

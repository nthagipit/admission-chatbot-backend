from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import os
import re
from unittest.mock import MagicMock

import pytest

from app.core.config import settings
from app.core.exception import AppException
from app.services import knowledge_document_service
from app.utils.upload_validation import (
    MAX_TITLE_LENGTH,
    generate_safe_storage_key,
    generate_safe_temp_path,
    get_max_upload_size_bytes,
    read_upload_file_limited,
    resolve_document_title,
    sanitize_original_filename,
    validate_pdf_signature,
    validate_pdf_upload,
)


class _TrackingUploadFile:
    """Minimal async UploadFile test double that tracks exact bytes read."""

    def __init__(
        self,
        data: bytes,
        *,
        filename: str | None = "tuyen_sinh_2026.pdf",
        content_type: str | None = "application/pdf",
    ) -> None:
        self._data = data
        self._pos = 0
        self.filename = filename
        self.content_type = content_type
        self.read_calls: int = 0
        self.bytes_read: int = 0

    async def read(self, size: int = -1) -> bytes:
        self.read_calls += 1
        if size is None or size < 0:
            chunk = self._data[self._pos :]
            self._pos = len(self._data)
        else:
            chunk = self._data[self._pos : self._pos + size]
            self._pos += len(chunk)
        self.bytes_read += len(chunk)
        return chunk


def _run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# 1. File size tests
# ---------------------------------------------------------------------------

def test_config_default_max_upload_size():
    assert settings.MAX_UPLOAD_FILE_SIZE_MB >= 1
    assert get_max_upload_size_bytes(20) == 20 * 1024 * 1024


def test_file_size_smaller_than_limit():
    payload = b"%PDF-1.7\nhello"
    upload = _TrackingUploadFile(payload)
    result = _run(read_upload_file_limited(upload, max_size_bytes=1024, chunk_size=4))
    assert result == payload
    assert upload.bytes_read == len(payload)


def test_file_size_exact_limit():
    limit = 64
    payload = b"%PDF-1.7" + b"a" * (limit - 8)
    upload = _TrackingUploadFile(payload)
    result = _run(read_upload_file_limited(upload, max_size_bytes=limit, chunk_size=16))
    assert len(result) == limit
    assert result == payload


def test_file_size_exceeds_limit_by_one_byte():
    limit = 64
    payload = b"%PDF-1.7" + b"a" * (limit - 8 + 1)
    upload = _TrackingUploadFile(payload)
    with pytest.raises(AppException) as exc_info:
        _run(read_upload_file_limited(upload, max_size_bytes=limit, chunk_size=16))
    assert exc_info.value.status_code == 413


def test_file_size_exceeds_limit_by_many_mb_aborts_early():
    limit = 128 * 1024  # 128 KB
    chunk_size = 32 * 1024  # 32 KB
    total_payload_size = 5 * 1024 * 1024  # 5 MB
    payload = b"%PDF-1.7" + b"x" * (total_payload_size - 8)
    upload = _TrackingUploadFile(payload)

    with pytest.raises(AppException) as exc_info:
        _run(read_upload_file_limited(upload, max_size_bytes=limit, chunk_size=chunk_size))

    assert exc_info.value.status_code == 413
    # Must stop immediately after exceeding limit (at 5th 32KB chunk = 160KB), NOT read 5MB
    assert upload.bytes_read == limit + chunk_size
    assert upload.bytes_read < total_payload_size


# ---------------------------------------------------------------------------
# 2. Filename tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_name", [None, "", "   ", ".pdf", ".PDF", "doc.txt", "a.pdf.exe", "bad\x00.pdf"])
def test_invalid_filenames_rejected(bad_name):
    with pytest.raises(AppException) as exc_info:
        sanitize_original_filename(bad_name)
    assert exc_info.value.status_code == 400


def test_filename_uppercase_pdf_extension_accepted():
    assert sanitize_original_filename("DE_AN_2026.PDF") == "DE_AN_2026.PDF"


def test_filename_path_traversal_unix_stripped():
    assert sanitize_original_filename("../../evil.pdf") == "evil.pdf"


def test_filename_path_traversal_windows_backslash_stripped():
    assert sanitize_original_filename(r"C:\Users\Admin\..\..\secret\tuyen_sinh.pdf") == "tuyen_sinh.pdf"


def test_filename_vietnamese_unicode_and_special_chars():
    name = "Đề án tuyển sinh 2026 (bản chính thức) #1.pdf"
    assert sanitize_original_filename(name) == name


# ---------------------------------------------------------------------------
# 3. PDF signature tests
# ---------------------------------------------------------------------------

def test_pdf_signature_at_byte_zero():
    validate_pdf_signature(b"%PDF-1.7\n1 0 obj\n", content_type="application/pdf")


def test_pdf_signature_within_first_1024_bytes():
    payload = (b"\x00" * 512) + b"%PDF-1.4\nbody"
    validate_pdf_signature(payload, content_type="application/pdf")


def test_pdf_signature_beyond_1024_bytes_rejected():
    payload = (b"A" * 1024) + b"%PDF-1.7\n"
    with pytest.raises(AppException) as exc_info:
        validate_pdf_signature(payload, content_type="application/pdf")
    assert exc_info.value.status_code == 400


def test_fake_pdf_without_signature_rejected():
    with pytest.raises(AppException) as exc_info:
        validate_pdf_signature(b"<html><body>not a pdf</body></html>", content_type="application/pdf")
    assert exc_info.value.status_code == 400


def test_empty_file_rejected():
    upload = _TrackingUploadFile(b"")
    with pytest.raises(AppException) as exc_info:
        _run(read_upload_file_limited(upload, max_size_bytes=1024))
    assert exc_info.value.status_code == 400

    with pytest.raises(AppException) as exc_info2:
        validate_pdf_signature(b"")
    assert exc_info2.value.status_code == 400


# ---------------------------------------------------------------------------
# 4. MIME type tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mime", ["application/pdf", "application/octet-stream", None, "application/pdf; charset=binary"])
def test_allowed_or_absent_mime_with_valid_signature_accepted(mime):
    validate_pdf_signature(b"%PDF-1.7\ncontent", content_type=mime)


def test_mismatched_mime_with_valid_signature_rejected():
    with pytest.raises(AppException) as exc_info:
        validate_pdf_signature(b"%PDF-1.7\ncontent", content_type="text/html")
    assert exc_info.value.status_code == 400


def test_valid_mime_with_invalid_signature_rejected():
    with pytest.raises(AppException) as exc_info:
        validate_pdf_signature(b"MZ\x90\x00fake-binary", content_type="application/pdf")
    assert exc_info.value.status_code == 400


# ---------------------------------------------------------------------------
# 5. Title tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw_title", [None, "", "   \t\n  "])
def test_title_fallback_from_filename_strips_pdf_and_preserves_unicode(raw_title):
    resolved = resolve_document_title(raw_title, "Đề án tuyển sinh 2026.PDF")
    assert resolved == "Đề án tuyển sinh 2026"


def test_title_explicit_trimmed_and_preserves_unicode():
    resolved = resolve_document_title("  Thông tin tuyển sinh Đại học 2026  ", "abc.pdf")
    assert resolved == "Thông tin tuyển sinh Đại học 2026"


def test_title_exact_255_chars_accepted():
    title_255 = "A" * MAX_TITLE_LENGTH
    assert resolve_document_title(title_255, "doc.pdf") == title_255


def test_title_256_chars_rejected_without_silent_truncation():
    title_256 = "A" * (MAX_TITLE_LENGTH + 1)
    with pytest.raises(AppException) as exc_info:
        resolve_document_title(title_256, "doc.pdf")
    assert exc_info.value.status_code == 400


# ---------------------------------------------------------------------------
# 6. Storage key & temp path safety tests
# ---------------------------------------------------------------------------

def test_storage_key_and_temp_path_are_uuid_based_ascii_pdf(tmp_path):
    key = generate_safe_storage_key()
    assert re.fullmatch(r"[0-9a-f]{32}\.pdf", key)

    temp_path = generate_safe_temp_path(temp_dir=str(tmp_path))
    assert os.path.dirname(temp_path) == str(tmp_path)
    assert re.fullmatch(r"[0-9a-f]{32}\.pdf", os.path.basename(temp_path))


# ---------------------------------------------------------------------------
# 7. Integration tests with upload_document() (all external services mocked)
# ---------------------------------------------------------------------------

def test_upload_document_validation_failure_never_touches_supabase_db_or_bg_tasks(
    monkeypatch: pytest.MonkeyPatch,
):
    mock_upload_supabase = MagicMock()
    mock_delete_supabase = MagicMock()
    monkeypatch.setattr(knowledge_document_service, "upload_file_to_supabase", mock_upload_supabase)
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", mock_delete_supabase)

    mock_db = MagicMock()
    mock_bg = MagicMock()
    mock_user = MagicMock(id="admin-1")

    # Fake PDF (valid .pdf extension, invalid signature)
    fake_pdf = _TrackingUploadFile(b"NOT A PDF", filename="fake.pdf", content_type="application/pdf")

    with pytest.raises(AppException) as exc_info:
        _run(
            knowledge_document_service.upload_document(
                file=fake_pdf,
                title=None,
                current_user=mock_user,
                background_tasks=mock_bg,
                db=mock_db,
            )
        )

    assert exc_info.value.status_code == 400
    mock_upload_supabase.assert_not_called()
    mock_delete_supabase.assert_not_called()
    mock_db.query.assert_not_called()
    mock_db.add.assert_not_called()
    mock_db.commit.assert_not_called()
    mock_bg.add_task.assert_not_called()


def test_upload_document_omit_title_and_unicode_traversal_filename_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    captured_storage_keys: list[str] = []

    def _fake_upload(file_bytes: bytes, file_name: str, content_type: str = "application/pdf"):
        captured_storage_keys.append(file_name)
        return f"https://example.supabase.co/storage/v1/object/public/docs/{file_name}"

    monkeypatch.setattr(knowledge_document_service, "upload_file_to_supabase", _fake_upload)
    monkeypatch.setattr(
        "app.utils.upload_validation.tempfile.gettempdir",
        lambda: str(tmp_path),
    )

    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.first.return_value = None

    def _fake_refresh(obj):
        obj.id = "doc-new-1"
        obj.created_at = datetime.now(timezone.utc)
        obj.updated_at = datetime.now(timezone.utc)

    mock_db.refresh.side_effect = _fake_refresh
    mock_bg = MagicMock()
    mock_user = MagicMock(id="admin-1")

    pdf_bytes = b"%PDF-1.7\n%mock pdf content"
    upload = _TrackingUploadFile(
        pdf_bytes,
        filename=r"..\..\Đề án tuyển sinh 2026.PDF",
        content_type="application/pdf",
    )

    response = _run(
        knowledge_document_service.upload_document(
            file=upload,
            title=None,  # Previously crashed with AttributeError: file.name
            current_user=mock_user,
            background_tasks=mock_bg,
            db=mock_db,
        )
    )

    assert response.title == "Đề án tuyển sinh 2026"
    assert response.file_name == "Đề án tuyển sinh 2026.PDF"
    assert len(captured_storage_keys) == 1
    assert re.fullmatch(r"[0-9a-f]{32}\.pdf", captured_storage_keys[0])

    # Background task receives safe server-generated temp path inside tmp_path
    mock_bg.add_task.assert_called_once()
    _fn, doc_id, temp_path = mock_bg.add_task.call_args.args
    assert doc_id == "doc-new-1"
    assert os.path.dirname(temp_path) == str(tmp_path)
    assert re.fullmatch(r"[0-9a-f]{32}\.pdf", os.path.basename(temp_path))
    assert os.path.exists(temp_path)
    with open(temp_path, "rb") as f:
        assert f.read() == pdf_bytes

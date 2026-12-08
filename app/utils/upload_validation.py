from __future__ import annotations

from dataclasses import dataclass
import os
import tempfile
import uuid

from fastapi import UploadFile

from app.core.config import settings
from app.core.exception import AppException

PDF_SIGNATURE = b"%PDF-"
PDF_SIGNATURE_SCAN_BYTES = 1024
DEFAULT_READ_CHUNK_SIZE = 64 * 1024  # 64 KB
MAX_TITLE_LENGTH = 255
ALLOWED_PDF_MIME_TYPES = frozenset(
    {
        "application/pdf",
        "application/octet-stream",
    }
)


@dataclass(frozen=True)
class ValidatedUpload:
    original_filename: str
    title: str
    file_bytes: bytes
    file_size: int
    storage_key: str
    temp_file_path: str


def get_max_upload_size_bytes(max_size_mb: int | None = None) -> int:
    mb = settings.MAX_UPLOAD_FILE_SIZE_MB if max_size_mb is None else max_size_mb
    if isinstance(mb, bool) or not isinstance(mb, int) or mb <= 0:
        raise ValueError("MAX_UPLOAD_FILE_SIZE_MB must be a positive integer.")
    return mb * 1024 * 1024


def sanitize_original_filename(raw_filename: str | None) -> str:
    """
    Validate and sanitize client-supplied filename:
    - Rejects None, empty, or whitespace-only names.
    - Normalizes '/' and '\\' separators and strips all path components.
    - Rejects null bytes, '.' / '..', missing '.pdf' extension, or empty stem (e.g. '.PDF').
    """
    if raw_filename is None or not isinstance(raw_filename, str):
        raise AppException(status_code=400, message="Tên file tải lên không hợp lệ")

    if "\x00" in raw_filename:
        raise AppException(status_code=400, message="Tên file chứa ký tự không hợp lệ")

    normalized = raw_filename.replace("\\", "/")
    basename = normalized.split("/")[-1].strip()

    if not basename or basename in {".", ".."}:
        raise AppException(status_code=400, message="Tên file tải lên không hợp lệ")

    if not basename.lower().endswith(".pdf"):
        raise AppException(
            status_code=400,
            message="Hệ thống chỉ chấp nhận định dạng file .pdf",
        )

    stem = basename[:-4].strip()
    if not stem:
        raise AppException(status_code=400, message="Tên file tải lên không hợp lệ")

    return basename


async def read_upload_file_limited(
    file: UploadFile,
    *,
    max_size_bytes: int | None = None,
    chunk_size: int = DEFAULT_READ_CHUNK_SIZE,
) -> bytes:
    """
    Read UploadFile incrementally in fixed chunks and abort immediately
    with HTTP 413 once total bytes exceed max_size_bytes.
    """
    limit = get_max_upload_size_bytes() if max_size_bytes is None else max_size_bytes
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("max_size_bytes must be a positive integer.")

    buffer = bytearray()
    total_size = 0

    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total_size += len(chunk)
        if total_size > limit:
            max_mb = limit / (1024 * 1024)
            raise AppException(
                status_code=413,
                message=f"Kích thước file vượt quá giới hạn cho phép ({max_mb:g} MB)",
            )
        buffer.extend(chunk)

    if total_size == 0:
        raise AppException(status_code=400, message="File tải lên không có nội dung")

    return bytes(buffer)


def validate_pdf_signature(
    file_bytes: bytes,
    *,
    content_type: str | None = None,
) -> None:
    """
    Validate PDF binary signature ('%PDF-') within the first 1024 bytes,
    and apply explicit auxiliary MIME type policy:
    - 'application/pdf', 'application/octet-stream', or None/empty: allowed if signature is valid.
    - Other MIME types (e.g. 'text/html', 'image/png'): rejected with HTTP 400.
    MIME type is never sufficient by itself; signature check is always required.
    """
    if not file_bytes:
        raise AppException(status_code=400, message="File tải lên không có nội dung")

    header_window = file_bytes[:PDF_SIGNATURE_SCAN_BYTES]
    if PDF_SIGNATURE not in header_window:
        raise AppException(
            status_code=400,
            message="Nội dung file không đúng định dạng PDF hợp lệ",
        )

    if content_type is not None:
        normalized_mime = content_type.split(";", 1)[0].strip().lower()
        if normalized_mime and normalized_mime not in ALLOWED_PDF_MIME_TYPES:
            raise AppException(
                status_code=400,
                message=f"Loại tệp không được hỗ trợ: {normalized_mime}",
            )


def resolve_document_title(
    title: str | None,
    sanitized_filename: str,
    *,
    max_length: int = MAX_TITLE_LENGTH,
) -> str:
    """
    Resolve display title:
    - Uses trimmed explicit title if non-empty.
    - Otherwise falls back to sanitized filename without '.pdf' extension (preserving Unicode).
    - Rejects empty title or title exceeding max_length (255); never silently truncates.
    """
    if title is not None and title.strip():
        resolved = title.strip()
    else:
        if sanitized_filename.lower().endswith(".pdf"):
            resolved = sanitized_filename[:-4].strip()
        else:
            resolved = sanitized_filename.strip()

    if not resolved:
        raise AppException(status_code=400, message="Tiêu đề tài liệu không được để trống")

    if len(resolved) > max_length:
        raise AppException(
            status_code=400,
            message=f"Tiêu đề tài liệu không được vượt quá {max_length} ký tự",
        )

    return resolved


def generate_safe_storage_key() -> str:
    """Generate an ASCII UUID-based storage key with '.pdf' extension."""
    return f"{uuid.uuid4().hex}.pdf"


def generate_safe_temp_path(temp_dir: str | None = None) -> str:
    """Generate a server-controlled temporary PDF path independent of client filename."""
    base_dir = temp_dir or tempfile.gettempdir()
    return os.path.join(base_dir, f"{uuid.uuid4().hex}.pdf")


async def validate_pdf_upload(
    file: UploadFile,
    title: str | None,
    *,
    max_size_bytes: int | None = None,
    temp_dir: str | None = None,
) -> ValidatedUpload:
    """
    Execute full upload validation before any Storage, DB, or BackgroundTask operation:
    1. Validate & sanitize filename + '.pdf' extension.
    2. Stream-read file bytes with strict size cap (HTTP 413 on overflow).
    3. Verify PDF magic signature '%PDF-' (within first 1024 bytes) & auxiliary MIME policy.
    4. Resolve & validate display title (<= 255 chars, Unicode preserved).
    5. Generate server-controlled storage key and temporary file path.
    """
    original_filename = sanitize_original_filename(file.filename)
    file_bytes = await read_upload_file_limited(file, max_size_bytes=max_size_bytes)
    validate_pdf_signature(file_bytes, content_type=file.content_type)
    doc_title = resolve_document_title(title, original_filename)
    storage_key = generate_safe_storage_key()
    temp_file_path = generate_safe_temp_path(temp_dir=temp_dir)

    return ValidatedUpload(
        original_filename=original_filename,
        title=doc_title,
        file_bytes=file_bytes,
        file_size=len(file_bytes),
        storage_key=storage_key,
        temp_file_path=temp_file_path,
    )

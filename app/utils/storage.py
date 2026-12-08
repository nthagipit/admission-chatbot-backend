from urllib.parse import unquote, urlparse

from app.core.exception import AppException
import logging
from app.core.supabase import supabase
from app.core.config import settings

logger = logging.getLogger("app.utils.storage")

_ALLOWED_STORAGE_OBJECT_PREFIXES = (
    "/storage/v1/object/public/",
    "/storage/v1/object/sign/",
)


def extract_storage_key_from_path(
    file_path: str | None,
    bucket_name: str | None = None,
) -> str | None:
    """
    Extract and UTF-8 decode a Supabase Storage object key from a public or
    signed Supabase URL belonging to the configured project and bucket.

    Returns None for any invalid, external, mismatched-bucket, or local CLI path.
    """
    if not isinstance(file_path, str) or not file_path.strip():
        return None

    configured_url = getattr(settings, "SUPABASE_URL", None)
    configured_bucket = getattr(settings, "SUPABASE_BUCKET_NAME", None)
    if (
        not isinstance(configured_url, str)
        or not configured_url.strip()
        or not isinstance(configured_bucket, str)
        or not configured_bucket.strip()
    ):
        return None

    expected_bucket = configured_bucket.strip()
    if bucket_name is not None:
        if not isinstance(bucket_name, str) or bucket_name.strip() != expected_bucket:
            return None

    try:
        configured_parsed = urlparse(configured_url.strip())
        configured_port = configured_parsed.port
    except ValueError:
        return None

    if (
        configured_parsed.scheme.lower() not in {"http", "https"}
        or not configured_parsed.hostname
        or not configured_parsed.netloc
    ):
        return None

    try:
        parsed = urlparse(file_path.strip())
        parsed_port = parsed.port
    except ValueError:
        return None

    if (
        not parsed.scheme
        or not parsed.netloc
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        return None

    if parsed.scheme.lower() != configured_parsed.scheme.lower():
        return None
    if parsed.hostname.lower() != configured_parsed.hostname.lower():
        return None
    if parsed_port != configured_port:
        return None

    base_path = configured_parsed.path.rstrip("/")
    url_path = parsed.path
    if base_path:
        if not url_path.startswith(base_path + "/"):
            return None
        url_path = url_path[len(base_path) :]

    remainder: str | None = None
    for prefix in _ALLOWED_STORAGE_OBJECT_PREFIXES:
        if url_path.startswith(prefix):
            remainder = url_path[len(prefix) :]
            break

    if not remainder or "/" not in remainder:
        return None

    url_bucket, raw_key = remainder.split("/", 1)
    if url_bucket != expected_bucket:
        return None

    if not raw_key or raw_key.startswith("/") or raw_key.endswith("/"):
        return None

    raw_segments = raw_key.split("/")
    if any(not seg for seg in raw_segments):
        return None

    try:
        decoded_segments = [
            unquote(seg, encoding="utf-8", errors="strict")
            for seg in raw_segments
        ]
    except UnicodeDecodeError:
        return None

    for seg in decoded_segments:
        if not seg or seg in {".", ".."} or "\x00" in seg or "/" in seg or "\\" in seg:
            return None

    decoded_key = "/".join(decoded_segments)
    if not decoded_key.strip():
        return None

    return decoded_key

def upload_file_to_supabase(file_bytes: bytes, file_name: str, content_type: str = "application/pdf"):
    bucket = settings.SUPABASE_BUCKET_NAME

    try:
        res = supabase.storage.from_(bucket).upload(
            path=file_name,
            file=file_bytes,
            file_options={"content-type": content_type, "upsert": "true"}
        )

        public_url = supabase.storage.from_(bucket).get_public_url(file_name)
        return public_url
    except Exception as e:
        logger.error(f"Supabase upload error: {str(e)}", exc_info=True)
        raise AppException(status_code=500, message=f"Supabase upload error: {str(e)}")

def download_file_from_supabase(file_name: str):
    bucket = settings.SUPABASE_BUCKET_NAME
    try:
        return supabase.storage.from_(bucket).download(file_name)
    except Exception as e:
        logger.error(f"Supabase download error: {str(e)}", exc_info=True)
        raise AppException(status_code=500, message=f"Couldn't download file from Supabase Storage: {str(e)}")

def delete_file_from_supabase(file_name: str) -> bool:
    bucket = settings.SUPABASE_BUCKET_NAME
    try:
        res = supabase.storage.from_(bucket).remove([file_name])
        return len(res) > 0
    except Exception as e:
        logger.error(f"Supabase delete error: {str(e)}", exc_info=True)
        return False
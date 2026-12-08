from __future__ import annotations

import pytest

from app.core.config import settings
from app.utils.storage import extract_storage_key_from_path

BASE_URL = "https://proj123.supabase.co"
BUCKET = "admissions-documents"


@pytest.fixture(autouse=True)
def _configure_supabase(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "SUPABASE_URL", BASE_URL)
    monkeypatch.setattr(settings, "SUPABASE_BUCKET_NAME", BUCKET)


# ---------------------------------------------------------------------------
# Group A — Public URL
# ---------------------------------------------------------------------------

def test_a1_public_url_standard_uuid_key():
    url = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/9f4c2a1b3d4e5f60718293a4b5c6d7e8.pdf"
    assert extract_storage_key_from_path(url) == "9f4c2a1b3d4e5f60718293a4b5c6d7e8.pdf"


def test_a2_public_url_with_subfolder():
    url = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/2026/admission.pdf"
    assert extract_storage_key_from_path(url) == "2026/admission.pdf"


def test_a3_public_url_with_multi_level_subfolders():
    url = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/2026/ute/regular/de_an.pdf"
    assert extract_storage_key_from_path(url) == "2026/ute/regular/de_an.pdf"


def test_a4_public_url_with_download_query():
    url = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/abc123.pdf?download=true"
    assert extract_storage_key_from_path(url) == "abc123.pdf"


def test_a5_public_url_with_query_token():
    url = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/abc123.pdf?token=eyJhbGciOiJIUzI1NiJ9"
    assert extract_storage_key_from_path(url) == "abc123.pdf"


def test_a6_public_url_with_fragment():
    url = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/abc123.pdf#page=12"
    assert extract_storage_key_from_path(url) == "abc123.pdf"


def test_a7_public_url_with_trailing_question_mark():
    url = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/abc123.pdf?"
    assert extract_storage_key_from_path(url) == "abc123.pdf"


# ---------------------------------------------------------------------------
# Group B — Signed URL
# ---------------------------------------------------------------------------

def test_b1_signed_url_valid():
    url = f"{BASE_URL}/storage/v1/object/sign/{BUCKET}/abc123.pdf"
    assert extract_storage_key_from_path(url) == "abc123.pdf"


def test_b2_signed_url_with_query_token():
    url = f"{BASE_URL}/storage/v1/object/sign/{BUCKET}/abc123.pdf?token=secret.jwt.token"
    assert extract_storage_key_from_path(url) == "abc123.pdf"


def test_b3_signed_url_with_subfolder():
    url = f"{BASE_URL}/storage/v1/object/sign/{BUCKET}/2026/docs/abc123.pdf?token=xyz"
    assert extract_storage_key_from_path(url) == "2026/docs/abc123.pdf"


def test_b4_signed_url_wrong_bucket():
    url = f"{BASE_URL}/storage/v1/object/sign/other-bucket/abc123.pdf?token=xyz"
    assert extract_storage_key_from_path(url) is None


# ---------------------------------------------------------------------------
# Group C — URL encoding
# ---------------------------------------------------------------------------

def test_c1_key_with_percent_20_spaces():
    url = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/tuyen%20sinh%202026.pdf"
    assert extract_storage_key_from_path(url) == "tuyen sinh 2026.pdf"


def test_c2_key_with_vietnamese_unicode_url_encoded():
    # "Đề án tuyển sinh 2026.pdf" UTF-8 percent-encoded
    encoded = "%C4%90%E1%BB%81%20%C3%A1n%20tuy%E1%BB%83n%20sinh%202026.pdf"
    url = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{encoded}"
    assert extract_storage_key_from_path(url) == "Đề án tuyển sinh 2026.pdf"


def test_c3_key_with_special_chars_url_encoded():
    url = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/de_an_%28v1%29_%232%2Bfinal.pdf"
    assert extract_storage_key_from_path(url) == "de_an_(v1)_#2+final.pdf"


def test_c4_key_with_subfolders_and_url_encoded_chars():
    url = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/n%C4%83m%202026/tuy%E1%BB%83n%20sinh%20%28ch%C3%ADnh%20th%E1%BB%A9c%29.pdf"
    assert extract_storage_key_from_path(url) == "năm 2026/tuyển sinh (chính thức).pdf"


@pytest.mark.parametrize("bad_encoded", ["%FF.pdf", "%C3%28.pdf", "folder/%E0%A4%A.pdf"])
def test_c5_invalid_utf8_percent_encoding_rejected_safely(bad_encoded):
    url = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{bad_encoded}"
    assert extract_storage_key_from_path(url) is None


# ---------------------------------------------------------------------------
# Group D — Security & invalid input
# ---------------------------------------------------------------------------

def test_d1_different_hostname_rejected():
    url = f"https://evil.supabase.co/storage/v1/object/public/{BUCKET}/abc.pdf"
    assert extract_storage_key_from_path(url) is None


def test_d2_different_scheme_rejected():
    url = f"http://proj123.supabase.co/storage/v1/object/public/{BUCKET}/abc.pdf"
    assert extract_storage_key_from_path(url) is None


def test_d3_different_port_rejected(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "SUPABASE_URL", "https://proj123.supabase.co:8443")
    same_port_url = f"https://proj123.supabase.co:8443/storage/v1/object/public/{BUCKET}/abc.pdf"
    diff_port_url = f"https://proj123.supabase.co:9443/storage/v1/object/public/{BUCKET}/abc.pdf"
    no_port_url = f"https://proj123.supabase.co/storage/v1/object/public/{BUCKET}/abc.pdf"

    assert extract_storage_key_from_path(same_port_url) == "abc.pdf"
    assert extract_storage_key_from_path(diff_port_url) is None
    assert extract_storage_key_from_path(no_port_url) is None


def test_d4_fake_host_with_supabase_host_in_path_rejected():
    url = f"https://evil.com/proj123.supabase.co/storage/v1/object/public/{BUCKET}/abc.pdf"
    assert extract_storage_key_from_path(url) is None


def test_d5_wrong_bucket_rejected():
    url = f"{BASE_URL}/storage/v1/object/public/wrong-bucket/abc.pdf"
    assert extract_storage_key_from_path(url) is None


@pytest.mark.parametrize(
    "bad_prefix_url",
    [
        f"{BASE_URL}/storage/v1/object/authenticated/{BUCKET}/abc.pdf",
        f"{BASE_URL}/storage/v1/render/image/public/{BUCKET}/abc.pdf",
        f"{BASE_URL}/v1/object/public/{BUCKET}/abc.pdf",
    ],
)
def test_d6_wrong_storage_path_prefix_rejected(bad_prefix_url):
    assert extract_storage_key_from_path(bad_prefix_url) is None


@pytest.mark.parametrize(
    "missing_key_url",
    [
        f"{BASE_URL}/storage/v1/object/public/{BUCKET}",
        f"{BASE_URL}/storage/v1/object/public/{BUCKET}/",
        f"{BASE_URL}/storage/v1/object/public/{BUCKET}/?download=true",
        f"{BASE_URL}/storage/v1/object/public/{BUCKET}/folder/",
        f"{BASE_URL}/storage/v1/object/public/{BUCKET}/a//b.pdf",
        f"{BASE_URL}/storage/v1/object/public/{BUCKET}/../secret.pdf",
    ],
)
def test_d7_missing_or_malformed_object_key_rejected(missing_key_url):
    assert extract_storage_key_from_path(missing_key_url) is None


@pytest.mark.parametrize(
    "bad_input",
    [
        None,
        "",
        "   \t\n  ",
        "data/sample.pdf",
        "../data/sample.pdf",
        "proj123.supabase.co/storage/v1/object/public/admissions-documents/abc.pdf",
        "/storage/v1/object/public/admissions-documents/abc.pdf",
    ],
)
def test_d8_to_d13_none_empty_local_relative_and_schemeless_inputs_rejected(bad_input):
    assert extract_storage_key_from_path(bad_input) is None


# ---------------------------------------------------------------------------
# Group E — Configuration
# ---------------------------------------------------------------------------

def test_e1_default_bucket_from_settings_and_trailing_slash_in_supabase_url(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "SUPABASE_URL", f"{BASE_URL}/")
    url = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/abc.pdf"
    assert extract_storage_key_from_path(url) == "abc.pdf"


def test_e2_explicit_bucket_matching_settings_accepted():
    url = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/abc.pdf"
    assert extract_storage_key_from_path(url, bucket_name=BUCKET) == "abc.pdf"


def test_e3_explicit_bucket_different_from_settings_rejected():
    url = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/abc.pdf"
    assert extract_storage_key_from_path(url, bucket_name="another-bucket") is None


@pytest.mark.parametrize("bad_supabase_url", ["", "   ", "not-a-url", "ftp://proj123.supabase.co", None])
def test_e4_invalid_configured_supabase_url_handled_safely(
    monkeypatch: pytest.MonkeyPatch,
    bad_supabase_url,
):
    monkeypatch.setattr(settings, "SUPABASE_URL", bad_supabase_url)
    url = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/abc.pdf"
    assert extract_storage_key_from_path(url) is None

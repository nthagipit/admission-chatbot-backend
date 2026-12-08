from __future__ import annotations

import pytest

from tests.postgres_test_config import (
    EXPECTED_DATABASE,
    EXPECTED_PORT,
    get_validated_test_postgres_url,
    validate_test_postgres_url,
)


def test_valid_local_test_postgres_urls_accepted():
    u1 = f"postgresql+psycopg2://concurrency_test_user:secret@127.0.0.1:{EXPECTED_PORT}/{EXPECTED_DATABASE}"
    u2 = f"postgresql://concurrency_test_user:secret@localhost:{EXPECTED_PORT}/{EXPECTED_DATABASE}"
    assert validate_test_postgres_url(u1) == u1
    assert validate_test_postgres_url(u2) == u2


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "sqlite:///:memory:",
        f"postgresql+psycopg2://user:super_secret_pw@ep-demo.ap-southeast-1.aws.neon.tech:5432/neondb",
        f"postgresql+psycopg2://user:super_secret_pw@127.0.0.1:5432/{EXPECTED_DATABASE}",
        f"postgresql+psycopg2://user:super_secret_pw@127.0.0.1:{EXPECTED_PORT}/admissions_db",
        f"postgresql+psycopg2://user:super_secret_pw@127.0.0.1:{EXPECTED_PORT}/other_test",
        f"postgresql+psycopg2://user:super_secret_pw@10.0.0.5:{EXPECTED_PORT}/{EXPECTED_DATABASE}",
    ],
)
def test_invalid_or_production_urls_rejected_without_leaking_credentials(bad_url: str):
    with pytest.raises(RuntimeError) as exc_info:
        validate_test_postgres_url(bad_url)
    assert "super_secret_pw" not in str(exc_info.value)


def test_missing_env_returns_none_when_optional_and_raises_when_required(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("TEST_POSTGRES_URL", raising=False)
    assert get_validated_test_postgres_url(required=False) is None
    with pytest.raises(RuntimeError, match="TEST_POSTGRES_URL is not set"):
        get_validated_test_postgres_url(required=True)

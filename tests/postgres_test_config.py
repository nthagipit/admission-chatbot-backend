from __future__ import annotations

import os
from urllib.parse import urlparse

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

ALLOWED_SCHEMES = frozenset({"postgresql", "postgresql+psycopg2", "postgresql+psycopg"})
ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost"})
EXPECTED_PORT = 5433
EXPECTED_DATABASE = "admission_chatbot_concurrency_test"


def validate_test_postgres_url(raw_url: str) -> str:
    """
    Strictly validate that the supplied PostgreSQL URL targets ONLY the local
    isolated concurrency test database. Raises RuntimeError without ever
    exposing credentials or passwords.
    """
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise RuntimeError("TEST_POSTGRES_URL must be a non-empty PostgreSQL URL.")

    url = raw_url.strip()
    try:
        parsed = urlparse(url)
        port = parsed.port
    except ValueError as exc:
        raise RuntimeError("TEST_POSTGRES_URL could not be parsed as a valid URL.") from exc

    scheme = (parsed.scheme or "").lower()
    hostname = (parsed.hostname or "").lower()
    database = (parsed.path or "").lstrip("/")

    if scheme not in ALLOWED_SCHEMES:
        raise RuntimeError(
            f"Refusing TEST_POSTGRES_URL: unsupported scheme {scheme!r}."
        )

    if "neon.tech" in hostname:
        raise RuntimeError(
            "Refusing TEST_POSTGRES_URL: Neon production hostname is strictly forbidden."
        )

    neon_env = os.getenv("NEON_POSTGRESQL", "")
    if neon_env:
        try:
            neon_host = (urlparse(neon_env).hostname or "").lower()
            if neon_host and hostname == neon_host:
                raise RuntimeError(
                    "Refusing TEST_POSTGRES_URL: hostname matches NEON_POSTGRESQL."
                )
        except ValueError:
            pass

    if hostname not in ALLOWED_HOSTS:
        raise RuntimeError(
            f"Refusing TEST_POSTGRES_URL: host {hostname!r} is not local "
            f"(allowed: {sorted(ALLOWED_HOSTS)})."
        )

    if port != EXPECTED_PORT:
        raise RuntimeError(
            f"Refusing TEST_POSTGRES_URL: port {port!r} != expected {EXPECTED_PORT}."
        )

    if database != EXPECTED_DATABASE:
        raise RuntimeError(
            f"Refusing TEST_POSTGRES_URL: database {database!r} != expected "
            f"{EXPECTED_DATABASE!r}."
        )

    return url


def get_validated_test_postgres_url(*, required: bool = False) -> str | None:
    """
    Read TEST_POSTGRES_URL from environment and validate via safety guard.
    Never falls back to NEON_POSTGRESQL or DATABASE_URL.
    """
    raw_url = os.getenv("TEST_POSTGRES_URL")
    if raw_url is None or not raw_url.strip():
        if required:
            raise RuntimeError(
                "TEST_POSTGRES_URL is not set. Refusing to fall back to production database."
            )
        return None
    return validate_test_postgres_url(raw_url)


def create_test_engine(test_url: str) -> Engine:
    validated_url = validate_test_postgres_url(test_url)
    return create_engine(
        validated_url,
        pool_size=10,
        max_overflow=10,
        pool_pre_ping=True,
        connect_args={
            "options": "-c lock_timeout=5000 -c statement_timeout=15000"
        },
    )


def create_test_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )

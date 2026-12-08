from __future__ import annotations

from collections.abc import Generator

import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.services import knowledge_document_service
from tests.postgres_test_config import (
    create_test_engine,
    create_test_session_factory,
    get_validated_test_postgres_url,
)


@pytest.fixture(scope="session")
def pg_test_engine() -> Generator[Engine, None, None]:
    test_url = get_validated_test_postgres_url(required=False)
    if test_url is None:
        pytest.skip(
            "TEST_POSTGRES_URL is not set; skipping PostgreSQL concurrency tests."
        )

    engine = create_test_engine(test_url)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture(scope="session")
def pg_test_session_factory(
    pg_test_engine: Engine,
) -> sessionmaker[Session]:
    return create_test_session_factory(pg_test_engine)


@pytest.fixture()
def pg_concurrency_session_factory(
    pg_test_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> sessionmaker[Session]:
    """
    Bind knowledge_document_service.SessionLocal to the isolated PostgreSQL
    test session factory without modifying global app.db.base.SessionLocal.
    """
    monkeypatch.setattr(
        knowledge_document_service,
        "SessionLocal",
        pg_test_session_factory,
    )
    return pg_test_session_factory

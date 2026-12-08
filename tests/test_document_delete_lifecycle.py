from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy import ForeignKey, Integer, String, Text, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from app.core.config import settings
from app.core.exception import AppException
from app.enums.status_document_enum import StatusDocumentEnum
from app.services import knowledge_document_service

BASE_URL = "https://proj123.supabase.co"
BUCKET = "admissions-documents"
KEY_STD = "11111111111111111111111111111111.pdf"
URL_STD = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/{KEY_STD}"


@pytest.fixture(autouse=True)
def _patch_settings(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "SUPABASE_URL", BASE_URL)
    monkeypatch.setattr(settings, "SUPABASE_BUCKET_NAME", BUCKET)


def _make_doc(file_path: str | None = URL_STD, doc_id: str = "doc-del-1") -> SimpleNamespace:
    return SimpleNamespace(
        id=doc_id,
        file_path=file_path,
        title="Đề án 2026",
        status=StatusDocumentEnum.COMPLETED,
    )


# ---------------------------------------------------------------------------
# D01 — Document not found -> preserves HTTP 404 AppException
# ---------------------------------------------------------------------------

def test_d01_document_not_found_raises_404(monkeypatch: pytest.MonkeyPatch):
    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = None
    mock_delete = MagicMock()
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", mock_delete)

    with pytest.raises(AppException) as exc_info:
        knowledge_document_service.delete_document("missing-id", mock_db)

    assert exc_info.value.status_code == 404
    mock_db.delete.assert_not_called()
    mock_db.commit.assert_not_called()
    mock_delete.assert_not_called()


# ---------------------------------------------------------------------------
# D02 — Happy delete: exact event trace read -> db_delete -> db_commit -> storage_delete
# ---------------------------------------------------------------------------

def test_d02_delete_success_commits_db_before_storage_delete(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    doc = _make_doc()
    mock_db = MagicMock()

    def _read():
        events.append("read_document")
        return doc

    mock_db.query.return_value.filter.return_value.with_for_update.return_value.first.side_effect = _read
    mock_db.delete.side_effect = lambda obj: events.append("db_delete")
    mock_db.commit.side_effect = lambda: events.append("db_commit")

    def _fake_storage_delete(key: str) -> bool:
        events.append(f"storage_delete:{key}")
        return True

    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", _fake_storage_delete)

    result = knowledge_document_service.delete_document(doc.id, mock_db)

    assert result is True
    assert events == [
        "read_document",
        "db_delete",
        "db_commit",
        f"storage_delete:{KEY_STD}",
    ]


# ---------------------------------------------------------------------------
# D03 — DB commit failure -> rollback, never delete Storage
# ---------------------------------------------------------------------------

def test_d03_db_commit_failure_rolls_back_and_never_deletes_storage(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []
    doc = _make_doc()
    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.with_for_update.return_value.first.side_effect = lambda: (
        events.append("read_document") or doc
    )
    mock_db.delete.side_effect = lambda obj: events.append("db_delete")

    def _fail_commit():
        events.append("db_commit_failure")
        raise RuntimeError("db delete commit failed")

    mock_db.commit.side_effect = _fail_commit
    mock_db.rollback.side_effect = lambda: events.append("db_rollback")

    mock_delete = MagicMock()
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", mock_delete)

    with pytest.raises(RuntimeError, match="db delete commit failed"):
        knowledge_document_service.delete_document(doc.id, mock_db)

    assert events == [
        "read_document",
        "db_delete",
        "db_commit_failure",
        "db_rollback",
    ]
    mock_delete.assert_not_called()


# ---------------------------------------------------------------------------
# D04 — Storage delete returns False -> DB stays committed, warning logged
# ---------------------------------------------------------------------------

def test_d04_storage_delete_returns_false_keeps_db_committed_and_logs_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    doc = _make_doc()
    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = doc
    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        MagicMock(return_value=False),
    )

    with caplog.at_level(logging.WARNING, logger="app.services.knowledge_document_service"):
        result = knowledge_document_service.delete_document(doc.id, mock_db)

    assert result is True
    mock_db.commit.assert_called_once()
    mock_db.rollback.assert_not_called()
    assert any(
        "cleanup_deleted_document_storage" in rec.message
        and doc.id in rec.message
        and BUCKET in rec.message
        and KEY_STD in rec.message
        for rec in caplog.records
    )


# ---------------------------------------------------------------------------
# D05 — Storage delete raises exception -> DB stays committed, error logged
# ---------------------------------------------------------------------------

def test_d05_storage_delete_exception_keeps_db_committed_and_logs_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    doc = _make_doc()
    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = doc
    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        MagicMock(side_effect=RuntimeError("supabase timeout")),
    )

    with caplog.at_level(logging.ERROR, logger="app.services.knowledge_document_service"):
        result = knowledge_document_service.delete_document(doc.id, mock_db)

    assert result is True
    mock_db.commit.assert_called_once()
    mock_db.rollback.assert_not_called()
    assert any(
        "cleanup_deleted_document_storage" in rec.message
        and doc.id in rec.message
        and KEY_STD in rec.message
        and "RuntimeError" in rec.message
        for rec in caplog.records
    )


# ---------------------------------------------------------------------------
# D06 — Local CLI path -> never calls Supabase delete
# ---------------------------------------------------------------------------

def test_d06_local_path_skips_supabase_delete(monkeypatch: pytest.MonkeyPatch):
    doc = _make_doc(file_path="data/local_2026.pdf")
    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = doc
    mock_delete = MagicMock()
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", mock_delete)

    result = knowledge_document_service.delete_document(doc.id, mock_db)

    assert result is True
    mock_db.delete.assert_called_once_with(doc)
    mock_db.commit.assert_called_once()
    mock_delete.assert_not_called()


# ---------------------------------------------------------------------------
# D07 — Supabase URL with query/fragment -> extracts clean key
# ---------------------------------------------------------------------------

def test_d07_supabase_url_with_query_and_fragment_extracts_clean_key(
    monkeypatch: pytest.MonkeyPatch,
):
    url = f"{BASE_URL}/storage/v1/object/sign/{BUCKET}/{KEY_STD}?token=secret123#page=2"
    doc = _make_doc(file_path=url)
    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = doc
    deleted_keys: list[str] = []

    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        lambda key: deleted_keys.append(key) or True,
    )

    assert knowledge_document_service.delete_document(doc.id, mock_db) is True
    assert deleted_keys == [KEY_STD]


# ---------------------------------------------------------------------------
# D08 — URL-encoded characters and subfolder -> passes decoded full key
# ---------------------------------------------------------------------------

def test_d08_encoded_characters_and_subfolder_decoded_properly(
    monkeypatch: pytest.MonkeyPatch,
):
    url = f"{BASE_URL}/storage/v1/object/public/{BUCKET}/2026/%C4%90%E1%BB%81%20%C3%A1n.pdf"
    doc = _make_doc(file_path=url)
    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = doc
    deleted_keys: list[str] = []

    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        lambda key: deleted_keys.append(key) or True,
    )

    assert knowledge_document_service.delete_document(doc.id, mock_db) is True
    assert deleted_keys == ["2026/Đề án.pdf"]


# ---------------------------------------------------------------------------
# D09 — Document with chunks -> ORM/FK cascade deletes chunks
# ---------------------------------------------------------------------------

def test_d09_delete_document_cascades_chunks_in_sqlite(
    monkeypatch: pytest.MonkeyPatch,
):
    class _Base(DeclarativeBase):
        pass

    class _Doc(_Base):
        __tablename__ = "knowledge_documents"
        id: Mapped[str] = mapped_column(String(36), primary_key=True)
        file_path: Mapped[str] = mapped_column(String(255), nullable=False)
        status: Mapped[str] = mapped_column(String(50), nullable=False, default=StatusDocumentEnum.COMPLETED)
        chunks: Mapped[list["_Chunk"]] = relationship(
            back_populates="document",
            cascade="all, delete-orphan",
        )

    class _Chunk(_Base):
        __tablename__ = "document_chunks"
        id: Mapped[str] = mapped_column(String(36), primary_key=True)
        document_id: Mapped[str] = mapped_column(
            String(36),
            ForeignKey("knowledge_documents.id", ondelete="CASCADE"),
            nullable=False,
        )
        chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
        content: Mapped[str] = mapped_column(Text, nullable=False)
        document: Mapped["_Doc"] = relationship(back_populates="chunks")

    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    _Base.metadata.create_all(engine)
    SessionFactory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session: Session = SessionFactory()

    try:
        doc = _Doc(id="doc-cascade-1", file_path=URL_STD)
        session.add(doc)
        session.flush()
        session.add_all([
            _Chunk(id="c1", document_id=doc.id, chunk_index=0, content="A"),
            _Chunk(id="c2", document_id=doc.id, chunk_index=1, content="B"),
        ])
        session.commit()

        monkeypatch.setattr(knowledge_document_service, "KnowledgeDocument", _Doc)
        deleted_keys: list[str] = []
        monkeypatch.setattr(
            knowledge_document_service,
            "delete_file_from_supabase",
            lambda key: deleted_keys.append(key) or True,
        )

        assert knowledge_document_service.delete_document(doc.id, session) is True
        assert session.query(_Doc).count() == 0
        assert session.query(_Chunk).count() == 0
        assert deleted_keys == [KEY_STD]
    finally:
        session.close()
        engine.dispose()


# ---------------------------------------------------------------------------
# D10 — Invalid / external Storage URL -> never guesses key, never calls Supabase delete
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_path",
    [
        "https://evil.supabase.co/storage/v1/object/public/admissions-documents/abc.pdf",
        f"{BASE_URL}/storage/v1/object/public/wrong-bucket/abc.pdf",
        "",
        None,
    ],
)
def test_d10_invalid_storage_key_skips_supabase_delete(
    monkeypatch: pytest.MonkeyPatch,
    bad_path,
):
    doc = _make_doc(file_path=bad_path)
    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = doc
    mock_delete = MagicMock()
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", mock_delete)

    assert knowledge_document_service.delete_document(doc.id, mock_db) is True
    mock_db.commit.assert_called_once()
    mock_delete.assert_not_called()

from __future__ import annotations

import asyncio
import hashlib
import io
from pathlib import Path
import threading
import uuid

from fastapi import UploadFile
import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker
from starlette.datastructures import Headers

from app.core.config import settings
from app.enums.status_document_enum import StatusDocumentEnum
from app.models.document_chunk_model import DocumentChunk
from app.models.knowledge_document_model import KnowledgeDocument
from app.models.user_model import User
from app.services import knowledge_document_service
from app.services.knowledge_document_service import (
    _IngestionDocumentSnapshot,
    _finalize_document_ingestion,
    _mark_document_ingestion_failed,
)
from app.utils import upload_validation

pytestmark = pytest.mark.pg_concurrency


def _storage_public_url(storage_key: str) -> str:
    base_url = (
        settings.SUPABASE_URL.rstrip("/")
        if settings.SUPABASE_URL
        else "https://example.supabase.co"
    )
    return (
        f"{base_url}/storage/v1/object/public/"
        f"{settings.SUPABASE_BUCKET_NAME}/{storage_key}"
    )


def _make_pdf_bytes(tag: str) -> bytes:
    return f"%PDF-1.4\n% pg-ing-test-{tag}\n%%EOF\n".encode("utf-8")


def _make_upload_file(filename: str, payload: bytes) -> UploadFile:
    return UploadFile(
        file=io.BytesIO(payload),
        filename=filename,
        headers=Headers({"content-type": "application/pdf"}),
    )


def _create_test_user(session_factory: sessionmaker[Session], tag: str) -> User:
    user = User(
        id=str(uuid.uuid4()),
        email=f"pg-ing-{tag}-{uuid.uuid4().hex[:10]}@test.local",
        password_hash=None,
        full_name="PG Ingestion Concurrency User",
        auth_provider="local",
        role="admin",
    )
    db = session_factory()
    try:
        db.add(user)
        db.commit()
        db.refresh(user)
        return user
    finally:
        db.close()


def _create_document_with_chunks(
    session_factory: sessionmaker[Session],
    *,
    uploaded_by: str,
    title: str,
    storage_key: str,
    payload: bytes,
    status: str = StatusDocumentEnum.PROCESSING,
    chunk_prefix: str = "old-chunk",
    num_chunks: int = 2,
) -> KnowledgeDocument:
    doc = KnowledgeDocument(
        id=str(uuid.uuid4()),
        uploaded_by=uploaded_by,
        title=title,
        file_path=_storage_public_url(storage_key),
        status=status,
        file_hash=hashlib.sha256(payload).hexdigest(),
        enabled=True,
        file_size=len(payload),
        total_pages=None,
        error_message=None,
    )
    db = session_factory()
    try:
        db.add(doc)
        db.flush()
        for idx in range(num_chunks):
            db.add(
                DocumentChunk(
                    id=str(uuid.uuid4()),
                    document_id=doc.id,
                    chunk_index=idx,
                    content=f"{chunk_prefix}-{idx}",
                    embedding=[0.0] * 768,
                    embedding_text=f"{chunk_prefix}-{idx}",
                    chunk_metadata={"page": idx + 1},
                )
            )
        db.commit()
        db.refresh(doc)
        return doc
    finally:
        db.close()


def _cleanup_records_by_ids(
    session_factory: sessionmaker[Session],
    *,
    document_ids: list[str],
    user_ids: list[str],
) -> None:
    db = session_factory()
    try:
        for doc_id in document_ids:
            doc = (
                db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == doc_id)
                .first()
            )
            if doc is not None:
                db.delete(doc)
        for user_id in user_ids:
            user = db.query(User).filter(User.id == user_id).first()
            if user is not None:
                db.delete(user)
        db.commit()
    finally:
        db.close()

    check_db = session_factory()
    try:
        if document_ids:
            assert (
                check_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id.in_(document_ids))
                .count()
                == 0
            )
            assert (
                check_db.query(DocumentChunk)
                .filter(DocumentChunk.document_id.in_(document_ids))
                .count()
                == 0
            )
        if user_ids:
            assert (
                check_db.query(User).filter(User.id.in_(user_ids)).count() == 0
            )
    finally:
        check_db.close()


def _patch_mock_phase2(
    monkeypatch: pytest.MonkeyPatch,
    *,
    chunks_payload: list[dict],
    total_pages: int = 4,
    on_embed: callable | None = None,
) -> None:
    monkeypatch.setattr(
        knowledge_document_service,
        "extract_pdf",
        lambda _path: {"blocks": [{"text": "mock"}], "total_pages": total_pages},
    )
    monkeypatch.setattr(knowledge_document_service, "blocks_to_docs", lambda b: b)
    monkeypatch.setattr(
        knowledge_document_service, "chunk_documents", lambda _d: list(chunks_payload)
    )

    def _fake_embed(texts: list[str]) -> list[list[float]]:
        if on_embed is not None:
            on_embed(texts)
        return [[0.25] * 768 for _ in texts]

    monkeypatch.setattr(
        knowledge_document_service.embedder, "embed_documents", _fake_embed
    )


# ---------------------------------------------------------------------------
# PG-I1 — No `idle in transaction` PostgreSQL connection during Phase 2
# ---------------------------------------------------------------------------


def test_pg_i1_no_idle_in_transaction_during_phase2(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_id = uuid.uuid4().hex[:12]
    user = _create_test_user(pg_concurrency_session_factory, f"i1-{run_id}")
    storage_key = f"{uuid.uuid4().hex}.pdf"
    payload = _make_pdf_bytes(f"i1-{run_id}")
    doc = _create_document_with_chunks(
        pg_concurrency_session_factory,
        uploaded_by=user.id,
        title=f"PG I1 No Idle Tx {run_id}",
        storage_key=storage_key,
        payload=payload,
        status=StatusDocumentEnum.PROCESSING,
        num_chunks=1,
    )
    temp_pdf = tmp_path / f"i1_{run_id}.pdf"
    temp_pdf.write_bytes(payload)

    embed_entered = threading.Event()
    release_embed = threading.Event()

    def _pause_in_embed(_texts: list[str]) -> None:
        embed_entered.set()
        assert release_embed.wait(timeout=10.0)

    _patch_mock_phase2(
        monkeypatch,
        chunks_payload=[
            {"chunk_index": 0, "content": "fresh-i1-0", "metadata": {"page": 1}},
            {"chunk_index": 1, "content": "fresh-i1-1", "metadata": {"page": 2}},
        ],
        total_pages=5,
        on_embed=_pause_in_embed,
    )

    worker_error: list[BaseException] = []

    def _run_ingestion() -> None:
        try:
            knowledge_document_service.process_knowledge_document_ingestion(
                doc.id, str(temp_pdf)
            )
        except BaseException as exc:  # noqa: BLE001
            worker_error.append(exc)

    t = threading.Thread(target=_run_ingestion, name="pg-i1-worker")
    try:
        t.start()
        assert embed_entered.wait(timeout=10.0)

        # Observe PostgreSQL pg_stat_activity from an independent connection
        observer_db = pg_concurrency_session_factory()
        try:
            observer_pid = observer_db.execute(text("SELECT pg_backend_pid()")).scalar_one()
            idle_in_tx_rows = (
                observer_db.execute(
                    text(
                        "SELECT pid, state, query FROM pg_stat_activity "
                        "WHERE datname = current_database() "
                        "AND pid <> :observer_pid "
                        "AND state LIKE 'idle in transaction%'"
                    ),
                    {"observer_pid": observer_pid},
                )
                .mappings()
                .all()
            )
            assert idle_in_tx_rows == [], (
                f"Expected 0 idle-in-transaction connections during Phase 2, found: {idle_in_tx_rows}"
            )
        finally:
            observer_db.close()

        release_embed.set()
        t.join(timeout=15.0)
        assert not t.is_alive()
        assert worker_error == []
        assert not temp_pdf.exists()

        verify_db = pg_concurrency_session_factory()
        try:
            persisted = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == doc.id)
                .one()
            )
            assert persisted.status == StatusDocumentEnum.COMPLETED
            assert persisted.total_pages == 5
            chunks = (
                verify_db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == doc.id)
                .order_by(DocumentChunk.chunk_index.asc())
                .all()
            )
            assert [c.content for c in chunks] == ["fresh-i1-0", "fresh-i1-1"]
        finally:
            verify_db.close()
    finally:
        release_embed.set()
        if t.is_alive():
            t.join(timeout=5.0)
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[doc.id],
            user_ids=[user.id],
        )


# ---------------------------------------------------------------------------
# PG-I2 — Zombie Task A after Overwrite to File B
# ---------------------------------------------------------------------------


def test_pg_i2_zombie_task_a_after_overwrite_does_not_overwrite_b(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_id = uuid.uuid4().hex[:12]
    user = _create_test_user(pg_concurrency_session_factory, f"i2-{run_id}")
    key_a = f"{uuid.uuid4().hex}.pdf"
    payload_a = _make_pdf_bytes(f"i2-a-{run_id}")
    payload_b = _make_pdf_bytes(f"i2-b-{run_id}")
    hash_b = hashlib.sha256(payload_b).hexdigest()
    doc_title = f"PG I2 Zombie Overwrite {run_id}"

    doc = _create_document_with_chunks(
        pg_concurrency_session_factory,
        uploaded_by=user.id,
        title=doc_title,
        storage_key=key_a,
        payload=payload_a,
        status=StatusDocumentEnum.PROCESSING,
        chunk_prefix="initial-a",
        num_chunks=1,
    )
    temp_pdf_a = tmp_path / f"i2_a_{run_id}.pdf"
    temp_pdf_a.write_bytes(payload_a)

    embed_entered = threading.Event()
    release_embed = threading.Event()

    def _pause_in_embed(_texts: list[str]) -> None:
        embed_entered.set()
        assert release_embed.wait(timeout=10.0)

    _patch_mock_phase2(
        monkeypatch,
        chunks_payload=[
            {"chunk_index": 0, "content": "STALE-FROM-TASK-A", "metadata": {"page": 1}},
        ],
        total_pages=99,
        on_embed=_pause_in_embed,
    )

    uploaded_b_keys: list[str] = []

    def _fake_upload(file_bytes: bytes, file_name: str, content_type: str = "application/pdf") -> str:
        uploaded_b_keys.append(file_name)
        return _storage_public_url(file_name)

    monkeypatch.setattr(knowledge_document_service, "upload_file_to_supabase", _fake_upload)
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", lambda _k: True)
    monkeypatch.setattr(upload_validation.tempfile, "gettempdir", lambda: str(tmp_path))

    class _NoopBg:
        def add_task(self, *args, **kwargs) -> None:
            pass

    t = threading.Thread(
        target=knowledge_document_service.process_knowledge_document_ingestion,
        args=(doc.id, str(temp_pdf_a)),
        name="pg-i2-zombie-a",
    )
    try:
        t.start()
        assert embed_entered.wait(timeout=10.0)

        # Simulate recovery (reset to FAILED) + real upload_document() overwrite to File B
        reset_db = pg_concurrency_session_factory()
        try:
            d = reset_db.query(KnowledgeDocument).filter(KnowledgeDocument.id == doc.id).one()
            d.status = StatusDocumentEnum.FAILED
            reset_db.commit()
        finally:
            reset_db.close()

        ovr_db = pg_concurrency_session_factory()
        try:
            asyncio.run(
                knowledge_document_service.upload_document(
                    file=_make_upload_file("file_b.pdf", payload_b),
                    title=doc_title,
                    current_user=user,
                    background_tasks=_NoopBg(),
                    db=ovr_db,
                )
            )
        finally:
            ovr_db.close()

        assert len(uploaded_b_keys) == 1
        key_b = uploaded_b_keys[0]
        url_b = _storage_public_url(key_b)

        # Populate File B's chunks while File B is STILL PROCESSING (tests hash/path guard!)
        b_chunks_db = pg_concurrency_session_factory()
        try:
            b_chunks_db.query(DocumentChunk).filter(
                DocumentChunk.document_id == doc.id
            ).delete(synchronize_session=False)
            b_chunks_db.flush()
            b_chunks_db.add(
                DocumentChunk(
                    id=str(uuid.uuid4()),
                    document_id=doc.id,
                    chunk_index=0,
                    content="VALID-CHUNK-B",
                    embedding=[0.5] * 768,
                    embedding_text="VALID-CHUNK-B",
                    chunk_metadata={"page": 1},
                )
            )
            b_chunks_db.commit()
        finally:
            b_chunks_db.close()

        # Release Zombie Task A -> Session B must abort due to file_hash/file_path mismatch
        release_embed.set()
        t.join(timeout=15.0)
        assert not t.is_alive()
        assert not temp_pdf_a.exists()

        verify_db = pg_concurrency_session_factory()
        try:
            persisted = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == doc.id)
                .one()
            )
            assert persisted.status == StatusDocumentEnum.PROCESSING
            assert persisted.file_hash == hash_b
            assert persisted.file_path == url_b
            assert persisted.total_pages is None
            chunks = (
                verify_db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == doc.id)
                .all()
            )
            assert [c.content for c in chunks] == ["VALID-CHUNK-B"]
        finally:
            verify_db.close()
    finally:
        release_embed.set()
        if t.is_alive():
            t.join(timeout=5.0)
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[doc.id],
            user_ids=[user.id],
        )


# ---------------------------------------------------------------------------
# PG-I3 — Zombie Task A after Delete
# ---------------------------------------------------------------------------


def test_pg_i3_zombie_task_a_after_delete_leaves_zero_orphan_chunks(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_id = uuid.uuid4().hex[:12]
    user = _create_test_user(pg_concurrency_session_factory, f"i3-{run_id}")
    key_a = f"{uuid.uuid4().hex}.pdf"
    payload_a = _make_pdf_bytes(f"i3-a-{run_id}")
    doc = _create_document_with_chunks(
        pg_concurrency_session_factory,
        uploaded_by=user.id,
        title=f"PG I3 Zombie Delete {run_id}",
        storage_key=key_a,
        payload=payload_a,
        status=StatusDocumentEnum.PROCESSING,
        num_chunks=2,
    )
    temp_pdf = tmp_path / f"i3_{run_id}.pdf"
    temp_pdf.write_bytes(payload_a)

    embed_entered = threading.Event()
    release_embed = threading.Event()

    def _pause_in_embed(_texts: list[str]) -> None:
        embed_entered.set()
        assert release_embed.wait(timeout=10.0)

    _patch_mock_phase2(
        monkeypatch,
        chunks_payload=[
            {"chunk_index": 0, "content": "ORPHAN-ATTEMPT", "metadata": {"page": 1}},
        ],
        total_pages=3,
        on_embed=_pause_in_embed,
    )
    monkeypatch.setattr(knowledge_document_service, "delete_file_from_supabase", lambda _k: True)

    t = threading.Thread(
        target=knowledge_document_service.process_knowledge_document_ingestion,
        args=(doc.id, str(temp_pdf)),
        name="pg-i3-zombie-a",
    )
    try:
        t.start()
        assert embed_entered.wait(timeout=10.0)

        # Reset status and execute real delete_document()
        del_db = pg_concurrency_session_factory()
        try:
            d = del_db.query(KnowledgeDocument).filter(KnowledgeDocument.id == doc.id).one()
            d.status = StatusDocumentEnum.FAILED
            del_db.commit()
            assert knowledge_document_service.delete_document(doc.id, del_db) is True
        finally:
            del_db.close()

        release_embed.set()
        t.join(timeout=15.0)
        assert not t.is_alive()
        assert not temp_pdf.exists()

        verify_db = pg_concurrency_session_factory()
        try:
            assert (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == doc.id)
                .count()
                == 0
            )
            assert (
                verify_db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == doc.id)
                .count()
                == 0
            )
        finally:
            verify_db.close()
    finally:
        release_embed.set()
        if t.is_alive():
            t.join(timeout=5.0)
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[doc.id],
            user_ids=[user.id],
        )


# ---------------------------------------------------------------------------
# PG-I4 — Zombie Task A fails after status changed (or after overwrite)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mutation", ["status_completed", "overwritten_processing"])
def test_pg_i4_zombie_task_a_failure_does_not_overwrite_newer_state(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mutation: str,
) -> None:
    run_id = uuid.uuid4().hex[:12]
    user = _create_test_user(pg_concurrency_session_factory, f"i4-{run_id}")
    key_a = f"{uuid.uuid4().hex}.pdf"
    payload_a = _make_pdf_bytes(f"i4-a-{run_id}")
    doc = _create_document_with_chunks(
        pg_concurrency_session_factory,
        uploaded_by=user.id,
        title=f"PG I4 Zombie Fail {mutation} {run_id}",
        storage_key=key_a,
        payload=payload_a,
        status=StatusDocumentEnum.PROCESSING,
        num_chunks=1,
    )
    temp_pdf = tmp_path / f"i4_{mutation}_{run_id}.pdf"
    temp_pdf.write_bytes(payload_a)

    embed_entered = threading.Event()
    release_embed = threading.Event()

    def _pause_then_fail(_texts: list[str]) -> None:
        embed_entered.set()
        assert release_embed.wait(timeout=10.0)
        raise RuntimeError("gemini 503 unavailable")

    _patch_mock_phase2(
        monkeypatch,
        chunks_payload=[
            {"chunk_index": 0, "content": "chunk-a", "metadata": {"page": 1}},
        ],
        on_embed=_pause_then_fail,
    )

    t = threading.Thread(
        target=knowledge_document_service.process_knowledge_document_ingestion,
        args=(doc.id, str(temp_pdf)),
        name=f"pg-i4-{mutation}",
    )
    new_hash = hashlib.sha256(_make_pdf_bytes(f"i4-b-{run_id}")).hexdigest()
    new_url = _storage_public_url(f"{uuid.uuid4().hex}.pdf")

    try:
        t.start()
        assert embed_entered.wait(timeout=10.0)

        mut_db = pg_concurrency_session_factory()
        try:
            d = mut_db.query(KnowledgeDocument).filter(KnowledgeDocument.id == doc.id).one()
            if mutation == "status_completed":
                d.status = StatusDocumentEnum.COMPLETED
                d.total_pages = 10
            else:
                d.status = StatusDocumentEnum.PROCESSING
                d.file_hash = new_hash
                d.file_path = new_url
            mut_db.commit()
        finally:
            mut_db.close()

        release_embed.set()
        t.join(timeout=15.0)
        assert not t.is_alive()
        assert not temp_pdf.exists()

        verify_db = pg_concurrency_session_factory()
        try:
            persisted = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == doc.id)
                .one()
            )
            if mutation == "status_completed":
                assert persisted.status == StatusDocumentEnum.COMPLETED
                assert persisted.total_pages == 10
                assert persisted.error_message is None
            else:
                assert persisted.status == StatusDocumentEnum.PROCESSING
                assert persisted.file_hash == new_hash
                assert persisted.file_path == new_url
                assert persisted.error_message is None
        finally:
            verify_db.close()
    finally:
        release_embed.set()
        if t.is_alive():
            t.join(timeout=5.0)
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[doc.id],
            user_ids=[user.id],
        )


# ---------------------------------------------------------------------------
# PG-I5 — Atomic chunk replacement (uq_document_chunk_index safe)
# ---------------------------------------------------------------------------


def test_pg_i5_atomic_chunk_replacement_without_unique_index_conflict(
    pg_concurrency_session_factory: sessionmaker[Session],
) -> None:
    run_id = uuid.uuid4().hex[:12]
    user = _create_test_user(pg_concurrency_session_factory, f"i5-{run_id}")
    storage_key = f"{uuid.uuid4().hex}.pdf"
    payload = _make_pdf_bytes(f"i5-{run_id}")
    doc = _create_document_with_chunks(
        pg_concurrency_session_factory,
        uploaded_by=user.id,
        title=f"PG I5 Atomic Replace {run_id}",
        storage_key=storage_key,
        payload=payload,
        status=StatusDocumentEnum.PROCESSING,
        chunk_prefix="old-v1",
        num_chunks=3,
    )

    snapshot = _IngestionDocumentSnapshot(
        document_id=doc.id,
        title=doc.title,
        status=doc.status,
        file_hash=doc.file_hash,
        file_path=doc.file_path,
    )
    new_chunks = [
        DocumentChunk(
            document_id=doc.id,
            chunk_index=0,
            content="replaced-v2-0",
            chunk_metadata={"page": 1},
            embedding=[0.1] * 768,
        ),
        DocumentChunk(
            document_id=doc.id,
            chunk_index=1,
            content="replaced-v2-1",
            chunk_metadata={"page": 2},
            embedding=[0.2] * 768,
        ),
    ]

    try:
        ok = _finalize_document_ingestion(
            snapshot=snapshot,
            chunk_objects=new_chunks,
            total_pages=9,
        )
        assert ok is True

        verify_db = pg_concurrency_session_factory()
        try:
            persisted = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == doc.id)
                .one()
            )
            assert persisted.status == StatusDocumentEnum.COMPLETED
            assert persisted.total_pages == 9
            assert persisted.error_message is None
            chunks = (
                verify_db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == doc.id)
                .order_by(DocumentChunk.chunk_index.asc())
                .all()
            )
            assert [(c.chunk_index, c.content) for c in chunks] == [
                (0, "replaced-v2-0"),
                (1, "replaced-v2-1"),
            ]
        finally:
            verify_db.close()
    finally:
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[doc.id],
            user_ids=[user.id],
        )


# ---------------------------------------------------------------------------
# PG-I6 — Atomic rollback on finalize failure preserves old chunks & marks FAILED
# ---------------------------------------------------------------------------


def test_pg_i6_finalize_failure_rolls_back_preserving_old_chunks_and_marks_failed(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_id = uuid.uuid4().hex[:12]
    user = _create_test_user(pg_concurrency_session_factory, f"i6-{run_id}")
    storage_key = f"{uuid.uuid4().hex}.pdf"
    payload = _make_pdf_bytes(f"i6-{run_id}")
    doc = _create_document_with_chunks(
        pg_concurrency_session_factory,
        uploaded_by=user.id,
        title=f"PG I6 Rollback {run_id}",
        storage_key=storage_key,
        payload=payload,
        status=StatusDocumentEnum.PROCESSING,
        chunk_prefix="preserved-old",
        num_chunks=2,
    )
    temp_pdf = tmp_path / f"i6_{run_id}.pdf"
    temp_pdf.write_bytes(payload)

    # Duplicate chunk_index=0 triggers a real PostgreSQL IntegrityError on
    # `uq_document_chunk_index` during INSERT/flush AFTER DELETE+flush executed!
    _patch_mock_phase2(
        monkeypatch,
        chunks_payload=[
            {"chunk_index": 0, "content": "bad-new-0a", "metadata": {"page": 1}},
            {"chunk_index": 0, "content": "bad-new-0b", "metadata": {"page": 1}},
        ],
        total_pages=2,
    )

    try:
        knowledge_document_service.process_knowledge_document_ingestion(
            doc.id, str(temp_pdf)
        )
        assert not temp_pdf.exists()

        verify_db = pg_concurrency_session_factory()
        try:
            persisted = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == doc.id)
                .one()
            )
            # Session C marked FAILED with sanitized SQLAlchemyError message
            assert persisted.status == StatusDocumentEnum.FAILED
            assert (
                persisted.error_message
                == "Lỗi cơ sở dữ liệu khi lưu kết quả xử lý tài liệu."
            )
            # Old chunks survived rollback intact; zero partial new chunks
            chunks = (
                verify_db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == doc.id)
                .order_by(DocumentChunk.chunk_index.asc())
                .all()
            )
            assert [(c.chunk_index, c.content) for c in chunks] == [
                (0, "preserved-old-0"),
                (1, "preserved-old-1"),
            ]
        finally:
            verify_db.close()
    finally:
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[doc.id],
            user_ids=[user.id],
        )


# ---------------------------------------------------------------------------
# PG-I7 — Session C does not overwrite newer state / metadata
# ---------------------------------------------------------------------------


def test_pg_i7_session_c_does_not_overwrite_newer_document_state(
    pg_concurrency_session_factory: sessionmaker[Session],
) -> None:
    run_id = uuid.uuid4().hex[:12]
    user = _create_test_user(pg_concurrency_session_factory, f"i7-{run_id}")
    storage_key_a = f"{uuid.uuid4().hex}.pdf"
    payload_a = _make_pdf_bytes(f"i7-a-{run_id}")
    doc = _create_document_with_chunks(
        pg_concurrency_session_factory,
        uploaded_by=user.id,
        title=f"PG I7 Session C Guard {run_id}",
        storage_key=storage_key_a,
        payload=payload_a,
        status=StatusDocumentEnum.PROCESSING,
        num_chunks=1,
    )

    stale_snapshot = _IngestionDocumentSnapshot(
        document_id=doc.id,
        title=doc.title,
        status=doc.status,
        file_hash=doc.file_hash,
        file_path=doc.file_path,
    )
    new_hash = hashlib.sha256(_make_pdf_bytes(f"i7-b-{run_id}")).hexdigest()
    new_url = _storage_public_url(f"{uuid.uuid4().hex}.pdf")

    try:
        # Update document to newer hash/path while still PROCESSING
        upd_db = pg_concurrency_session_factory()
        try:
            d = upd_db.query(KnowledgeDocument).filter(KnowledgeDocument.id == doc.id).one()
            d.file_hash = new_hash
            d.file_path = new_url
            upd_db.commit()
        finally:
            upd_db.close()

        marked = _mark_document_ingestion_failed(
            snapshot=stale_snapshot,
            error_message="stale failure should be ignored",
        )
        assert marked is False

        verify_db = pg_concurrency_session_factory()
        try:
            persisted = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == doc.id)
                .one()
            )
            assert persisted.status == StatusDocumentEnum.PROCESSING
            assert persisted.file_hash == new_hash
            assert persisted.file_path == new_url
            assert persisted.error_message is None
        finally:
            verify_db.close()
    finally:
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[doc.id],
            user_ids=[user.id],
        )

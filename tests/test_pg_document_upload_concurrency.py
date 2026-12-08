from __future__ import annotations

import asyncio
import hashlib
import io
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any, Callable
import uuid

from fastapi import UploadFile
import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker
from starlette.datastructures import Headers

from app.core.config import settings
from app.core.exception import AppException
from app.enums.status_document_enum import StatusDocumentEnum
from app.models.knowledge_document_model import KnowledgeDocument
from app.models.user_model import User
from app.schemas.knowledge_document_schema import DocumentResponseSchema
from app.services import knowledge_document_service
from app.utils import upload_validation
from app.utils.storage import extract_storage_key_from_path

pytestmark = pytest.mark.pg_concurrency


class _ThreadSafeFakeStorage:
    """Thread-safe in-memory fake for Supabase Storage upload/delete calls."""

    def __init__(
        self,
        *,
        on_upload: Callable[[str], None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._on_upload = on_upload
        self.uploads: list[str] = []
        self.deletes: list[str] = []
        self.objects: dict[str, bytes] = {}
        self.thread_to_key: dict[int, str] = {}

    def upload(
        self,
        file_bytes: bytes,
        file_name: str,
        content_type: str = "application/pdf",
    ) -> str:
        with self._lock:
            self.uploads.append(file_name)
            self.objects[file_name] = file_bytes
            self.thread_to_key[threading.get_ident()] = file_name

        if self._on_upload is not None:
            self._on_upload(file_name)

        base_url = (
            settings.SUPABASE_URL.rstrip("/")
            if settings.SUPABASE_URL
            else "https://example.supabase.co"
        )
        return (
            f"{base_url}/storage/v1/object/public/"
            f"{settings.SUPABASE_BUCKET_NAME}/{file_name}"
        )

    def delete(self, file_name: str) -> bool:
        with self._lock:
            self.deletes.append(file_name)
            self.objects.pop(file_name, None)
        return True


class _ThreadSafeFakeBackgroundTasks:
    """Thread-safe recorder replacing FastAPI BackgroundTasks (no real ingestion)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.tasks: list[tuple[Any, tuple[Any, ...], dict[str, Any]]] = []

    def add_task(self, func: Any, *args: Any, **kwargs: Any) -> None:
        with self._lock:
            self.tasks.append((func, args, kwargs))


def _make_pdf_bytes(tag: str) -> bytes:
    return f"%PDF-1.4\n% pg-d1-test-{tag}\n%%EOF\n".encode("utf-8")


def _make_upload_file(filename: str, payload: bytes) -> UploadFile:
    return UploadFile(
        file=io.BytesIO(payload),
        filename=filename,
        headers=Headers({"content-type": "application/pdf"}),
    )


def _create_test_user(session_factory: sessionmaker[Session], tag: str) -> User:
    user_id = str(uuid.uuid4())
    user = User(
        id=user_id,
        email=f"pg-d1-{tag}-{uuid.uuid4().hex[:10]}@test.local",
        password_hash=None,
        full_name="PG D1 Concurrency Test User",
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


def test_pg_d1_01_concurrent_duplicate_file_hash(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    PG-D1-PG-01: Two concurrent workers upload identical PDF bytes (same SHA-256).
    Synchronized via threading.Barrier AFTER both pass the initial SELECT duplicate check
    and BEFORE either commits, proving PostgreSQL unique index
    `ix_knowledge_documents_file_hash` resolves the race deterministically:
    1 winner (persisted, Storage kept, enqueued) and 1 loser (HTTP 409, rolled back,
    Storage & temp file cleaned up, not enqueued).
    """
    run_id = uuid.uuid4().hex[:12]
    test_user = _create_test_user(pg_concurrency_session_factory, f"dup-{run_id}")
    payload = _make_pdf_bytes(f"duplicate-{run_id}")
    expected_hash = hashlib.sha256(payload).hexdigest()

    barrier = threading.Barrier(2, timeout=10.0)
    fake_storage = _ThreadSafeFakeStorage(
        on_upload=lambda _key: barrier.wait(timeout=10.0)
    )
    fake_bg = _ThreadSafeFakeBackgroundTasks()

    monkeypatch.setattr(
        knowledge_document_service,
        "upload_file_to_supabase",
        fake_storage.upload,
    )
    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        fake_storage.delete,
    )
    monkeypatch.setattr(
        upload_validation.tempfile,
        "gettempdir",
        lambda: str(tmp_path),
    )

    outcomes: list[dict[str, Any]] = []
    outcomes_lock = threading.Lock()
    created_doc_ids: list[str] = []

    def worker(worker_name: str, doc_title: str) -> None:
        db = pg_concurrency_session_factory()
        backend_pid: int | None = None
        response: DocumentResponseSchema | None = None
        error: BaseException | None = None
        thread_id = threading.get_ident()
        try:
            backend_pid = db.execute(text("SELECT pg_backend_pid()")).scalar_one()
            response = asyncio.run(
                knowledge_document_service.upload_document(
                    file=_make_upload_file(f"{worker_name}.pdf", payload),
                    title=doc_title,
                    current_user=test_user,
                    background_tasks=fake_bg,
                    db=db,
                )
            )
        except BaseException as exc:  # noqa: BLE001 - capture exact exception for assertions
            error = exc
        finally:
            db.close()

        with outcomes_lock:
            outcomes.append(
                {
                    "worker": worker_name,
                    "pid": backend_pid,
                    "thread_id": thread_id,
                    "storage_key": fake_storage.thread_to_key.get(thread_id),
                    "response": response,
                    "error": error,
                }
            )

    threads = [
        threading.Thread(
            target=worker,
            args=("worker-a", f"PG D1 Duplicate A {run_id}"),
            name="pg-d1-worker-a",
        ),
        threading.Thread(
            target=worker,
            args=("worker-b", f"PG D1 Duplicate B {run_id}"),
            name="pg-d1-worker-b",
        ),
    ]

    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            assert not t.is_alive(), f"Thread {t.name} hung beyond timeout"

        assert len(outcomes) == 2

        # Prove two distinct real PostgreSQL backend connections executed concurrently
        pids = {o["pid"] for o in outcomes}
        assert None not in pids
        assert len(pids) == 2, f"Expected 2 distinct pg_backend_pid values, got {pids}"

        winners = [o for o in outcomes if o["error"] is None]
        losers = [o for o in outcomes if o["error"] is not None]
        assert len(winners) == 1, f"Expected 1 winner, got {outcomes}"
        assert len(losers) == 1, f"Expected 1 loser, got {outcomes}"

        winner = winners[0]
        loser = losers[0]
        assert isinstance(winner["response"], DocumentResponseSchema)
        created_doc_ids.append(winner["response"].id)

        # Verify loser got HTTP 409 caused by real PostgreSQL unique index IntegrityError
        loser_err = loser["error"]
        assert isinstance(loser_err, AppException), (
            f"Expected AppException(409), got {type(loser_err).__name__}: {loser_err}"
        )
        assert loser_err.status_code == 409
        assert loser_err.message == "Nội dung file này đã tồn tại trong hệ thống."
        assert isinstance(loser_err.__cause__, IntegrityError), (
            f"Expected real IntegrityError cause, got {type(loser_err.__cause__)}"
        )
        orig = loser_err.__cause__.orig
        diag = getattr(orig, "diag", None)
        assert diag is not None
        assert diag.constraint_name == "ix_knowledge_documents_file_hash"

        # Verify PostgreSQL state in a fresh independent session
        verify_db = pg_concurrency_session_factory()
        try:
            index_exists = verify_db.execute(
                text(
                    "SELECT 1 FROM pg_indexes "
                    "WHERE tablename = 'knowledge_documents' "
                    "AND indexname = 'ix_knowledge_documents_file_hash'"
                )
            ).scalar_one_or_none()
            assert index_exists == 1

            persisted_docs = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.file_hash == expected_hash)
                .all()
            )
            assert len(persisted_docs) == 1
            persisted = persisted_docs[0]
            assert persisted.id == winner["response"].id
            assert persisted.status == StatusDocumentEnum.PROCESSING
            persisted_key = extract_storage_key_from_path(
                persisted.file_path,
                settings.SUPABASE_BUCKET_NAME,
            )
            assert persisted_key == winner["storage_key"]
        finally:
            verify_db.close()

        # Verify Storage cleanup: loser's object deleted, winner's object untouched
        winner_key = winner["storage_key"]
        loser_key = loser["storage_key"]
        assert winner_key is not None and loser_key is not None
        assert winner_key != loser_key
        assert len(fake_storage.uploads) == 2
        assert fake_storage.deletes == [loser_key]
        assert list(fake_storage.objects.keys()) == [winner_key]

        # Verify temp file cleanup: only winner's temp PDF remains in tmp_path
        remaining_pdfs = list(tmp_path.glob("*.pdf"))
        assert len(remaining_pdfs) == 1

        # Verify BackgroundTasks: only winner enqueued
        assert len(fake_bg.tasks) == 1
        enqueued_func, enqueued_args, _ = fake_bg.tasks[0]
        assert (
            enqueued_func
            is knowledge_document_service.process_knowledge_document_ingestion
        )
        assert enqueued_args[0] == winner["response"].id
        assert Path(enqueued_args[1]) == remaining_pdfs[0]
    finally:
        # Collect any unexpected rows for this hash so cleanup is always complete
        cleanup_lookup = pg_concurrency_session_factory()
        try:
            extra_ids = [
                row.id
                for row in cleanup_lookup.query(KnowledgeDocument)
                .filter(KnowledgeDocument.file_hash == expected_hash)
                .all()
            ]
        finally:
            cleanup_lookup.close()

        all_doc_ids = list(dict.fromkeys(created_doc_ids + extra_ids))
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=all_doc_ids,
            user_ids=[test_user.id],
        )

        # Verify zero leftover test records in PostgreSQL
        check_db = pg_concurrency_session_factory()
        try:
            assert (
                check_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.file_hash == expected_hash)
                .count()
                == 0
            )
            assert (
                check_db.query(User).filter(User.id == test_user.id).count() == 0
            )
        finally:
            check_db.close()


def test_pg_d1_02_concurrent_different_file_hashes(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    PG-D1-PG-02: Two concurrent workers upload different PDF contents (different SHA-256).
    Both must succeed, persist two separate rows, keep both Storage objects, and enqueue twice.
    """
    run_id = uuid.uuid4().hex[:12]
    test_user = _create_test_user(pg_concurrency_session_factory, f"diff-{run_id}")
    payload_a = _make_pdf_bytes(f"distinct-a-{run_id}")
    payload_b = _make_pdf_bytes(f"distinct-b-{run_id}")
    hash_a = hashlib.sha256(payload_a).hexdigest()
    hash_b = hashlib.sha256(payload_b).hexdigest()
    assert hash_a != hash_b

    barrier = threading.Barrier(2, timeout=10.0)
    fake_storage = _ThreadSafeFakeStorage(
        on_upload=lambda _key: barrier.wait(timeout=10.0)
    )
    fake_bg = _ThreadSafeFakeBackgroundTasks()

    monkeypatch.setattr(
        knowledge_document_service,
        "upload_file_to_supabase",
        fake_storage.upload,
    )
    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        fake_storage.delete,
    )
    monkeypatch.setattr(
        upload_validation.tempfile,
        "gettempdir",
        lambda: str(tmp_path),
    )

    outcomes: list[dict[str, Any]] = []
    outcomes_lock = threading.Lock()
    created_doc_ids: list[str] = []

    def worker(worker_name: str, doc_title: str, payload: bytes) -> None:
        db = pg_concurrency_session_factory()
        backend_pid: int | None = None
        response: DocumentResponseSchema | None = None
        error: BaseException | None = None
        thread_id = threading.get_ident()
        try:
            backend_pid = db.execute(text("SELECT pg_backend_pid()")).scalar_one()
            response = asyncio.run(
                knowledge_document_service.upload_document(
                    file=_make_upload_file(f"{worker_name}.pdf", payload),
                    title=doc_title,
                    current_user=test_user,
                    background_tasks=fake_bg,
                    db=db,
                )
            )
        except BaseException as exc:  # noqa: BLE001
            error = exc
        finally:
            db.close()

        with outcomes_lock:
            outcomes.append(
                {
                    "worker": worker_name,
                    "pid": backend_pid,
                    "storage_key": fake_storage.thread_to_key.get(thread_id),
                    "response": response,
                    "error": error,
                }
            )

    threads = [
        threading.Thread(
            target=worker,
            args=("worker-a", f"PG D1 Distinct A {run_id}", payload_a),
            name="pg-d1-diff-a",
        ),
        threading.Thread(
            target=worker,
            args=("worker-b", f"PG D1 Distinct B {run_id}", payload_b),
            name="pg-d1-diff-b",
        ),
    ]

    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            assert not t.is_alive(), f"Thread {t.name} hung beyond timeout"

        assert len(outcomes) == 2
        assert all(o["error"] is None for o in outcomes), f"Unexpected errors: {outcomes}"

        pids = {o["pid"] for o in outcomes}
        assert len(pids) == 2, f"Expected 2 distinct pg_backend_pid values, got {pids}"

        created_doc_ids = [o["response"].id for o in outcomes]
        assert len(set(created_doc_ids)) == 2

        # Verify both documents persisted in PostgreSQL
        verify_db = pg_concurrency_session_factory()
        try:
            persisted = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.file_hash.in_([hash_a, hash_b]))
                .all()
            )
            assert len(persisted) == 2
            assert {d.id for d in persisted} == set(created_doc_ids)
            assert {d.file_hash for d in persisted} == {hash_a, hash_b}
            assert all(d.status == StatusDocumentEnum.PROCESSING for d in persisted)
        finally:
            verify_db.close()

        # Verify both Storage objects kept, zero deletions, two enqueues
        assert len(fake_storage.uploads) == 2
        assert fake_storage.deletes == []
        assert len(fake_storage.objects) == 2
        assert len(list(tmp_path.glob("*.pdf"))) == 2
        assert len(fake_bg.tasks) == 2
        assert {task[1][0] for task in fake_bg.tasks} == set(created_doc_ids)
    finally:
        cleanup_lookup = pg_concurrency_session_factory()
        try:
            extra_ids = [
                row.id
                for row in cleanup_lookup.query(KnowledgeDocument)
                .filter(KnowledgeDocument.file_hash.in_([hash_a, hash_b]))
                .all()
            ]
        finally:
            cleanup_lookup.close()

        all_doc_ids = list(dict.fromkeys(created_doc_ids + extra_ids))
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=all_doc_ids,
            user_ids=[test_user.id],
        )

        check_db = pg_concurrency_session_factory()
        try:
            assert (
                check_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.file_hash.in_([hash_a, hash_b]))
                .count()
                == 0
            )
            assert (
                check_db.query(User).filter(User.id == test_user.id).count() == 0
            )
        finally:
            check_db.close()


def test_pg_d1_03_unrelated_integrity_error_not_mapped_to_409(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    PG-D1-PG-03: Real PostgreSQL IntegrityError on an unrelated constraint
    (`knowledge_documents_uploaded_by_fkey` FK violation via non-existent user ID)
    must NOT be misclassified as duplicate-file HTTP 409.
    It must rollback, cleanup Storage object & temp file, not enqueue, and re-raise IntegrityError.
    """
    run_id = uuid.uuid4().hex[:12]
    payload = _make_pdf_bytes(f"fk-violation-{run_id}")
    expected_hash = hashlib.sha256(payload).hexdigest()
    non_existent_user = SimpleNamespace(id=str(uuid.uuid4()))

    fake_storage = _ThreadSafeFakeStorage()
    fake_bg = _ThreadSafeFakeBackgroundTasks()

    monkeypatch.setattr(
        knowledge_document_service,
        "upload_file_to_supabase",
        fake_storage.upload,
    )
    monkeypatch.setattr(
        knowledge_document_service,
        "delete_file_from_supabase",
        fake_storage.delete,
    )
    monkeypatch.setattr(
        upload_validation.tempfile,
        "gettempdir",
        lambda: str(tmp_path),
    )

    db = pg_concurrency_session_factory()
    try:
        with pytest.raises(IntegrityError) as exc_info:
            asyncio.run(
                knowledge_document_service.upload_document(
                    file=_make_upload_file("fk_violation.pdf", payload),
                    title=f"PG D1 FK Violation {run_id}",
                    current_user=non_existent_user,  # type: ignore[arg-type]
                    background_tasks=fake_bg,
                    db=db,
                )
            )

        # Confirm real PostgreSQL FK constraint violation (NOT ix_knowledge_documents_file_hash)
        orig = exc_info.value.orig
        diag = getattr(orig, "diag", None)
        assert diag is not None
        assert diag.constraint_name == "knowledge_documents_uploaded_by_fkey"
        assert diag.constraint_name != "ix_knowledge_documents_file_hash"

        # Confirm session was rolled back cleanly (can still run a query without InFailedSqlTransaction)
        assert db.execute(text("SELECT 1")).scalar_one() == 1

        # Confirm zero rows persisted in PostgreSQL
        assert (
            db.query(KnowledgeDocument)
            .filter(KnowledgeDocument.file_hash == expected_hash)
            .count()
            == 0
        )

        # Confirm Storage object & temp file cleaned up, and 0 background tasks enqueued
        assert len(fake_storage.uploads) == 1
        uploaded_key = fake_storage.uploads[0]
        assert fake_storage.deletes == [uploaded_key]
        assert fake_storage.objects == {}
        assert list(tmp_path.glob("*.pdf")) == []
        assert fake_bg.tasks == []
    finally:
        db.close()

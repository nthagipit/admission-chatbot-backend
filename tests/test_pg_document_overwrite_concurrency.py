from __future__ import annotations

import asyncio
import hashlib
import io
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable
import uuid

from fastapi import UploadFile
import pytest
from sqlalchemy import event, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker
from starlette.datastructures import Headers

from app.core.config import settings
from app.core.exception import AppException
from app.enums.status_document_enum import StatusDocumentEnum
from app.models.document_chunk_model import DocumentChunk
from app.models.knowledge_document_model import KnowledgeDocument
from app.models.user_model import User
from app.schemas.knowledge_document_schema import DocumentResponseSchema
from app.services import knowledge_document_service
from app.utils import upload_validation
from app.utils.storage import extract_storage_key_from_path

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


class _EventTimeline:
    """Thread-safe ordered event recorder for verifying transaction boundaries."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.events: list[str] = []

    def record(self, label: str) -> None:
        with self._lock:
            self.events.append(label)

    def snapshot(self) -> list[str]:
        with self._lock:
            return list(self.events)


class _ThreadSafeFakeStorage:
    """Thread-safe in-memory fake for Supabase Storage upload/delete calls."""

    def __init__(
        self,
        *,
        initial_objects: dict[str, bytes] | None = None,
        on_upload: Callable[[str], None] | None = None,
        on_delete: Callable[[str], None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._on_upload = on_upload
        self._on_delete = on_delete
        self.uploads: list[str] = []
        self.deletes: list[str] = []
        self.objects: dict[str, bytes] = dict(initial_objects or {})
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

        return _storage_public_url(file_name)

    def delete(self, file_name: str) -> bool:
        with self._lock:
            self.deletes.append(file_name)
            self.objects.pop(file_name, None)

        if self._on_delete is not None:
            self._on_delete(file_name)

        return True


class _ThreadSafeFakeBackgroundTasks:
    """Thread-safe recorder replacing FastAPI BackgroundTasks (no real ingestion)."""

    def __init__(self, *, timeline: _EventTimeline | None = None) -> None:
        self._lock = threading.Lock()
        self._timeline = timeline
        self.tasks: list[tuple[Any, tuple[Any, ...], dict[str, Any]]] = []

    def add_task(self, func: Any, *args: Any, **kwargs: Any) -> None:
        with self._lock:
            self.tasks.append((func, args, kwargs))
        if self._timeline is not None:
            self._timeline.record("BACKGROUND_ENQUEUE")


def _make_pdf_bytes(tag: str) -> bytes:
    return f"%PDF-1.4\n% pg-d2-test-{tag}\n%%EOF\n".encode("utf-8")


def _make_upload_file(filename: str, payload: bytes) -> UploadFile:
    return UploadFile(
        file=io.BytesIO(payload),
        filename=filename,
        headers=Headers({"content-type": "application/pdf"}),
    )


def _create_test_user(session_factory: sessionmaker[Session], tag: str) -> User:
    user = User(
        id=str(uuid.uuid4()),
        email=f"pg-d2-{tag}-{uuid.uuid4().hex[:10]}@test.local",
        password_hash=None,
        full_name="PG D2 Concurrency Test User",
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


def _create_initial_document(
    session_factory: sessionmaker[Session],
    *,
    uploaded_by: str,
    title: str,
    old_storage_key: str,
    old_payload: bytes,
    status: str = StatusDocumentEnum.COMPLETED,
    total_pages: int = 5,
    error_message: str | None = "previous non-fatal note",
    num_chunks: int = 0,
) -> KnowledgeDocument:
    doc = KnowledgeDocument(
        id=str(uuid.uuid4()),
        uploaded_by=uploaded_by,
        title=title,
        file_path=_storage_public_url(old_storage_key),
        status=status,
        file_hash=hashlib.sha256(old_payload).hexdigest(),
        enabled=True,
        file_size=len(old_payload),
        total_pages=total_pages,
        error_message=error_message,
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
                    content=f"Initial chunk {idx} for {title}",
                    embedding=[0.0] * 768,
                    embedding_text=f"Initial chunk {idx}",
                    chunk_metadata={"page": idx + 1},
                )
            )
        db.commit()
        db.refresh(doc)
        return doc
    finally:
        db.close()


def _wait_for_pg_row_lock_block(
    session_factory: sessionmaker[Session],
    *,
    blocker_pid: int,
    blocked_pid: int,
    timeout_seconds: float = 5.0,
) -> dict[str, Any]:
    """
    Use an independent observer PostgreSQL connection to verify via PostgreSQL
    system views (`pg_stat_activity` + `pg_blocking_pids()`) that `blocked_pid`
    is actively blocked on a Lock held by `blocker_pid`.
    """
    deadline = time.monotonic() + timeout_seconds
    observer_db = session_factory()
    try:
        while time.monotonic() < deadline:
            row = observer_db.execute(
                text(
                    "SELECT state, wait_event_type, wait_event, "
                    "pg_blocking_pids(pid) AS blocking_pids "
                    "FROM pg_stat_activity "
                    "WHERE pid = :blocked_pid"
                ),
                {"blocked_pid": blocked_pid},
            ).mappings().first()
            observer_db.rollback()
            if (
                row is not None
                and row["wait_event_type"] == "Lock"
                and blocker_pid in (row["blocking_pids"] or [])
            ):
                return dict(row)
            time.sleep(0.02)
    finally:
        observer_db.close()

    raise AssertionError(
        f"Timed out waiting for PostgreSQL to report pid={blocked_pid} blocked by pid={blocker_pid}"
    )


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


def test_pg_d2_01_concurrent_overwrite_same_document(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    PG-D2-PG-01: Two concurrent workers overwrite the same COMPLETED document
    with two different PDFs. Proves via PostgreSQL `pg_blocking_pids()` and
    `pg_stat_activity` that Worker B is genuinely blocked on PostgreSQL's
    `SELECT ... FOR UPDATE` row lock held by Worker A, then unblocks after A commits,
    reads `status == PROCESSING`, returns HTTP 409, and cleans up only B's resources.
    """
    run_id = uuid.uuid4().hex[:12]
    user_initial = _create_test_user(pg_concurrency_session_factory, f"init-{run_id}")
    user_a = _create_test_user(pg_concurrency_session_factory, f"a-{run_id}")
    user_b = _create_test_user(pg_concurrency_session_factory, f"b-{run_id}")

    old_key = f"{uuid.uuid4().hex}.pdf"
    old_payload = _make_pdf_bytes(f"old-{run_id}")
    payload_a = _make_pdf_bytes(f"overwrite-a-{run_id}")
    payload_b = _make_pdf_bytes(f"overwrite-b-{run_id}")
    hash_old = hashlib.sha256(old_payload).hexdigest()
    hash_a = hashlib.sha256(payload_a).hexdigest()
    hash_b = hashlib.sha256(payload_b).hexdigest()
    assert len({hash_old, hash_a, hash_b}) == 3

    doc_title = f"PG D2 Overwrite Same Doc {run_id}"
    initial_doc = _create_initial_document(
        pg_concurrency_session_factory,
        uploaded_by=user_initial.id,
        title=doc_title,
        old_storage_key=old_key,
        old_payload=old_payload,
        status=StatusDocumentEnum.COMPLETED,
        total_pages=7,
        error_message="stale note",
        num_chunks=2,
    )

    timeline = _EventTimeline()
    upload_barrier = threading.Barrier(2, timeout=10.0)
    a_lock_acquired_event = threading.Event()
    release_a_commit_event = threading.Event()

    pids: dict[str, int] = {}
    pids_ready = {
        "A": threading.Event(),
        "B": threading.Event(),
    }
    thread_labels: dict[int, str] = {}
    worker_keys: dict[str, str] = {}
    state_lock = threading.Lock()

    def on_upload(storage_key: str) -> None:
        label = thread_labels[threading.get_ident()]
        with state_lock:
            worker_keys[label] = storage_key
        timeline.record(f"{label}_STORAGE_UPLOAD")
        upload_barrier.wait(timeout=10.0)
        if label == "B":
            # Let A enter SELECT FOR UPDATE first, then release B to block on A's row lock
            assert a_lock_acquired_event.wait(timeout=10.0), (
                "Timed out waiting for Worker A to acquire row lock"
            )

    def on_delete(storage_key: str) -> None:
        label = thread_labels[threading.get_ident()]
        if storage_key == old_key:
            timeline.record(f"{label}_OLD_STORAGE_DELETE")
        elif storage_key == worker_keys.get(label):
            timeline.record(f"{label}_NEW_STORAGE_CLEANUP")
        else:
            timeline.record(f"{label}_UNEXPECTED_DELETE:{storage_key}")

    fake_storage = _ThreadSafeFakeStorage(
        initial_objects={old_key: old_payload},
        on_upload=on_upload,
        on_delete=on_delete,
    )
    fake_bg = _ThreadSafeFakeBackgroundTasks(timeline=timeline)

    real_extract = knowledge_document_service.extract_storage_key_from_path

    def spy_extract(file_path: str | None, bucket_name: str | None = None) -> str | None:
        result = real_extract(file_path, bucket_name)
        label = thread_labels.get(threading.get_ident())
        if label == "A":
            # Reached immediately AFTER Worker A acquired real SELECT FOR UPDATE lock
            # and BEFORE Worker A commits.
            timeline.record("A_LOCK_ACQUIRED")
            a_lock_acquired_event.set()
            assert release_a_commit_event.wait(timeout=10.0), (
                "Timed out waiting for observer to confirm B blocked on PG row lock"
            )
        return result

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
        knowledge_document_service,
        "extract_storage_key_from_path",
        spy_extract,
    )
    monkeypatch.setattr(
        upload_validation.tempfile,
        "gettempdir",
        lambda: str(tmp_path),
    )

    outcomes: dict[str, dict[str, Any]] = {}

    def worker(label: str, user: User, payload: bytes) -> None:
        thread_labels[threading.get_ident()] = label
        db = pg_concurrency_session_factory()
        backend_pid: int | None = None
        response: DocumentResponseSchema | None = None
        error: BaseException | None = None

        @event.listens_for(db, "after_commit")
        def _after_commit(_session: Session) -> None:
            timeline.record(f"{label}_DB_COMMIT")

        try:
            backend_pid = db.execute(text("SELECT pg_backend_pid()")).scalar_one()
            with state_lock:
                pids[label] = backend_pid
            pids_ready[label].set()

            response = asyncio.run(
                knowledge_document_service.upload_document(
                    file=_make_upload_file(f"overwrite_{label}.pdf", payload),
                    title=doc_title,
                    current_user=user,
                    background_tasks=fake_bg,
                    db=db,
                )
            )
        except BaseException as exc:  # noqa: BLE001
            error = exc
            if isinstance(exc, AppException) and exc.status_code == 409:
                timeline.record(f"{label}_HTTP_409")
        finally:
            db.close()

        with state_lock:
            outcomes[label] = {
                "pid": backend_pid,
                "storage_key": worker_keys.get(label),
                "response": response,
                "error": error,
            }

    thread_a = threading.Thread(
        target=worker, args=("A", user_a, payload_a), name="pg-d2-overwrite-a"
    )
    thread_b = threading.Thread(
        target=worker, args=("B", user_b, payload_b), name="pg-d2-overwrite-b"
    )

    lock_evidence: dict[str, Any] | None = None
    try:
        thread_a.start()
        thread_b.start()

        assert pids_ready["A"].wait(timeout=10.0), "Worker A PID not ready"
        assert pids_ready["B"].wait(timeout=10.0), "Worker B PID not ready"
        assert a_lock_acquired_event.wait(timeout=10.0), (
            "Worker A did not acquire row lock in time"
        )

        # Independently verify from PostgreSQL's own lock manager that B is actively
        # blocked waiting on the FOR UPDATE row lock held by A.
        lock_evidence = _wait_for_pg_row_lock_block(
            pg_concurrency_session_factory,
            blocker_pid=pids["A"],
            blocked_pid=pids["B"],
            timeout_seconds=5.0,
        )
        timeline.record("B_BLOCKED_ON_PG_ROW_LOCK_BY_A")

        # Release A to commit and unlock the row
        release_a_commit_event.set()

        thread_a.join(timeout=15.0)
        thread_b.join(timeout=15.0)
        assert not thread_a.is_alive(), "Worker A hung beyond timeout"
        assert not thread_b.is_alive(), "Worker B hung beyond timeout"

        # 1. Backend PID & real PG lock evidence
        assert pids["A"] != pids["B"]
        assert lock_evidence is not None
        assert lock_evidence["wait_event_type"] == "Lock"
        assert pids["A"] in lock_evidence["blocking_pids"]

        # 2. Outcomes: A succeeded, B got HTTP 409
        outcome_a = outcomes["A"]
        outcome_b = outcomes["B"]
        assert outcome_a["error"] is None, f"Worker A failed: {outcome_a['error']}"
        assert isinstance(outcome_a["response"], DocumentResponseSchema)
        assert outcome_a["response"].id == initial_doc.id
        assert outcome_a["response"].status == StatusDocumentEnum.PROCESSING

        err_b = outcome_b["error"]
        assert isinstance(err_b, AppException), (
            f"Expected AppException(409) for B, got {type(err_b).__name__}: {err_b}"
        )
        assert err_b.status_code == 409
        assert err_b.message == "Tài liệu đang được xử lý, không thể ghi đè lúc này."

        key_a = outcome_a["storage_key"]
        key_b = outcome_b["storage_key"]
        assert key_a is not None and key_b is not None
        assert len({old_key, key_a, key_b}) == 3

        # 3. Database state verification in a fresh independent session
        verify_db = pg_concurrency_session_factory()
        try:
            docs_with_title = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.title == doc_title)
                .all()
            )
            assert len(docs_with_title) == 1
            persisted = docs_with_title[0]
            assert persisted.id == initial_doc.id
            assert persisted.file_hash == hash_a
            assert persisted.file_size == len(payload_a)
            assert persisted.status == StatusDocumentEnum.PROCESSING
            assert persisted.total_pages is None
            assert persisted.error_message is None
            assert persisted.uploaded_by == user_a.id
            assert (
                extract_storage_key_from_path(
                    persisted.file_path, settings.SUPABASE_BUCKET_NAME
                )
                == key_a
            )
            assert (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.file_hash == hash_b)
                .count()
                == 0
            )
            # Existing chunks untouched until background ingestion runs
            assert (
                verify_db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == initial_doc.id)
                .count()
                == 2
            )
        finally:
            verify_db.close()

        # 4. Storage cleanup verification
        assert len(fake_storage.uploads) == 2
        assert fake_storage.deletes.count(old_key) == 1
        assert fake_storage.deletes.count(key_b) == 1
        assert key_a not in fake_storage.deletes
        assert list(fake_storage.objects.keys()) == [key_a]

        # 5. Temporary file & BackgroundTasks verification
        remaining_pdfs = list(tmp_path.glob("*.pdf"))
        assert len(remaining_pdfs) == 1
        assert len(fake_bg.tasks) == 1
        enqueued_func, enqueued_args, _ = fake_bg.tasks[0]
        assert (
            enqueued_func
            is knowledge_document_service.process_knowledge_document_ingestion
        )
        assert enqueued_args[0] == initial_doc.id
        assert Path(enqueued_args[1]) == remaining_pdfs[0]

        # 6. Transaction & event-ordering timeline assertions
        events = timeline.snapshot()
        assert events.index("A_STORAGE_UPLOAD") < events.index("A_LOCK_ACQUIRED")
        assert events.index("B_STORAGE_UPLOAD") < events.index("A_LOCK_ACQUIRED")
        assert events.index("A_LOCK_ACQUIRED") < events.index(
            "B_BLOCKED_ON_PG_ROW_LOCK_BY_A"
        )
        assert events.index("B_BLOCKED_ON_PG_ROW_LOCK_BY_A") < events.index(
            "A_DB_COMMIT"
        )
        assert events.index("A_DB_COMMIT") < events.index("A_OLD_STORAGE_DELETE")
        assert events.index("A_OLD_STORAGE_DELETE") < events.index(
            "BACKGROUND_ENQUEUE"
        )
        assert events.index("A_DB_COMMIT") < events.index("B_NEW_STORAGE_CLEANUP")
        assert events.index("B_NEW_STORAGE_CLEANUP") < events.index("B_HTTP_409")
    finally:
        release_a_commit_event.set()
        a_lock_acquired_event.set()
        if thread_a.is_alive():
            thread_a.join(timeout=5.0)
        if thread_b.is_alive():
            thread_b.join(timeout=5.0)

        assert not thread_a.is_alive() and not thread_b.is_alive()

        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[initial_doc.id],
            user_ids=[user_initial.id, user_a.id, user_b.id],
        )

        # Verify zero leftover records (including FK cascade on document_chunks)
        check_db = pg_concurrency_session_factory()
        try:
            assert (
                check_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == initial_doc.id)
                .count()
                == 0
            )
            assert (
                check_db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == initial_doc.id)
                .count()
                == 0
            )
            assert (
                check_db.query(User)
                .filter(User.id.in_([user_initial.id, user_a.id, user_b.id]))
                .count()
                == 0
            )
        finally:
            check_db.close()


def test_pg_d2_02_overwrite_commit_failure_preserves_old_storage_and_row(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    PG-D2-PG-02: Real PostgreSQL commit failure during overwrite (FK violation on
    `knowledge_documents_uploaded_by_fkey` via a non-existent 36-char user UUID).
    Proves rollback preserves the original row & old Storage object, while cleaning up
    the newly uploaded Storage object and temporary file, with 0 enqueues.
    """
    run_id = uuid.uuid4().hex[:12]
    user_initial = _create_test_user(pg_concurrency_session_factory, f"fail-{run_id}")
    missing_user = SimpleNamespace(id=str(uuid.uuid4()))

    old_key = f"{uuid.uuid4().hex}.pdf"
    old_payload = _make_pdf_bytes(f"fail-old-{run_id}")
    new_payload = _make_pdf_bytes(f"fail-new-{run_id}")
    old_hash = hashlib.sha256(old_payload).hexdigest()

    doc_title = f"PG D2 Commit Failure {run_id}"
    initial_doc = _create_initial_document(
        pg_concurrency_session_factory,
        uploaded_by=user_initial.id,
        title=doc_title,
        old_storage_key=old_key,
        old_payload=old_payload,
        status=StatusDocumentEnum.COMPLETED,
        total_pages=12,
        error_message=None,
    )

    fake_storage = _ThreadSafeFakeStorage(initial_objects={old_key: old_payload})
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
                    file=_make_upload_file("overwrite_fail.pdf", new_payload),
                    title=doc_title,
                    current_user=missing_user,  # type: ignore[arg-type]
                    background_tasks=fake_bg,
                    db=db,
                )
            )

        orig = exc_info.value.orig
        diag = getattr(orig, "diag", None)
        assert diag is not None
        assert diag.constraint_name == "knowledge_documents_uploaded_by_fkey"

        # Session rolled back cleanly
        assert db.execute(text("SELECT 1")).scalar_one() == 1

        # Verify original document state preserved in PostgreSQL
        verify_db = pg_concurrency_session_factory()
        try:
            persisted = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == initial_doc.id)
                .one()
            )
            assert persisted.file_hash == old_hash
            assert persisted.status == StatusDocumentEnum.COMPLETED
            assert persisted.file_size == len(old_payload)
            assert persisted.total_pages == 12
            assert persisted.uploaded_by == user_initial.id
            assert (
                extract_storage_key_from_path(
                    persisted.file_path, settings.SUPABASE_BUCKET_NAME
                )
                == old_key
            )
        finally:
            verify_db.close()

        # Verify old Storage object untouched, new Storage object & temp file cleaned up
        assert len(fake_storage.uploads) == 1
        new_key = fake_storage.uploads[0]
        assert new_key != old_key
        assert fake_storage.deletes == [new_key]
        assert old_key in fake_storage.objects
        assert new_key not in fake_storage.objects
        assert list(tmp_path.glob("*.pdf")) == []
        assert fake_bg.tasks == []
    finally:
        db.close()
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[initial_doc.id],
            user_ids=[user_initial.id],
        )
        check_db = pg_concurrency_session_factory()
        try:
            assert (
                check_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == initial_doc.id)
                .count()
                == 0
            )
            assert (
                check_db.query(User).filter(User.id == user_initial.id).count() == 0
            )
        finally:
            check_db.close()


def test_pg_d2_03_concurrent_overwrite_different_documents(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    PG-D2-PG-03: Two concurrent workers overwrite two DIFFERENT documents.
    Both synchronize at a Barrier AFTER acquiring their respective `SELECT FOR UPDATE`
    row locks and BEFORE committing — proving deterministically that row locks on
    distinct documents do NOT block or serialize each other.
    """
    run_id = uuid.uuid4().hex[:12]
    test_user = _create_test_user(pg_concurrency_session_factory, f"diff-{run_id}")

    old_key_1 = f"{uuid.uuid4().hex}.pdf"
    old_key_2 = f"{uuid.uuid4().hex}.pdf"
    old_payload_1 = _make_pdf_bytes(f"doc1-old-{run_id}")
    old_payload_2 = _make_pdf_bytes(f"doc2-old-{run_id}")
    new_payload_1 = _make_pdf_bytes(f"doc1-new-{run_id}")
    new_payload_2 = _make_pdf_bytes(f"doc2-new-{run_id}")
    hash_new_1 = hashlib.sha256(new_payload_1).hexdigest()
    hash_new_2 = hashlib.sha256(new_payload_2).hexdigest()

    title_1 = f"PG D2 Independent Doc 1 {run_id}"
    title_2 = f"PG D2 Independent Doc 2 {run_id}"
    doc_1 = _create_initial_document(
        pg_concurrency_session_factory,
        uploaded_by=test_user.id,
        title=title_1,
        old_storage_key=old_key_1,
        old_payload=old_payload_1,
    )
    doc_2 = _create_initial_document(
        pg_concurrency_session_factory,
        uploaded_by=test_user.id,
        title=title_2,
        old_storage_key=old_key_2,
        old_payload=old_payload_2,
    )

    upload_barrier = threading.Barrier(2, timeout=10.0)
    # Second barrier INSIDE critical section (after SELECT FOR UPDATE, before commit):
    # passing this barrier proves both workers hold row locks simultaneously without blocking!
    row_lock_overlap_barrier = threading.Barrier(2, timeout=10.0)

    fake_storage = _ThreadSafeFakeStorage(
        initial_objects={old_key_1: old_payload_1, old_key_2: old_payload_2},
        on_upload=lambda _key: upload_barrier.wait(timeout=10.0),
    )
    fake_bg = _ThreadSafeFakeBackgroundTasks()

    real_extract = knowledge_document_service.extract_storage_key_from_path

    def spy_extract(file_path: str | None, bucket_name: str | None = None) -> str | None:
        result = real_extract(file_path, bucket_name)
        row_lock_overlap_barrier.wait(timeout=10.0)
        return result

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
        knowledge_document_service,
        "extract_storage_key_from_path",
        spy_extract,
    )
    monkeypatch.setattr(
        upload_validation.tempfile,
        "gettempdir",
        lambda: str(tmp_path),
    )

    outcomes: dict[str, dict[str, Any]] = {}
    outcomes_lock = threading.Lock()

    def worker(label: str, doc_title: str, payload: bytes) -> None:
        db = pg_concurrency_session_factory()
        backend_pid: int | None = None
        response: DocumentResponseSchema | None = None
        error: BaseException | None = None
        thread_id = threading.get_ident()
        try:
            backend_pid = db.execute(text("SELECT pg_backend_pid()")).scalar_one()
            response = asyncio.run(
                knowledge_document_service.upload_document(
                    file=_make_upload_file(f"{label}.pdf", payload),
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
            outcomes[label] = {
                "pid": backend_pid,
                "storage_key": fake_storage.thread_to_key.get(thread_id),
                "response": response,
                "error": error,
            }

    t1 = threading.Thread(target=worker, args=("doc1", title_1, new_payload_1))
    t2 = threading.Thread(target=worker, args=("doc2", title_2, new_payload_2))

    try:
        t1.start()
        t2.start()
        t1.join(timeout=15.0)
        t2.join(timeout=15.0)
        assert not t1.is_alive() and not t2.is_alive()

        assert outcomes["doc1"]["error"] is None, f"doc1 failed: {outcomes['doc1']['error']}"
        assert outcomes["doc2"]["error"] is None, f"doc2 failed: {outcomes['doc2']['error']}"
        assert outcomes["doc1"]["pid"] != outcomes["doc2"]["pid"]

        new_key_1 = outcomes["doc1"]["storage_key"]
        new_key_2 = outcomes["doc2"]["storage_key"]
        assert new_key_1 is not None and new_key_2 is not None
        assert len({old_key_1, old_key_2, new_key_1, new_key_2}) == 4

        verify_db = pg_concurrency_session_factory()
        try:
            p1 = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == doc_1.id)
                .one()
            )
            p2 = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == doc_2.id)
                .one()
            )
            assert p1.file_hash == hash_new_1
            assert p1.status == StatusDocumentEnum.PROCESSING
            assert (
                extract_storage_key_from_path(p1.file_path, settings.SUPABASE_BUCKET_NAME)
                == new_key_1
            )
            assert p2.file_hash == hash_new_2
            assert p2.status == StatusDocumentEnum.PROCESSING
            assert (
                extract_storage_key_from_path(p2.file_path, settings.SUPABASE_BUCKET_NAME)
                == new_key_2
            )
        finally:
            verify_db.close()

        # Both old keys deleted once, both new keys preserved, no cross-delete
        assert set(fake_storage.deletes) == {old_key_1, old_key_2}
        assert len(fake_storage.deletes) == 2
        assert set(fake_storage.objects.keys()) == {new_key_1, new_key_2}
        assert len(list(tmp_path.glob("*.pdf"))) == 2
        assert len(fake_bg.tasks) == 2
        assert {task[1][0] for task in fake_bg.tasks} == {doc_1.id, doc_2.id}
    finally:
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[doc_1.id, doc_2.id],
            user_ids=[test_user.id],
        )
        check_db = pg_concurrency_session_factory()
        try:
            assert (
                check_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id.in_([doc_1.id, doc_2.id]))
                .count()
                == 0
            )
            assert (
                check_db.query(User).filter(User.id == test_user.id).count() == 0
            )
        finally:
            check_db.close()


def test_pg_d2_04a_delete_wins_before_overwrite_returns_404(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    PG-D2-PG-04a: Delete acquires `SELECT FOR UPDATE` first while Overwrite has
    already passed its pre-lock SELECT and uploaded its new Storage object.
    Proves Overwrite blocks on PostgreSQL's row lock held by Delete; once Delete
    commits, Overwrite unblocks, sees `locked_doc is None`, raises HTTP 404,
    cleans up its new Storage object & temp file, and does not enqueue.
    """
    run_id = uuid.uuid4().hex[:12]
    test_user = _create_test_user(pg_concurrency_session_factory, f"delwin-{run_id}")

    old_key = f"{uuid.uuid4().hex}.pdf"
    old_payload = _make_pdf_bytes(f"delwin-old-{run_id}")
    new_payload = _make_pdf_bytes(f"delwin-new-{run_id}")
    doc_title = f"PG D2 Delete Wins Overwrite {run_id}"
    initial_doc = _create_initial_document(
        pg_concurrency_session_factory,
        uploaded_by=test_user.id,
        title=doc_title,
        old_storage_key=old_key,
        old_payload=old_payload,
        num_chunks=1,
    )

    overwrite_uploaded_event = threading.Event()
    delete_lock_acquired_event = threading.Event()
    release_delete_commit_event = threading.Event()

    pids: dict[str, int] = {}
    pids_ready = {"DELETE": threading.Event(), "OVERWRITE": threading.Event()}
    thread_labels: dict[int, str] = {}
    state_lock = threading.Lock()

    def on_upload(_storage_key: str) -> None:
        # Overwrite has passed pre-lock SELECT and uploaded new Storage object.
        overwrite_uploaded_event.set()
        assert delete_lock_acquired_event.wait(timeout=10.0), (
            "Timed out waiting for Delete to acquire row lock"
        )

    fake_storage = _ThreadSafeFakeStorage(
        initial_objects={old_key: old_payload},
        on_upload=on_upload,
    )
    fake_bg = _ThreadSafeFakeBackgroundTasks()

    real_extract = knowledge_document_service.extract_storage_key_from_path

    def spy_extract(file_path: str | None, bucket_name: str | None = None) -> str | None:
        result = real_extract(file_path, bucket_name)
        if thread_labels.get(threading.get_ident()) == "DELETE":
            delete_lock_acquired_event.set()
            assert release_delete_commit_event.wait(timeout=10.0), (
                "Timed out waiting for observer to confirm Overwrite blocked on Delete's row lock"
            )
        return result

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
        knowledge_document_service,
        "extract_storage_key_from_path",
        spy_extract,
    )
    monkeypatch.setattr(
        upload_validation.tempfile,
        "gettempdir",
        lambda: str(tmp_path),
    )

    outcomes: dict[str, dict[str, Any]] = {}

    def delete_worker() -> None:
        thread_labels[threading.get_ident()] = "DELETE"
        db = pg_concurrency_session_factory()
        backend_pid: int | None = None
        result: Any = None
        error: BaseException | None = None
        try:
            backend_pid = db.execute(text("SELECT pg_backend_pid()")).scalar_one()
            with state_lock:
                pids["DELETE"] = backend_pid
            pids_ready["DELETE"].set()

            assert overwrite_uploaded_event.wait(timeout=10.0), (
                "Timed out waiting for Overwrite to pass pre-lock SELECT"
            )
            result = knowledge_document_service.delete_document(initial_doc.id, db)
        except BaseException as exc:  # noqa: BLE001
            error = exc
        finally:
            db.close()
        with state_lock:
            outcomes["DELETE"] = {"pid": backend_pid, "result": result, "error": error}

    def overwrite_worker() -> None:
        thread_labels[threading.get_ident()] = "OVERWRITE"
        db = pg_concurrency_session_factory()
        backend_pid: int | None = None
        result: Any = None
        error: BaseException | None = None
        thread_id = threading.get_ident()
        try:
            backend_pid = db.execute(text("SELECT pg_backend_pid()")).scalar_one()
            with state_lock:
                pids["OVERWRITE"] = backend_pid
            pids_ready["OVERWRITE"].set()

            result = asyncio.run(
                knowledge_document_service.upload_document(
                    file=_make_upload_file("overwrite_after_delete.pdf", new_payload),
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
        with state_lock:
            outcomes["OVERWRITE"] = {
                "pid": backend_pid,
                "storage_key": fake_storage.thread_to_key.get(thread_id),
                "result": result,
                "error": error,
            }

    t_del = threading.Thread(target=delete_worker, name="pg-d2-04a-delete")
    t_ovr = threading.Thread(target=overwrite_worker, name="pg-d2-04a-overwrite")

    try:
        t_del.start()
        t_ovr.start()

        assert pids_ready["DELETE"].wait(timeout=10.0)
        assert pids_ready["OVERWRITE"].wait(timeout=10.0)
        assert delete_lock_acquired_event.wait(timeout=10.0)

        lock_evidence = _wait_for_pg_row_lock_block(
            pg_concurrency_session_factory,
            blocker_pid=pids["DELETE"],
            blocked_pid=pids["OVERWRITE"],
            timeout_seconds=5.0,
        )
        assert lock_evidence["wait_event_type"] == "Lock"
        assert pids["DELETE"] in lock_evidence["blocking_pids"]

        release_delete_commit_event.set()

        t_del.join(timeout=15.0)
        t_ovr.join(timeout=15.0)
        assert not t_del.is_alive() and not t_ovr.is_alive()

        assert pids["DELETE"] != pids["OVERWRITE"]
        assert outcomes["DELETE"]["error"] is None
        assert outcomes["DELETE"]["result"] is True

        ovr_err = outcomes["OVERWRITE"]["error"]
        assert isinstance(ovr_err, AppException)
        assert ovr_err.status_code == 404

        new_key = outcomes["OVERWRITE"]["storage_key"]
        assert new_key is not None and new_key != old_key
        assert set(fake_storage.deletes) == {old_key, new_key}
        assert fake_storage.objects == {}
        assert list(tmp_path.glob("*.pdf")) == []
        assert fake_bg.tasks == []

        verify_db = pg_concurrency_session_factory()
        try:
            assert (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == initial_doc.id)
                .count()
                == 0
            )
            assert (
                verify_db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == initial_doc.id)
                .count()
                == 0
            )
        finally:
            verify_db.close()
    finally:
        overwrite_uploaded_event.set()
        delete_lock_acquired_event.set()
        release_delete_commit_event.set()
        if t_del.is_alive():
            t_del.join(timeout=5.0)
        if t_ovr.is_alive():
            t_ovr.join(timeout=5.0)

        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[initial_doc.id],
            user_ids=[test_user.id],
        )


def test_pg_d2_04b_overwrite_wins_before_delete_returns_409(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    PG-D2-PG-04b: Overwrite acquires `SELECT FOR UPDATE` first, holds row lock while
    Delete blocks on PostgreSQL's row lock, then Overwrite commits `PROCESSING`.
    Delete unblocks, reads `status == PROCESSING`, raises HTTP 409, and does NOT delete
    either the DB row or Overwrite's new Storage object.
    """
    run_id = uuid.uuid4().hex[:12]
    test_user = _create_test_user(pg_concurrency_session_factory, f"ovrwin-{run_id}")

    old_key = f"{uuid.uuid4().hex}.pdf"
    old_payload = _make_pdf_bytes(f"ovrwin-old-{run_id}")
    new_payload = _make_pdf_bytes(f"ovrwin-new-{run_id}")
    new_hash = hashlib.sha256(new_payload).hexdigest()
    doc_title = f"PG D2 Overwrite Wins Delete {run_id}"
    initial_doc = _create_initial_document(
        pg_concurrency_session_factory,
        uploaded_by=test_user.id,
        title=doc_title,
        old_storage_key=old_key,
        old_payload=old_payload,
    )

    overwrite_lock_acquired_event = threading.Event()
    release_overwrite_commit_event = threading.Event()

    pids: dict[str, int] = {}
    pids_ready = {"OVERWRITE": threading.Event(), "DELETE": threading.Event()}
    thread_labels: dict[int, str] = {}
    state_lock = threading.Lock()

    fake_storage = _ThreadSafeFakeStorage(initial_objects={old_key: old_payload})
    fake_bg = _ThreadSafeFakeBackgroundTasks()

    real_extract = knowledge_document_service.extract_storage_key_from_path

    def spy_extract(file_path: str | None, bucket_name: str | None = None) -> str | None:
        result = real_extract(file_path, bucket_name)
        if thread_labels.get(threading.get_ident()) == "OVERWRITE":
            overwrite_lock_acquired_event.set()
            assert release_overwrite_commit_event.wait(timeout=10.0), (
                "Timed out waiting for observer to confirm Delete blocked on Overwrite's row lock"
            )
        return result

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
        knowledge_document_service,
        "extract_storage_key_from_path",
        spy_extract,
    )
    monkeypatch.setattr(
        upload_validation.tempfile,
        "gettempdir",
        lambda: str(tmp_path),
    )

    outcomes: dict[str, dict[str, Any]] = {}

    def overwrite_worker() -> None:
        thread_labels[threading.get_ident()] = "OVERWRITE"
        db = pg_concurrency_session_factory()
        backend_pid: int | None = None
        result: Any = None
        error: BaseException | None = None
        thread_id = threading.get_ident()
        try:
            backend_pid = db.execute(text("SELECT pg_backend_pid()")).scalar_one()
            with state_lock:
                pids["OVERWRITE"] = backend_pid
            pids_ready["OVERWRITE"].set()

            result = asyncio.run(
                knowledge_document_service.upload_document(
                    file=_make_upload_file("overwrite_wins.pdf", new_payload),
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
        with state_lock:
            outcomes["OVERWRITE"] = {
                "pid": backend_pid,
                "storage_key": fake_storage.thread_to_key.get(thread_id),
                "result": result,
                "error": error,
            }

    def delete_worker() -> None:
        thread_labels[threading.get_ident()] = "DELETE"
        db = pg_concurrency_session_factory()
        backend_pid: int | None = None
        result: Any = None
        error: BaseException | None = None
        try:
            backend_pid = db.execute(text("SELECT pg_backend_pid()")).scalar_one()
            with state_lock:
                pids["DELETE"] = backend_pid
            pids_ready["DELETE"].set()

            assert overwrite_lock_acquired_event.wait(timeout=10.0)
            result = knowledge_document_service.delete_document(initial_doc.id, db)
        except BaseException as exc:  # noqa: BLE001
            error = exc
        finally:
            db.close()
        with state_lock:
            outcomes["DELETE"] = {"pid": backend_pid, "result": result, "error": error}

    t_ovr = threading.Thread(target=overwrite_worker, name="pg-d2-04b-overwrite")
    t_del = threading.Thread(target=delete_worker, name="pg-d2-04b-delete")

    try:
        t_ovr.start()
        t_del.start()

        assert pids_ready["OVERWRITE"].wait(timeout=10.0)
        assert pids_ready["DELETE"].wait(timeout=10.0)
        assert overwrite_lock_acquired_event.wait(timeout=10.0)

        lock_evidence = _wait_for_pg_row_lock_block(
            pg_concurrency_session_factory,
            blocker_pid=pids["OVERWRITE"],
            blocked_pid=pids["DELETE"],
            timeout_seconds=5.0,
        )
        assert lock_evidence["wait_event_type"] == "Lock"
        assert pids["OVERWRITE"] in lock_evidence["blocking_pids"]

        release_overwrite_commit_event.set()

        t_ovr.join(timeout=15.0)
        t_del.join(timeout=15.0)
        assert not t_ovr.is_alive() and not t_del.is_alive()

        assert pids["OVERWRITE"] != pids["DELETE"]
        assert outcomes["OVERWRITE"]["error"] is None
        assert isinstance(outcomes["OVERWRITE"]["result"], DocumentResponseSchema)

        del_err = outcomes["DELETE"]["error"]
        assert isinstance(del_err, AppException)
        assert del_err.status_code == 409
        assert del_err.message == "Tài liệu đang được xử lý, không thể xóa lúc này."

        new_key = outcomes["OVERWRITE"]["storage_key"]
        assert new_key is not None and new_key != old_key
        assert fake_storage.deletes == [old_key]
        assert list(fake_storage.objects.keys()) == [new_key]
        assert len(fake_bg.tasks) == 1
        assert fake_bg.tasks[0][1][0] == initial_doc.id

        verify_db = pg_concurrency_session_factory()
        try:
            persisted = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == initial_doc.id)
                .one()
            )
            assert persisted.file_hash == new_hash
            assert persisted.status == StatusDocumentEnum.PROCESSING
        finally:
            verify_db.close()
    finally:
        overwrite_lock_acquired_event.set()
        release_overwrite_commit_event.set()
        if t_ovr.is_alive():
            t_ovr.join(timeout=5.0)
        if t_del.is_alive():
            t_del.join(timeout=5.0)

        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[initial_doc.id],
            user_ids=[test_user.id],
        )

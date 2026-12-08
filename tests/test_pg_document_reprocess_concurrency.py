from __future__ import annotations

import asyncio
import hashlib
import io
from pathlib import Path
import threading
import time
from typing import Any, Callable
import uuid

from fastapi import UploadFile
import pytest
from sqlalchemy import event, text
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
    """Thread-safe in-memory fake for Supabase Storage upload/download/delete calls."""

    def __init__(
        self,
        *,
        initial_objects: dict[str, bytes] | None = None,
        on_upload: Callable[[str], None] | None = None,
        on_download: Callable[[str], bytes | None] | None = None,
        on_delete: Callable[[str], None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._on_upload = on_upload
        self._on_download = on_download
        self._on_delete = on_delete
        self.uploads: list[str] = []
        self.downloads: list[str] = []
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

    def download(self, file_name: str) -> bytes:
        with self._lock:
            self.downloads.append(file_name)
            data = self.objects.get(file_name)

        if self._on_download is not None:
            override = self._on_download(file_name)
            if override is not None:
                return override

        if data is None:
            raise AppException(
                status_code=500,
                message=f"Fake storage object not found: {file_name}",
            )
        return data

    def delete(self, file_name: str) -> bool:
        with self._lock:
            self.deletes.append(file_name)
            self.objects.pop(file_name, None)

        if self._on_delete is not None:
            self._on_delete(file_name)

        return True


class _ThreadSafeFakeBackgroundTasks:
    """Thread-safe recorder replacing FastAPI BackgroundTasks (no real ingestion)."""

    def __init__(
        self,
        *,
        timeline: _EventTimeline | None = None,
        on_add_task: Callable[[Any, tuple[Any, ...], dict[str, Any]], None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._timeline = timeline
        self._on_add_task = on_add_task
        self.attempts: int = 0
        self.tasks: list[tuple[Any, tuple[Any, ...], dict[str, Any]]] = []

    def add_task(self, func: Any, *args: Any, **kwargs: Any) -> None:
        with self._lock:
            self.attempts += 1
        if self._on_add_task is not None:
            self._on_add_task(func, args, kwargs)
        with self._lock:
            self.tasks.append((func, args, kwargs))
        if self._timeline is not None:
            self._timeline.record("BACKGROUND_ENQUEUE")


def _make_pdf_bytes(tag: str) -> bytes:
    return f"%PDF-1.4\n% pg-d3-test-{tag}\n%%EOF\n".encode("utf-8")


def _make_upload_file(filename: str, payload: bytes) -> UploadFile:
    return UploadFile(
        file=io.BytesIO(payload),
        filename=filename,
        headers=Headers({"content-type": "application/pdf"}),
    )


def _create_test_user(session_factory: sessionmaker[Session], tag: str) -> User:
    user = User(
        id=str(uuid.uuid4()),
        email=f"pg-d3-{tag}-{uuid.uuid4().hex[:10]}@test.local",
        password_hash=None,
        full_name="PG D3 Concurrency Test User",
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
    storage_key: str,
    payload: bytes,
    status: str = StatusDocumentEnum.COMPLETED,
    total_pages: int = 6,
    error_message: str | None = None,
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
            row = (
                observer_db.execute(
                    text(
                        "SELECT state, wait_event_type, wait_event, "
                        "pg_blocking_pids(pid) AS blocking_pids "
                        "FROM pg_stat_activity "
                        "WHERE pid = :blocked_pid"
                    ),
                    {"blocked_pid": blocked_pid},
                )
                .mappings()
                .first()
            )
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


# ---------------------------------------------------------------------------
# PG-D3-PG-01 — Concurrent Reprocess Same Document
# ---------------------------------------------------------------------------


def test_pg_d3_01_concurrent_reprocess_same_document(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_id = uuid.uuid4().hex[:12]
    user = _create_test_user(pg_concurrency_session_factory, f"r01-{run_id}")
    storage_key = f"{uuid.uuid4().hex}.pdf"
    payload = _make_pdf_bytes(f"reproc-01-{run_id}")
    doc = _create_initial_document(
        pg_concurrency_session_factory,
        uploaded_by=user.id,
        title=f"PG D3 Reprocess Same {run_id}",
        storage_key=storage_key,
        payload=payload,
        status=StatusDocumentEnum.COMPLETED,
        error_message="previous note",
        num_chunks=2,
    )

    timeline = _EventTimeline()
    a_lock_acquired_event = threading.Event()
    release_a_commit_event = threading.Event()

    pids: dict[str, int] = {}
    pids_ready = {"A": threading.Event(), "B": threading.Event()}
    thread_labels: dict[int, str] = {}
    state_lock = threading.Lock()

    def on_download(_key: str) -> bytes | None:
        label = thread_labels[threading.get_ident()]
        timeline.record(f"{label}_STORAGE_DOWNLOAD")
        return None

    fake_storage = _ThreadSafeFakeStorage(
        initial_objects={storage_key: payload},
        on_download=on_download,
    )
    fake_bg = _ThreadSafeFakeBackgroundTasks(timeline=timeline)

    real_extract = knowledge_document_service.extract_storage_key_from_path

    def spy_extract(file_path: str | None, bucket_name: str | None = None) -> str | None:
        result = real_extract(file_path, bucket_name)
        if thread_labels.get(threading.get_ident()) == "A":
            timeline.record("A_LOCK_ACQUIRED")
            a_lock_acquired_event.set()
            assert release_a_commit_event.wait(timeout=10.0), (
                "Timed out waiting for observer to confirm B blocked on A's row lock"
            )
        return result

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        fake_storage.download,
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

    def worker(label: str) -> None:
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

            if label == "B":
                assert a_lock_acquired_event.wait(timeout=10.0)

            response = knowledge_document_service.reprocess_document(
                doc.id, fake_bg, db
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
                "response": response,
                "error": error,
            }

    t_a = threading.Thread(target=worker, args=("A",), name="pg-d3-01-a")
    t_b = threading.Thread(target=worker, args=("B",), name="pg-d3-01-b")

    try:
        t_a.start()
        t_b.start()

        assert pids_ready["A"].wait(timeout=10.0)
        assert pids_ready["B"].wait(timeout=10.0)
        assert a_lock_acquired_event.wait(timeout=10.0)

        lock_evidence = _wait_for_pg_row_lock_block(
            pg_concurrency_session_factory,
            blocker_pid=pids["A"],
            blocked_pid=pids["B"],
            timeout_seconds=5.0,
        )
        timeline.record("B_BLOCKED_ON_PG_ROW_LOCK_BY_A")

        release_a_commit_event.set()

        t_a.join(timeout=15.0)
        t_b.join(timeout=15.0)
        assert not t_a.is_alive() and not t_b.is_alive()

        assert pids["A"] != pids["B"]
        assert lock_evidence["wait_event_type"] == "Lock"
        assert pids["A"] in lock_evidence["blocking_pids"]

        assert outcomes["A"]["error"] is None, f"Worker A failed: {outcomes['A']['error']}"
        assert isinstance(outcomes["A"]["response"], DocumentResponseSchema)
        assert outcomes["A"]["response"].id == doc.id
        assert outcomes["A"]["response"].status == StatusDocumentEnum.PROCESSING

        err_b = outcomes["B"]["error"]
        assert isinstance(err_b, AppException)
        assert err_b.status_code == 409
        assert err_b.message == "Tài liệu đang được xử lý, vui lòng thử lại sau."

        verify_db = pg_concurrency_session_factory()
        try:
            rows = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == doc.id)
                .all()
            )
            assert len(rows) == 1
            persisted = rows[0]
            assert persisted.status == StatusDocumentEnum.PROCESSING
            assert persisted.error_message is None
            assert (
                verify_db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == doc.id)
                .count()
                == 2
            )
        finally:
            verify_db.close()

        assert fake_storage.deletes == []
        assert storage_key in fake_storage.objects
        assert fake_storage.downloads == [storage_key]
        assert len(fake_bg.tasks) == 1
        assert fake_bg.tasks[0][1][0] == doc.id

        remaining_pdfs = list(tmp_path.glob("*.pdf"))
        assert len(remaining_pdfs) == 1
        assert Path(fake_bg.tasks[0][1][1]) == remaining_pdfs[0]

        events = timeline.snapshot()
        assert events.index("A_LOCK_ACQUIRED") < events.index(
            "B_BLOCKED_ON_PG_ROW_LOCK_BY_A"
        )
        assert events.index("B_BLOCKED_ON_PG_ROW_LOCK_BY_A") < events.index(
            "A_DB_COMMIT"
        )
        assert events.index("A_DB_COMMIT") < events.index("A_STORAGE_DOWNLOAD")
        assert events.index("A_STORAGE_DOWNLOAD") < events.index("BACKGROUND_ENQUEUE")
        assert events.index("A_DB_COMMIT") < events.index("B_HTTP_409")
    finally:
        a_lock_acquired_event.set()
        release_a_commit_event.set()
        if t_a.is_alive():
            t_a.join(timeout=5.0)
        if t_b.is_alive():
            t_b.join(timeout=5.0)
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[doc.id],
            user_ids=[user.id],
        )


# ---------------------------------------------------------------------------
# PG-D3-PG-02a — Reprocess Wins Before Delete (Delete -> HTTP 409)
# ---------------------------------------------------------------------------


def test_pg_d3_02a_reprocess_wins_before_delete_returns_409(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_id = uuid.uuid4().hex[:12]
    user = _create_test_user(pg_concurrency_session_factory, f"r02a-{run_id}")
    storage_key = f"{uuid.uuid4().hex}.pdf"
    payload = _make_pdf_bytes(f"reproc-02a-{run_id}")
    doc = _create_initial_document(
        pg_concurrency_session_factory,
        uploaded_by=user.id,
        title=f"PG D3 Reproc Wins Del {run_id}",
        storage_key=storage_key,
        payload=payload,
        num_chunks=2,
    )

    reproc_lock_acquired = threading.Event()
    release_reproc_commit = threading.Event()
    pids: dict[str, int] = {}
    pids_ready = {"REPROC": threading.Event(), "DELETE": threading.Event()}
    thread_labels: dict[int, str] = {}
    state_lock = threading.Lock()

    fake_storage = _ThreadSafeFakeStorage(initial_objects={storage_key: payload})
    fake_bg = _ThreadSafeFakeBackgroundTasks()

    real_extract = knowledge_document_service.extract_storage_key_from_path

    def spy_extract(file_path: str | None, bucket_name: str | None = None) -> str | None:
        result = real_extract(file_path, bucket_name)
        if thread_labels.get(threading.get_ident()) == "REPROC":
            reproc_lock_acquired.set()
            assert release_reproc_commit.wait(timeout=10.0)
        return result

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        fake_storage.download,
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

    def reproc_worker() -> None:
        thread_labels[threading.get_ident()] = "REPROC"
        db = pg_concurrency_session_factory()
        pid: int | None = None
        res: Any = None
        err: BaseException | None = None
        try:
            pid = db.execute(text("SELECT pg_backend_pid()")).scalar_one()
            with state_lock:
                pids["REPROC"] = pid
            pids_ready["REPROC"].set()
            res = knowledge_document_service.reprocess_document(doc.id, fake_bg, db)
        except BaseException as exc:  # noqa: BLE001
            err = exc
        finally:
            db.close()
        with state_lock:
            outcomes["REPROC"] = {"pid": pid, "result": res, "error": err}

    def delete_worker() -> None:
        thread_labels[threading.get_ident()] = "DELETE"
        db = pg_concurrency_session_factory()
        pid: int | None = None
        res: Any = None
        err: BaseException | None = None
        try:
            pid = db.execute(text("SELECT pg_backend_pid()")).scalar_one()
            with state_lock:
                pids["DELETE"] = pid
            pids_ready["DELETE"].set()
            assert reproc_lock_acquired.wait(timeout=10.0)
            res = knowledge_document_service.delete_document(doc.id, db)
        except BaseException as exc:  # noqa: BLE001
            err = exc
        finally:
            db.close()
        with state_lock:
            outcomes["DELETE"] = {"pid": pid, "result": res, "error": err}

    t_rep = threading.Thread(target=reproc_worker, name="pg-d3-02a-reproc")
    t_del = threading.Thread(target=delete_worker, name="pg-d3-02a-delete")

    try:
        t_rep.start()
        t_del.start()

        assert pids_ready["REPROC"].wait(timeout=10.0)
        assert pids_ready["DELETE"].wait(timeout=10.0)
        assert reproc_lock_acquired.wait(timeout=10.0)

        lock_evidence = _wait_for_pg_row_lock_block(
            pg_concurrency_session_factory,
            blocker_pid=pids["REPROC"],
            blocked_pid=pids["DELETE"],
            timeout_seconds=5.0,
        )
        assert lock_evidence["wait_event_type"] == "Lock"
        assert pids["REPROC"] in lock_evidence["blocking_pids"]

        release_reproc_commit.set()
        t_rep.join(timeout=15.0)
        t_del.join(timeout=15.0)
        assert not t_rep.is_alive() and not t_del.is_alive()

        assert pids["REPROC"] != pids["DELETE"]
        assert outcomes["REPROC"]["error"] is None
        assert isinstance(outcomes["REPROC"]["result"], DocumentResponseSchema)

        del_err = outcomes["DELETE"]["error"]
        assert isinstance(del_err, AppException)
        assert del_err.status_code == 409
        assert del_err.message == "Tài liệu đang được xử lý, không thể xóa lúc này."

        verify_db = pg_concurrency_session_factory()
        try:
            persisted = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == doc.id)
                .one()
            )
            assert persisted.status == StatusDocumentEnum.PROCESSING
            assert (
                verify_db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == doc.id)
                .count()
                == 2
            )
        finally:
            verify_db.close()

        assert fake_storage.deletes == []
        assert storage_key in fake_storage.objects
        assert fake_storage.downloads == [storage_key]
        assert len(fake_bg.tasks) == 1
        assert len(list(tmp_path.glob("*.pdf"))) == 1
    finally:
        reproc_lock_acquired.set()
        release_reproc_commit.set()
        if t_rep.is_alive():
            t_rep.join(timeout=5.0)
        if t_del.is_alive():
            t_del.join(timeout=5.0)
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[doc.id],
            user_ids=[user.id],
        )


# ---------------------------------------------------------------------------
# PG-D3-PG-02b — Delete Wins Before Reprocess (Reprocess -> HTTP 404)
# ---------------------------------------------------------------------------


def test_pg_d3_02b_delete_wins_before_reprocess_returns_404(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_id = uuid.uuid4().hex[:12]
    user = _create_test_user(pg_concurrency_session_factory, f"r02b-{run_id}")
    storage_key = f"{uuid.uuid4().hex}.pdf"
    payload = _make_pdf_bytes(f"reproc-02b-{run_id}")
    doc = _create_initial_document(
        pg_concurrency_session_factory,
        uploaded_by=user.id,
        title=f"PG D3 Del Wins Reproc {run_id}",
        storage_key=storage_key,
        payload=payload,
        num_chunks=2,
    )

    timeline = _EventTimeline()
    delete_lock_acquired = threading.Event()
    release_delete_commit = threading.Event()
    pids: dict[str, int] = {}
    pids_ready = {"DELETE": threading.Event(), "REPROC": threading.Event()}
    thread_labels: dict[int, str] = {}
    state_lock = threading.Lock()

    fake_storage = _ThreadSafeFakeStorage(
        initial_objects={storage_key: payload},
        on_delete=lambda _key: timeline.record("DELETE_STORAGE_CLEANUP"),
    )
    fake_bg = _ThreadSafeFakeBackgroundTasks()

    real_extract = knowledge_document_service.extract_storage_key_from_path

    def spy_extract(file_path: str | None, bucket_name: str | None = None) -> str | None:
        result = real_extract(file_path, bucket_name)
        if thread_labels.get(threading.get_ident()) == "DELETE":
            timeline.record("DELETE_LOCK_ACQUIRED")
            delete_lock_acquired.set()
            assert release_delete_commit.wait(timeout=10.0)
        return result

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        fake_storage.download,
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
        pid: int | None = None
        res: Any = None
        err: BaseException | None = None

        @event.listens_for(db, "after_commit")
        def _after_commit(_session: Session) -> None:
            timeline.record("DELETE_DB_COMMIT")

        try:
            pid = db.execute(text("SELECT pg_backend_pid()")).scalar_one()
            with state_lock:
                pids["DELETE"] = pid
            pids_ready["DELETE"].set()
            res = knowledge_document_service.delete_document(doc.id, db)
        except BaseException as exc:  # noqa: BLE001
            err = exc
        finally:
            db.close()
        with state_lock:
            outcomes["DELETE"] = {"pid": pid, "result": res, "error": err}

    def reproc_worker() -> None:
        thread_labels[threading.get_ident()] = "REPROC"
        db = pg_concurrency_session_factory()
        pid: int | None = None
        res: Any = None
        err: BaseException | None = None
        try:
            pid = db.execute(text("SELECT pg_backend_pid()")).scalar_one()
            with state_lock:
                pids["REPROC"] = pid
            pids_ready["REPROC"].set()
            assert delete_lock_acquired.wait(timeout=10.0)
            res = knowledge_document_service.reprocess_document(doc.id, fake_bg, db)
        except BaseException as exc:  # noqa: BLE001
            err = exc
        finally:
            db.close()
        with state_lock:
            outcomes["REPROC"] = {"pid": pid, "result": res, "error": err}

    t_del = threading.Thread(target=delete_worker, name="pg-d3-02b-delete")
    t_rep = threading.Thread(target=reproc_worker, name="pg-d3-02b-reproc")

    try:
        t_del.start()
        t_rep.start()

        assert pids_ready["DELETE"].wait(timeout=10.0)
        assert pids_ready["REPROC"].wait(timeout=10.0)
        assert delete_lock_acquired.wait(timeout=10.0)

        lock_evidence = _wait_for_pg_row_lock_block(
            pg_concurrency_session_factory,
            blocker_pid=pids["DELETE"],
            blocked_pid=pids["REPROC"],
            timeout_seconds=5.0,
        )
        assert lock_evidence["wait_event_type"] == "Lock"
        assert pids["DELETE"] in lock_evidence["blocking_pids"]

        release_delete_commit.set()
        t_del.join(timeout=15.0)
        t_rep.join(timeout=15.0)
        assert not t_del.is_alive() and not t_rep.is_alive()

        assert pids["DELETE"] != pids["REPROC"]
        assert outcomes["DELETE"]["error"] is None
        assert outcomes["DELETE"]["result"] is True

        rep_err = outcomes["REPROC"]["error"]
        assert isinstance(rep_err, AppException)
        assert rep_err.status_code == 404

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

        assert fake_storage.deletes == [storage_key]
        assert fake_storage.objects == {}
        assert fake_storage.downloads == []
        assert fake_bg.tasks == []
        assert list(tmp_path.glob("*.pdf")) == []

        events = timeline.snapshot()
        assert events.index("DELETE_DB_COMMIT") < events.index("DELETE_STORAGE_CLEANUP")
    finally:
        delete_lock_acquired.set()
        release_delete_commit.set()
        if t_del.is_alive():
            t_del.join(timeout=5.0)
        if t_rep.is_alive():
            t_rep.join(timeout=5.0)
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[doc.id],
            user_ids=[user.id],
        )


# ---------------------------------------------------------------------------
# PG-D3-PG-03a — Reprocess Wins Before Overwrite (Overwrite -> HTTP 409)
# ---------------------------------------------------------------------------


def test_pg_d3_03a_reprocess_wins_before_overwrite_returns_409(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_id = uuid.uuid4().hex[:12]
    user = _create_test_user(pg_concurrency_session_factory, f"r03a-{run_id}")
    old_key = f"{uuid.uuid4().hex}.pdf"
    old_payload = _make_pdf_bytes(f"reproc-03a-old-{run_id}")
    new_payload = _make_pdf_bytes(f"reproc-03a-new-{run_id}")
    old_hash = hashlib.sha256(old_payload).hexdigest()
    doc_title = f"PG D3 Reproc Wins Ovr {run_id}"
    doc = _create_initial_document(
        pg_concurrency_session_factory,
        uploaded_by=user.id,
        title=doc_title,
        storage_key=old_key,
        payload=old_payload,
        num_chunks=2,
    )

    overwrite_uploaded = threading.Event()
    reproc_lock_acquired = threading.Event()
    release_reproc_commit = threading.Event()

    pids: dict[str, int] = {}
    pids_ready = {"REPROC": threading.Event(), "OVR": threading.Event()}
    thread_labels: dict[int, str] = {}
    state_lock = threading.Lock()

    def on_upload(_key: str) -> None:
        overwrite_uploaded.set()
        assert reproc_lock_acquired.wait(timeout=10.0)

    fake_storage = _ThreadSafeFakeStorage(
        initial_objects={old_key: old_payload},
        on_upload=on_upload,
    )
    fake_bg = _ThreadSafeFakeBackgroundTasks()

    real_extract = knowledge_document_service.extract_storage_key_from_path

    def spy_extract(file_path: str | None, bucket_name: str | None = None) -> str | None:
        result = real_extract(file_path, bucket_name)
        if thread_labels.get(threading.get_ident()) == "REPROC":
            reproc_lock_acquired.set()
            assert release_reproc_commit.wait(timeout=10.0)
        return result

    monkeypatch.setattr(
        knowledge_document_service,
        "upload_file_to_supabase",
        fake_storage.upload,
    )
    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        fake_storage.download,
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

    def reproc_worker() -> None:
        thread_labels[threading.get_ident()] = "REPROC"
        db = pg_concurrency_session_factory()
        pid: int | None = None
        res: Any = None
        err: BaseException | None = None
        try:
            pid = db.execute(text("SELECT pg_backend_pid()")).scalar_one()
            with state_lock:
                pids["REPROC"] = pid
            pids_ready["REPROC"].set()
            assert overwrite_uploaded.wait(timeout=10.0)
            res = knowledge_document_service.reprocess_document(doc.id, fake_bg, db)
        except BaseException as exc:  # noqa: BLE001
            err = exc
        finally:
            db.close()
        with state_lock:
            outcomes["REPROC"] = {"pid": pid, "result": res, "error": err}

    def overwrite_worker() -> None:
        thread_labels[threading.get_ident()] = "OVR"
        db = pg_concurrency_session_factory()
        pid: int | None = None
        res: Any = None
        err: BaseException | None = None
        tid = threading.get_ident()
        try:
            pid = db.execute(text("SELECT pg_backend_pid()")).scalar_one()
            with state_lock:
                pids["OVR"] = pid
            pids_ready["OVR"].set()
            res = asyncio.run(
                knowledge_document_service.upload_document(
                    file=_make_upload_file("ovr_after_reproc.pdf", new_payload),
                    title=doc_title,
                    current_user=user,
                    background_tasks=fake_bg,
                    db=db,
                )
            )
        except BaseException as exc:  # noqa: BLE001
            err = exc
        finally:
            db.close()
        with state_lock:
            outcomes["OVR"] = {
                "pid": pid,
                "storage_key": fake_storage.thread_to_key.get(tid),
                "result": res,
                "error": err,
            }

    t_rep = threading.Thread(target=reproc_worker, name="pg-d3-03a-reproc")
    t_ovr = threading.Thread(target=overwrite_worker, name="pg-d3-03a-ovr")

    try:
        t_rep.start()
        t_ovr.start()

        assert pids_ready["REPROC"].wait(timeout=10.0)
        assert pids_ready["OVR"].wait(timeout=10.0)
        assert reproc_lock_acquired.wait(timeout=10.0)

        lock_evidence = _wait_for_pg_row_lock_block(
            pg_concurrency_session_factory,
            blocker_pid=pids["REPROC"],
            blocked_pid=pids["OVR"],
            timeout_seconds=5.0,
        )
        assert lock_evidence["wait_event_type"] == "Lock"
        assert pids["REPROC"] in lock_evidence["blocking_pids"]

        release_reproc_commit.set()
        t_rep.join(timeout=15.0)
        t_ovr.join(timeout=15.0)
        assert not t_rep.is_alive() and not t_ovr.is_alive()

        assert pids["REPROC"] != pids["OVR"]
        assert outcomes["REPROC"]["error"] is None
        assert isinstance(outcomes["REPROC"]["result"], DocumentResponseSchema)

        ovr_err = outcomes["OVR"]["error"]
        assert isinstance(ovr_err, AppException)
        assert ovr_err.status_code == 409
        assert ovr_err.message == "Tài liệu đang được xử lý, không thể ghi đè lúc này."

        verify_db = pg_concurrency_session_factory()
        try:
            persisted = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == doc.id)
                .one()
            )
            assert persisted.file_hash == old_hash
            assert persisted.status == StatusDocumentEnum.PROCESSING
            assert (
                extract_storage_key_from_path(
                    persisted.file_path, settings.SUPABASE_BUCKET_NAME
                )
                == old_key
            )
        finally:
            verify_db.close()

        new_key = outcomes["OVR"]["storage_key"]
        assert new_key is not None and new_key != old_key
        assert fake_storage.deletes == [new_key]
        assert list(fake_storage.objects.keys()) == [old_key]
        assert fake_storage.downloads == [old_key]
        assert len(fake_bg.tasks) == 1
        assert fake_bg.tasks[0][1][0] == doc.id
        # Only reprocess's temp file remains; overwrite's temp file was cleaned up
        remaining_pdfs = list(tmp_path.glob("*.pdf"))
        assert len(remaining_pdfs) == 1
        assert Path(fake_bg.tasks[0][1][1]) == remaining_pdfs[0]
    finally:
        overwrite_uploaded.set()
        reproc_lock_acquired.set()
        release_reproc_commit.set()
        if t_rep.is_alive():
            t_rep.join(timeout=5.0)
        if t_ovr.is_alive():
            t_ovr.join(timeout=5.0)
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[doc.id],
            user_ids=[user.id],
        )


# ---------------------------------------------------------------------------
# PG-D3-PG-03b — Overwrite Wins Before Reprocess (Reprocess -> HTTP 409)
# ---------------------------------------------------------------------------


def test_pg_d3_03b_overwrite_wins_before_reprocess_returns_409(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_id = uuid.uuid4().hex[:12]
    user = _create_test_user(pg_concurrency_session_factory, f"r03b-{run_id}")
    old_key = f"{uuid.uuid4().hex}.pdf"
    old_payload = _make_pdf_bytes(f"reproc-03b-old-{run_id}")
    new_payload = _make_pdf_bytes(f"reproc-03b-new-{run_id}")
    new_hash = hashlib.sha256(new_payload).hexdigest()
    doc_title = f"PG D3 Ovr Wins Reproc {run_id}"
    doc = _create_initial_document(
        pg_concurrency_session_factory,
        uploaded_by=user.id,
        title=doc_title,
        storage_key=old_key,
        payload=old_payload,
        num_chunks=2,
    )

    timeline = _EventTimeline()
    ovr_lock_acquired = threading.Event()
    release_ovr_commit = threading.Event()

    pids: dict[str, int] = {}
    pids_ready = {"OVR": threading.Event(), "REPROC": threading.Event()}
    thread_labels: dict[int, str] = {}
    state_lock = threading.Lock()

    fake_storage = _ThreadSafeFakeStorage(
        initial_objects={old_key: old_payload},
        on_delete=lambda _key: timeline.record("OVR_OLD_STORAGE_DELETE"),
    )
    fake_bg = _ThreadSafeFakeBackgroundTasks(timeline=timeline)

    real_extract = knowledge_document_service.extract_storage_key_from_path

    def spy_extract(file_path: str | None, bucket_name: str | None = None) -> str | None:
        result = real_extract(file_path, bucket_name)
        if thread_labels.get(threading.get_ident()) == "OVR":
            timeline.record("OVR_LOCK_ACQUIRED")
            ovr_lock_acquired.set()
            assert release_ovr_commit.wait(timeout=10.0)
        return result

    monkeypatch.setattr(
        knowledge_document_service,
        "upload_file_to_supabase",
        fake_storage.upload,
    )
    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        fake_storage.download,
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
        thread_labels[threading.get_ident()] = "OVR"
        db = pg_concurrency_session_factory()
        pid: int | None = None
        res: Any = None
        err: BaseException | None = None
        tid = threading.get_ident()

        @event.listens_for(db, "after_commit")
        def _after_commit(_session: Session) -> None:
            timeline.record("OVR_DB_COMMIT")

        try:
            pid = db.execute(text("SELECT pg_backend_pid()")).scalar_one()
            with state_lock:
                pids["OVR"] = pid
            pids_ready["OVR"].set()
            res = asyncio.run(
                knowledge_document_service.upload_document(
                    file=_make_upload_file("ovr_wins_reproc.pdf", new_payload),
                    title=doc_title,
                    current_user=user,
                    background_tasks=fake_bg,
                    db=db,
                )
            )
        except BaseException as exc:  # noqa: BLE001
            err = exc
        finally:
            db.close()
        with state_lock:
            outcomes["OVR"] = {
                "pid": pid,
                "storage_key": fake_storage.thread_to_key.get(tid),
                "result": res,
                "error": err,
            }

    def reproc_worker() -> None:
        thread_labels[threading.get_ident()] = "REPROC"
        db = pg_concurrency_session_factory()
        pid: int | None = None
        res: Any = None
        err: BaseException | None = None
        try:
            pid = db.execute(text("SELECT pg_backend_pid()")).scalar_one()
            with state_lock:
                pids["REPROC"] = pid
            pids_ready["REPROC"].set()
            assert ovr_lock_acquired.wait(timeout=10.0)
            res = knowledge_document_service.reprocess_document(doc.id, fake_bg, db)
        except BaseException as exc:  # noqa: BLE001
            err = exc
        finally:
            db.close()
        with state_lock:
            outcomes["REPROC"] = {"pid": pid, "result": res, "error": err}

    t_ovr = threading.Thread(target=overwrite_worker, name="pg-d3-03b-ovr")
    t_rep = threading.Thread(target=reproc_worker, name="pg-d3-03b-reproc")

    try:
        t_ovr.start()
        t_rep.start()

        assert pids_ready["OVR"].wait(timeout=10.0)
        assert pids_ready["REPROC"].wait(timeout=10.0)
        assert ovr_lock_acquired.wait(timeout=10.0)

        lock_evidence = _wait_for_pg_row_lock_block(
            pg_concurrency_session_factory,
            blocker_pid=pids["OVR"],
            blocked_pid=pids["REPROC"],
            timeout_seconds=5.0,
        )
        assert lock_evidence["wait_event_type"] == "Lock"
        assert pids["OVR"] in lock_evidence["blocking_pids"]

        release_ovr_commit.set()
        t_ovr.join(timeout=15.0)
        t_rep.join(timeout=15.0)
        assert not t_ovr.is_alive() and not t_rep.is_alive()

        assert pids["OVR"] != pids["REPROC"]
        assert outcomes["OVR"]["error"] is None
        assert isinstance(outcomes["OVR"]["result"], DocumentResponseSchema)

        rep_err = outcomes["REPROC"]["error"]
        assert isinstance(rep_err, AppException)
        assert rep_err.status_code == 409
        assert rep_err.message == "Tài liệu đang được xử lý, vui lòng thử lại sau."

        new_key = outcomes["OVR"]["storage_key"]
        assert new_key is not None and new_key != old_key

        verify_db = pg_concurrency_session_factory()
        try:
            persisted = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == doc.id)
                .one()
            )
            assert persisted.file_hash == new_hash
            assert persisted.status == StatusDocumentEnum.PROCESSING
            assert (
                extract_storage_key_from_path(
                    persisted.file_path, settings.SUPABASE_BUCKET_NAME
                )
                == new_key
            )
        finally:
            verify_db.close()

        assert fake_storage.deletes == [old_key]
        assert list(fake_storage.objects.keys()) == [new_key]
        assert fake_storage.downloads == []
        assert len(fake_bg.tasks) == 1
        assert fake_bg.tasks[0][1][0] == doc.id

        events = timeline.snapshot()
        assert events.index("OVR_DB_COMMIT") < events.index("OVR_OLD_STORAGE_DELETE")
    finally:
        ovr_lock_acquired.set()
        release_ovr_commit.set()
        if t_ovr.is_alive():
            t_ovr.join(timeout=5.0)
        if t_rep.is_alive():
            t_rep.join(timeout=5.0)
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[doc.id],
            user_ids=[user.id],
        )


# ---------------------------------------------------------------------------
# PG-D3-PG-04a — Download Failure Restores Previous Status
# ---------------------------------------------------------------------------


def test_pg_d3_04a_download_failure_restores_previous_status(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_id = uuid.uuid4().hex[:12]
    user = _create_test_user(pg_concurrency_session_factory, f"r04a-{run_id}")
    storage_key = f"{uuid.uuid4().hex}.pdf"
    payload = _make_pdf_bytes(f"reproc-04a-{run_id}")
    prev_error = "previous warning note"
    doc = _create_initial_document(
        pg_concurrency_session_factory,
        uploaded_by=user.id,
        title=f"PG D3 Download Fail {run_id}",
        storage_key=storage_key,
        payload=payload,
        status=StatusDocumentEnum.COMPLETED,
        error_message=prev_error,
        num_chunks=1,
    )

    def _fail_download(_key: str) -> bytes | None:
        raise AppException(status_code=500, message="Supabase download failed")

    fake_storage = _ThreadSafeFakeStorage(
        initial_objects={storage_key: payload},
        on_download=_fail_download,
    )
    fake_bg = _ThreadSafeFakeBackgroundTasks()

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        fake_storage.download,
    )
    monkeypatch.setattr(
        upload_validation.tempfile,
        "gettempdir",
        lambda: str(tmp_path),
    )

    db = pg_concurrency_session_factory()
    try:
        with pytest.raises(AppException) as exc_info:
            knowledge_document_service.reprocess_document(doc.id, fake_bg, db)

        assert exc_info.value.status_code == 500
        assert fake_storage.downloads == [storage_key]
        assert fake_bg.tasks == []
        assert list(tmp_path.glob("*.pdf")) == []

        verify_db = pg_concurrency_session_factory()
        try:
            persisted = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == doc.id)
                .one()
            )
            assert persisted.status == StatusDocumentEnum.COMPLETED
            assert persisted.error_message == prev_error
        finally:
            verify_db.close()
    finally:
        db.close()
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[doc.id],
            user_ids=[user.id],
        )


# ---------------------------------------------------------------------------
# PG-D3-PG-04b — Recovery Must Not Overwrite Changed Status
# ---------------------------------------------------------------------------


def test_pg_d3_04b_download_failure_does_not_overwrite_changed_status(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_id = uuid.uuid4().hex[:12]
    user = _create_test_user(pg_concurrency_session_factory, f"r04b-{run_id}")
    storage_key = f"{uuid.uuid4().hex}.pdf"
    payload = _make_pdf_bytes(f"reproc-04b-{run_id}")
    doc = _create_initial_document(
        pg_concurrency_session_factory,
        uploaded_by=user.id,
        title=f"PG D3 External Change {run_id}",
        storage_key=storage_key,
        payload=payload,
        status=StatusDocumentEnum.COMPLETED,
        error_message=None,
        num_chunks=1,
    )

    def _mutate_externally_then_fail(_key: str) -> bytes | None:
        ext_db = pg_concurrency_session_factory()
        try:
            ext_doc = (
                ext_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == doc.id)
                .with_for_update()
                .one()
            )
            assert ext_doc.status == StatusDocumentEnum.PROCESSING
            ext_doc.status = StatusDocumentEnum.FAILED
            ext_doc.error_message = "external"
            ext_db.commit()
        finally:
            ext_db.close()
        raise RuntimeError("download failed after external status update")

    fake_storage = _ThreadSafeFakeStorage(
        initial_objects={storage_key: payload},
        on_download=_mutate_externally_then_fail,
    )
    fake_bg = _ThreadSafeFakeBackgroundTasks()

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        fake_storage.download,
    )
    monkeypatch.setattr(
        upload_validation.tempfile,
        "gettempdir",
        lambda: str(tmp_path),
    )

    db = pg_concurrency_session_factory()
    try:
        with pytest.raises(RuntimeError, match="download failed after external status update"):
            knowledge_document_service.reprocess_document(doc.id, fake_bg, db)

        assert fake_storage.downloads == [storage_key]
        assert fake_bg.tasks == []
        assert list(tmp_path.glob("*.pdf")) == []

        verify_db = pg_concurrency_session_factory()
        try:
            persisted = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == doc.id)
                .one()
            )
            assert persisted.status == StatusDocumentEnum.FAILED
            assert persisted.error_message == "external"
        finally:
            verify_db.close()
    finally:
        db.close()
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[doc.id],
            user_ids=[user.id],
        )


# ---------------------------------------------------------------------------
# PG-D3-PG-04c — Temporary File Write Failure Restores Previous Status
# ---------------------------------------------------------------------------


def test_pg_d3_04c_temp_file_write_failure_restores_previous_status(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_id = uuid.uuid4().hex[:12]
    user = _create_test_user(pg_concurrency_session_factory, f"r04c-{run_id}")
    storage_key = f"{uuid.uuid4().hex}.pdf"
    payload = _make_pdf_bytes(f"reproc-04c-{run_id}")
    prev_error = "initial ingestion timeout"
    doc = _create_initial_document(
        pg_concurrency_session_factory,
        uploaded_by=user.id,
        title=f"PG D3 Temp Write Fail {run_id}",
        storage_key=storage_key,
        payload=payload,
        status=StatusDocumentEnum.FAILED,
        error_message=prev_error,
        num_chunks=1,
    )

    fake_storage = _ThreadSafeFakeStorage(initial_objects={storage_key: payload})
    fake_bg = _ThreadSafeFakeBackgroundTasks()

    real_open = open
    tmp_prefix = str(tmp_path)

    def _failing_temp_open(path: Any, mode: str = "r", *args: Any, **kwargs: Any):
        if mode == "wb" and str(path).startswith(tmp_prefix):
            raise OSError("disk full")
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        fake_storage.download,
    )
    monkeypatch.setattr(
        upload_validation.tempfile,
        "gettempdir",
        lambda: str(tmp_path),
    )
    monkeypatch.setattr("builtins.open", _failing_temp_open)

    db = pg_concurrency_session_factory()
    try:
        with pytest.raises(OSError, match="disk full"):
            knowledge_document_service.reprocess_document(doc.id, fake_bg, db)

        assert fake_storage.downloads == [storage_key]
        assert fake_bg.tasks == []
        assert list(tmp_path.glob("*.pdf")) == []

        verify_db = pg_concurrency_session_factory()
        try:
            persisted = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == doc.id)
                .one()
            )
            assert persisted.status == StatusDocumentEnum.FAILED
            assert persisted.error_message == prev_error
        finally:
            verify_db.close()
    finally:
        db.close()
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[doc.id],
            user_ids=[user.id],
        )


# ---------------------------------------------------------------------------
# PG-D3-PG-04d — Enqueue Failure Marks Document Failed
# ---------------------------------------------------------------------------


def test_pg_d3_04d_enqueue_failure_marks_document_failed(
    pg_concurrency_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_id = uuid.uuid4().hex[:12]
    user = _create_test_user(pg_concurrency_session_factory, f"r04d-{run_id}")
    storage_key = f"{uuid.uuid4().hex}.pdf"
    payload = _make_pdf_bytes(f"reproc-04d-{run_id}")
    doc = _create_initial_document(
        pg_concurrency_session_factory,
        uploaded_by=user.id,
        title=f"PG D3 Enqueue Fail {run_id}",
        storage_key=storage_key,
        payload=payload,
        status=StatusDocumentEnum.COMPLETED,
        error_message=None,
        num_chunks=1,
    )

    fake_storage = _ThreadSafeFakeStorage(initial_objects={storage_key: payload})

    def _boom_enqueue(_fn: Any, _args: tuple[Any, ...], _kwargs: dict[str, Any]) -> None:
        raise RuntimeError("enqueue boom")

    fake_bg = _ThreadSafeFakeBackgroundTasks(on_add_task=_boom_enqueue)

    monkeypatch.setattr(
        knowledge_document_service,
        "download_file_from_supabase",
        fake_storage.download,
    )
    monkeypatch.setattr(
        upload_validation.tempfile,
        "gettempdir",
        lambda: str(tmp_path),
    )

    db = pg_concurrency_session_factory()
    try:
        with pytest.raises(RuntimeError, match="enqueue boom"):
            knowledge_document_service.reprocess_document(doc.id, fake_bg, db)

        assert fake_storage.downloads == [storage_key]
        assert fake_bg.attempts == 1
        assert fake_bg.tasks == []
        assert list(tmp_path.glob("*.pdf")) == []

        verify_db = pg_concurrency_session_factory()
        try:
            persisted = (
                verify_db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == doc.id)
                .one()
            )
            assert persisted.status == StatusDocumentEnum.FAILED
            assert (
                persisted.error_message
                == "Không thể khởi chạy tiến trình xử lý lại tài liệu."
            )
        finally:
            verify_db.close()
    finally:
        db.close()
        _cleanup_records_by_ids(
            pg_concurrency_session_factory,
            document_ids=[doc.id],
            user_ids=[user.id],
        )

from app.rag.v2.service import build_v2_orm_chunks_from_pdf
from dataclasses import dataclass
import hashlib
from app.utils.storage import download_file_from_supabase
from app.schemas.document_chunk_schema import DocumentUpdateSchema
from app.schemas.document_chunk_schema import DocumentChunkItemSchema, DocumentChunksPageSchema
from app.schemas.knowledge_document_schema import DocumentListResponseSchema
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from app.enums.status_document_enum import StatusDocumentEnum
import logging
import os
import uuid
import tempfile
from app.core.config import settings
from app.schemas.knowledge_document_schema import DocumentResponseSchema
from app.utils.storage import (
    upload_file_to_supabase,
    delete_file_from_supabase,
    extract_storage_key_from_path,
)
from app.utils.upload_validation import (
    generate_safe_temp_path,
    validate_pdf_upload,
)
from app.core.exception import AppException
from fastapi import BackgroundTasks
from app.models.user_model import User
from app.models.document_chunk_model import DocumentChunk
from app.rag.v1.embedding.embedding import embedder
from app.rag.v1.ingestion.chunking import chunk_documents
from app.rag.v1.ingestion.chunking import blocks_to_docs
from app.rag.v1.ingestion.pdf_extractor import extract_pdf
from app.models import KnowledgeDocument
from app.db.base import SessionLocal
from sqlalchemy.orm import Session
from fastapi import UploadFile
from app.utils.pagination import paginate

logger = logging.getLogger("app.services.knowledge_document_service")


def check_existing_document(document_id: str, db: Session) -> KnowledgeDocument:
    doc = db.query(KnowledgeDocument).filter(KnowledgeDocument.id == document_id).first()

    if not doc:
        logger.error(f"Not found knowledge document {document_id}")
        raise AppException(status_code=404, message="Tài liệu không tồn tại")

    return doc
    

MAX_INGESTION_ERROR_MESSAGE_LENGTH = 300


@dataclass(frozen=True)
class _IngestionDocumentSnapshot:
    document_id: str
    title: str
    status: str
    file_hash: str | None
    file_path: str


def _sanitize_ingestion_error_message(exc: Exception) -> str:
    """
    Convert an ingestion exception into a safe, bounded Admin-facing error
    message without exposing raw SQL, file paths, connection strings, or secrets.
    """
    try:
        if isinstance(exc, AppException):
            raw_msg = exc.message if isinstance(exc.message, str) and exc.message.strip() else ""
            if raw_msg:
                return raw_msg.strip()[:MAX_INGESTION_ERROR_MESSAGE_LENGTH]

        if isinstance(exc, ValueError) and str(exc) == "No chunk is created from this PDF.":
            return "Không thể trích xuất nội dung hợp lệ từ file PDF."

        if isinstance(exc, SQLAlchemyError):
            return "Lỗi cơ sở dữ liệu khi lưu kết quả xử lý tài liệu."

        if isinstance(exc, OSError):
            return "Không thể đọc file tạm trong quá trình xử lý tài liệu."

        return (
            f"Xử lý tài liệu thất bại ({type(exc).__name__}). Vui lòng thử lại sau."
        )[:MAX_INGESTION_ERROR_MESSAGE_LENGTH]
    except Exception:
        return "Xử lý tài liệu thất bại. Vui lòng thử lại sau."


def _load_ingestion_snapshot(document_id: str) -> _IngestionDocumentSnapshot | None:
    """
    Session A (short read transaction): load an immutable snapshot of the
    document and close the DB session immediately before any PDF/LLM work.
    """
    read_db: Session = SessionLocal()
    try:
        doc = (
            read_db.query(KnowledgeDocument)
            .filter(KnowledgeDocument.id == document_id)
            .first()
        )
        if doc is None:
            logger.warning(
                "Background ingestion skipped: document not found | operation=ingestion_snapshot document_id=%s",
                document_id,
            )
            return None

        if doc.status != StatusDocumentEnum.PROCESSING:
            logger.warning(
                "Background ingestion skipped: document status is not PROCESSING | operation=ingestion_snapshot document_id=%s current_status=%s",
                document_id,
                doc.status,
            )
            return None

        return _IngestionDocumentSnapshot(
            document_id=doc.id,
            title=doc.title,
            status=doc.status,
            file_hash=doc.file_hash,
            file_path=doc.file_path,
        )
    finally:
        read_db.close()


def _finalize_document_ingestion(
    *,
    snapshot: _IngestionDocumentSnapshot,
    chunk_objects: list[DocumentChunk],
    total_pages: int,
) -> bool:
    """
    Session B (short finalization transaction): acquire row lock with
    populate_existing().with_for_update(), verify document still matches
    snapshot & PROCESSING, then atomically replace chunks and mark COMPLETED.
    """
    write_db: Session = SessionLocal()
    try:
        locked_doc = (
            write_db.query(KnowledgeDocument)
            .filter(KnowledgeDocument.id == snapshot.document_id)
            .populate_existing()
            .with_for_update()
            .first()
        )
        if locked_doc is None:
            write_db.rollback()
            logger.warning(
                "Background ingestion finalize aborted | operation=ingestion_finalize reason=document_deleted document_id=%s",
                snapshot.document_id,
            )
            return False

        if locked_doc.status != StatusDocumentEnum.PROCESSING:
            write_db.rollback()
            logger.warning(
                "Background ingestion finalize aborted | operation=ingestion_finalize reason=status_changed document_id=%s current_status=%s",
                snapshot.document_id,
                locked_doc.status,
            )
            return False

        if (
            locked_doc.file_hash != snapshot.file_hash
            or locked_doc.file_path != snapshot.file_path
        ):
            write_db.rollback()
            logger.warning(
                "Background ingestion finalize aborted | operation=ingestion_finalize reason=snapshot_mismatch document_id=%s",
                snapshot.document_id,
            )
            return False

        write_db.query(DocumentChunk).filter(
            DocumentChunk.document_id == locked_doc.id
        ).delete(synchronize_session=False)
        write_db.flush()

        write_db.add_all(chunk_objects)
        write_db.flush()

        locked_doc.status = StatusDocumentEnum.COMPLETED
        locked_doc.total_pages = total_pages
        locked_doc.error_message = None
        write_db.commit()
        return True
    except Exception:
        write_db.rollback()
        raise
    finally:
        write_db.close()


def _mark_document_ingestion_failed(
    *,
    snapshot: _IngestionDocumentSnapshot,
    error_message: str,
) -> bool:
    """
    Session C (short failure-marking transaction): acquire row lock with
    populate_existing().with_for_update(), verify snapshot & PROCESSING guard,
    then mark FAILED with sanitized error_message. Never masks the original error.
    """
    fail_db: Session = SessionLocal()
    try:
        locked_doc = (
            fail_db.query(KnowledgeDocument)
            .filter(KnowledgeDocument.id == snapshot.document_id)
            .populate_existing()
            .with_for_update()
            .first()
        )
        if locked_doc is None:
            fail_db.rollback()
            logger.warning(
                "Background ingestion failure mark aborted | operation=ingestion_failure_mark reason=document_deleted document_id=%s",
                snapshot.document_id,
            )
            return False

        if locked_doc.status != StatusDocumentEnum.PROCESSING:
            fail_db.rollback()
            logger.warning(
                "Background ingestion failure mark aborted | operation=ingestion_failure_mark reason=status_changed document_id=%s current_status=%s",
                snapshot.document_id,
                locked_doc.status,
            )
            return False

        if (
            locked_doc.file_hash != snapshot.file_hash
            or locked_doc.file_path != snapshot.file_path
        ):
            fail_db.rollback()
            logger.warning(
                "Background ingestion failure mark aborted | operation=ingestion_failure_mark reason=snapshot_mismatch document_id=%s",
                snapshot.document_id,
            )
            return False

        locked_doc.status = StatusDocumentEnum.FAILED
        locked_doc.error_message = error_message
        fail_db.commit()
        logger.info(
            "Document marked FAILED after ingestion error | operation=ingestion_failure_mark document_id=%s",
            snapshot.document_id,
        )
        return True
    except Exception as fail_exc:
        try:
            fail_db.rollback()
        except Exception:
            pass
        logger.error(
            "Failed to mark document FAILED after ingestion error | operation=ingestion_failure_mark document_id=%s error=%s",
            snapshot.document_id,
            type(fail_exc).__name__,
        )
        return False
    finally:
        fail_db.close()


def process_knowledge_document_ingestion(document_id: str, temp_pdf_path: str):
    """
    Hàm này chạy NGẦM (Background Task) với kiến trúc short-transaction:
    - Phase 1 (Session A): Đọc snapshot ngắn rồi đóng Session ngay.
    - Phase 2 (No DB Session): Trích xuất PDF, cắt chunk, tạo embedding vector.
    - Phase 3 (Session B / C): Khóa dòng + kiểm tra snapshot guard để finalize
      COMPLETED hoặc đánh dấu FAILED độc lập.
    """
    try:
        # Phase 1: Session A — Load immutable snapshot and close DB connection immediately
        try:
            snapshot = _load_ingestion_snapshot(document_id)
        except Exception as snapshot_exc:
            logger.error(
                "Background ingestion snapshot load failed | operation=ingestion_snapshot document_id=%s error=%s",
                document_id,
                type(snapshot_exc).__name__,
                exc_info=True,
            )
            return

        if snapshot is None:
            return

        logger.info(
            "Starting process RAG for knowledge document: %s",
            snapshot.title,
        )

        # Phase 2: Pure compute & external I/O (NO DB session / NO open transaction)
        try:
            if settings.RAG_VERSION == "v2":
                chunk_objects, total_pages = build_v2_orm_chunks_from_pdf(
                    temp_pdf_path,
                    document_id=snapshot.document_id,
                    document_title=snapshot.title
                )
            else:
                extraction_result = extract_pdf(temp_pdf_path)
                blocks = extraction_result.get("blocks", [])
                total_pages = extraction_result.get("total_pages", 0)

                docs = blocks_to_docs(blocks)
                chunks = chunk_documents(docs)

                if not chunks:
                    raise ValueError("No chunk is created from this PDF.")

                texts = [chunk["content"] for chunk in chunks]
                vectors = embedder.embed_documents(texts)

                chunk_objects = [
                    DocumentChunk(
                        document_id=snapshot.document_id,
                        chunk_index=chunk_data["chunk_index"],
                        content=chunk_data["content"],
                        chunk_metadata=chunk_data["metadata"],
                        embedding=vector,
                    )
                    for chunk_data, vector in zip(chunks, vectors)
                ]
        except Exception as compute_exc:
            logger.error(
                "Background ingestion compute failed | operation=ingestion_compute document_id=%s error=%s",
                snapshot.document_id,
                type(compute_exc).__name__,
                exc_info=True,
            )
            _mark_document_ingestion_failed(
                snapshot=snapshot,
                error_message=_sanitize_ingestion_error_message(compute_exc),
            )
            return

        # Phase 3: Session B — Short locked finalization transaction
        try:
            finalized = _finalize_document_ingestion(
                snapshot=snapshot,
                chunk_objects=chunk_objects,
                total_pages=total_pages,
            )
        except Exception as finalize_exc:
            logger.error(
                "Background ingestion finalization failed | operation=ingestion_finalize document_id=%s error=%s",
                snapshot.document_id,
                type(finalize_exc).__name__,
                exc_info=True,
            )
            _mark_document_ingestion_failed(
                snapshot=snapshot,
                error_message=_sanitize_ingestion_error_message(finalize_exc),
            )
            return

        if finalized:
            logger.info(
                "Finished Ingestion '%s': %s chunks saved.",
                snapshot.title,
                len(chunk_objects),
            )
    finally:
        _cleanup_temp_file(temp_pdf_path)

FILE_HASH_UNIQUE_INDEX_NAME = "ix_knowledge_documents_file_hash"


def _is_file_hash_unique_violation(exc: IntegrityError) -> bool:
    orig = getattr(exc, "orig", None)
    diag = getattr(orig, "diag", None)
    constraint_name = getattr(diag, "constraint_name", None)
    return constraint_name == FILE_HASH_UNIQUE_INDEX_NAME


def _cleanup_temp_file(temp_file_path: str | None) -> None:
    if not temp_file_path:
        return
    try:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
    except Exception as exc:
        logger.warning(
            "Temp file cleanup failed | operation=cleanup_temp_file error=%s",
            type(exc).__name__,
        )


def _cleanup_storage_object(
    *,
    operation: str,
    storage_key: str,
    document_id: str | None = None,
) -> bool:
    bucket_name = settings.SUPABASE_BUCKET_NAME
    try:
        deleted = delete_file_from_supabase(storage_key)
    except Exception as exc:
        logger.error(
            "Storage cleanup failed | operation=%s document_id=%s bucket=%s storage_key=%s result=exception error=%s",
            operation,
            document_id,
            bucket_name,
            storage_key,
            type(exc).__name__,
        )
        return False

    if not deleted:
        logger.warning(
            "Storage cleanup unsuccessful | operation=%s document_id=%s bucket=%s storage_key=%s result=False",
            operation,
            document_id,
            bucket_name,
            storage_key,
        )
        return False

    return True


def _mark_document_failed_after_enqueue_error(
    *,
    document_id: str,
    error_message: str,
    operation: str = "enqueue_ingestion",
) -> None:
    status_db: Session = SessionLocal()
    try:
        status_db.query(KnowledgeDocument).filter(
            KnowledgeDocument.id == document_id
        ).update(
            {
                "status": StatusDocumentEnum.FAILED,
                "error_message": error_message,
            }
        )
        status_db.commit()
    except Exception as status_exc:
        status_db.rollback()
        logger.error(
            "Failed to mark document FAILED after enqueue error | operation=%s document_id=%s error=%s",
            operation,
            document_id,
            type(status_exc).__name__,
        )
    finally:
        status_db.close()


async def upload_document(
    file: UploadFile,
    title: str| None,
    current_user: User,
    background_tasks: BackgroundTasks,
    db: Session
):

    # 1. Validate filename, extension, size limit, PDF signature, title & safe paths
    validated = await validate_pdf_upload(file=file, title=title)
    file_bytes = validated.file_bytes
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    file_size = validated.file_size
    doc_title = validated.title

    # 2. Check existing document (overwrite) & duplicate hash
    existing_doc = db.query(KnowledgeDocument).filter(
        KnowledgeDocument.title == doc_title
    ).first()

    if existing_doc and existing_doc.status == StatusDocumentEnum.PROCESSING:
        raise AppException(
            status_code=400, 
            message=f"Tài liệu '{doc_title}' đang được xử lý, vui lòng chờ hoàn thành trước khi tải đè."
        )
    
    # Check file_hash is existing
    duplicate_doc = db.query(KnowledgeDocument).filter(
        KnowledgeDocument.file_hash == file_hash
    ).first()

    if duplicate_doc:
        raise AppException(
            status_code=400,
            message=f"Nội dung file này giống hệt tài liệu '{duplicate_doc.title} đã tồn tài trong hệ thống"
        )

    existing_doc_id = existing_doc.id if existing_doc is not None else None
    new_storage_key = validated.storage_key

    # 3. Upload new object to Supabase Storage (outside row lock; keep old object untouched)
    public_url = upload_file_to_supabase(
        file_bytes=file_bytes,
        file_name=new_storage_key,
        content_type="application/pdf"
    )

    # 4. Write temporary PDF safely; cleanup new Storage object if write fails
    temp_file_path = validated.temp_file_path
    try:
        with open(temp_file_path, "wb") as f:
            f.write(file_bytes)
    except Exception:
        _cleanup_temp_file(temp_file_path)
        _cleanup_storage_object(
            operation="cleanup_new_storage",
            storage_key=new_storage_key,
            document_id=existing_doc_id,
        )
        raise

    # 5. Short critical section: lock row (for overwrite), re-validate state, read latest old_storage_key, commit
    old_storage_key: str | None = None
    try:
        if existing_doc_id is not None:
            locked_doc = (
                db.query(KnowledgeDocument)
                .filter(KnowledgeDocument.id == existing_doc_id)
                .populate_existing()
                .with_for_update()
                .first()
            )
            if locked_doc is None:
                logger.warning(
                    "Overwrite aborted: document deleted before lock | operation=overwrite_upload document_id=%s bucket=%s storage_key=%s",
                    existing_doc_id,
                    settings.SUPABASE_BUCKET_NAME,
                    new_storage_key,
                )
                raise AppException(
                    status_code=404,
                    message="Tài liệu không tồn tại",
                )
            if locked_doc.status == StatusDocumentEnum.PROCESSING:
                logger.warning(
                    "Overwrite conflict: document is PROCESSING | operation=overwrite_upload document_id=%s bucket=%s storage_key=%s",
                    locked_doc.id,
                    settings.SUPABASE_BUCKET_NAME,
                    new_storage_key,
                )
                raise AppException(
                    status_code=409,
                    message="Tài liệu đang được xử lý, không thể ghi đè lúc này.",
                )

            old_storage_key = extract_storage_key_from_path(
                locked_doc.file_path,
                settings.SUPABASE_BUCKET_NAME,
            )
            locked_doc.file_path = public_url
            locked_doc.file_hash = file_hash
            locked_doc.file_size = file_size
            locked_doc.status = StatusDocumentEnum.PROCESSING
            locked_doc.total_pages = None
            locked_doc.error_message = None
            locked_doc.uploaded_by = current_user.id
            db.commit()
            db.refresh(locked_doc)
            target_doc = locked_doc
            logger.info(
                "Document overwrite committed | operation=overwrite_upload document_id=%s bucket=%s storage_key=%s",
                target_doc.id,
                settings.SUPABASE_BUCKET_NAME,
                new_storage_key,
            )
        else:
            new_doc = KnowledgeDocument(
                title=doc_title,
                file_path=public_url,
                uploaded_by=current_user.id,
                status=StatusDocumentEnum.PROCESSING,
                enabled=True,
                file_size=file_size,
                file_hash=file_hash
            )
            db.add(new_doc)
            db.commit()
            db.refresh(new_doc)
            target_doc = new_doc
    except AppException:
        db.rollback()
        _cleanup_storage_object(
            operation="cleanup_new_storage",
            storage_key=new_storage_key,
            document_id=existing_doc_id,
        )
        _cleanup_temp_file(temp_file_path)
        raise
    except IntegrityError as exc:
        try:
            db.rollback()
        except Exception as rollback_exc:
            logger.error(
                "DB rollback failed after IntegrityError | operation=upload_commit_rollback document_id=%s error=%s",
                existing_doc_id,
                type(rollback_exc).__name__,
            )
        _cleanup_storage_object(
            operation="cleanup_new_storage",
            storage_key=new_storage_key,
            document_id=existing_doc_id,
        )
        _cleanup_temp_file(temp_file_path)
        if _is_file_hash_unique_violation(exc):
            raise AppException(
                status_code=409,
                message="Nội dung file này đã tồn tại trong hệ thống.",
            ) from exc
        raise
    except Exception:
        db.rollback()
        _cleanup_storage_object(
            operation="cleanup_new_storage",
            storage_key=new_storage_key,
            document_id=existing_doc_id,
        )
        _cleanup_temp_file(temp_file_path)
        raise

    # 6. Delete old Storage object ONLY AFTER DB commit succeeds (using key read inside row lock)
    if existing_doc_id is not None:
        if old_storage_key and old_storage_key != new_storage_key:
            _cleanup_storage_object(
                operation="cleanup_old_storage",
                storage_key=old_storage_key,
                document_id=target_doc.id,
            )
        elif old_storage_key is None:
            logger.info(
                "Skipping old storage deletion for non-Supabase path | operation=cleanup_old_storage document_id=%s bucket=%s",
                target_doc.id,
                settings.SUPABASE_BUCKET_NAME,
            )

    # 7. Enqueue background ingestion task; mark FAILED in separate session if enqueue fails
    try:
        background_tasks.add_task(
            process_knowledge_document_ingestion,
            target_doc.id,
            temp_file_path,
        )
    except Exception as enqueue_exc:
        logger.error(
            "Background task enqueue failed | operation=enqueue_ingestion document_id=%s bucket=%s storage_key=%s error=%s",
            target_doc.id,
            settings.SUPABASE_BUCKET_NAME,
            new_storage_key,
            type(enqueue_exc).__name__,
        )
        _cleanup_temp_file(temp_file_path)
        _mark_document_failed_after_enqueue_error(
            document_id=target_doc.id,
            error_message="Không thể khởi chạy tiến trình xử lý tài liệu.",
        )
        raise

    return DocumentResponseSchema(
        id=target_doc.id,
        title=target_doc.title,
        file_name=validated.original_filename,
        file_type="PDF",
        file_size=target_doc.file_size,
        status=target_doc.status,
        enabled=target_doc.enabled,
        total_pages=None,
        total_chunks=None,
        error_message=None,
        created_at=target_doc.created_at,
        updated_at=target_doc.updated_at,
    )

def get_all_documents(
    page: int,
    page_size: int,
    search: str | None,
    status: str| None,
    sort: str | None,
    db: Session
):
    # 1. Status 4 field
    status_counts = dict(
    db.query(
        KnowledgeDocument.status, 
        func.count(KnowledgeDocument.id)
    )
    .group_by(KnowledgeDocument.status)
    .all()
    )
    completed_count = status_counts.get(StatusDocumentEnum.COMPLETED, 0)
    processing_count = status_counts.get(StatusDocumentEnum.PROCESSING, 0)
    failed_count = status_counts.get(StatusDocumentEnum.FAILED, 0)
    total_all = completed_count + processing_count + failed_count

    stats = {
        "total": total_all,
        "completed": completed_count,
        "processing": processing_count,
        "failed": failed_count
    }

    # 2. Build query list document + count the number of chunk
    query = (
        db.query(
            KnowledgeDocument,
            func.count(DocumentChunk.id).label("total_chunks")
        )
        .outerjoin(DocumentChunk, KnowledgeDocument.id == DocumentChunk.document_id)
        .group_by(KnowledgeDocument.id)
    )
    if search and search.strip():
        search_kw = f"%{search.strip()}%"
        query = query.filter(KnowledgeDocument.title.ilike(search_kw))
    if status and status.strip():
        query = query.filter(KnowledgeDocument.status == status.strip().upper())
    if sort == "oldest":
        query = query.order_by(KnowledgeDocument.created_at.asc())
    else:
        query = query.order_by(KnowledgeDocument.created_at.desc())
    # 3. Panigate for project
    paginated = paginate(query=query, page=page, page_size=page_size)

    # 4. Map items data to DocumentResponseSchema

    items = []
    for doc, total_chunks in paginated["items"]:
        file_name = doc.file_path.split("/")[-1] if doc.file_path else doc.title
        if "_" in file_name:
            file_name = file_name.split("_", 1)[-1]
        items.append(
            DocumentResponseSchema(
                id=doc.id,
                title=doc.title,
                file_name=file_name,
                file_type="PDF",
                file_size=doc.file_size,
                status=doc.status,
                enabled=doc.enabled,
                total_pages=doc.total_pages,
                total_chunks=total_chunks,
                error_message=doc.error_message,
                created_at=doc.created_at,
                updated_at=doc.updated_at,
            )
        )
    
    return DocumentListResponseSchema(
        stats=stats,
        items=items,
        total=paginated["total"],
        page=paginated["page"],
        page_size=paginated["page_size"],
        total_pages=paginated["total_pages"]
    )

def get_document_by_id(document_id: str, db: Session):
    doc = check_existing_document(document_id, db)
    total_chunks = db.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).count()
    file_name = doc.file_path.split("/")[-1] if doc.file_path else doc.title

    if "_" in file_name:
        file_name = file_name.split("_", 1)[-1]

    return DocumentResponseSchema(
        id=doc.id,
        title=doc.title,
        file_name=file_name,
        file_type="PDF",
        file_size=doc.file_size,
        status=doc.status,
        enabled=doc.enabled,
        total_pages=doc.total_pages,
        total_chunks=total_chunks,
        error_message=doc.error_message,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )

def get_document_chunks(document_id: str, page: int, page_size: int, db: Session):
    
    check_existing_document(document_id, db)
    
    query = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index.asc())
    )

    paginated = paginate(query=query, page=page, page_size=page_size)

    items = []

    for chunk in paginated["items"]:
        meta = chunk.chunk_metadata or {}
        page_num = meta.get("page") or meta.get("page_number")
        section = meta.get("section")

        items.append(
            DocumentChunkItemSchema(
                id=chunk.id,
                index=chunk.chunk_index,
                page_number=page_num,
                section=section,
                content=chunk.content,
                created_at=chunk.created_at
            )
        )

    return DocumentChunksPageSchema(
        items=items,
        total=paginated["total"],
        page=paginated["page"],
        page_size=paginated["page_size"],
        total_pages=paginated["total_pages"]
    )

def update_document_enabled(document_id: str, data: DocumentUpdateSchema, db: Session):
    doc = check_existing_document(document_id, db)

    doc.enabled = data.enabled
    db.commit()
    db.refresh(doc)

    return get_document_by_id(doc.id, db)

def delete_document(document_id: str, db: Session):
    # Stage A: Lock document row, validate state, extract latest key, delete & commit
    try:
        doc = (
            db.query(KnowledgeDocument)
            .filter(KnowledgeDocument.id == document_id)
            .with_for_update()
            .first()
        )
        if not doc:
            logger.error(f"Not found knowledge document {document_id}")
            raise AppException(status_code=404, message="Tài liệu không tồn tại")

        if doc.status == StatusDocumentEnum.PROCESSING:
            logger.warning(
                "Delete conflict: document is PROCESSING | operation=delete_document document_id=%s",
                doc.id,
            )
            raise AppException(
                status_code=409,
                message="Tài liệu đang được xử lý, không thể xóa lúc này.",
            )

        doc_id = doc.id
        storage_key = extract_storage_key_from_path(
            doc.file_path,
            settings.SUPABASE_BUCKET_NAME,
        )

        db.delete(doc)
        db.commit()
    except Exception:
        db.rollback()
        raise

    # Stage B: Delete Storage object ONLY AFTER DB commit succeeds
    if storage_key:
        _cleanup_storage_object(
            operation="cleanup_deleted_document_storage",
            storage_key=storage_key,
            document_id=doc_id,
        )
    else:
        logger.info(
            "Skipping storage deletion for non-Supabase or unrecognized path | operation=delete_document document_id=%s bucket=%s",
            doc_id,
            settings.SUPABASE_BUCKET_NAME,
        )

    return True

def _restore_status_after_reprocess_prep_error(
    *,
    document_id: str,
    previous_status: str,
    previous_error_message: str | None,
    operation: str = "reprocess_status_restore",
) -> None:
    """
    Safely restore previous status in an independent session if download or
    temp-file creation fails after claiming PROCESSING. Only restores when the
    document still exists and is still PROCESSING. Never masks the original error.
    """
    restore_db: Session = SessionLocal()
    try:
        locked_doc = (
            restore_db.query(KnowledgeDocument)
            .filter(KnowledgeDocument.id == document_id)
            .with_for_update()
            .first()
        )
        if locked_doc is None:
            logger.warning(
                "Skipping reprocess status restore: document no longer exists | operation=%s document_id=%s",
                operation,
                document_id,
            )
            restore_db.rollback()
            return

        if locked_doc.status != StatusDocumentEnum.PROCESSING:
            logger.warning(
                "Skipping reprocess status restore: status already changed | operation=%s document_id=%s current_status=%s",
                operation,
                document_id,
                locked_doc.status,
            )
            restore_db.rollback()
            return

        locked_doc.status = previous_status
        locked_doc.error_message = previous_error_message
        restore_db.commit()
    except Exception as restore_exc:
        try:
            restore_db.rollback()
        except Exception:
            pass
        logger.error(
            "Failed to restore document status after reprocess error | operation=%s document_id=%s error=%s",
            operation,
            document_id,
            type(restore_exc).__name__,
        )
    finally:
        restore_db.close()


def reprocess_document(document_id: str, background_tasks: BackgroundTasks, db: Session):
    # Stage A: Atomic claim with row lock — commit PROCESSING before any Supabase download
    try:
        doc = (
            db.query(KnowledgeDocument)
            .filter(KnowledgeDocument.id == document_id)
            .with_for_update()
            .first()
        )
        if not doc:
            logger.error(f"Not found knowledge document {document_id}")
            raise AppException(status_code=404, message="Tài liệu không tồn tại")

        if doc.status == StatusDocumentEnum.PROCESSING:
            logger.warning(
                "Reprocess conflict: document is already PROCESSING | operation=reprocess_claim document_id=%s",
                doc.id,
            )
            raise AppException(
                status_code=409,
                message="Tài liệu đang được xử lý, vui lòng thử lại sau.",
            )

        storage_key = extract_storage_key_from_path(
            doc.file_path,
            settings.SUPABASE_BUCKET_NAME,
        )
        if not storage_key:
            logger.warning(
                "Reprocess rejected: non-Supabase or invalid storage path | operation=reprocess_download document_id=%s bucket=%s",
                doc.id,
                settings.SUPABASE_BUCKET_NAME,
            )
            raise AppException(
                status_code=400,
                message="Không thể chạy lại tài liệu do đường dẫn lưu trữ không hợp lệ.",
            )

        previous_status = doc.status
        previous_error_message = doc.error_message
        claimed_doc_id = doc.id

        doc.status = StatusDocumentEnum.PROCESSING
        doc.error_message = None
        db.commit()
        db.refresh(doc)
    except Exception:
        db.rollback()
        raise

    # Stage B: Download PDF & write safe temporary file (outside row lock)
    try:
        file_bytes = download_file_from_supabase(storage_key)
    except Exception as dl_exc:
        logger.error(
            "Reprocess storage download failed | operation=reprocess_download document_id=%s bucket=%s storage_key=%s error=%s",
            claimed_doc_id,
            settings.SUPABASE_BUCKET_NAME,
            storage_key,
            type(dl_exc).__name__,
        )
        _restore_status_after_reprocess_prep_error(
            document_id=claimed_doc_id,
            previous_status=previous_status,
            previous_error_message=previous_error_message,
            operation="reprocess_status_restore",
        )
        raise

    temp_file_path = generate_safe_temp_path()
    try:
        with open(temp_file_path, "wb") as f:
            f.write(file_bytes)
    except Exception as write_exc:
        logger.error(
            "Reprocess temp file write failed | operation=reprocess_temp_file document_id=%s bucket=%s storage_key=%s error=%s",
            claimed_doc_id,
            settings.SUPABASE_BUCKET_NAME,
            storage_key,
            type(write_exc).__name__,
        )
        _cleanup_temp_file(temp_file_path)
        _restore_status_after_reprocess_prep_error(
            document_id=claimed_doc_id,
            previous_status=previous_status,
            previous_error_message=previous_error_message,
            operation="reprocess_status_restore",
        )
        raise

    # Stage C: Enqueue BackgroundTask; mark FAILED in separate session on enqueue failure
    try:
        background_tasks.add_task(
            process_knowledge_document_ingestion,
            claimed_doc_id,
            temp_file_path,
        )
    except Exception as enqueue_exc:
        logger.error(
            "Reprocess background task enqueue failed | operation=reprocess_enqueue document_id=%s bucket=%s storage_key=%s error=%s",
            claimed_doc_id,
            settings.SUPABASE_BUCKET_NAME,
            storage_key,
            type(enqueue_exc).__name__,
        )
        _cleanup_temp_file(temp_file_path)
        _mark_document_failed_after_enqueue_error(
            document_id=claimed_doc_id,
            error_message="Không thể khởi chạy tiến trình xử lý lại tài liệu.",
            operation="reprocess_status_update",
        )
        raise

    return get_document_by_id(claimed_doc_id, db)


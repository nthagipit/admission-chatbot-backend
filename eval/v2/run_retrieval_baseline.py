from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any

# Ensure project root is importable when executed as a standalone script
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from sqlalchemy.orm import Session

from app.enums.status_document_enum import StatusDocumentEnum
from app.models.document_chunk_model import DocumentChunk
from app.models.knowledge_document_model import KnowledgeDocument
from app.rag.v2.config import EmbeddingConfig, RetrievalConfig
from app.rag.v2.embedding import V2EmbeddingService
from app.rag.v2.retrieval import V2VectorRetriever
from app.rag.v2.schemas.retrieval_schema import RetrievalChunk

logger = logging.getLogger(__name__)

DEFAULT_DATASET_PATH = Path("eval/v2/dataset_v2.json")
DEFAULT_DOCUMENT_ID = "7327c32d-e085-4382-bdaf-7d7ccdadb8ca"
DEFAULT_TOP_K = 10
DEFAULT_PIPELINE_VERSION = "v2"
DEFAULT_INTER_QUERY_DELAY = 0.65
DEFAULT_OUTPUT_DIR = Path("eval/v2/runs")
SCHEMA_VERSION = "v2.eval.raw_retrieval.1"

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(postgresql(?:\+\w+)?://)([^@\s]+)(@)"), r"\1***\3"),
    (re.compile(r"AIza[0-9A-Za-z\-_]{20,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)(api[_-]?key|password|passwd|secret|token)\s*[:=]\s*[^\s,;'\"]+"), r"\1=[REDACTED]"),
)


def sanitize_error_message(message: str, *, max_length: int = 400) -> str:
    """Loại bỏ credentials/secrets khỏi thông báo lỗi trước khi log hoặc lưu JSON."""
    cleaned = str(message)
    for pattern, replacement in _SECRET_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_length:
        return cleaned[: max_length - 3] + "..."
    return cleaned


def load_and_validate_dataset(
    dataset_path: str | Path,
    *,
    expected_count: int = 100,
) -> list[dict[str, Any]]:
    """Đọc và kiểm tra tính toàn vẹn của dataset JSON (read-only, không sửa file gốc)."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    questions = raw.get("questions") if isinstance(raw, dict) else None
    if not isinstance(questions, list):
        raise ValueError("Dataset JSON must contain a 'questions' list.")

    if len(questions) != expected_count:
        raise ValueError(
            f"Expected exactly {expected_count} questions, found {len(questions)}."
        )

    seen_ids: set[str] = set()
    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(questions):
        if not isinstance(item, dict):
            raise ValueError(f"Question at index {idx} must be a JSON object.")

        qid = item.get("question_id")
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"Question at index {idx} has empty question_id.")
        if qid in seen_ids:
            raise ValueError(f"Duplicate question_id in dataset: {qid!r}")
        seen_ids.add(qid)

        qtext = item.get("question")
        if not isinstance(qtext, str) or not qtext.strip():
            raise ValueError(f"Question {qid!r} has empty question text.")

        validated.append(
            {
                "question_id": qid,
                "question": qtext,
                "category": item.get("category", ""),
                "answerability": item.get("answerability", ""),
            }
        )

    return validated


def preflight_check_v2_document(
    session_factory: Callable[[], Session],
    *,
    document_id: str,
    pipeline_version: str = DEFAULT_PIPELINE_VERSION,
) -> dict[str, Any]:
    """
    Kiểm tra điều kiện DB trước khi gọi Gemini:
    - document_id tồn tại
    - status == COMPLETED
    - enabled is True
    - có ít nhất 1 chunk với metadata->>'pipeline_version' == pipeline_version
    """
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be a non-empty string.")

    db = session_factory()
    try:
        doc = (
            db.query(KnowledgeDocument)
            .filter(KnowledgeDocument.id == document_id)
            .one_or_none()
        )
        if doc is None:
            raise RuntimeError(f"Pre-flight failed: KnowledgeDocument {document_id!r} not found.")
        if doc.status != StatusDocumentEnum.COMPLETED:
            raise RuntimeError(
                f"Pre-flight failed: document {document_id!r} status is {doc.status!r}, expected 'COMPLETED'."
            )
        if doc.enabled is not True:
            raise RuntimeError(
                f"Pre-flight failed: document {document_id!r} is disabled (enabled={doc.enabled!r})."
            )

        v2_chunk_count = (
            db.query(DocumentChunk)
            .filter(DocumentChunk.document_id == document_id)
            .filter(DocumentChunk.chunk_metadata["pipeline_version"].astext == pipeline_version)
            .count()
        )
        if v2_chunk_count < 1:
            raise RuntimeError(
                f"Pre-flight failed: document {document_id!r} has 0 chunks with "
                f"pipeline_version={pipeline_version!r}."
            )

        return {
            "document_id": str(doc.id),
            "title": doc.title,
            "status": doc.status,
            "enabled": bool(doc.enabled),
            "v2_chunk_count": int(v2_chunk_count),
            "pipeline_version": pipeline_version,
        }
    finally:
        db.close()


def _serialize_chunk(chunk: RetrievalChunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "chunk_index": chunk.chunk_index,
        "rank": chunk.rank,
        "similarity": chunk.similarity,
        "content": chunk.content,
        "page_number": chunk.page_number,
        "source_pages": list(chunk.source_pages),
        "section": chunk.section,
        "content_type": chunk.content_type,
        "metadata": dict(chunk.metadata),
    }


def atomic_write_json(payload: dict[str, Any], output_path: str | Path) -> Path:
    """Ghi UTF-8 JSON an toàn theo kiểu atomic (.tmp -> os.replace)."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(serialized)
        os.replace(tmp_path, target)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise

    return target


def run_retrieval_baseline(
    *,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    document_id: str = DEFAULT_DOCUMENT_ID,
    output_path: str | Path | None = None,
    top_k: int = DEFAULT_TOP_K,
    inter_query_delay: float = DEFAULT_INTER_QUERY_DELAY,
    expected_question_count: int = 100,
    session_factory: Callable[[], Session] | None = None,
    retriever: V2VectorRetriever | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, Any], Path]:
    """Chạy V2 Vector Retrieval Baseline tuần tự cho toàn bộ câu hỏi và lưu raw JSON."""
    questions = load_and_validate_dataset(
        dataset_path,
        expected_count=expected_question_count,
    )

    if session_factory is None:
        from app.db.base import SessionLocal

        session_factory = SessionLocal

    # Pre-flight DB check trước khi khởi tạo/gọi Gemini API
    preflight_info = preflight_check_v2_document(
        session_factory,
        document_id=document_id,
        pipeline_version=DEFAULT_PIPELINE_VERSION,
    )
    logger.info(
        "Pre-flight OK | document_id=%s | status=%s | enabled=%s | v2_chunks=%d",
        preflight_info["document_id"],
        preflight_info["status"],
        preflight_info["enabled"],
        preflight_info["v2_chunk_count"],
    )

    embedding_config = EmbeddingConfig(
        model="models/gemini-embedding-001",
        dimensions=768,
        task_type="RETRIEVAL_DOCUMENT",
        normalize=True,
    )
    retrieval_config = RetrievalConfig(
        top_k=top_k,
        min_similarity=None,
        pipeline_version=DEFAULT_PIPELINE_VERSION,
    )

    if retriever is None:
        embedding_service = V2EmbeddingService(config=embedding_config)
        retriever = V2VectorRetriever(
            embedding_service=embedding_service,
            config=retrieval_config,
        )

    now_utc = datetime.now(timezone.utc)
    run_id = f"baseline_{now_utc.strftime('%Y%m%d_%H%M%S')}"
    resolved_output = (
        Path(output_path)
        if output_path is not None
        else DEFAULT_OUTPUT_DIR / f"{run_id}_raw_retrievals.json"
    )

    results: list[dict[str, Any]] = []
    succeeded = 0
    failed = 0
    started_monotonic = time.perf_counter()

    total_q = len(questions)
    for idx, item in enumerate(questions, start=1):
        qid = item["question_id"]
        qtext = item["question"]
        q_start = time.perf_counter()

        db = session_factory()
        try:
            ret_result = retriever.retrieve(
                db,
                query=qtext,
                top_k=top_k,
                document_id=document_id,
                min_similarity=None,
            )
            latency_ms = (time.perf_counter() - q_start) * 1000.0
            serialized_chunks = [_serialize_chunk(c) for c in ret_result.chunks]
            results.append(
                {
                    "question_id": qid,
                    "question": qtext,
                    "category": item["category"],
                    "answerability": item["answerability"],
                    "query": ret_result.query,
                    "document_id": document_id,
                    "top_k": top_k,
                    "status": "ok",
                    "error": None,
                    "total_candidates": ret_result.total_candidates,
                    "latency_ms": latency_ms,
                    "retrieved_chunks": serialized_chunks,
                }
            )
            succeeded += 1
            top1_sim = serialized_chunks[0]["similarity"] if serialized_chunks else None
            logger.info(
                "[%d/%d] %s | status=ok | chunks=%d | top1_sim=%s | %.1fms",
                idx,
                total_q,
                qid,
                len(serialized_chunks),
                f"{top1_sim:.4f}" if top1_sim is not None else "None",
                latency_ms,
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - q_start) * 1000.0
            safe_err = f"{type(exc).__name__}: {sanitize_error_message(str(exc))}"
            results.append(
                {
                    "question_id": qid,
                    "question": qtext,
                    "category": item["category"],
                    "answerability": item["answerability"],
                    "query": qtext,
                    "document_id": document_id,
                    "top_k": top_k,
                    "status": "error",
                    "error": safe_err,
                    "total_candidates": 0,
                    "latency_ms": latency_ms,
                    "retrieved_chunks": [],
                }
            )
            failed += 1
            logger.error(
                "[%d/%d] %s | status=error | %s | %.1fms",
                idx,
                total_q,
                qid,
                safe_err,
                latency_ms,
            )
        finally:
            db.close()

        if inter_query_delay > 0 and idx < total_q:
            sleep_fn(inter_query_delay)

    total_duration = time.perf_counter() - started_monotonic
    avg_latency_ms = (
        sum(r["latency_ms"] for r in results) / len(results) if results else 0.0
    )
    avg_chunks = (
        sum(len(r["retrieved_chunks"]) for r in results) / len(results) if results else 0.0
    )

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "created_at_utc": now_utc.isoformat(),
        "dataset_path": str(Path(dataset_path).as_posix()),
        "document_id": document_id,
        "config": {
            "embedding_model": embedding_config.model,
            "query_task_type": "RETRIEVAL_QUERY",
            "dimensions": embedding_config.dimensions,
            "normalize": embedding_config.normalize,
            "top_k": top_k,
            "min_similarity": None,
            "pipeline_version": DEFAULT_PIPELINE_VERSION,
            "inter_query_delay": inter_query_delay,
        },
        "execution_summary": {
            "total_questions": total_q,
            "succeeded": succeeded,
            "failed": failed,
            "duration_seconds": total_duration,
            "avg_latency_ms": avg_latency_ms,
            "avg_chunks_per_question": avg_chunks,
        },
        "results": results,
    }

    written_path = atomic_write_json(payload, resolved_output)
    logger.info(
        "Completed V2 retrieval baseline | succeeded=%d | failed=%d | duration=%.2fs | output=%s",
        succeeded,
        failed,
        total_duration,
        written_path.as_posix(),
    )
    return payload, written_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run RAG V2 Vector Retrieval Baseline on evaluation dataset."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--document-id", type=str, default=DEFAULT_DOCUMENT_ID)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--inter-query-delay", type=float, default=DEFAULT_INTER_QUERY_DELAY)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = _build_arg_parser().parse_args()
    payload, out_path = run_retrieval_baseline(
        dataset_path=args.dataset,
        document_id=args.document_id,
        output_path=args.output,
        top_k=args.top_k,
        inter_query_delay=args.inter_query_delay,
    )
    summary = payload["execution_summary"]
    print(
        f"DONE | succeeded={summary['succeeded']} | failed={summary['failed']} "
        f"| duration={summary['duration_seconds']:.2f}s "
        f"| avg_latency_ms={summary['avg_latency_ms']:.1f} "
        f"| avg_chunks={summary['avg_chunks_per_question']:.2f} "
        f"| output={out_path.as_posix()}"
    )


if __name__ == "__main__":
    main()

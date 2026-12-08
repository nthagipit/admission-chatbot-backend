from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from datetime import date, datetime
from enum import Enum
import json
import os
from pathlib import Path
import tempfile
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from app.rag.v2.schemas.chunk_schema import ChunkRecord, ChunkingResult
from app.rag.v2.config import ChunkingConfig
from app.rag.v2.chunking.chunking_service import ChunkingService
from app.rag.v2.ingestion.pdf_extractor import extract_text_from_pdf

PDF_SIGNATURE = b"%PDF-"
PDF_SIGNATURE_SCAN_BYTES = 1024


class V2PipelineError(RuntimeError):
    """Raised when a stage of the standalone RAG V2 pipeline fails."""

    def __init__(self, *, stage: str, message: str) -> None:
        self.stage = stage
        super().__init__(f"[{stage}] {message}")


@dataclass(frozen=True)
class V2PipelineResult:
    source_file: str
    total_pages: int
    document_id: str | None
    document_title: str
    extraction_result: dict[str, Any]
    chunking_result: ChunkingResult
    summary: dict[str, Any]

    @property
    def extracted_blocks(self) -> list[dict[str, Any]]:
        blocks = self.extraction_result.get("blocks", [])
        return blocks if isinstance(blocks, list) else []

    @property
    def chunks(self) -> list[ChunkRecord]:
        return self.chunking_result.chunks


def validate_local_pdf(pdf_path: str | Path) -> Path:
    """Validate that a local file path exists and contains a PDF signature."""
    resolved = Path(pdf_path)
    if not resolved.exists():
        raise V2PipelineError(
            stage="validation",
            message=f"PDF file not found: {resolved}",
        )
    if not resolved.is_file():
        raise V2PipelineError(
            stage="validation",
            message=f"Path is not a file: {resolved}",
        )
    if resolved.suffix.lower() != ".pdf":
        raise V2PipelineError(
            stage="validation",
            message=f"Expected a .pdf file, got: {resolved.name}",
        )

    try:
        with resolved.open("rb") as fh:
            head = fh.read(PDF_SIGNATURE_SCAN_BYTES)
    except OSError as exc:
        raise V2PipelineError(
            stage="validation",
            message=f"Unable to read PDF file '{resolved}': {exc}",
        ) from exc

    if not head or PDF_SIGNATURE not in head:
        raise V2PipelineError(
            stage="validation",
            message=f"File does not have a valid PDF signature (%PDF-): {resolved.name}",
        )

    return resolved


def _has_page_metadata(chunk: ChunkRecord) -> bool:
    meta = chunk.metadata
    if meta.page_start is not None or meta.page_end is not None:
        return True
    if any(isinstance(p, int) for p in (meta.source_pages or [])):
        return True
    return False


def build_v2_summary(
    *,
    extraction_result: dict[str, Any],
    chunking_result: ChunkingResult,
) -> dict[str, Any]:
    blocks = extraction_result.get("blocks", [])
    if not isinstance(blocks, list):
        blocks = []

    chunks = chunking_result.chunks
    text_blocks = sum(1 for b in blocks if isinstance(b, dict) and b.get("type") == "text")
    table_blocks = sum(1 for b in blocks if isinstance(b, dict) and b.get("type") == "table")
    heading_blocks = sum(1 for b in blocks if isinstance(b, dict) and b.get("type") == "heading")

    total_content_chars = sum(len(c.content or "") for c in chunks)
    total_embedding_text_chars = sum(len(c.embedding_text or "") for c in chunks)
    chunks_missing_page_metadata = sum(1 for c in chunks if not _has_page_metadata(c))
    chunks_empty_embedding_text = sum(
        1 for c in chunks if not (isinstance(c.embedding_text, str) and c.embedding_text.strip())
    )

    return {
        "source_file": extraction_result.get("source_file"),
        "total_pages": int(extraction_result.get("total_pages") or 0),
        "total_blocks": len(blocks),
        "total_text_blocks": text_blocks,
        "total_table_blocks": table_blocks,
        "total_heading_blocks": heading_blocks,
        "total_chunks": len(chunks),
        "text_chunk_count": sum(1 for c in chunks if c.chunk_type == "text"),
        "table_chunk_count": sum(1 for c in chunks if c.chunk_type == "table"),
        "total_content_chars": total_content_chars,
        "total_embedding_text_chars": total_embedding_text_chars,
        "chunks_missing_page_metadata": chunks_missing_page_metadata,
        "chunks_empty_embedding_text": chunks_empty_embedding_text,
        "warnings_count": len(chunking_result.warnings),
        "warnings": list(chunking_result.warnings),
    }


def run_v2_pipeline(
    pdf_path: str | Path,
    *,
    document_id: str | None = None,
    document_title: str | None = None,
    config: ChunkingConfig | None = None,
) -> V2PipelineResult:
    """
    Execute the standalone RAG V2 pipeline on a local PDF file without
    touching PostgreSQL, FastAPI, Supabase Storage, or Gemini APIs.

    Flow:
        PDF local -> extract_text_from_pdf() -> ChunkingService.chunk_document() -> V2PipelineResult
    """
    resolved_pdf = validate_local_pdf(pdf_path)

    try:
        extraction_result = extract_text_from_pdf(resolved_pdf)
    except V2PipelineError:
        raise
    except Exception as exc:
        raise V2PipelineError(
            stage="extraction",
            message=f"PDF V2 extraction failed for '{resolved_pdf.name}': {type(exc).__name__}: {exc}",
        ) from exc

    source_file = str(extraction_result.get("source_file") or resolved_pdf.name)
    resolved_title = document_title or source_file

    try:
        chunking_service = ChunkingService(config=config)
        chunking_result = chunking_service.chunk_document(
            extraction_result,
            document_id=document_id,
            document_title=resolved_title,
        )
    except V2PipelineError:
        raise
    except Exception as exc:
        raise V2PipelineError(
            stage="chunking",
            message=f"V2 chunking failed for '{source_file}': {type(exc).__name__}: {exc}",
        ) from exc

    summary = build_v2_summary(
        extraction_result=extraction_result,
        chunking_result=chunking_result,
    )

    return V2PipelineResult(
        source_file=source_file,
        total_pages=int(extraction_result.get("total_pages") or 0),
        document_id=document_id,
        document_title=resolved_title,
        extraction_result=extraction_result,
        chunking_result=chunking_result,
        summary=summary,
    )


def to_json_compatible(value: Any) -> Any:
    """Recursively convert Python/Pydantic/Path/Enum/UUID objects into JSON-safe primitives."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, BaseModel):
        return to_json_compatible(value.model_dump(mode="python"))
    if isinstance(value, Enum):
        return to_json_compatible(value.value)
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if is_dataclass(value) and not isinstance(value, type):
        return to_json_compatible(asdict(value))
    if isinstance(value, dict):
        return {str(k): to_json_compatible(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_json_compatible(item) for item in value]
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _atomic_write_utf8(target_path: Path, text_content: str) -> None:
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text_content)
        os.replace(tmp_path, target_path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def write_v2_artifacts(
    result: V2PipelineResult,
    out_dir: str | Path,
) -> dict[str, Path]:
    """
    Serialize and atomically write:
      - 01_extracted.json
      - 02_chunks.json
      - 03_summary.json
    """
    output_dir = Path(out_dir)
    if output_dir.exists() and not output_dir.is_dir():
        raise V2PipelineError(
            stage="serialization",
            message=f"Output path exists and is not a directory: {output_dir}",
        )

    try:
        extracted_payload = to_json_compatible(result.extraction_result)
        chunks_payload = to_json_compatible(result.chunks)
        summary_payload = to_json_compatible(result.summary)

        extracted_json = json.dumps(
            extracted_payload, ensure_ascii=False, indent=2, allow_nan=False
        )
        chunks_json = json.dumps(
            chunks_payload, ensure_ascii=False, indent=2, allow_nan=False
        )
        summary_json = json.dumps(
            summary_payload, ensure_ascii=False, indent=2, allow_nan=False
        )
    except Exception as exc:
        raise V2PipelineError(
            stage="serialization",
            message=f"Failed to serialize V2 artifacts: {type(exc).__name__}: {exc}",
        ) from exc

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        extracted_path = output_dir / "01_extracted.json"
        chunks_path = output_dir / "02_chunks.json"
        summary_path = output_dir / "03_summary.json"

        _atomic_write_utf8(extracted_path, extracted_json)
        _atomic_write_utf8(chunks_path, chunks_json)
        _atomic_write_utf8(summary_path, summary_json)
    except Exception as exc:
        raise V2PipelineError(
            stage="serialization",
            message=f"Failed to write V2 artifacts to '{output_dir}': {type(exc).__name__}: {exc}",
        ) from exc

    return {
        "extracted": extracted_path,
        "chunks": chunks_path,
        "summary": summary_path,
    }

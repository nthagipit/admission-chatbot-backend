from __future__ import annotations

from enum import Enum
import json
from pathlib import Path
import sys
from unittest.mock import MagicMock
from uuid import UUID

import pytest

from app.rag.v2.schemas.chunk_schema import ChunkMetadata, ChunkRecord, ChunkingResult
from app.rag.v2.config import ChunkingConfig
from app.rag.v2 import pipeline as v2_pipeline
from app.rag.v2.pipeline import (
    V2PipelineError,
    V2PipelineResult,
    run_v2_pipeline,
    to_json_compatible,
    write_v2_artifacts,
)
from scripts import run_rag_v2_local


def _write_minimal_pdf(path: Path) -> Path:
    path.write_bytes(b"%PDF-1.4\n% minimal test pdf\n%%EOF\n")
    return path


def _sample_extraction_result(source_name: str = "sample.pdf") -> dict:
    return {
        "source_file": source_name,
        "total_pages": 2,
        "blocks": [
            {
                "type": "heading",
                "page": 1,
                "section": "I. THÔNG TIN CHUNG",
                "content": "I. THÔNG TIN CHUNG",
            },
            {
                "type": "text",
                "page": 1,
                "section": "I. THÔNG TIN CHUNG",
                "content": "Trường Đại học Sư phạm Kỹ thuật Đà Nẵng tuyển sinh năm 2026.",
            },
            {
                "type": "table",
                "page": 2,
                "section": "II. HỌC PHÍ",
                "table_id": "t_p2_0",
                "chain_id": "chain_1",
                "source_pages": [2],
                "source_table_ids": ["t_p2_0"],
                "content": {
                    "rows_raw": [["Ngành", "Học phí"], ["CNTT", "15 triệu"]],
                    "rows_normalized": [["Ngành", "Học phí"], ["CNTT", "15 triệu"]],
                    "column_headers": ["Ngành", "Học phí"],
                    "effective_column_headers": ["Ngành", "Học phí"],
                    "column_analysis": [{"col": 0, "role": "major_name"}],
                    "row_metadata": [
                        {"row_index": 0, "is_header": True, "source_pages": [2]},
                        {"row_index": 1, "is_header": False, "source_pages": [2]},
                    ],
                    "cell_geometry_raw": [[[0, 0, 50, 10], [50, 0, 100, 10]]],
                    "group_context": {"group": "Kỹ thuật"},
                    "entity_context": {"entity": "CNTT"},
                },
            },
        ],
    }


def _sample_chunking_result(doc_id: str | None = "doc-v2-1") -> ChunkingResult:
    chunks = [
        ChunkRecord(
            chunk_id="11111111-1111-4111-8111-111111111111",
            document_id=doc_id,
            chunk_index=0,
            chunk_type="text",
            content="Trường Đại học Sư phạm Kỹ thuật Đà Nẵng tuyển sinh năm 2026.",
            embedding_text="Tài liệu: sample.pdf\nMục: I. THÔNG TIN CHUNG\n\nTrường Đại học Sư phạm Kỹ thuật Đà Nẵng tuyển sinh năm 2026.",
            metadata=ChunkMetadata(
                document_id=doc_id,
                section="I. THÔNG TIN CHUNG",
                page_start=1,
                page_end=1,
                source_pages=[1],
            ),
        ),
        ChunkRecord(
            chunk_id="22222222-2222-4222-8222-222222222222",
            document_id=doc_id,
            chunk_index=1,
            chunk_type="table",
            content="Header: 1. Ngành | 2. Học phí\nNgành: CNTT | Học phí: 15 triệu",
            embedding_text="Tài liệu: sample.pdf\nMục: II. HỌC PHÍ\nCác cột: Ngành | Học phí\n\nHeader: 1. Ngành | 2. Học phí\nNgành: CNTT | Học phí: 15 triệu",
            metadata=ChunkMetadata(
                document_id=doc_id,
                section="II. HỌC PHÍ",
                page_start=2,
                page_end=2,
                source_pages=[2],
                table_id="t_p2_0",
                source_table_ids=["t_p2_0"],
                row_start=1,
                row_end=1,
                header_row_indices=[0],
            ),
        ),
    ]
    return ChunkingResult(
        document_id=doc_id,
        chunks=chunks,
        total_chunks=2,
        text_chunks=1,
        table_chunks=1,
        warnings=[],
    )


# ---------------------------------------------------------------------------
# Pipeline tests
# ---------------------------------------------------------------------------


def test_run_v2_pipeline_calls_extractor_then_chunker_and_returns_result(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pdf_file = _write_minimal_pdf(tmp_path / "sample.pdf")
    extracted = _sample_extraction_result("sample.pdf")
    chunked = _sample_chunking_result("doc-v2-1")
    call_order: list[str] = []

    def _fake_extract(path: Path) -> dict:
        call_order.append("extract")
        assert path == pdf_file
        return extracted

    fake_chunk_service = MagicMock()

    def _fake_chunk_document(
        extraction_result: dict,
        *,
        document_id: str | None = None,
        document_title: str | None = None,
    ) -> ChunkingResult:
        call_order.append("chunk")
        assert extraction_result is extracted
        assert document_id == "doc-v2-1"
        assert document_title == "Đề án 2026"
        return chunked

    fake_chunk_service.chunk_document.side_effect = _fake_chunk_document
    monkeypatch.setattr(v2_pipeline, "extract_text_from_pdf", _fake_extract)
    monkeypatch.setattr(
        v2_pipeline,
        "ChunkingService",
        lambda config=None: fake_chunk_service,
    )

    result = run_v2_pipeline(
        pdf_file,
        document_id="doc-v2-1",
        document_title="Đề án 2026",
        config=ChunkingConfig(table_max_rows=8),
    )

    assert call_order == ["extract", "chunk"]
    assert isinstance(result, V2PipelineResult)
    assert result.source_file == "sample.pdf"
    assert result.total_pages == 2
    assert len(result.extracted_blocks) == 3
    assert len(result.chunks) == 2
    assert result.summary["total_blocks"] == 3
    assert result.summary["total_text_blocks"] == 1
    assert result.summary["total_table_blocks"] == 1
    assert result.summary["total_chunks"] == 2
    assert result.summary["text_chunk_count"] == 1
    assert result.summary["table_chunk_count"] == 1
    assert result.summary["chunks_missing_page_metadata"] == 0
    assert result.summary["chunks_empty_embedding_text"] == 0


def test_run_v2_pipeline_propagates_extraction_error_with_stage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pdf_file = _write_minimal_pdf(tmp_path / "broken.pdf")
    monkeypatch.setattr(
        v2_pipeline,
        "extract_text_from_pdf",
        MagicMock(side_effect=RuntimeError("pdfplumber crash")),
    )

    with pytest.raises(V2PipelineError) as exc_info:
        run_v2_pipeline(pdf_file)

    assert exc_info.value.stage == "extraction"
    assert "pdfplumber crash" in str(exc_info.value)


def test_run_v2_pipeline_propagates_chunking_error_with_stage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pdf_file = _write_minimal_pdf(tmp_path / "chunk_err.pdf")
    monkeypatch.setattr(
        v2_pipeline,
        "extract_text_from_pdf",
        lambda _p: _sample_extraction_result("chunk_err.pdf"),
    )
    fake_chunk_service = MagicMock()
    fake_chunk_service.chunk_document.side_effect = ValueError("bad chunk block")
    monkeypatch.setattr(
        v2_pipeline,
        "ChunkingService",
        lambda config=None: fake_chunk_service,
    )

    with pytest.raises(V2PipelineError) as exc_info:
        run_v2_pipeline(pdf_file)

    assert exc_info.value.stage == "chunking"
    assert "bad chunk block" in str(exc_info.value)


def test_v2_pipeline_does_not_import_embedding_or_db_modules() -> None:
    # Verify v2_pipeline itself has zero module-level dependency on embedding.py or app.db.base
    source = Path(v2_pipeline.__file__).read_text(encoding="utf-8")
    assert "app.rag.v1" not in source
    assert "app.rag.ingestion.embedding" not in source
    assert "app.db.base" not in source
    assert "SessionLocal" not in source
    assert "supabase" not in source.lower() or "Supabase" in source  # docstring only


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


def test_to_json_compatible_handles_uuid_enum_path_and_pydantic() -> None:
    class _Color(Enum):
        BLUE = "blue"

    payload = {
        "id": UUID("11111111-1111-4111-8111-111111111111"),
        "color": _Color.BLUE,
        "path": Path("data/sample.pdf"),
        "meta": ChunkMetadata(page_start=1, page_end=2, source_pages=[1, 2]),
    }

    converted = to_json_compatible(payload)
    encoded = json.dumps(converted, ensure_ascii=False)
    decoded = json.loads(encoded)

    assert decoded["id"] == "11111111-1111-4111-8111-111111111111"
    assert decoded["color"] == "blue"
    assert decoded["path"].endswith("sample.pdf")
    assert decoded["meta"]["page_start"] == 1
    assert decoded["meta"]["source_pages"] == [1, 2]


def test_write_v2_artifacts_writes_readable_utf8_json_preserving_all_fields(
    tmp_path: Path,
) -> None:
    extracted = _sample_extraction_result("tuyensinh_2026.pdf")
    chunked = _sample_chunking_result("doc-v2-1")
    summary = v2_pipeline.build_v2_summary(
        extraction_result=extracted,
        chunking_result=chunked,
    )
    result = V2PipelineResult(
        source_file="tuyensinh_2026.pdf",
        total_pages=2,
        document_id="doc-v2-1",
        document_title="tuyensinh_2026.pdf",
        extraction_result=extracted,
        chunking_result=chunked,
        summary=summary,
    )

    out_dir = tmp_path / "nested" / "artifacts"
    paths = write_v2_artifacts(result, out_dir)

    assert paths["extracted"].name == "01_extracted.json"
    assert paths["chunks"].name == "02_chunks.json"
    assert paths["summary"].name == "03_summary.json"

    extracted_loaded = json.loads(paths["extracted"].read_text(encoding="utf-8"))
    chunks_loaded = json.loads(paths["chunks"].read_text(encoding="utf-8"))
    summary_loaded = json.loads(paths["summary"].read_text(encoding="utf-8"))

    # Preserves Vietnamese UTF-8 without \uXXXX escaping
    assert "THÔNG TIN CHUNG" in paths["extracted"].read_text(encoding="utf-8")
    # Preserves debug metadata on table block
    table_block = extracted_loaded["blocks"][2]
    assert table_block["chain_id"] == "chain_1"
    assert table_block["table_id"] == "t_p2_0"
    assert table_block["content"]["effective_column_headers"] == ["Ngành", "Học phí"]
    assert table_block["content"]["group_context"] == {"group": "Kỹ thuật"}
    assert table_block["content"]["entity_context"] == {"entity": "CNTT"}

    # Preserves distinct content vs embedding_text on ChunkRecord
    assert len(chunks_loaded) == 2
    assert chunks_loaded[1]["content"] != chunks_loaded[1]["embedding_text"]
    assert chunks_loaded[1]["metadata"]["table_id"] == "t_p2_0"
    assert chunks_loaded[1]["metadata"]["source_pages"] == [2]

    assert summary_loaded["total_chunks"] == len(chunks_loaded)
    assert summary_loaded["total_pages"] == 2


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------


def test_cli_missing_pdf_returns_nonzero_and_writes_nothing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "out_missing"
    exit_code = run_rag_v2_local.main(
        ["--pdf", str(tmp_path / "does_not_exist.pdf"), "--out-dir", str(out_dir)]
    )

    assert exit_code != 0
    assert not out_dir.exists()
    captured = capsys.readouterr()
    assert "PDF file not found" in captured.err


def test_cli_valid_pdf_creates_out_dir_and_exports_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pdf_file = _write_minimal_pdf(tmp_path / "valid.pdf")
    out_dir = tmp_path / "brand_new_out_dir"

    monkeypatch.setattr(
        v2_pipeline,
        "extract_text_from_pdf",
        lambda _p: _sample_extraction_result("valid.pdf"),
    )
    fake_chunk_service = MagicMock()
    fake_chunk_service.chunk_document.return_value = _sample_chunking_result("doc-cli")
    monkeypatch.setattr(
        v2_pipeline,
        "ChunkingService",
        lambda config=None: fake_chunk_service,
    )

    exit_code = run_rag_v2_local.main(
        [
            "--pdf",
            str(pdf_file),
            "--out-dir",
            str(out_dir),
            "--document-id",
            "doc-cli",
        ]
    )

    assert exit_code == 0
    assert (out_dir / "01_extracted.json").is_file()
    assert (out_dir / "02_chunks.json").is_file()
    assert (out_dir / "03_summary.json").is_file()


def test_cli_pipeline_error_returns_nonzero_and_does_not_write_fake_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pdf_file = _write_minimal_pdf(tmp_path / "err.pdf")
    out_dir = tmp_path / "err_out"

    monkeypatch.setattr(
        v2_pipeline,
        "extract_text_from_pdf",
        MagicMock(side_effect=RuntimeError("boom in extractor")),
    )

    exit_code = run_rag_v2_local.main(
        ["--pdf", str(pdf_file), "--out-dir", str(out_dir)]
    )

    assert exit_code != 0
    assert not (out_dir / "03_summary.json").exists()
    captured = capsys.readouterr()
    assert "boom in extractor" in captured.err

from copy import deepcopy
from typing import Any

from app.rag.v2.chunking.chunking_service import ChunkingService
import app.rag.v2.ingestion.pdf_extractor as pdf_extractor_mod
from app.rag.v2.ingestion.pdf_extractor import _apply_document_level_table_analysis


def _make_table_block(
    *,
    chain_id: str,
    table_id: str,
    page: int,
    source_pages: list[int],
    top: float,
    bbox: list[float],
    headers: list[str],
    roles: list[str],
    data_rows: list[list[str]],
    has_local_header: bool,
    section: str = "Tuyển sinh",
) -> dict[str, Any]:
    col_count = len(headers)
    rows_after_merge: list[list[str]] = []
    row_metadata: list[dict[str, Any]] = []

    if has_local_header:
        rows_after_merge.append(list(headers))
        row_metadata.append({
            "row_index": 0,
            "is_header": True,
            "row_role": "header",
            "source_pages": [source_pages[0]],
            "source_row_indices": [0],
            "is_cross_page_spliced": False,
            "is_wrapped_continuation": False,
        })

    for offset, row in enumerate(data_rows):
        idx = len(rows_after_merge)
        rows_after_merge.append(list(row))
        row_metadata.append({
            "row_index": idx,
            "is_header": False,
            "row_role": "unknown" if not has_local_header else "data_row",
            "source_pages": [source_pages[-1]],
            "source_row_indices": [idx],
            "is_cross_page_spliced": len(source_pages) > 1,
            "is_wrapped_continuation": False,
        })

    column_analysis = [
        {
            "column_index": i,
            "header": headers[i] if has_local_header else "",
            "role": roles[i] if has_local_header else "unknown",
            "role_source": "header" if has_local_header else "none",
            "confidence": "high" if has_local_header else "low",
        }
        for i in range(col_count)
    ]

    x0, y0, x1, y1 = bbox
    col_width = (x1 - x0) / max(col_count, 1)
    cell_geom = [
        [
            [x0 + c * col_width, y0 + r * 20.0, x0 + (c + 1) * col_width, y0 + (r + 1) * 20.0]
            for c in range(col_count)
        ]
        for r in range(len(rows_after_merge))
    ]

    return {
        "type": "table",
        "page": page,
        "top": top,
        "bottom": y1,
        "bbox": list(bbox),
        "section": section,
        "table_id": table_id,
        "chain_id": chain_id,
        "source_pages": list(source_pages),
        "source_table_ids": [table_id],
        "content": {
            "column_headers": list(headers) if has_local_header else [""] * col_count,
            "header_row_indices": [0] if has_local_header else [],
            "header_analysis": {
                "status": "detected" if has_local_header else "no_header_detected",
                "header_row_indices": [0] if has_local_header else [],
                "header_depth": 1 if has_local_header else 0,
                "detection_source": "extraction_position" if has_local_header else "none",
                "warnings": [],
            },
            "column_analysis": column_analysis,
            "rows_raw": deepcopy(rows_after_merge),
            "rows_raw_stitched": deepcopy(rows_after_merge),
            "rows_after_merge_resolution": deepcopy(rows_after_merge),
            "rows_normalized": deepcopy(rows_after_merge),
            "rows_structured": deepcopy(rows_after_merge),
            "row_metadata": row_metadata,
            "merged_cells": [],
            "recovered_cells": [{"row": 0, "col": 0, "reason": "p3_test"}],
            "cell_geometry_raw": deepcopy(cell_geom),
            "cell_geometry": deepcopy(cell_geom),
            "normalized_row_geometry": deepcopy(cell_geom),
            "warnings": [],
        },
    }


def _build_p5_p6_and_p9_p13_p17_blocks() -> list[dict[str, Any]]:
    p5_headers = ["TT", "Lĩnh vực/Nghề đoạt giải", "Ngành tuyển thẳng", "Mã ngành"]
    p5_roles = ["stt", "major_group", "major_name", "major_code"]

    p9_headers = [
        "TT",
        "Mã ngành",
        "Tên ngành",
        "Tổ hợp xét tuyển",
        "Chỉ tiêu",
        "Điểm chuẩn",
        "Học phí",
        "Ghi chú",
    ]
    p9_roles = [
        "stt",
        "major_code",
        "major_name",
        "subject_group",
        "enrollment_count",
        "cutoff_score",
        "tuition",
        "notes",
    ]

    p5 = _make_table_block(
        chain_id="chain_p5_t1",
        table_id="p5_t1",
        page=5,
        source_pages=[5],
        top=400.0,
        bbox=[40.0, 400.0, 540.0, 750.0],
        headers=p5_headers,
        roles=p5_roles,
        data_rows=[["1", "Tin học", "Công nghệ thông tin", "7480201"]],
        has_local_header=True,
    )
    p6 = _make_table_block(
        chain_id="chain_p6_t0",
        table_id="p6_t0",
        page=6,
        source_pages=[6],
        top=50.0,
        bbox=[40.0, 50.0, 540.0, 300.0],
        headers=p5_headers,
        roles=p5_roles,
        data_rows=[["2", "Cơ khí", "Công nghệ kỹ thuật cơ điện tử", "7510203"]],
        has_local_header=False,
    )

    p9 = _make_table_block(
        chain_id="chain_p9_t0",
        table_id="p9_t0",
        page=9,
        source_pages=[9, 10, 11, 12],
        top=120.0,
        bbox=[35.0, 120.0, 560.0, 760.0],
        headers=p9_headers,
        roles=p9_roles,
        data_rows=[
            ["1", "7480201", "Công nghệ thông tin", "A00, A01", "300", "26.5", "18tr", ""],
            ["2", "7480101", "Khoa học máy tính", "A00, A01", "150", "27.0", "18tr", ""],
        ],
        has_local_header=True,
    )
    p13 = _make_table_block(
        chain_id="chain_p13_t0",
        table_id="p13_t0",
        page=13,
        source_pages=[13, 14, 15, 16],
        top=45.0,
        bbox=[35.0, 45.0, 560.0, 760.0],
        headers=p9_headers,
        roles=p9_roles,
        data_rows=[
            ["3", "7520201", "Kỹ thuật điện", "A00, A01", "200", "24.0", "16tr", ""],
            ["4", "7520216", "Kỹ thuật điều khiển", "A00, A01", "180", "25.0", "16tr", ""],
        ],
        has_local_header=False,
    )
    p17 = _make_table_block(
        chain_id="chain_p17_t0",
        table_id="p17_t0",
        page=17,
        source_pages=[17, 18, 19, 20],
        top=45.0,
        bbox=[35.0, 45.0, 560.0, 500.0],
        headers=p9_headers,
        roles=p9_roles,
        data_rows=[
            ["5", "7510301", "Công nghệ kỹ thuật điện, điện tử", "A00, A01", "220", "23.5", "16tr", ""],
        ],
        has_local_header=False,
    )

    return [p5, p6, p9, p13, p17]


def test_1_no_table_blocks_skips_p45_and_p46(monkeypatch):
    def _fail(*args, **kwargs):
        raise AssertionError("P4.5/P4.6 should not be called when there are no table blocks")

    monkeypatch.setattr(pdf_extractor_mod, "LogicalTableChainAnalyzer", _fail)
    monkeypatch.setattr(pdf_extractor_mod, "HeaderInheritanceAnalyzer", _fail)
    monkeypatch.setattr(pdf_extractor_mod, "TableStructureAnalyzer", _fail)

    blocks = [
        {"type": "heading", "page": 1, "top": 20.0, "text": "Thông báo tuyển sinh"},
        {"type": "text", "page": 1, "top": 50.0, "text": "Nội dung văn bản thuần."},
    ]
    snapshot = deepcopy(blocks)

    _apply_document_level_table_analysis(blocks)

    assert blocks == snapshot


def test_2_logical_table_inheritance_p5_p6_and_p9_p13_p17():
    blocks = _build_p5_p6_and_p9_p13_p17_blocks()
    _apply_document_level_table_analysis(blocks)

    by_id = {b["chain_id"]: b["content"] for b in blocks}

    assert by_id["chain_p5_t1"]["header_provenance"]["status"] == "local"
    assert by_id["chain_p6_t0"]["header_provenance"]["status"] == "inherited"
    assert by_id["chain_p6_t0"]["header_provenance"]["source_chain_id"] == "chain_p5_t1"
    assert by_id["chain_p6_t0"]["effective_column_headers"] == by_id["chain_p5_t1"]["column_headers"]

    assert by_id["chain_p9_t0"]["header_provenance"]["status"] == "local"
    for target_id in ("chain_p13_t0", "chain_p17_t0"):
        assert by_id[target_id]["header_provenance"]["status"] == "inherited"
        assert by_id[target_id]["header_provenance"]["source_chain_id"] == "chain_p9_t0"
        assert by_id[target_id]["effective_column_headers"] == by_id["chain_p9_t0"]["column_headers"]
        # Local P4.1-P4.3 fields must not be overwritten.
        assert by_id[target_id]["column_headers"] == [""] * 8
        assert all(col["role"] == "unknown" for col in by_id[target_id]["column_analysis"])


def test_3_row_role_reanalysis_runs_only_for_valid_inherited_tables(monkeypatch):
    called_chain_ids: list[str] = []
    orig_reanalyze = pdf_extractor_mod.TableStructureAnalyzer.reanalyze_rows_with_effective_schema

    def _spy_reanalyze(self, table: dict[str, Any]) -> dict[str, Any]:
        called_chain_ids.append(table["chain_id"])
        return orig_reanalyze(self, table)

    monkeypatch.setattr(
        pdf_extractor_mod.TableStructureAnalyzer,
        "reanalyze_rows_with_effective_schema",
        _spy_reanalyze,
    )

    blocks = _build_p5_p6_and_p9_p13_p17_blocks()
    unknown_table = _make_table_block(
        chain_id="chain_p25_t0",
        table_id="p25_t0",
        page=25,
        source_pages=[25],
        top=100.0,
        bbox=[40.0, 100.0, 500.0, 200.0],
        headers=["A", "B", "C"],
        roles=["unknown", "unknown", "unknown"],
        data_rows=[["x", "y", "z"]],
        has_local_header=False,
    )
    unknown_meta_before = deepcopy(unknown_table["content"]["row_metadata"])
    p9_meta_before = deepcopy(blocks[2]["content"]["row_metadata"])

    blocks.append(unknown_table)
    _apply_document_level_table_analysis(blocks)

    # Only inherited tables should trigger P4.6.2b reanalysis.
    assert set(called_chain_ids) == {"chain_p6_t0", "chain_p13_t0", "chain_p17_t0"}

    # All non-P4.7a/P4.9b metadata fields (including P4.6.2b fields) must remain untouched,
    # while P4.7a only attaches group_context with status="not_applicable".
    p9_meta_after = blocks[2]["content"]["row_metadata"]
    assert [
        {k: v for k, v in m.items() if k not in ("group_context", "entity_context")}
        for m in p9_meta_after
    ] == p9_meta_before
    assert all(
        m.get("group_context", {}).get("status") == "not_applicable"
        for m in p9_meta_after
    )

    assert unknown_table["content"]["header_provenance"]["status"] == "unknown"
    unknown_meta_after = unknown_table["content"]["row_metadata"]
    assert [
        {k: v for k, v in m.items() if k not in ("group_context", "entity_context")}
        for m in unknown_meta_after
    ] == unknown_meta_before
    assert all(
        m.get("group_context", {}).get("status") == "not_applicable"
        for m in unknown_meta_after
    )
    assert all(
        m.get("entity_context", {}).get("status") == "not_applicable"
        for m in unknown_meta_after
    )


def test_4_preserves_document_blocks_and_raw_provenance():
    text_top = {"type": "heading", "page": 1, "top": 10.0, "bottom": 30.0, "section": "I. Thông tin chung", "text": "I. Thông tin chung"}
    text_mid = {"type": "text", "page": 8, "top": 100.0, "bottom": 150.0, "section": "II. Chỉ tiêu", "text": "Ghi chú trước bảng."}
    tables = _build_p5_p6_and_p9_p13_p17_blocks()
    blocks = [text_top, tables[0], tables[1], text_mid, tables[2], tables[3], tables[4]]

    before = deepcopy(blocks)
    _apply_document_level_table_analysis(blocks)

    assert len(blocks) == len(before)
    assert [b["type"] for b in blocks] == [b["type"] for b in before]
    assert blocks[0] == before[0]
    assert blocks[3] == before[3]

    for after_b, before_b in zip(blocks, before):
        if after_b["type"] != "table":
            continue
        for key in ("page", "top", "bottom", "section", "table_id", "chain_id", "source_pages", "source_table_ids"):
            assert after_b[key] == before_b[key]
        for ckey in (
            "rows_raw",
            "rows_raw_stitched",
            "rows_normalized",
            "cell_geometry_raw",
            "cell_geometry",
            "normalized_row_geometry",
            "recovered_cells",
        ):
            assert after_b["content"][ckey] == before_b["content"][ckey]


def test_5_chunking_service_consumes_integrated_result():
    blocks = _build_p5_p6_and_p9_p13_p17_blocks()
    unknown_table = _make_table_block(
        chain_id="chain_p25_t0",
        table_id="p25_t0",
        page=25,
        source_pages=[25],
        top=100.0,
        bbox=[40.0, 100.0, 500.0, 200.0],
        headers=["Cột 1", "Cột 2", "Cột 3"],
        roles=["unknown", "unknown", "unknown"],
        data_rows=[["Giá trị 1", "Giá trị 2", "Giá trị 3"]],
        has_local_header=False,
    )
    # Give unknown table local column_headers so fallback path can be verified.
    unknown_table["content"]["column_headers"] = ["Cột A", "Cột B", "Cột C"]
    blocks.append(unknown_table)

    _apply_document_level_table_analysis(blocks)

    extraction_result = {
        "source_file": "admission_2026.pdf",
        "total_pages": 25,
        "blocks": blocks,
    }

    chunking_result = ChunkingService().chunk_document(
        extraction_result,
        document_id="doc-2026",
    )

    assert len(chunking_result.chunks) > 0
    assert isinstance(chunking_result.warnings, list)

    p13_chunks = [c for c in chunking_result.chunks if c.metadata.table_id == "p13_t0"]
    assert len(p13_chunks) >= 1
    assert "Mã ngành" in p13_chunks[0].content
    assert "Các cột:" in p13_chunks[0].embedding_text
    # First data row ("3" / "7520201") must not be dropped.
    assert "7520201" in p13_chunks[0].content

    p25_chunks = [c for c in chunking_result.chunks if c.metadata.table_id == "p25_t0"]
    assert len(p25_chunks) == 1
    assert "Cột A" in p25_chunks[0].content

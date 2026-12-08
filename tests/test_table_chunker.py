from copy import deepcopy

from app.rag.v2.config import ChunkingConfig
from app.rag.v2.chunking.context_builder import ContextBuilder
from app.rag.v2.chunking.table_chunker import TableChunker


def _make_chunker() -> TableChunker:
    return TableChunker(
        config=ChunkingConfig(table_max_rows=12, table_max_chars=2500),
        context_builder=ContextBuilder(),
    )


def test_1_local_headers_uses_effective_column_headers():
    table = {
        "table_id": "p5_t1",
        "page": 5,
        "section": "2.1. Xét tuyển thẳng",
        "content": {
            "rows_normalized": [
                ["TT", "Ngành tuyển thẳng", "Mã ngành"],
                ["1", "Công nghệ thông tin", "7480201"],
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [5]},
                {"row_index": 1, "is_header": False, "source_pages": [5]},
            ],
            "header_row_indices": [0],
            "column_headers": ["TT", "Ngành tuyển thẳng", "Mã ngành"],
            "effective_column_headers": ["TT", "Ngành tuyển thẳng", "Mã ngành"],
            "header_provenance": {"status": "local", "source_chain_id": "chain_p5_t1"},
        },
    }
    chunks = _make_chunker().chunk_table(table, document_id="doc1", document_title="Đề án 2026")
    assert len(chunks) == 1
    assert "Header: 1. TT | 2. Ngành tuyển thẳng | 3. Mã ngành" in chunks[0].content
    assert "TT: 1 | Ngành tuyển thẳng: Công nghệ thông tin | Mã ngành: 7480201" in chunks[0].content


def test_2_inherited_headers_applied_to_content_and_embedding_text():
    table = {
        "table_id": "p6_t0",
        "page": 6,
        "section": "2.1. Xét tuyển thẳng",
        "content": {
            "rows_normalized": [
                ["2", "Công nghệ kỹ thuật cơ điện tử", "7510203"],
                ["3", "Công nghệ kỹ thuật xây dựng", "7510103"],
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": False, "source_pages": [6]},
                {"row_index": 1, "is_header": False, "source_pages": [6]},
            ],
            "header_row_indices": [],
            "column_headers": ["", "", ""],
            "effective_column_headers": ["TT", "Ngành tuyển thẳng", "Mã ngành"],
            "header_provenance": {
                "status": "inherited",
                "logical_table_id": "logical_table_001",
                "source_chain_id": "chain_p5_t1",
                "source_header_row_indices": [0],
            },
        },
    }
    chunks = _make_chunker().chunk_table(table, document_id="doc1", document_title="Đề án 2026")
    assert len(chunks) == 1
    c = chunks[0]
    assert "Header: 1. TT | 2. Ngành tuyển thẳng | 3. Mã ngành" in c.content
    assert "TT: 2 | Ngành tuyển thẳng: Công nghệ kỹ thuật cơ điện tử | Mã ngành: 7510203" in c.content
    assert "Các cột: TT | Ngành tuyển thẳng | Mã ngành" in c.embedding_text


def test_3_unknown_status_falls_back_to_local_headers():
    table = {
        "table_id": "t_unknown",
        "page": 1,
        "content": {
            "rows_normalized": [
                ["TT", "Ngành"],
                ["1", "CNTT"],
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [1]},
                {"row_index": 1, "is_header": False, "source_pages": [1]},
            ],
            "header_row_indices": [0],
            "column_headers": ["TT", "Ngành"],
            "effective_column_headers": ["SAI_1", "SAI_2"],
            "header_provenance": {"status": "unknown", "source_chain_id": None},
        },
    }
    chunks = _make_chunker().chunk_table(table, document_id="doc1", document_title="Doc")
    assert "Header: 1. TT | 2. Ngành" in chunks[0].content
    assert "SAI_1" not in chunks[0].content


def test_4_legacy_table_without_p46_fields_preserves_old_behavior():
    table = {
        "table_id": "t_legacy",
        "page": 1,
        "content": {
            "rows_normalized": [
                ["STT", "Học phí"],
                ["1", "1.790.000"],
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [1]},
                {"row_index": 1, "is_header": False, "source_pages": [1]},
            ],
            "header_row_indices": [0],
            "column_headers": ["STT", "Học phí"],
        },
    }
    chunks = _make_chunker().chunk_table(table, document_id="doc1", document_title="Doc")
    assert "STT: 1 | Học phí: 1.790.000" in chunks[0].content


def test_5_inherited_headers_do_not_drop_first_data_row():
    table = {
        "table_id": "p13_t0",
        "page": 13,
        "content": {
            "rows_normalized": [
                ["10", "7510206", "Công nghệ kỹ thuật nhiệt"],
                ["11", "7510301", "Công nghệ kỹ thuật điện"],
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": False, "source_pages": [13]},
                {"row_index": 1, "is_header": False, "source_pages": [13]},
            ],
            "header_row_indices": [],
            "column_headers": ["", "", ""],
            "effective_column_headers": ["TT", "Mã ngành", "Tên ngành"],
            "header_provenance": {
                "status": "inherited",
                "source_chain_id": "chain_p9_t0",
                "source_header_row_indices": [0, 1],
            },
        },
    }
    chunks = _make_chunker().chunk_table(table, document_id="doc1", document_title="Doc")
    assert chunks[0].metadata.row_start == 0
    assert "TT: 10 | Mã ngành: 7510206 | Tên ngành: Công nghệ kỹ thuật nhiệt" in chunks[0].content


def test_6_local_header_indices_remain_authoritative():
    table = {
        "table_id": "t_local_hdr_idx",
        "page": 2,
        "content": {
            "rows_normalized": [
                ["TT", "Ngành"],
                ["1", "CNTT"],
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [2]},
                {"row_index": 1, "is_header": False, "source_pages": [2]},
            ],
            "header_row_indices": [0],
            "column_headers": ["TT", "Ngành"],
            "effective_column_headers": ["TT", "Ngành"],
            "header_provenance": {"status": "inherited", "source_chain_id": "chain_p1_t0"},
        },
    }
    chunks = _make_chunker().chunk_table(table, document_id="doc1", document_title="Doc")
    assert chunks[0].metadata.row_start == 1
    assert "TT: 1 | Ngành: CNTT" in chunks[0].content
    assert "TT: TT" not in chunks[0].content


def test_7_invalid_effective_headers_fall_back_to_local_or_row_headers():
    base_rows = [["STT", "Ngành"], ["1", "CNTT"]]
    base_meta = [
        {"row_index": 0, "is_header": True, "source_pages": [1]},
        {"row_index": 1, "is_header": False, "source_pages": [1]},
    ]

    # Wrong type (non-string item)
    t_bad_type = {
        "table_id": "t_bad1",
        "page": 1,
        "content": {
            "rows_normalized": deepcopy(base_rows),
            "row_metadata": deepcopy(base_meta),
            "header_row_indices": [0],
            "column_headers": ["STT", "Ngành"],
            "effective_column_headers": ["STT", 123],
            "header_provenance": {"status": "inherited", "source_chain_id": "c0"},
        },
    }
    assert "Header: 1. STT | 2. Ngành" in _make_chunker().chunk_table(t_bad_type, document_id="d", document_title="D")[0].content

    # Empty list -> falls back to row headers when local column_headers also empty
    t_empty = {
        "table_id": "t_bad2",
        "page": 1,
        "content": {
            "rows_normalized": deepcopy(base_rows),
            "row_metadata": deepcopy(base_meta),
            "header_row_indices": [0],
            "column_headers": [],
            "effective_column_headers": [],
            "header_provenance": {"status": "inherited", "source_chain_id": "c0"},
        },
    }
    assert "Header: 1. STT | 2. Ngành" in _make_chunker().chunk_table(t_empty, document_id="d", document_title="D")[0].content

    # Column count mismatch
    t_mismatch = {
        "table_id": "t_bad3",
        "page": 1,
        "content": {
            "rows_normalized": deepcopy(base_rows),
            "row_metadata": deepcopy(base_meta),
            "header_row_indices": [0],
            "column_headers": ["STT", "Ngành"],
            "effective_column_headers": ["Chỉ 1 cột"],
            "header_provenance": {"status": "inherited", "source_chain_id": "c0"},
        },
    }
    assert "Header: 1. STT | 2. Ngành" in _make_chunker().chunk_table(t_mismatch, document_id="d", document_title="D")[0].content


def test_8_source_data_not_mutated_by_chunk_table():
    table = {
        "table_id": "p6_t0",
        "page": 6,
        "content": {
            "rows_normalized": [["2", "Kỹ thuật cơ điện tử", "7510203"]],
            "rows_structured": [["2", "Kỹ thuật cơ điện tử", "7510203"]],
            "row_metadata": [{"row_index": 0, "is_header": False, "source_pages": [6]}],
            "header_row_indices": [],
            "column_headers": ["", "", ""],
            "effective_column_headers": ["TT", "Ngành", "Mã ngành"],
            "header_provenance": {"status": "inherited", "source_chain_id": "chain_p5_t1"},
        },
    }
    before = deepcopy(table["content"])
    _make_chunker().chunk_table(table, document_id="doc1", document_title="Doc")
    assert table["content"] == before


# ---------------- P4.7b: GroupContext integration tests ----------------


def _make_p47b_table(
    *,
    row: list[str],
    group_context: dict | None,
    column_analysis: list[dict] | None = None,
    headers: list[str] | None = None,
) -> dict:
    if headers is None:
        headers = [
            "TT",
            "Lĩnh vực thi khoa học kỹ thuật",
            "Ngành được xét tuyển thẳng",
            "Mã ngành",
        ]
    if column_analysis is None:
        column_analysis = [
            {"column_index": 0, "header": headers[0], "role": "stt"},
            {"column_index": 1, "header": headers[1], "role": "major_group"},
            {"column_index": 2, "header": headers[2], "role": "unknown"},
            {"column_index": 3, "header": headers[3], "role": "major_code"},
        ]
    meta_row: dict = {"row_index": 1, "is_header": False, "source_pages": [25]}
    if group_context is not None:
        meta_row["group_context"] = deepcopy(group_context)

    rows = [list(headers), list(row)]
    return {
        "table_id": "p24_t1",
        "chain_id": "chain_p24_t1",
        "page": 24,
        "section": "5.2. Điểm cộng",
        "content": {
            "rows_after_merge_resolution": deepcopy(rows),
            "rows_normalized": deepcopy(rows),
            "rows_structured": deepcopy(rows),
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [24]},
                meta_row,
            ],
            "header_row_indices": [0],
            "column_headers": list(headers),
            "effective_column_headers": list(headers),
            "header_provenance": {"status": "local", "source_chain_id": "chain_p24_t1"},
            "column_analysis": deepcopy(column_analysis),
        },
    }


def test_9_p47b_inherited_group_context_rendered_in_chunk_and_embedding():
    table = _make_p47b_table(
        row=["", "", "Sư phạm Kỹ thuật công nghiệp (chuyên ngành Công nghệ thông tin)", "7140214"],
        group_context={
            "status": "inherited",
            "stt": "3",
            "major_group": "Phần mềm hệ thống",
            "confidence": "high",
        },
    )
    chunks = _make_chunker().chunk_table(table, document_id="doc2026", document_title="Đề án 2026")
    assert len(chunks) == 1
    assert "TT: 3" in chunks[0].content
    assert "Lĩnh vực thi khoa học kỹ thuật: Phần mềm hệ thống" in chunks[0].content
    assert "Ngành được xét tuyển thẳng: Sư phạm Kỹ thuật công nghiệp (chuyên ngành Công nghệ thông tin)" in chunks[0].content
    assert "Mã ngành: 7140214" in chunks[0].content
    assert "TT: 3" in chunks[0].embedding_text
    assert "Lĩnh vực thi khoa học kỹ thuật: Phần mềm hệ thống" in chunks[0].embedding_text


def test_10_p47b_original_cell_values_take_precedence_over_inherited_context():
    table = _make_p47b_table(
        row=["9", "Nhóm gốc", "Ngành X", "7480201"],
        group_context={
            "status": "inherited",
            "stt": "3",
            "major_group": "Phần mềm hệ thống",
            "confidence": "high",
        },
    )
    chunks = _make_chunker().chunk_table(table, document_id="doc2026", document_title="Đề án 2026")
    assert "TT: 9" in chunks[0].content
    assert "Lĩnh vực thi khoa học kỹ thuật: Nhóm gốc" in chunks[0].content
    assert "Phần mềm hệ thống" not in chunks[0].content


def test_11_p47b_without_group_context_preserves_previous_behavior():
    table = _make_p47b_table(
        row=["", "", "Sư phạm Kỹ thuật công nghiệp", "7140214"],
        group_context=None,
    )
    chunks = _make_chunker().chunk_table(table, document_id="doc2026", document_title="Đề án 2026")
    assert len(chunks) == 1
    assert "TT:" not in chunks[0].content
    assert "Lĩnh vực thi khoa học kỹ thuật:" not in chunks[0].content
    assert "Mã ngành: 7140214" in chunks[0].content


def test_12_p47b_non_inherited_statuses_are_ignored():
    for status in ("direct", "unknown", "ambiguous", "not_applicable"):
        table = _make_p47b_table(
            row=["", "", "Sư phạm Kỹ thuật công nghiệp", "7140214"],
            group_context={
                "status": status,
                "stt": "3",
                "major_group": "Phần mềm hệ thống",
                "confidence": "high",
            },
        )
        chunks = _make_chunker().chunk_table(table, document_id="doc2026", document_title="Đề án 2026")
        assert "TT: 3" not in chunks[0].content, f"status={status} should not inject stt"
        assert "Phần mềm hệ thống" not in chunks[0].content, f"status={status} should not inject major_group"


def test_13_p47b_schema_mapping_works_with_non_default_column_positions():
    # Put major_group at col 2 and stt at col 3 (not 0 and 1).
    headers = ["Mã ngành", "Tên ngành", "Lĩnh vực", "STT"]
    schema = [
        {"column_index": 0, "header": "Mã ngành", "role": "major_code"},
        {"column_index": 1, "header": "Tên ngành", "role": "major_name"},
        {"column_index": 2, "header": "Lĩnh vực", "role": "major_group"},
        {"column_index": 3, "header": "STT", "role": "stt"},
    ]
    table = _make_p47b_table(
        row=["7140214", "Sư phạm Kỹ thuật công nghiệp", "", ""],
        group_context={
            "status": "inherited",
            "stt": "3",
            "major_group": "Phần mềm hệ thống",
            "confidence": "high",
        },
        column_analysis=schema,
        headers=headers,
    )
    chunks = _make_chunker().chunk_table(table, document_id="doc2026", document_title="Đề án 2026")
    assert "STT: 3" in chunks[0].content
    assert "Lĩnh vực: Phần mềm hệ thống" in chunks[0].content
    assert "Mã ngành: 7140214" in chunks[0].content


def test_14_p47b_does_not_mutate_source_rows_or_metadata():
    table = _make_p47b_table(
        row=["", "", "Sư phạm Kỹ thuật công nghiệp", "7140214"],
        group_context={
            "status": "inherited",
            "stt": "3",
            "major_group": "Phần mềm hệ thống",
            "confidence": "high",
        },
    )
    before_norm = deepcopy(table["content"]["rows_normalized"])
    before_struct = deepcopy(table["content"]["rows_structured"])
    before_meta = deepcopy(table["content"]["row_metadata"])
    before_after_merge = deepcopy(table["content"]["rows_after_merge_resolution"])

    _make_chunker().chunk_table(table, document_id="doc2026", document_title="Đề án 2026")

    assert table["content"]["rows_normalized"] == before_norm
    assert table["content"]["rows_structured"] == before_struct
    assert table["content"]["row_metadata"] == before_meta
    assert table["content"]["rows_after_merge_resolution"] == before_after_merge


def test_15_p47b_real_chain_p24_t1_row_7140214():
    import json
    from pathlib import Path

    json_path = Path("extraction_results/admission_2026_extracted.json")
    if json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        table = next(
            b for b in data.get("blocks", [])
            if b.get("type") == "table" and b.get("chain_id") == "chain_p24_t1"
        )
    else:
        table = _make_p47b_table(
            row=["", "", "Sư phạm Kỹ thuật công nghiệp\n(chuyên ngành Công nghệ thông tin)", "7140214"],
            group_context={
                "status": "inherited",
                "stt": "3",
                "major_group": "Phần mềm hệ thống",
                "confidence": "high",
            },
        )

    chunker = _make_chunker()
    chunks = chunker.chunk_table(table, document_id="doc2026", document_title="Đề án 2026")
    target_chunks = [c for c in chunks if "7140214" in c.content]
    assert len(target_chunks) == 1

    # Verify the rendered row for 7140214 directly (cell values/headers may contain newlines).
    content_dict = table["content"]
    rows = content_dict.get("rows_normalized") or content_dict.get("rows_structured") or []
    meta_rows = content_dict.get("row_metadata") or []
    row_idx = next(i for i, r in enumerate(rows) if any("7140214" in str(cell) for cell in r))
    headers = chunker._resolve_headers(
        content_dict,
        rows,
        set(content_dict.get("header_row_indices") or []),
    )
    role_cols = chunker._resolve_group_context_columns(content_dict, max(len(r) for r in rows))
    rendered_row = chunker._row_text(
        headers,
        chunker._get_render_row(rows[row_idx], meta_rows[row_idx], role_cols),
    )

    assert "TT: 3" in rendered_row
    assert "Phần mềm hệ thống" in rendered_row
    assert "Sư phạm Kỹ thuật công nghiệp" in rendered_row
    assert "chuyên ngành Công nghệ thông tin" in rendered_row
    assert "Mã ngành: 7140214" in rendered_row
    assert rendered_row in target_chunks[0].content
    assert rendered_row in target_chunks[0].embedding_text


# ---------------- P4.9c: EntityContext rendering tests ----------------


def _make_p49c_table(
    *,
    row: list[str],
    entity_context: dict | None,
    group_context: dict | None = None,
) -> dict:
    headers = [
        "TT",
        "Mã xét tuyển",
        "Tên CTĐT xét tuyển",
        "Mã ngành",
        "Tên ngành",
        "Phương thức",
        "Chỉ tiêu",
        "Điểm chuẩn",
        "Ghi chú",
    ]
    meta_row: dict = {"row_index": 1, "is_header": False, "source_pages": [34]}
    if entity_context is not None:
        meta_row["entity_context"] = deepcopy(entity_context)
    if group_context is not None:
        meta_row["group_context"] = deepcopy(group_context)

    rows = [list(headers), list(row)]
    return {
        "table_id": "p31_t0",
        "chain_id": "chain_p31_t0",
        "page": 31,
        "section": "11. Thông tin về tuyển sinh của 02 năm gần nhất",
        "content": {
            "rows_after_merge_resolution": deepcopy(rows),
            "rows_normalized": deepcopy(rows),
            "rows_structured": deepcopy(rows),
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [31]},
                meta_row,
            ],
            "header_row_indices": [0],
            "column_headers": list(headers),
            "effective_column_headers": list(headers),
            "header_provenance": {"status": "local", "source_chain_id": "chain_p31_t0"},
            "column_analysis": [
                {"column_index": 0, "header": headers[0], "role": "stt"},
                {"column_index": 1, "header": headers[1], "role": "admission_code"},
                {"column_index": 2, "header": headers[2], "role": "major_name"},
                {"column_index": 3, "header": headers[3], "role": "major_code"},
                {"column_index": 4, "header": headers[4], "role": "major_name"},
                {"column_index": 5, "header": headers[5], "role": "admission_method"},
                {"column_index": 6, "header": headers[6], "role": "quota"},
                {"column_index": 7, "header": headers[7], "role": "admission_score"},
                {"column_index": 8, "header": headers[8], "role": "note"},
            ],
        },
    }


def test_16_p49c_inherited_entity_context_fills_identity_and_two_major_names():
    table = _make_p49c_table(
        row=["", "", "", "", "", "402 - ĐGNL", "", "16.11", ""],
        entity_context={
            "status": "inherited",
            "column_values": {
                "0": "3.",
                "1": "7510103A",
                "2": "Tên xét tuyển A",
                "3": "7510103",
                "4": "Công nghệ kỹ thuật xây dựng",
            },
        },
    )
    chunks = _make_chunker().chunk_table(table, document_id="doc2026", document_title="Đề án 2026")
    assert len(chunks) == 1
    c = chunks[0]
    assert "TT: 3." in c.content
    assert "Mã xét tuyển: 7510103A" in c.content
    assert "Tên CTĐT xét tuyển: Tên xét tuyển A" in c.content
    assert "Mã ngành: 7510103" in c.content
    assert "Tên ngành: Công nghệ kỹ thuật xây dựng" in c.content
    assert "Phương thức: 402 - ĐGNL" in c.content
    assert "Điểm chuẩn: 16.11" in c.content
    # Non-identity empty columns (Chỉ tiêu, Ghi chú) must stay absent.
    assert "Chỉ tiêu:" not in c.content
    assert "Ghi chú:" not in c.content
    assert c.content in c.embedding_text


def test_17_p49c_original_cell_values_not_overwritten_by_entity_context():
    table = _make_p49c_table(
        row=["9.", "7510999", "", "7510999", "", "200 - Học bạ", "50", "24.0", ""],
        entity_context={
            "status": "inherited",
            "column_values": {
                "0": "3.",
                "1": "7510103",
                "2": "Tên xét tuyển cũ",
                "3": "7510103",
                "4": "Tên ngành cũ",
            },
        },
    )
    chunks = _make_chunker().chunk_table(table, document_id="doc2026", document_title="Đề án 2026")
    assert "TT: 9." in chunks[0].content
    assert "Mã xét tuyển: 7510999" in chunks[0].content
    assert "Mã ngành: 7510999" in chunks[0].content
    assert "TT: 3." not in chunks[0].content
    assert "7510103" not in chunks[0].content
    # Empty col 2 and col 4 can still be filled from inherited entity_context.
    assert "Tên CTĐT xét tuyển: Tên xét tuyển cũ" in chunks[0].content
    assert "Tên ngành: Tên ngành cũ" in chunks[0].content


def test_18_p49c_non_inherited_entity_context_statuses_ignored():
    for status in ("direct", "unknown", "ambiguous", "not_applicable"):
        table = _make_p49c_table(
            row=["", "", "", "", "", "402 - ĐGNL", "", "16.11", ""],
            entity_context={
                "status": status,
                "column_values": {"0": "3.", "3": "7510103", "4": "Xây dựng"},
            },
        )
        chunks = _make_chunker().chunk_table(table, document_id="doc2026", document_title="Đề án 2026")
        assert "7510103" not in chunks[0].content
        assert "Xây dựng" not in chunks[0].content


def test_19_p49c_group_context_and_entity_context_coexist_without_overwriting():
    # Col 0 = stt (filled by group_context), col 1 = major_group (filled by group_context),
    # col 2 = major_code (filled by entity_context), col 3 = major_name (filled by entity_context).
    headers = ["TT", "Lĩnh vực", "Mã ngành", "Tên ngành", "Phương thức"]
    table = {
        "table_id": "combo_t0",
        "page": 10,
        "content": {
            "rows_normalized": [headers, ["", "", "", "", "402 - ĐGNL"]],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [10]},
                {
                    "row_index": 1,
                    "is_header": False,
                    "source_pages": [11],
                    "group_context": {
                        "status": "inherited",
                        "stt": "3",
                        "major_group": "Phần mềm hệ thống",
                    },
                    "entity_context": {
                        "status": "inherited",
                        "column_values": {
                            "0": "99",  # Must NOT overwrite group_context's STT "3"
                            "2": "7140214",
                            "3": "Sư phạm Kỹ thuật công nghiệp",
                        },
                    },
                },
            ],
            "header_row_indices": [0],
            "column_headers": headers,
            "effective_column_headers": headers,
            "header_provenance": {"status": "local", "source_chain_id": "combo_t0"},
            "column_analysis": [
                {"column_index": 0, "header": "TT", "role": "stt"},
                {"column_index": 1, "header": "Lĩnh vực", "role": "major_group"},
                {"column_index": 2, "header": "Mã ngành", "role": "major_code"},
                {"column_index": 3, "header": "Tên ngành", "role": "major_name"},
                {"column_index": 4, "header": "Phương thức", "role": "admission_method"},
            ],
        },
    }
    chunks = _make_chunker().chunk_table(table, document_id="d", document_title="D")
    assert "TT: 3" in chunks[0].content
    assert "TT: 99" not in chunks[0].content
    assert "Lĩnh vực: Phần mềm hệ thống" in chunks[0].content
    assert "Mã ngành: 7140214" in chunks[0].content
    assert "Tên ngành: Sư phạm Kỹ thuật công nghiệp" in chunks[0].content


def test_20_p49c_row_cost_consistency_immutability_and_idempotency():
    # Two rows where entity_context adds ~100 chars per row; tight max_chars forces split
    # only if row_cost uses the rendered row (not the short raw row).
    table = _make_p49c_table(
        row=["", "", "", "", "", "402 - ĐGNL", "", "16.11", ""],
        entity_context={
            "status": "inherited",
            "column_values": {
                "0": "3.",
                "1": "7510103",
                "2": "Công nghệ kỹ thuật xây dựng dân dụng và công nghiệp",
                "3": "7510103",
                "4": "Công nghệ kỹ thuật xây dựng dân dụng và công nghiệp",
            },
        },
    )
    # Add a second identical continuation row.
    table["content"]["rows_normalized"].append(deepcopy(table["content"]["rows_normalized"][1]))
    m2 = deepcopy(table["content"]["row_metadata"][1])
    m2["row_index"] = 2
    table["content"]["row_metadata"].append(m2)

    before = deepcopy(table["content"])
    tight_chunker = TableChunker(
        config=ChunkingConfig(table_max_rows=12, table_max_chars=260),
        context_builder=ContextBuilder(),
    )
    chunks_first = tight_chunker.chunk_table(table, document_id="d", document_title="D")
    chunks_second = tight_chunker.chunk_table(table, document_id="d", document_title="D")

    # Because row_cost includes entity_context (~220 chars/row), 2 rows must split into 2 chunks.
    assert len(chunks_first) == 2
    assert [c.content for c in chunks_first] == [c.content for c in chunks_second]
    assert table["content"] == before


def test_21_p49c_real_chain_p31_t0_all_11_continuation_rows_and_row_28():
    import json
    from pathlib import Path
    from app.rag.v2.ingestion.analyzers.entity_context_analyzer import EntityContextAnalyzer

    json_path = Path("extraction_results/admission_2026_extracted.json")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    table = deepcopy(next(
        b for b in data.get("blocks", [])
        if b.get("type") == "table" and b.get("chain_id") == "chain_p31_t0"
    ))
    EntityContextAnalyzer().analyze(table)

    chunker = _make_chunker()
    chunks = chunker.chunk_table(table, document_id="doc2026", document_title=data.get("source_file"))

    expected_rows = {
        14: ("3.", "7510103", "xây dựng", "301 - Xét"),
        15: ("3.", "7510103", "xây dựng", "402 - Sử"),
        17: ("4.", "7510104", "giao thông", "200 - Xét"),
        18: ("4.", "7510104", "giao thông", "303 - Xét"),
        19: ("4.", "7510104", "giao thông", "301 - Xét"),
        21: ("5.", "7510201", "cơ\nkhí", "200 - Xét"),
        22: ("5.", "7510201", "cơ\nkhí", "303 - Xét"),
        23: ("5.", "7510201", "cơ\nkhí", "301 - Xét"),
        25: ("6.", "7510203", "cơ\nđiện tử", "200 - Xét"),
        26: ("6.", "7510203", "cơ\nđiện tử", "303 - Xét"),
        27: ("6.", "7510203", "cơ\nđiện tử", "301 - Xét"),
    }

    rows = table["content"]["rows_normalized"]
    meta_rows = table["content"]["row_metadata"]
    headers = chunker._resolve_headers(
        table["content"], rows, set(table["content"]["header_row_indices"])
    )
    role_cols = chunker._resolve_group_context_columns(
        table["content"], max(len(r) for r in rows)
    )

    for idx, (exp_stt, exp_code, exp_name_frag, exp_method_frag) in expected_rows.items():
        rendered = chunker._row_text(
            headers,
            chunker._get_render_row(rows[idx], meta_rows[idx], role_cols),
        )
        assert f"TT: {exp_stt}" in rendered
        assert exp_code in rendered
        assert exp_name_frag.lower() in rendered.lower()
        assert exp_method_frag in rendered

        covering = [
            c for c in chunks
            if c.metadata.row_start is not None
            and c.metadata.row_end is not None
            and c.metadata.row_start <= idx <= c.metadata.row_end
        ]
        assert len(covering) == 1
        assert rendered in covering[0].content
        assert rendered in covering[0].embedding_text

    # Row 15 specifically has 16.11 alongside 7510103 in its chunk.
    c15 = next(c for c in chunks if c.metadata.row_start <= 15 <= c.metadata.row_end)
    assert "7510103" in c15.content
    assert "16.11" in c15.content
    assert "402 - Sử" in c15.content

    # Row 28 must belong to 7510205 and NOT inherit STT "6." or 7510203.
    rendered_28 = chunker._row_text(
        headers,
        chunker._get_render_row(rows[28], meta_rows[28], role_cols),
    )
    assert "7510205" in rendered_28
    assert "TT: 6." not in rendered_28
    assert "7510203" not in rendered_28


# ---------------- P4.11b: Unified render & character budget tests ----------------


def _make_budget_table(
    *,
    headers: list[str],
    data_rows: list[list[str]],
    has_header_row: bool = True,
    extra_meta_by_data_idx: dict[int, dict] | None = None,
    column_analysis: list[dict] | None = None,
) -> dict:
    rows: list[list[str]] = []
    meta: list[dict] = []
    if has_header_row and headers:
        rows.append(list(headers))
        meta.append({"row_index": 0, "is_header": True, "source_pages": [1]})
    for idx, r in enumerate(data_rows):
        row_idx = len(rows)
        rows.append(list(r))
        m = {"row_index": row_idx, "is_header": False, "source_pages": [1]}
        if extra_meta_by_data_idx and idx in extra_meta_by_data_idx:
            m.update(deepcopy(extra_meta_by_data_idx[idx]))
        meta.append(m)

    content: dict = {
        "rows_raw": deepcopy(rows),
        "rows_normalized": deepcopy(rows),
        "rows_structured": deepcopy(rows),
        "row_metadata": meta,
        "merged_cells": [],
        "header_row_indices": [0] if (has_header_row and headers) else [],
        "column_headers": list(headers) if headers else [""] * (len(data_rows[0]) if data_rows else 0),
        "effective_column_headers": list(headers) if headers else [],
        "header_provenance": {
            "status": "local" if headers else "unknown",
            "source_chain_id": "t_budget" if headers else None,
        },
    }
    if column_analysis is not None:
        content["column_analysis"] = deepcopy(column_analysis)
    return {"table_id": "t_budget", "page": 1, "section": "Budget Test", "content": content}


def test_22_p411b_01_header_prefix_counted_in_character_budget():
    # Header prefix is ~420 chars; each row is ~750 chars.
    # 3 rows body = ~2252 (< 2500), but with header prefix = ~2672 (> 2500) -> must flush after 2 rows!
    headers = [f"Cột tiêu đề rất dài số {i:02d}" for i in range(1, 13)]
    data_rows = [
        [f"GiaTri_{r}_{c:02d}_" + "x" * 28 for c in range(12)]
        for r in range(4)
    ]
    table = _make_budget_table(headers=headers, data_rows=data_rows)
    chunker = TableChunker(
        config=ChunkingConfig(table_max_rows=12, table_max_chars=2500),
        context_builder=ContextBuilder(),
    )
    chunks = chunker.chunk_table(table, document_id="doc1", document_title="Doc")
    assert len(chunks) >= 2
    for c in chunks:
        assert len(c.content) <= 2500
        assert c.content.count("Header: ") == 1


def test_23_p411b_02_exact_boundary_equals_table_max_chars_stays_in_chunk():
    headers = ["A", "B"]
    header_prefix = "Header: 1. A | 2. B\n"
    # Build two rows whose exact final content length == 2500.
    row1 = ["r1", "x" * 1200]
    row1_text = "A: r1 | B: " + "x" * 1200
    remaining = 2500 - len(header_prefix) - len(row1_text) - 1  # -1 for "\n"
    row2_val_len = remaining - len("A: r2 | B: ")
    row2 = ["r2", "y" * row2_val_len]

    table = _make_budget_table(headers=headers, data_rows=[row1, row2])
    chunker = TableChunker(
        config=ChunkingConfig(table_max_rows=12, table_max_chars=2500),
        context_builder=ContextBuilder(),
    )
    chunks = chunker.chunk_table(table, document_id="doc1", document_title="Doc")
    assert len(chunks) == 1
    assert len(chunks[0].content) == 2500
    assert "r1" in chunks[0].content and "r2" in chunks[0].content


def test_24_p411b_03_single_row_overflow_kept_intact_in_dedicated_chunk():
    headers = ["STT", "Mô tả"]
    huge_text = "Z" * 2600
    table = _make_budget_table(
        headers=headers,
        data_rows=[
            ["1", "Ngắn 1"],
            ["2", huge_text],
            ["3", "Ngắn 3"],
        ],
    )
    chunker = TableChunker(
        config=ChunkingConfig(table_max_rows=12, table_max_chars=2500),
        context_builder=ContextBuilder(),
    )
    chunks = chunker.chunk_table(table, document_id="doc1", document_title="Doc")
    assert len(chunks) == 3
    assert chunks[0].metadata.row_start == 1 and chunks[0].metadata.row_end == 1
    assert chunks[1].metadata.row_start == 2 and chunks[1].metadata.row_end == 2
    assert huge_text in chunks[1].content
    assert len(chunks[1].content) > 2500
    assert chunks[2].metadata.row_start == 3 and chunks[2].metadata.row_end == 3
    assert "Ngắn 3" in chunks[2].content


def test_25_p411b_04_headerless_table_budget_without_fake_prefix():
    table = _make_budget_table(
        headers=[],
        has_header_row=False,
        data_rows=[["a" * 100, "b" * 100], ["c" * 100, "d" * 100]],
    )
    chunker = TableChunker(
        config=ChunkingConfig(table_max_rows=12, table_max_chars=250),
        context_builder=ContextBuilder(),
    )
    chunks = chunker.chunk_table(table, document_id="doc1", document_title="Doc")
    assert len(chunks) == 2
    for c in chunks:
        assert "Header:" not in c.content
        assert len(c.content) <= 250


def test_26_p411b_05_p47b_group_context_length_counted_in_budget():
    headers = ["TT", "Lĩnh vực", "Ngành", "Mã"]
    col_analysis = [
        {"column_index": 0, "header": "TT", "role": "stt"},
        {"column_index": 1, "header": "Lĩnh vực", "role": "major_group"},
        {"column_index": 2, "header": "Ngành", "role": "major_name"},
        {"column_index": 3, "header": "Mã", "role": "major_code"},
    ]
    gc = {"status": "inherited", "stt": "3", "major_group": "Phần mềm hệ thống mở rộng rất dài " * 2}
    table = _make_budget_table(
        headers=headers,
        data_rows=[
            ["", "", "Ngành A", "7140214"],
            ["", "", "Ngành B", "7140215"],
        ],
        extra_meta_by_data_idx={0: {"group_context": gc}, 1: {"group_context": gc}},
        column_analysis=col_analysis,
    )
    chunker = TableChunker(
        config=ChunkingConfig(table_max_rows=12, table_max_chars=200),
        context_builder=ContextBuilder(),
    )
    chunks = chunker.chunk_table(table, document_id="doc1", document_title="Doc")
    # Each enriched row + header is > 150 chars, so 2 rows must split into 2 chunks.
    assert len(chunks) == 2
    assert "Phần mềm hệ thống" in chunks[0].content
    assert "Phần mềm hệ thống" in chunks[1].content


def test_27_p411b_06_p49c_entity_context_length_counted_in_budget():
    headers = ["TT", "Mã ngành", "Tên ngành", "Phương thức", "Điểm"]
    ec = {
        "status": "inherited",
        "column_values": {
            "0": "3.",
            "1": "7510103",
            "2": "Công nghệ kỹ thuật xây dựng dân dụng và công nghiệp",
        },
    }
    table = _make_budget_table(
        headers=headers,
        data_rows=[
            ["", "", "", "402 - ĐGNL", "16.11"],
            ["", "", "", "301 - XTT", "20.00"],
        ],
        extra_meta_by_data_idx={0: {"entity_context": ec}, 1: {"entity_context": ec}},
    )
    chunker = TableChunker(
        config=ChunkingConfig(table_max_rows=12, table_max_chars=220),
        context_builder=ContextBuilder(),
    )
    chunks = chunker.chunk_table(table, document_id="doc1", document_title="Doc")
    assert len(chunks) == 2
    for c in chunks:
        assert "7510103" in c.content
        assert "Công nghệ kỹ thuật xây dựng" in c.content
        assert "TT: 3." in c.content


def test_28_p411b_07_row_integrity_under_both_row_and_char_flushes():
    headers = ["STT", "Ngành", "Ghi chú"]
    data_rows = [[str(i), f"Ngành {i}", "M" * (40 if i <= 5 else 250)] for i in range(1, 11)]
    table = _make_budget_table(headers=headers, data_rows=data_rows)
    chunker = TableChunker(
        config=ChunkingConfig(table_max_rows=3, table_max_chars=500),
        context_builder=ContextBuilder(),
    )
    chunks = chunker.chunk_table(table, document_id="doc1", document_title="Doc")

    covered: list[int] = []
    prev_end = 0
    for c in chunks:
        assert c.metadata.row_start == prev_end + 1
        assert c.metadata.row_end >= c.metadata.row_start
        assert (c.metadata.row_end - c.metadata.row_start + 1) <= 3
        covered.extend(range(c.metadata.row_start, c.metadata.row_end + 1))
        prev_end = c.metadata.row_end

    assert covered == list(range(1, 11))


def test_29_p411b_08_each_data_row_rendered_exactly_once(monkeypatch):
    headers = ["STT", "Ngành"]
    data_rows = [[str(i), f"Ngành {i}"] for i in range(1, 7)]
    table = _make_budget_table(headers=headers, data_rows=data_rows)

    chunker = _make_chunker()
    render_row_calls = 0
    row_text_calls = 0
    orig_get_render_row = TableChunker._get_render_row
    orig_row_text = TableChunker._row_text

    def spy_get_render_row(row, row_meta, role_columns):
        nonlocal render_row_calls
        render_row_calls += 1
        return orig_get_render_row(row, row_meta, role_columns)

    def spy_row_text(hdrs, row):
        nonlocal row_text_calls
        row_text_calls += 1
        return orig_row_text(hdrs, row)

    monkeypatch.setattr(TableChunker, "_get_render_row", staticmethod(spy_get_render_row))
    monkeypatch.setattr(TableChunker, "_row_text", staticmethod(spy_row_text))

    chunks = chunker.chunk_table(table, document_id="doc1", document_title="Doc")
    assert len(chunks) >= 1
    assert render_row_calls == len(data_rows)
    assert row_text_calls == len(data_rows)


def test_30_p411b_09_very_long_header_prefix_no_empty_chunk_no_infinite_loop():
    headers = [f"HeaderRấtDài_{i}_" + "H" * 60 for i in range(5)]
    table = _make_budget_table(
        headers=headers,
        data_rows=[["1", "A", "B", "C", "D"], ["2", "E", "F", "G", "H"]],
    )
    # table_max_chars smaller than header_prefix itself!
    chunker = TableChunker(
        config=ChunkingConfig(table_max_rows=12, table_max_chars=100),
        context_builder=ContextBuilder(),
    )
    chunks = chunker.chunk_table(table, document_id="doc1", document_title="Doc")
    assert len(chunks) == 2
    assert chunks[0].metadata.row_start == 1 and chunks[0].metadata.row_end == 1
    assert chunks[1].metadata.row_start == 2 and chunks[1].metadata.row_end == 2
    assert "A" in chunks[0].content and "E" in chunks[1].content


def test_31_p411b_10_immutability_of_raw_rows_metadata_merges_and_contexts():
    headers = ["TT", "Lĩnh vực", "Mã ngành", "Phương thức"]
    table = _make_budget_table(
        headers=headers,
        data_rows=[["", "", "", "402 - ĐGNL"]],
        extra_meta_by_data_idx={
            0: {
                "group_context": {"status": "inherited", "stt": "3", "major_group": "Phần mềm"},
                "entity_context": {"status": "inherited", "column_values": {"2": "7510103"}},
            }
        },
        column_analysis=[
            {"column_index": 0, "header": "TT", "role": "stt"},
            {"column_index": 1, "header": "Lĩnh vực", "role": "major_group"},
            {"column_index": 2, "header": "Mã ngành", "role": "major_code"},
            {"column_index": 3, "header": "Phương thức", "role": "admission_method"},
        ],
    )
    before = deepcopy(table["content"])
    _make_chunker().chunk_table(table, document_id="doc1", document_title="Doc")
    assert table["content"] == before

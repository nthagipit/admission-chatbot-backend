from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from app.rag.v2.ingestion.analyzers.entity_context_analyzer import EntityContextAnalyzer


def _p31_schema() -> list[dict[str, Any]]:
    return [
        {"column_index": 0, "header": "TT", "role": "stt"},
        {"column_index": 1, "header": "Mã xét tuyển", "role": "admission_code"},
        {"column_index": 2, "header": "Tên chương trình xét tuyển", "role": "major_name"},
        {"column_index": 3, "header": "Mã ngành", "role": "major_code"},
        {"column_index": 4, "header": "Tên ngành", "role": "major_name"},
        {"column_index": 5, "header": "Phương thức tuyển sinh", "role": "admission_method"},
        {"column_index": 6, "header": "Năm 2025 / Số lượng", "role": "quota"},
        {"column_index": 7, "header": "Năm 2025 / Số nhập học", "role": "enrollment_count"},
        {"column_index": 8, "header": "Năm 2025 / Điểm trúng tuyển", "role": "admission_score"},
    ]


def _make_table(
    *,
    rows: list[list[str]],
    row_metadata: list[dict[str, Any]],
    column_analysis: list[dict[str, Any]] | None = None,
    effective_column_schema: list[dict[str, Any]] | None = None,
    header_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    content: dict[str, Any] = {
        "rows_after_merge_resolution": deepcopy(rows),
        "rows_normalized": deepcopy(rows),
        "rows_structured": deepcopy(rows),
        "row_metadata": deepcopy(row_metadata),
        "column_analysis": deepcopy(_p31_schema() if column_analysis is None else column_analysis),
        "header_provenance": deepcopy(
            header_provenance or {"status": "local", "source_chain_id": "chain_p31_t0"}
        ),
    }
    if effective_column_schema is not None:
        content["effective_column_schema"] = deepcopy(effective_column_schema)

    return {
        "type": "table",
        "table_id": "p31_t0",
        "chain_id": "chain_p31_t0",
        "content": content,
    }


def _load_real_p31_copy() -> dict[str, Any]:
    json_path = Path("extraction_results/admission_2026_extracted.json")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    table = next(
        b for b in data.get("blocks", [])
        if b.get("type") == "table" and b.get("chain_id") == "chain_p31_t0"
    )
    return deepcopy(table)


def test_01_rows_14_15_reference_row_11():
    table = _load_real_p31_copy()
    res = EntityContextAnalyzer().analyze(table)
    meta = res["content"]["row_metadata"]

    for idx in (14, 15):
        ec = meta[idx]["entity_context"]
        assert ec["status"] == "inherited"
        assert ec["is_entity_start"] is False
        assert ec["provenance"]["source_row_index"] == 11
        assert ec["column_values"]["0"] == "3."
        assert ec["column_values"]["3"] == "7510103"


def test_02_rows_17_18_19_reference_row_16():
    table = _load_real_p31_copy()
    res = EntityContextAnalyzer().analyze(table)
    meta = res["content"]["row_metadata"]

    for idx in (17, 18, 19):
        ec = meta[idx]["entity_context"]
        assert ec["status"] == "inherited"
        assert ec["provenance"]["source_row_index"] == 16
        assert ec["column_values"]["0"] == "4."
        assert ec["column_values"]["3"] == "7510104"


def test_03_rows_21_22_23_reference_row_20():
    table = _load_real_p31_copy()
    res = EntityContextAnalyzer().analyze(table)
    meta = res["content"]["row_metadata"]

    for idx in (21, 22, 23):
        ec = meta[idx]["entity_context"]
        assert ec["status"] == "inherited"
        assert ec["provenance"]["source_row_index"] == 20
        assert ec["column_values"]["0"] == "5."
        assert ec["column_values"]["3"] == "7510201"


def test_04_rows_25_26_27_reference_row_24():
    table = _load_real_p31_copy()
    res = EntityContextAnalyzer().analyze(table)
    meta = res["content"]["row_metadata"]

    for idx in (25, 26, 27):
        ec = meta[idx]["entity_context"]
        assert ec["status"] == "inherited"
        assert ec["provenance"]["source_row_index"] == 24
        assert ec["column_values"]["0"] == "6."
        assert ec["column_values"]["3"] == "7510203"


def test_05_rows_12_13_are_direct_not_overwritten():
    table = _load_real_p31_copy()
    res = EntityContextAnalyzer().analyze(table)
    meta = res["content"]["row_metadata"]

    for idx in (12, 13):
        ec = meta[idx]["entity_context"]
        assert ec["status"] == "direct"
        assert ec["is_entity_start"] is False
        assert ec["provenance"]["source_row_index"] == idx
        assert ec["column_values"]["3"] == "7510103"


def test_06_row_28_empty_stt_new_entity_replaces_active_entity():
    rows = [
        ["6.", "7510203", "Cơ điện tử", "7510203", "Cơ điện tử", "100 - THPT", "170", "132", "21.31"],
        ["", "7510205", "Công nghệ ô tô", "7510205", "Công nghệ ô tô", "100 - THPT", "120", "58", "22.01"],
        ["", "", "", "", "", "200 - Học bạ", "", "20", "24.5"],
    ]
    meta = [
        {"row_index": 0, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "source_pages": [36]},
        {"row_index": 1, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "source_pages": [37]},
        {"row_index": 2, "is_header": False, "row_role": "data", "entity_relation": "continuation_of_previous_entity", "source_pages": [37]},
    ]
    res = EntityContextAnalyzer().analyze(_make_table(rows=rows, row_metadata=meta))
    m = res["content"]["row_metadata"]

    ec1 = m[1]["entity_context"]
    assert ec1["status"] == "direct"
    assert ec1["is_entity_start"] is True
    assert "0" not in ec1["column_values"]
    assert ec1["column_values"]["3"] == "7510205"

    ec2 = m[2]["entity_context"]
    assert ec2["status"] == "inherited"
    assert ec2["provenance"]["source_row_index"] == 1
    assert "0" not in ec2["column_values"]  # Must NOT inherit old STT "6."
    assert ec2["column_values"]["3"] == "7510205"


def test_07_two_major_name_columns_preserved_by_column_index():
    rows = [
        ["1.", "7510103A", "Tên xét tuyển A", "7510103", "Tên ngành chính thức", "100 - THPT", "100", "80", "20.0"],
        ["", "", "", "", "", "200 - Học bạ", "", "20", "24.0"],
    ]
    meta = [
        {"row_index": 0, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "source_pages": [31]},
        {"row_index": 1, "is_header": False, "row_role": "data", "entity_relation": "continuation_of_previous_entity", "source_pages": [31]},
    ]
    res = EntityContextAnalyzer().analyze(_make_table(rows=rows, row_metadata=meta))
    ec = res["content"]["row_metadata"][1]["entity_context"]
    assert ec["status"] == "inherited"
    assert ec["column_values"]["2"] == "Tên xét tuyển A"
    assert ec["column_values"]["4"] == "Tên ngành chính thức"


def test_08_admission_code_and_major_code_not_copied_or_confused():
    rows = [
        ["1.", "", "Ngành A", "7510103", "Ngành A", "100 - THPT", "100", "80", "20.0"],
        ["", "", "", "", "", "200 - Học bạ", "", "20", "24.0"],
    ]
    meta = [
        {"row_index": 0, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "source_pages": [31]},
        {"row_index": 1, "is_header": False, "row_role": "data", "entity_relation": "continuation_of_previous_entity", "source_pages": [31]},
    ]
    res = EntityContextAnalyzer().analyze(_make_table(rows=rows, row_metadata=meta))
    ec = res["content"]["row_metadata"][1]["entity_context"]
    assert ec["status"] == "inherited"
    assert ec["column_values"]["3"] == "7510103"
    assert "1" not in ec["column_values"]  # Must NOT copy major_code into empty admission_code
    assert "admission_code" not in ec["entity_fields"]


def test_09_continuation_at_table_top_without_parent_is_unknown():
    rows = [
        ["", "", "", "", "", "200 - Học bạ", "", "20", "24.0"],
    ]
    meta = [
        {"row_index": 0, "is_header": False, "row_role": "data", "entity_relation": "continuation_of_previous_entity", "source_pages": [31]},
    ]
    res = EntityContextAnalyzer().analyze(_make_table(rows=rows, row_metadata=meta))
    ec = res["content"]["row_metadata"][0]["entity_context"]
    assert ec["status"] == "unknown"
    assert ec["provenance"]["reason"] == "no_active_parent_entity"


def test_10_barrier_resets_active_entity():
    rows = [
        ["1.", "7510103", "Ngành A", "7510103", "Ngành A", "100 - THPT", "100", "80", "20.0"],
        ["Ghi chú: Phần bảng mới", "", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "200 - Học bạ", "", "20", "24.0"],
    ]
    meta = [
        {"row_index": 0, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "source_pages": [31]},
        {"row_index": 1, "is_header": False, "row_role": "data", "entity_relation": "unknown", "source_pages": [31]},
        {"row_index": 2, "is_header": False, "row_role": "data", "entity_relation": "continuation_of_previous_entity", "source_pages": [32]},
    ]
    res = EntityContextAnalyzer().analyze(_make_table(rows=rows, row_metadata=meta))
    assert res["content"]["row_metadata"][1]["entity_context"]["status"] == "not_applicable"
    assert res["content"]["row_metadata"][2]["entity_context"]["status"] == "unknown"


def test_11_conflicting_major_code_is_ambiguous():
    rows = [
        ["1.", "7510103", "Ngành A", "7510103", "Ngành A", "100 - THPT", "100", "80", "20.0"],
        ["", "7510999", "Ngành Khác", "7510999", "Ngành Khác", "200 - Học bạ", "", "20", "24.0"],
    ]
    meta = [
        {"row_index": 0, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "source_pages": [31]},
        {"row_index": 1, "is_header": False, "row_role": "data", "entity_relation": "continuation_of_previous_entity", "source_pages": [31]},
    ]
    res = EntityContextAnalyzer().analyze(_make_table(rows=rows, row_metadata=meta))
    ec = res["content"]["row_metadata"][1]["entity_context"]
    assert ec["status"] == "ambiguous"
    assert ec["provenance"]["reason"] == "conflicting_major_code_with_active_entity"


def test_12_table_without_major_identity_schema_is_not_applicable():
    rows = [["1", "Trường A"], ["2", "Trường B"]]
    meta = [
        {"row_index": 0, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "source_pages": [26]},
        {"row_index": 1, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "source_pages": [26]},
    ]
    schema = [
        {"column_index": 0, "header": "TT", "role": "stt"},
        {"column_index": 1, "header": "Tên trường", "role": "unknown"},
    ]
    res = EntityContextAnalyzer().analyze(_make_table(rows=rows, row_metadata=meta, column_analysis=schema))
    for m in res["content"]["row_metadata"]:
        assert m["entity_context"]["status"] == "not_applicable"


def test_13_immutability_and_idempotency():
    table = _load_real_p31_copy()
    before_norm = deepcopy(table["content"]["rows_normalized"])
    before_struct = deepcopy(table["content"]["rows_structured"])
    before_after_merge = deepcopy(table["content"]["rows_after_merge_resolution"])
    before_roles = [m.get("row_role") for m in table["content"]["row_metadata"]]
    before_rels = [m.get("entity_relation") for m in table["content"]["row_metadata"]]
    before_gc = [deepcopy(m.get("group_context")) for m in table["content"]["row_metadata"]]

    analyzer = EntityContextAnalyzer()
    analyzer.analyze(table)
    first_pass = deepcopy(table["content"]["row_metadata"])

    assert table["content"]["rows_normalized"] == before_norm
    assert table["content"]["rows_structured"] == before_struct
    assert table["content"]["rows_after_merge_resolution"] == before_after_merge
    assert [m.get("row_role") for m in table["content"]["row_metadata"]] == before_roles
    assert [m.get("entity_relation") for m in table["content"]["row_metadata"]] == before_rels
    assert [m.get("group_context") for m in table["content"]["row_metadata"]] == before_gc

    analyzer.analyze(table)
    assert table["content"]["row_metadata"] == first_pass


def test_14_real_data_chain_p31_t0_acceptance():
    table = _load_real_p31_copy()
    res = EntityContextAnalyzer().analyze(table)
    meta = res["content"]["row_metadata"]

    expected_parents = {
        14: (11, "3.", "7510103"),
        15: (11, "3.", "7510103"),
        17: (16, "4.", "7510104"),
        18: (16, "4.", "7510104"),
        19: (16, "4.", "7510104"),
        21: (20, "5.", "7510201"),
        22: (20, "5.", "7510201"),
        23: (20, "5.", "7510201"),
        25: (24, "6.", "7510203"),
        26: (24, "6.", "7510203"),
        27: (24, "6.", "7510203"),
    }

    inherited_indices = [
        i for i, m in enumerate(meta)
        if m.get("entity_context", {}).get("status") == "inherited"
    ]
    assert inherited_indices == sorted(expected_parents.keys())

    for idx, (parent_idx, exp_stt, exp_code) in expected_parents.items():
        ec = meta[idx]["entity_context"]
        assert ec["provenance"]["source_row_index"] == parent_idx
        assert ec["column_values"]["0"] == exp_stt
        assert ec["column_values"]["1"] == exp_code
        assert ec["column_values"]["3"] == exp_code
        assert "2" in ec["column_values"] and "4" in ec["column_values"]

    assert meta[12]["entity_context"]["status"] == "direct"
    assert meta[13]["entity_context"]["status"] == "direct"
    assert meta[28]["entity_context"]["status"] == "direct"
    assert meta[28]["entity_context"]["is_entity_start"] is True
    assert "0" not in meta[28]["entity_context"]["column_values"]
    assert meta[28]["entity_context"]["column_values"]["3"] == "7510205"

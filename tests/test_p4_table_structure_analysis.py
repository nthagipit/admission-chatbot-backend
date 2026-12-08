from copy import deepcopy
import json
from pathlib import Path

from app.rag.v2.ingestion.analyzers.logical_table_chain_analyzer import LogicalTableChainAnalyzer
from app.rag.v2.ingestion.analyzers.row_role_analyzer import RowRoleAnalyzer
from app.rag.v2.ingestion.analyzers.table_structure_analyzer import TableStructureAnalyzer


JSON_PATH = Path("extraction_results/admission_2026_extracted.json")


def _load_real_table(table_id: str) -> dict:
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    for block in data["blocks"]:
        if block.get("table_id") == table_id:
            return block
    raise KeyError(f"Table {table_id} not found in {JSON_PATH}")


def test_single_level_header():
    table = {
        "table_id": "single_hdr",
        "page": 1,
        "content": {
            "rows_after_merge_resolution": [
                ["STT", "Mã ngành", "Tên ngành", "Chỉ tiêu"],
                ["1.", "7480201", "Công nghệ thông tin", "150"],
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "header_source": "extraction_position", "source_pages": [1]},
                {"row_index": 1, "is_header": False, "source_pages": [1]},
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    ha = res["content"]["header_analysis"]
    assert ha["status"] == "detected"
    assert ha["header_row_indices"] == [0]
    assert ha["header_depth"] == 1
    assert res["content"]["column_headers"] == ["STT", "Mã ngành", "Tên ngành", "Chỉ tiêu"]


def test_multi_level_horizontal_and_vertical_merged_headers():
    table = {
        "table_id": "multi_hdr",
        "page": 31,
        "content": {
            "rows_after_merge_resolution": [
                ["TT", "Mã ngành", "Năm 2025", "Năm 2025", "Năm 2025"],
                ["TT", "Mã ngành", "Số lượng", "Số nhập học", "Điểm trúng tuyển"],
                ["1.", "7480201", "150", "136", "20.75"],
            ],
            "merged_cells": [
                {
                    "cell_id": "r0_c0",
                    "row_index": 0,
                    "column_index": 0,
                    "row_span": 2,
                    "column_span": 1,
                    "merge_type": "vertical",
                    "covered_cells": [[1, 0]],
                },
                {
                    "cell_id": "r0_c2",
                    "row_index": 0,
                    "column_index": 2,
                    "row_span": 1,
                    "column_span": 3,
                    "merge_type": "horizontal",
                    "covered_cells": [[0, 3], [0, 4]],
                },
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "header_source": "extraction_position", "source_pages": [31], "source_row_indices": [0]},
                {"row_index": 1, "is_header": False, "source_pages": [31], "source_row_indices": [1]},
                {"row_index": 2, "is_header": False, "source_pages": [31], "source_row_indices": [2]},
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    content = res["content"]
    assert content["header_row_indices"] == [0, 1]
    assert content["row_metadata"][1]["header_source"] == "merged_header_geometry"
    assert content["column_headers"] == [
        "TT",
        "Mã ngành",
        "Năm 2025 / Số lượng",
        "Năm 2025 / Số nhập học",
        "Năm 2025 / Điểm trúng tuyển",
    ]
    roles = [c["role"] for c in content["column_analysis"]]
    assert roles == ["stt", "major_code", "quota", "enrollment_count", "admission_score"]


def test_table_without_header_is_not_forced():
    table = {
        "table_id": "no_hdr",
        "page": 13,
        "content": {
            "rows_after_merge_resolution": [
                ["10", "7510206", "Công nghệ kỹ thuật nhiệt", "120"],
                ["11", "7510301", "Công nghệ kỹ thuật điện", "140"],
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [13]},
                {"row_index": 1, "is_header": False, "source_pages": [13]},
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    ha = res["content"]["header_analysis"]
    assert ha["status"] == "no_header_detected"
    assert ha["header_row_indices"] == []
    assert res["content"]["row_metadata"][0]["is_header"] is False
    assert res["content"]["row_metadata"][0]["row_role"] == "data"


def test_missing_and_extra_row_metadata_handled_safely():
    table = {
        "table_id": "meta_mismatch",
        "page": 1,
        "content": {
            "rows_after_merge_resolution": [
                ["STT", "Ghi chú"],
                ["1.", "Ghi chú 1"],
                ["2.", "Ghi chú 2"],
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [1]},
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    assert len(res["content"]["row_metadata"]) == 3
    assert res["content"]["row_metadata"][2]["row_role"] == "data"


def test_source_row_indices_mapping_differs_from_norm_index():
    table = {
        "table_id": "wrapped_hdr",
        "page": 1,
        "content": {
            "rows_after_merge_resolution": [
                ["TT", "Năm 2025", "Năm 2025"],
                ["TT", "Số lượng", "Điểm chuẩn"],
                ["1.", "100", "24.5"],
            ],
            "merged_cells": [
                {
                    "cell_id": "r0_c0",
                    "row_index": 0,
                    "column_index": 0,
                    "row_span": 2,
                    "column_span": 1,
                    "merge_type": "vertical",
                    "covered_cells": [[2, 0]],  # raw row 2 mapped to norm row 1
                }
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [1], "source_row_indices": [0, 1]},
                {"row_index": 1, "is_header": False, "source_pages": [1], "source_row_indices": [2]},
                {"row_index": 2, "is_header": False, "source_pages": [1], "source_row_indices": [3]},
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    assert res["content"]["header_row_indices"] == [0, 1]
    assert res["content"]["row_metadata"][1]["header_source"] == "merged_header_geometry"


def test_idempotency_and_heuristic_reset():
    table = {
        "table_id": "idempotent",
        "page": 1,
        "content": {
            "rows_after_merge_resolution": [
                ["STT", "Ngành", "Chỉ tiêu"],
                ["1.", "Ngành A", "100"],  # falsely marked heuristic before
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "header_source": "extraction_position", "source_pages": [1]},
                {"row_index": 1, "is_header": True, "header_detection": "heuristic", "source_pages": [1]},
            ],
        },
    }
    analyzer = TableStructureAnalyzer()
    res1 = analyzer.analyze(deepcopy(table))
    res2 = analyzer.analyze(deepcopy(res1))
    assert res1["content"]["header_row_indices"] == [0]
    assert res2["content"]["header_row_indices"] == [0]
    assert res2["content"]["row_metadata"][1]["is_header"] is False
    assert res2["content"]["row_metadata"][1]["row_role"] == "data"


def test_preserves_recovery_provenance_and_never_mutates_p2_p3():
    table = {
        "table_id": "preserve_p3",
        "page": 2,
        "content": {
            "rows_raw": [["TT", "Môn thi", "Ngành"], ["1.", "Toán", "CNTT"]],
            "rows_raw_stitched": [["TT", "Môn thi", "Ngành"], ["1.", "Toán", "CNTT"], ["2.", "", "KTPM"]],
            "rows_after_merge_resolution": [["TT", "Môn thi", "Ngành"], ["1.", "Toán", "CNTT"], ["2.", "Toán", "KTPM"]],
            "rows_normalized": [["TT", "Môn thi", "Ngành"], ["1.", "Toán", "CNTT"], ["2.", "Toán", "KTPM"]],
            "cell_geometry_raw": [[[0, 0, 10, 10], [10, 0, 20, 10], [20, 0, 30, 10]]],
            "merged_cells": [{"cell_id": "r1_c1", "row_index": 1, "column_index": 1, "row_span": 2, "column_span": 1, "merge_type": "vertical", "covered_cells": [[2, 1]]}],
            "cell_coverage": {"2_1": ["r1_c1"]},
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [2]},
                {"row_index": 1, "is_header": False, "source_pages": [2]},
                {
                    "row_index": 2,
                    "is_header": False,
                    "source_pages": [3],
                    "recovered_cells": [{"column_index": 1, "recovery_status": "recovered", "recovered_value": "Toán"}],
                },
            ],
        },
    }
    before = deepcopy(table["content"])
    res = TableStructureAnalyzer().analyze(table)
    after = res["content"]

    for immutable_key in (
        "rows_raw",
        "rows_raw_stitched",
        "rows_after_merge_resolution",
        "rows_normalized",
        "cell_geometry_raw",
        "merged_cells",
        "cell_coverage",
    ):
        assert after[immutable_key] == before[immutable_key]

    assert after["row_metadata"][2]["recovered_cells"] == before["row_metadata"][2]["recovered_cells"]


def test_row_roles_data_method_vs_wrapped_continuation():
    table = {
        "table_id": "row_roles",
        "page": 31,
        "content": {
            "rows_after_merge_resolution": [
                ["TT", "Mã ngành", "Phương thức", "Điểm trúng tuyển"],
                ["1.", "7480201", "100 - THPT", "20.75"],
                ["1.", "7480201", "200 - Học bạ", "25.36"],
                ["", "", "ghi chú kéo dài", ""],
                ["", "", "", ""],
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [31]},
                {"row_index": 1, "is_header": False, "source_pages": [31]},
                {"row_index": 2, "is_header": False, "source_pages": [31]},
                {"row_index": 3, "is_header": False, "is_wrapped_continuation": True, "source_pages": [31]},
                {"row_index": 4, "is_header": False, "source_pages": [31]},
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    metas = res["content"]["row_metadata"]
    assert metas[0]["row_role"] == "header"
    assert metas[1]["row_role"] == "data" and metas[1]["entity_relation"] == "new_entity"
    assert metas[2]["row_role"] == "data" and metas[2]["entity_relation"] == "continuation_of_previous_entity"
    assert metas[3]["row_role"] == "wrapped_continuation"
    assert metas[4]["row_role"] == "empty"


def test_unknown_column_role_not_forced():
    table = {
        "table_id": "unknown_col",
        "page": 1,
        "content": {
            "rows_after_merge_resolution": [
                ["STT", "Thông tin đặc biệt XYZ"],
                ["1.", "abc"],
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [1]},
                {"row_index": 1, "is_header": False, "source_pages": [1]},
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    assert res["content"]["column_analysis"][1]["role"] == "unknown"


def test_row_roles_same_major_code_same_stt_different_method():
    table = {
        "table_id": "same_code_same_stt",
        "page": 31,
        "content": {
            "rows_after_merge_resolution": [
                ["TT", "Mã ngành", "Phương thức", "Điểm trúng tuyển"],
                ["1.", "7480201", "100 - THPT", "20.75"],
                ["1.", "7480201", "200 - Học bạ", "25.36"],
                ["1.", "7480201", "301 - Tuyển thẳng", ""],
            ],
            "row_metadata": [
                {"row_index": i, "is_header": i == 0, "source_pages": [31]}
                for i in range(4)
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    metas = res["content"]["row_metadata"]
    assert metas[1]["row_role"] == "data" and metas[1]["entity_relation"] == "new_entity"
    assert metas[2]["row_role"] == "data" and metas[2]["entity_relation"] == "continuation_of_previous_entity"
    assert metas[3]["row_role"] == "data" and metas[3]["entity_relation"] == "continuation_of_previous_entity"


def test_row_roles_different_major_code_even_with_same_stt_is_new_entity():
    table = {
        "table_id": "diff_code_same_stt",
        "page": 4,
        "content": {
            "rows_after_merge_resolution": [
                ["TT", "Mã ngành", "Tên ngành"],
                ["6", "7510203", "Công nghệ kỹ thuật cơ điện tử"],
                ["6", "7510303", "Công nghệ kỹ thuật điều khiển và tự động hóa"],
            ],
            "row_metadata": [
                {"row_index": i, "is_header": i == 0, "source_pages": [4]}
                for i in range(3)
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    metas = res["content"]["row_metadata"]
    assert metas[1]["entity_relation"] == "new_entity"
    assert metas[2]["entity_relation"] == "new_entity"


def test_row_roles_wrapped_and_empty_rows_between_entities_preserve_context():
    table = {
        "table_id": "intervening_rows",
        "page": 31,
        "content": {
            "rows_after_merge_resolution": [
                ["TT", "Mã ngành", "Phương thức", "Điểm trúng tuyển"],
                ["1.", "7480201", "100 - THPT", "20.75"],
                ["", "", "ghi chú kéo dài của 100", ""],
                ["", "", "", ""],
                ["1.", "7480201", "200 - Học bạ", "25.36"],
                ["2.", "7510103", "100 - THPT", "17.91"],
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [31]},
                {"row_index": 1, "is_header": False, "source_pages": [31]},
                {"row_index": 2, "is_header": False, "is_wrapped_continuation": True, "source_pages": [31]},
                {"row_index": 3, "is_header": False, "source_pages": [31]},
                {"row_index": 4, "is_header": False, "source_pages": [31]},
                {"row_index": 5, "is_header": False, "source_pages": [31]},
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    metas = res["content"]["row_metadata"]
    assert metas[1]["entity_relation"] == "new_entity"
    assert metas[2]["row_role"] == "wrapped_continuation"
    assert metas[2]["entity_relation"] == "continuation_of_previous_entity"
    assert metas[3]["row_role"] == "empty"
    assert metas[4]["row_role"] == "data" and metas[4]["entity_relation"] == "continuation_of_previous_entity"
    assert metas[5]["row_role"] == "data" and metas[5]["entity_relation"] == "new_entity"


def test_row_roles_without_major_code_and_stt_returns_unknown():
    table = {
        "table_id": "no_code_no_stt",
        "page": 1,
        "content": {
            "rows_after_merge_resolution": [
                ["Hạng mục", "Mô tả"],
                ["Mục A", "Chi tiết A"],
                ["Mục B", "Chi tiết B"],
            ],
            "row_metadata": [
                {"row_index": i, "is_header": i == 0, "source_pages": [1]}
                for i in range(3)
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    metas = res["content"]["row_metadata"]
    assert metas[1]["row_role"] == "data" and metas[1]["entity_relation"] == "unknown"
    assert metas[2]["row_role"] == "data" and metas[2]["entity_relation"] == "unknown"


def test_row_roles_table_without_stt_column_does_not_treat_col0_as_stt():
    table = {
        "table_id": "no_stt_col",
        "page": 1,
        "content": {
            "rows_after_merge_resolution": [
                ["Phương thức", "Ngành", "Chỉ tiêu"],
                ["100", "CNTT", "150"],
                ["100", "KTPM", "100"],
            ],
            "row_metadata": [
                {"row_index": i, "is_header": i == 0, "source_pages": [1]}
                for i in range(3)
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    metas = res["content"]["row_metadata"]
    # Without an STT column or major_code column, "100" in col 0 must NOT trigger STT continuation.
    assert metas[2]["entity_relation"] == "unknown"


def test_row_roles_admission_code_with_non_major_codes_is_not_treated_as_major_id():
    table = {
        "table_id": "non_major_admission_code",
        "page": 1,
        "content": {
            "rows_after_merge_resolution": [
                ["Mã xét tuyển", "Phương thức", "Chỉ tiêu"],
                ["HB01", "Học bạ", "50"],
                ["HB01", "Học bạ", "60"],
            ],
            "row_metadata": [
                {"row_index": i, "is_header": i == 0, "source_pages": [1]}
                for i in range(3)
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    metas = res["content"]["row_metadata"]
    assert metas[2]["entity_relation"] == "unknown"


def test_row_roles_stt_not_at_col0_still_recognized():
    table = {
        "table_id": "stt_at_col1",
        "page": 1,
        "content": {
            "rows_after_merge_resolution": [
                ["Ghi chú", "STT", "Phương thức", "Chỉ tiêu"],
                ["", "1.", "100 - THPT", "50"],
                ["", "1.", "200 - Học bạ", "60"],
                ["", "2.", "100 - THPT", "70"],
            ],
            "row_metadata": [
                {"row_index": i, "is_header": i == 0, "source_pages": [1]}
                for i in range(4)
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    metas = res["content"]["row_metadata"]
    assert metas[1]["entity_relation"] == "new_entity"
    assert metas[2]["entity_relation"] == "continuation_of_previous_entity"
    assert metas[3]["entity_relation"] == "new_entity"


def test_row_roles_7_digit_admission_code_without_major_code_returns_unknown():
    table = {
        "table_id": "admission_code_7_digits_only",
        "page": 1,
        "content": {
            "rows_after_merge_resolution": [
                ["Mã xét tuyển", "Phương thức", "Chỉ tiêu"],
                ["7480201", "100 - THPT", "100"],
                ["7480201", "200 - Học bạ", "50"],
            ],
            "row_metadata": [
                {"row_index": i, "is_header": i == 0, "source_pages": [1]}
                for i in range(3)
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    metas = res["content"]["row_metadata"]
    assert metas[2]["entity_relation"] == "unknown"


def test_p43_column_roles_and_conflict_detection():
    table = {
        "table_id": "col_roles_p43",
        "page": 31,
        "content": {
            "rows_after_merge_resolution": [
                ["Mã ngành", "Mã xét tuyển", "Năm 2025", "Năm 2024"],
                ["Mã ngành", "Mã xét tuyển", "Chỉ tiêu", "Điểm chuẩn"],
                ["7480201", "7480201", "150", "24.5"],
                ["7510103", "7510103", "100", "21.0"],
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [31]},
                {"row_index": 1, "is_header": True, "source_pages": [31]},
                {"row_index": 2, "is_header": False, "source_pages": [31]},
                {"row_index": 3, "is_header": False, "source_pages": [31]},
            ],
        },
    }
    before_rows = deepcopy(table["content"]["rows_after_merge_resolution"])
    res = TableStructureAnalyzer().analyze(table)
    cols = res["content"]["column_analysis"]

    assert cols[0]["role"] == "major_code"
    assert cols[0]["header_role"] == "major_code"
    assert cols[0]["has_role_conflict"] is False

    # Header "Mã xét tuyển" with 7-digit data -> keep admission_code and record conflict.
    assert cols[1]["role"] == "admission_code"
    assert cols[1]["header_role"] == "admission_code"
    assert cols[1]["data_role"] == "major_code"
    assert cols[1]["has_role_conflict"] is True

    assert cols[2]["role"] == "quota"
    assert cols[3]["role"] == "admission_score"
    assert "column_index" in cols[0] and "role" in cols[0]
    assert res["content"]["rows_after_merge_resolution"] == before_rows


def test_p43_headerless_7_digit_column_not_promoted_to_major_code():
    table = {
        "table_id": "headerless_codes",
        "page": 13,
        "content": {
            "rows_after_merge_resolution": [
                ["7480201", "Dữ liệu A"],
                ["7510103", "Dữ liệu B"],
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": False, "source_pages": [13]},
                {"row_index": 1, "is_header": False, "source_pages": [13]},
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    cols = res["content"]["column_analysis"]
    assert cols[0]["header_role"] == "unknown"
    assert cols[0]["role"] == "unknown"
    assert cols[1]["role"] == "unknown"


def test_p44_identity_preserved_across_unmerged_method_and_score_rows():
    table = {
        "table_id": "preserve_identity_p44",
        "page": 31,
        "content": {
            "rows_after_merge_resolution": [
                ["TT", "Mã ngành", "Phương thức", "Điểm chuẩn"],
                ["1.", "7480201", "100 - THPT", "20.75"],
                ["", "", "200 - Học bạ", "25.36"],
                ["", "", "301 - Tuyển thẳng", "24.00"],
                ["2.", "7510103", "100 - THPT", "17.91"],
            ],
            "row_metadata": [
                {"row_index": i, "is_header": i == 0, "source_pages": [31]}
                for i in range(5)
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    metas = res["content"]["row_metadata"]
    assert metas[1]["entity_relation"] == "new_entity"
    # Rows 2 and 3 lack STT/major_code but must NOT erase row 1's identity.
    assert metas[2]["row_role"] == "data" and metas[2]["entity_relation"] == "continuation_of_previous_entity"
    assert metas[3]["row_role"] == "data" and metas[3]["entity_relation"] == "continuation_of_previous_entity"
    # Row 4 introduces a new major_code and STT.
    assert metas[4]["row_role"] == "data" and metas[4]["entity_relation"] == "new_entity"


def test_p44_group_and_header_rows_do_not_inherit_or_break_identity():
    table = {
        "table_id": "group_and_header_p44",
        "page": 1,
        "content": {
            "rows_after_merge_resolution": [
                ["TT", "Mã ngành", "Phương thức", "Chỉ tiêu"],
                ["1.", "7480201", "100 - THPT", "150"],
                ["Nhóm ngành Kỹ thuật", "", "", ""],
                ["", "", "", ""],
                ["1.", "7480201", "200 - Học bạ", "50"],
            ],
            "merged_cells": [
                {
                    "cell_id": "r2_c0",
                    "row_index": 2,
                    "column_index": 0,
                    "row_span": 1,
                    "column_span": 4,
                    "merge_type": "horizontal",
                    "covered_cells": [[2, 1], [2, 2], [2, 3]],
                }
            ],
            "row_metadata": [
                {"row_index": i, "is_header": i == 0, "source_pages": [1], "source_row_indices": [i]}
                for i in range(5)
            ],
        },
    }
    before_rows = deepcopy(table["content"]["rows_after_merge_resolution"])
    before_merges = deepcopy(table["content"]["merged_cells"])
    res = TableStructureAnalyzer().analyze(table)
    metas = res["content"]["row_metadata"]

    assert metas[2]["row_role"] == "group"
    assert metas[2]["entity_relation"] == "unknown"
    assert metas[3]["row_role"] == "empty"
    assert metas[4]["row_role"] == "data"
    assert metas[4]["entity_relation"] == "continuation_of_previous_entity"
    assert res["content"]["rows_after_merge_resolution"] == before_rows
    assert res["content"]["merged_cells"] == before_merges


# =====================================================================
# P4.5: LogicalTableChainAnalyzer Tests
# =====================================================================


def _make_chain(
    chain_id: str,
    pages: list[int],
    section: str | None = "4. Số lượng tuyển sinh",
    bbox: list[float] | None = None,
    rows: list[list[str]] | None = None,
    has_header: bool = True,
    col_analysis: list[dict] | None = None,
) -> dict:
    rows = rows or [["TT", "Ngành", "Chỉ tiêu"], ["1", "CNTT", "100"]]
    hdr_indices = [0] if has_header else []
    return {
        "type": "table",
        "chain_id": chain_id,
        "table_id": chain_id.replace("chain_", ""),
        "source_pages": pages,
        "page": pages[0] if pages else 1,
        "section": section,
        "bbox": bbox if bbox is not None else [42.5, 100.0, 788.2, 500.0],
        "content": {
            "rows_after_merge_resolution": rows,
            "rows_normalized": deepcopy(rows),
            "header_row_indices": hdr_indices,
            "column_headers": list(rows[0]) if has_header else [""] * len(rows[0]),
            "column_analysis": col_analysis if col_analysis is not None else [],
            "row_metadata": [
                {"row_index": i, "is_header": i in hdr_indices, "source_pages": [pages[0]]}
                for i in range(len(rows))
            ],
        },
    }


def test_p45_real_chains_p9_p13_p17_form_one_logical_table_group():
    if not JSON_PATH.exists():
        return
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    tables = [b for b in data["blocks"] if b.get("type") == "table"]
    before = deepcopy(tables)

    res = LogicalTableChainAnalyzer().analyze(tables)
    pairs = {
        (p["previous_chain_id"], p["current_chain_id"]): p
        for p in res["pairwise_relations"]
    }

    assert pairs[("chain_p9_t0", "chain_p13_t0")]["relation"] == "same_logical_table"
    assert pairs[("chain_p13_t0", "chain_p17_t0")]["relation"] == "same_logical_table"
    assert any(
        g["chain_ids"] == ["chain_p9_t0", "chain_p13_t0", "chain_p17_t0"]
        for g in res["logical_table_groups"]
    )
    assert tables == before  # Input chains untouched


def test_p45_same_column_count_alone_is_insufficient():
    c1 = _make_chain("c1", [1], section=None, bbox=None, has_header=False, rows=[["A", "B", "C"]])
    c2 = _make_chain("c2", [5], section=None, bbox=None, has_header=False, rows=[["D", "E", "F"]])
    res = LogicalTableChainAnalyzer().analyze([c1, c2])
    pair = res["pairwise_relations"][0]
    assert pair["relation"] != "same_logical_table"
    assert res["logical_table_groups"] == []


def test_p45_hard_conflicts_reject_pair():
    c_base = _make_chain("c1", [1, 2], section="Mục 1", bbox=[40.0, 100.0, 500.0, 500.0])

    # Different section
    c_diff_sec = _make_chain("c2", [3], section="Mục 2", bbox=[40.0, 100.0, 500.0, 500.0], has_header=False, rows=[["2", "KTPM", "50"]])
    r_sec = LogicalTableChainAnalyzer().analyze([c_base, c_diff_sec])["pairwise_relations"][0]
    assert r_sec["relation"] == "different_logical_table"
    assert "different_section" in r_sec["rejected_evidence"]

    # Different column count
    c_diff_col = _make_chain("c3", [3], section="Mục 1", bbox=[40.0, 100.0, 500.0, 500.0], has_header=False, rows=[["2", "KTPM"]])
    r_col = LogicalTableChainAnalyzer().analyze([c_base, c_diff_col])["pairwise_relations"][0]
    assert r_col["relation"] == "different_logical_table"
    assert "different_column_count" in r_col["rejected_evidence"]

    # Different horizontal bbox
    c_diff_bbox = _make_chain("c4", [3], section="Mục 1", bbox=[100.0, 100.0, 300.0, 500.0], has_header=False, rows=[["2", "KTPM", "50"]])
    r_bbox = LogicalTableChainAnalyzer().analyze([c_base, c_diff_bbox])["pairwise_relations"][0]
    assert r_bbox["relation"] == "different_logical_table"
    assert "different_horizontal_bbox" in r_bbox["rejected_evidence"]


def test_p45_compatible_headers_and_missing_stt_still_compatible():
    c1 = _make_chain("c1", [1], rows=[["Ngành", "Chỉ tiêu"], ["CNTT", "100"]], has_header=True)
    c2 = _make_chain("c2", [2], rows=[["Ngành", "Chỉ tiêu"], ["KTPM", "80"]], has_header=True)
    res = LogicalTableChainAnalyzer().analyze([c1, c2])
    pair = res["pairwise_relations"][0]
    assert pair["relation"] == "same_logical_table"
    assert "header_compatibility" in pair["matched_evidence"]
    assert "stt_continuity_unknown" in pair["unknown_evidence"]


def test_p45_missing_local_header_in_second_chain_is_neutral_not_conflict():
    c1 = _make_chain("c1", [1], rows=[["TT", "Ngành", "Chỉ tiêu"], ["1", "CNTT", "100"]], has_header=True)
    c2 = _make_chain("c2", [2], rows=[["2", "KTPM", "80"]], has_header=False)
    res = LogicalTableChainAnalyzer().analyze([c1, c2])
    pair = res["pairwise_relations"][0]
    assert pair["relation"] == "same_logical_table"
    assert "current_chain_has_no_local_header" in pair["unknown_evidence"]
    assert "incompatible_local_headers" not in pair["rejected_evidence"]


def test_p45_admission_code_and_7_digit_regex_never_used_as_entity_continuity():
    c1 = _make_chain(
        "c1", [1],
        rows=[["Mã xét tuyển", "Chỉ tiêu"], ["7480201", "100"]],
        col_analysis=[
            {"column_index": 0, "role": "admission_code"},
            {"column_index": 1, "role": "quota"},
        ],
    )
    c2 = _make_chain(
        "c2", [2],
        rows=[["Mã xét tuyển", "Chỉ tiêu"], ["7510103", "80"]],
        col_analysis=[
            {"column_index": 0, "role": "admission_code"},
            {"column_index": 1, "role": "quota"},
        ],
    )
    res = LogicalTableChainAnalyzer().analyze([c1, c2])
    pair = res["pairwise_relations"][0]
    assert "entity_continuity" not in pair["matched_evidence"]
    assert "entity_continuity_unknown" in pair["unknown_evidence"]


def test_p45_missing_optional_metadata_non_adjacent_unknown_and_determinism():
    # Minimal chains missing optional metadata
    c1 = {"chain_id": "c1", "source_pages": [1], "section": "Mục 1", "bbox": [40, 100, 500, 500], "content": {"rows_normalized": [["TT", "Tên"], ["1", "A"]]}}
    c2 = {"chain_id": "c2", "source_pages": [3], "section": "Mục 1", "bbox": [40, 100, 500, 500], "content": {"rows_normalized": [["2", "B"]]}}
    analyzer = LogicalTableChainAnalyzer()
    res1 = analyzer.analyze([c1, c2])
    res2 = analyzer.analyze([c1, c2])

    assert res1 == res2  # Deterministic
    pair = res1["pairwise_relations"][0]
    assert pair["relation"] == "unknown"  # Non-adjacent (page 1 -> 3), score=65 -> unknown
    assert res1["logical_table_groups"] == []
    assert res1["unassigned_chains"] == ["c1", "c2"]


# =====================================================================
# P4.6.2a: RowRoleAnalyzer Effective Schema Consumption Tests
# =====================================================================


def test_p462a_without_optional_args_preserves_existing_behavior():
    rows = [
        ["TT", "Mã ngành", "Chỉ tiêu"],
        ["1.", "7480201", "150"],
        ["1.", "7480201", "50"],
    ]
    meta = [{"row_index": i, "is_header": i == 0, "source_pages": [1]} for i in range(3)]
    col_analysis = [
        {"column_index": 0, "role": "stt"},
        {"column_index": 1, "role": "major_code"},
        {"column_index": 2, "role": "quota"},
    ]
    updated, warnings = RowRoleAnalyzer().analyze(rows, meta, [0], col_analysis)
    assert warnings == []
    assert updated[1]["entity_relation"] == "new_entity"
    assert updated[2]["entity_relation"] == "continuation_of_previous_entity"
    assert updated[1]["row_role_schema_source"] == "local"
    assert updated[1]["row_role_schema_source_chain_id"] is None


def test_p462a_inherited_schema_identifies_stt_and_major_code_when_local_unknown():
    rows = [
        ["2", "7510203", "Ngành A", "100"],
        ["2", "7510203", "Ngành A - PT2", "50"],
        ["3", "7510301", "Ngành B", "80"],
    ]
    meta = [{"row_index": i, "is_header": False, "source_pages": [6]} for i in range(3)]
    local_cols = [
        {"column_index": 0, "role": "unknown"},
        {"column_index": 1, "role": "unknown"},
        {"column_index": 2, "role": "unknown"},
        {"column_index": 3, "role": "unknown"},
    ]
    effective_schema = [
        {"column_index": 0, "role": "stt"},
        {"column_index": 1, "role": "major_code"},
        {"column_index": 2, "role": "major_name"},
        {"column_index": 3, "role": "quota"},
    ]
    provenance = {
        "status": "inherited",
        "logical_table_id": "logical_table_001",
        "source_chain_id": "chain_p5_t1",
        "source_header_row_indices": [0],
    }

    local_snapshot = deepcopy(local_cols)
    updated, warnings = RowRoleAnalyzer().analyze(
        rows,
        meta,
        [],  # local header_row_indices remain empty; row 0 is data!
        local_cols,
        effective_column_schema=effective_schema,
        header_provenance=provenance,
    )
    assert warnings == []
    assert local_cols == local_snapshot
    assert updated[0]["row_role"] == "data"
    assert updated[0]["entity_relation"] == "new_entity"
    assert updated[0]["classification_confidence"] == "high"
    assert updated[1]["entity_relation"] == "continuation_of_previous_entity"
    assert updated[2]["entity_relation"] == "new_entity"
    assert updated[0]["row_role_schema_source"] == "inherited"
    assert updated[0]["row_role_schema_source_chain_id"] == "chain_p5_t1"


def test_p462a_inherited_admission_code_is_never_treated_as_major_code():
    rows = [
        ["7480201", "Ngành A", "100"],
        ["7480201", "Ngành A - PT2", "50"],
    ]
    meta = [{"row_index": i, "is_header": False, "source_pages": [13]} for i in range(2)]
    local_cols = [{"column_index": i, "role": "unknown"} for i in range(3)]
    effective_schema = [
        {"column_index": 0, "role": "admission_code"},
        {"column_index": 1, "role": "major_name"},
        {"column_index": 2, "role": "quota"},
    ]
    provenance = {"status": "inherited", "source_chain_id": "chain_p9_t0"}

    updated, _ = RowRoleAnalyzer().analyze(
        rows, meta, [], local_cols,
        effective_column_schema=effective_schema,
        header_provenance=provenance,
    )
    assert updated[0]["entity_relation"] == "unknown"
    assert updated[1]["entity_relation"] == "unknown"


def test_p462a_conflicting_local_and_inherited_roles_emit_warning_and_fallback():
    rows = [
        ["1", "7480201", "100"],
        ["1", "7480201", "50"],
    ]
    meta = [{"row_index": i, "is_header": False, "source_pages": [6]} for i in range(2)]
    local_cols = [
        {"column_index": 0, "role": "stt"},
        {"column_index": 1, "role": "admission_code"},
        {"column_index": 2, "role": "unknown"},
    ]
    effective_schema = [
        {"column_index": 0, "role": "stt"},
        {"column_index": 1, "role": "major_code"},  # conflicts with local admission_code
        {"column_index": 2, "role": "quota"},
    ]
    provenance = {"status": "inherited", "source_chain_id": "chain_p5_t1"}

    updated, warnings = RowRoleAnalyzer().analyze(
        rows, meta, [], local_cols,
        effective_column_schema=effective_schema,
        header_provenance=provenance,
    )
    assert any("schema_role_conflict_at_col_1" in w for w in warnings)
    # Col 0 agrees ("stt"), Col 1 conflicts -> falls back to "unknown" (so STT is still used, not major_code)
    assert updated[1]["entity_relation"] == "continuation_of_previous_entity"
    assert updated[1]["classification_confidence"] == "medium"


def test_p462a_invalid_schema_mismatch_or_missing_provenance_falls_back_to_local():
    rows = [["1", "7480201", "100"], ["1", "7480201", "50"]]
    meta = [{"row_index": i, "is_header": False, "source_pages": [6]} for i in range(2)]
    local_cols = [{"column_index": i, "role": "unknown"} for i in range(3)]

    # 1. Missing provenance
    u1, _ = RowRoleAnalyzer().analyze(
        rows, meta, [], local_cols,
        effective_column_schema=[{"column_index": i, "role": "major_code"} for i in range(3)],
        header_provenance=None,
    )
    assert u1[0]["row_role_schema_source"] == "local"
    assert u1[1]["entity_relation"] == "unknown"

    # 2. Column count mismatch
    u2, _ = RowRoleAnalyzer().analyze(
        rows, meta, [], local_cols,
        effective_column_schema=[{"column_index": 0, "role": "stt"}],
        header_provenance={"status": "inherited", "source_chain_id": "chain_p5_t1"},
    )
    assert u2[0]["row_role_schema_source"] == "local"
    assert u2[1]["entity_relation"] == "unknown"

    # 3. Duplicate column_index in effective schema
    u3, _ = RowRoleAnalyzer().analyze(
        rows, meta, [], local_cols,
        effective_column_schema=[
            {"column_index": 0, "role": "stt"},
            {"column_index": 0, "role": "major_code"},
            {"column_index": 2, "role": "quota"},
        ],
        header_provenance={"status": "inherited", "source_chain_id": "chain_p5_t1"},
    )
    assert u3[0]["row_role_schema_source"] == "local"


def test_p462a_idempotent_repeated_execution():
    rows = [["2", "7510203", "100"], ["2", "7510203", "50"]]
    meta = [{"row_index": i, "is_header": False, "source_pages": [6]} for i in range(2)]
    local_cols = [{"column_index": i, "role": "unknown"} for i in range(3)]
    effective_schema = [
        {"column_index": 0, "role": "stt"},
        {"column_index": 1, "role": "major_code"},
        {"column_index": 2, "role": "quota"},
    ]
    provenance = {"status": "inherited", "source_chain_id": "chain_p5_t1"}

    analyzer = RowRoleAnalyzer()
    res1, w1 = analyzer.analyze(
        rows, meta, [], local_cols,
        effective_column_schema=effective_schema,
        header_provenance=provenance,
    )
    res2, w2 = analyzer.analyze(
        rows, deepcopy(res1), [], local_cols,
        effective_column_schema=effective_schema,
        header_provenance=provenance,
    )
    assert res1 == res2
    assert w1 == w2


# =====================================================================
# P4.6.2b: TableStructureAnalyzer.reanalyze_rows_with_effective_schema
# =====================================================================


def _make_inherited_table_fixture(
    status: str = "inherited",
    effective_schema: list[dict] | None = None,
    with_conflict: bool = False,
) -> dict:
    rows = [
        ["2", "7510203", "Công nghệ kỹ thuật cơ điện tử", "100"],
        ["2", "7510203", "Công nghệ kỹ thuật cơ điện tử (PT2)", "50"],
        ["3", "7510301", "Công nghệ kỹ thuật điện", "80"],
    ]
    local_col_analysis = [
        {"column_index": 0, "header": "", "role": "unknown"},
        {"column_index": 1, "header": "", "role": "admission_code" if with_conflict else "unknown"},
        {"column_index": 2, "header": "", "role": "unknown"},
        {"column_index": 3, "header": "", "role": "unknown"},
    ]
    if effective_schema is None:
        effective_schema = [
            {"column_index": 0, "header": "TT", "role": "stt"},
            {"column_index": 1, "header": "Mã ngành", "role": "major_code"},
            {"column_index": 2, "header": "Tên ngành", "role": "major_name"},
            {"column_index": 3, "header": "Chỉ tiêu", "role": "quota"},
        ]
    return {
        "table_id": "p6_t0",
        "chain_id": "chain_p6_t0",
        "page": 6,
        "content": {
            "rows_raw": deepcopy(rows),
            "rows_after_merge_resolution": deepcopy(rows),
            "rows_normalized": deepcopy(rows),
            "cell_geometry_raw": [[[0, 0, 10, 10]] * 4 for _ in rows],
            "merged_cells": [],
            "header_row_indices": [],
            "column_headers": ["", "", "", ""],
            "header_analysis": {
                "status": "no_header_detected",
                "header_row_indices": [],
                "header_depth": 0,
                "detection_source": "none",
                "warnings": ["no_header_detected"],
            },
            "column_analysis": local_col_analysis,
            "row_metadata": [
                {
                    "row_index": i,
                    "is_header": False,
                    "source_pages": [6],
                    "row_role": "data",
                    "entity_relation": "unknown",
                    "recovered_cells": [{"column_index": 2, "recovery_status": "recovered"}] if i == 0 else [],
                }
                for i in range(3)
            ],
            "structure_warnings": ["no_header_detected"],
            "effective_column_headers": ["TT", "Mã ngành", "Tên ngành", "Chỉ tiêu"],
            "effective_column_schema": effective_schema,
            "header_provenance": {
                "status": status,
                "logical_table_id": "logical_table_001" if status == "inherited" else None,
                "source_chain_id": "chain_p5_t1" if status == "inherited" else None,
                "source_header_row_indices": [0] if status == "inherited" else [],
            },
        },
    }


def test_p462b_inherited_table_reanalyzed_preserving_local_and_p3_provenance():
    table = _make_inherited_table_fixture(status="inherited")
    before_rows = deepcopy(table["content"]["rows_after_merge_resolution"])
    before_geom = deepcopy(table["content"]["cell_geometry_raw"])
    before_col_analysis = deepcopy(table["content"]["column_analysis"])
    before_hdr_indices = deepcopy(table["content"]["header_row_indices"])
    before_col_headers = deepcopy(table["content"]["column_headers"])

    res = TableStructureAnalyzer().reanalyze_rows_with_effective_schema(table)
    metas = res["content"]["row_metadata"]

    # Row 0 must remain data (using local header_row_indices=[], NOT source [0]).
    assert metas[0]["row_role"] == "data"
    assert metas[0]["entity_relation"] == "new_entity"
    assert metas[0]["recovered_cells"] == [{"column_index": 2, "recovery_status": "recovered"}]
    assert metas[0]["row_role_schema_source"] == "inherited"
    assert metas[0]["row_role_schema_source_chain_id"] == "chain_p5_t1"

    assert metas[1]["entity_relation"] == "continuation_of_previous_entity"
    assert metas[2]["entity_relation"] == "new_entity"

    # Local fields, rows, and geometry remain untouched.
    assert res["content"]["rows_after_merge_resolution"] == before_rows
    assert res["content"]["cell_geometry_raw"] == before_geom
    assert res["content"]["column_analysis"] == before_col_analysis
    assert res["content"]["header_row_indices"] == before_hdr_indices
    assert res["content"]["column_headers"] == before_col_headers
    assert "no_header_detected" in res["content"]["structure_warnings"]


def test_p462b_local_and_unknown_and_invalid_schema_tables_are_skipped():
    analyzer = TableStructureAnalyzer()

    for status in ("local", "unknown"):
        tbl = _make_inherited_table_fixture(status=status)
        before = deepcopy(tbl)
        res = analyzer.reanalyze_rows_with_effective_schema(tbl)
        assert res == before

    # Missing effective_column_schema
    tbl_missing = _make_inherited_table_fixture(status="inherited", effective_schema=[])
    before_missing = deepcopy(tbl_missing)
    assert analyzer.reanalyze_rows_with_effective_schema(tbl_missing) == before_missing

    # Invalid effective_column_schema (wrong column count)
    tbl_invalid = _make_inherited_table_fixture(
        status="inherited",
        effective_schema=[{"column_index": 0, "role": "stt"}],
    )
    before_invalid = deepcopy(tbl_invalid)
    assert analyzer.reanalyze_rows_with_effective_schema(tbl_invalid) == before_invalid


def test_p462b_conflict_warnings_preserved_and_idempotent_across_reruns():
    table = _make_inherited_table_fixture(status="inherited", with_conflict=True)
    analyzer = TableStructureAnalyzer()

    res1 = analyzer.reanalyze_rows_with_effective_schema(deepcopy(table))
    warnings1 = list(res1["content"]["structure_warnings"])
    assert "no_header_detected" in warnings1
    assert any("schema_role_conflict_at_col_1" in w for w in warnings1)

    res2 = analyzer.reanalyze_rows_with_effective_schema(deepcopy(res1))
    assert res2["content"]["row_metadata"] == res1["content"]["row_metadata"]
    assert res2["content"]["structure_warnings"] == res1["content"]["structure_warnings"]
    assert len(res2["content"]["structure_warnings"]) == len(warnings1)


def test_regression_real_fixtures_p31_p4_p24():
    if not JSON_PATH.exists():
        return

    analyzer = TableStructureAnalyzer()
    for tid in ("chain_p31_t0", "chain_p4_t0", "chain_p24_t1"):
        # Load by chain_id or table_id
        with open(JSON_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        table = next(
            b for b in data["blocks"]
            if b.get("chain_id") == tid or b.get("table_id") == tid.replace("chain_", "")
        )
        before = deepcopy(table["content"])
        res = analyzer.analyze(table)
        after = res["content"]

        # P2/P3 immutability
        for key in (
            "rows_raw",
            "rows_raw_stitched",
            "rows_after_merge_resolution",
            "rows_normalized",
            "cell_geometry_raw",
            "merged_cells",
            "cell_coverage",
        ):
            assert after[key] == before[key]

        # Idempotent re-run
        res2 = analyzer.analyze(deepcopy(res))
        assert res2["content"]["header_analysis"] == after["header_analysis"]
        assert res2["content"]["column_analysis"] == after["column_analysis"]

    # Specific checks on chain_p31_t0
    p31 = _load_real_table("p31_t0")
    p31_res = analyzer.analyze(p31)
    assert p31_res["content"]["header_analysis"]["header_row_indices"] == [0, 1]
    assert p31_res["content"]["header_analysis"]["header_depth"] == 2
    p31_roles = [c["role"] for c in p31_res["content"]["column_analysis"]]
    assert p31_roles[0] == "stt"
    assert p31_roles[5] == "admission_method"
    assert p31_roles[6] == "quota"
    assert p31_roles[7] == "enrollment_count"
    assert p31_roles[8] == "admission_score"


# ---------------- P4.10b: Structural header detection tests ----------------


def test_p410b_01_structural_header_with_horizontal_merges():
    rows = [
        ["Nhóm", "Mức A", "Mức B", "Mức B", "Mức C", "Mức C"],
        ["Loại 1", "5.0", "5.5", "6.0", "7.0", "8.0"],
        ["Loại 2", "5.5", "6-6.5", "7-7.5", "8.5-9", "9.5"],
    ]
    table = {
        "table_id": "matrix_hmerge",
        "page": 1,
        "content": {
            "rows_after_merge_resolution": deepcopy(rows),
            "merged_cells": [
                {"cell_id": "r0_c2", "row_index": 0, "column_index": 2, "row_span": 1, "column_span": 2, "merge_type": "horizontal"},
                {"cell_id": "r0_c4", "row_index": 0, "column_index": 4, "row_span": 1, "column_span": 2, "merge_type": "horizontal"},
            ],
            "row_metadata": [
                {"row_index": i, "is_header": (i == 0), "source_pages": [1], "source_row_indices": [i]}
                for i in range(len(rows))
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    ha = res["content"]["header_analysis"]
    assert ha["status"] == "detected"
    assert ha["header_row_indices"] == [0]
    assert ha["detection_source"] == "structural_contrast"
    assert res["content"]["column_headers"] == ["Nhóm", "Mức A", "Mức B", "Mức B", "Mức C", "Mức C"]


def test_p410b_02_numeric_contrast_without_horizontal_merge():
    # Strong matrix contrast without merges -> accepted.
    matrix_rows = [
        ["Hạng mục", "Mức 1", "Mức 2", "Mức 3"],
        ["Tiêu chuẩn X", "5.0", "6.5", "8.0"],
        ["Tiêu chuẩn Y", "6-6.5", "7-7.5", "9.0"],
    ]
    t_matrix = {
        "table_id": "matrix_no_merge",
        "page": 1,
        "content": {
            "rows_after_merge_resolution": deepcopy(matrix_rows),
            "merged_cells": [],
            "row_metadata": [
                {"row_index": i, "is_header": (i == 0), "source_pages": [1], "source_row_indices": [i]}
                for i in range(len(matrix_rows))
            ],
        },
    }
    res_matrix = TableStructureAnalyzer().analyze(t_matrix)
    assert res_matrix["content"]["header_analysis"]["status"] == "detected"
    assert res_matrix["content"]["header_analysis"]["header_row_indices"] == [0]

    # Weak numeric contrast (mostly text data rows) without merges -> rejected.
    weak_rows = [
        ["Hạng mục", "Mô tả A", "Mô tả B", "Phần phụ"],
        ["Dòng 1", "Nội dung chữ", "Thêm chữ", "10"],
        ["Dòng 2", "Văn bản khác", "Không phải số", "20"],
    ]
    t_weak = {
        "table_id": "weak_no_merge",
        "page": 1,
        "content": {
            "rows_after_merge_resolution": deepcopy(weak_rows),
            "merged_cells": [],
            "row_metadata": [
                {"row_index": i, "is_header": (i == 0), "source_pages": [1], "source_row_indices": [i]}
                for i in range(len(weak_rows))
            ],
        },
    }
    res_weak = TableStructureAnalyzer().analyze(t_weak)
    assert res_weak["content"]["header_analysis"]["status"] == "no_header_detected"
    assert res_weak["content"]["header_row_indices"] == []


def test_p410b_03_headerless_tables_starting_with_stt_remain_no_header():
    analyzer = TableStructureAnalyzer()
    for tid in ("p6_t0", "p13_t0", "p17_t0"):
        table = _load_real_table(tid)
        res = analyzer.analyze(table)
        assert res["content"]["header_analysis"]["status"] == "no_header_detected"
        assert res["content"]["header_row_indices"] == []


def test_p410b_04_headerless_table_with_7_digit_major_code_not_misclassified():
    rows = [
        ["7480201", "Công nghệ thông tin", "Hệ đại trà", "Chính quy"],
        ["7510203", "100", "25.5", "26.0"],
        ["7510205", "120", "24.0", "25.0"],
    ]
    table = {
        "table_id": "code_first",
        "page": 1,
        "content": {
            "rows_after_merge_resolution": deepcopy(rows),
            "merged_cells": [],
            "row_metadata": [
                {"row_index": i, "is_header": (i == 0), "source_pages": [1], "source_row_indices": [i]}
                for i in range(len(rows))
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    assert res["content"]["header_analysis"]["status"] == "no_header_detected"


def test_p410b_05_two_all_text_rows_without_numeric_contrast_not_header():
    rows = [
        ["Cột A", "Cột B", "Cột C"],
        ["Giá trị chữ 1", "Giá trị chữ 2", "Giá trị chữ 3"],
    ]
    table = {
        "table_id": "all_text_2rows",
        "page": 1,
        "content": {
            "rows_after_merge_resolution": deepcopy(rows),
            "merged_cells": [],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [1], "source_row_indices": [0]},
                {"row_index": 1, "is_header": False, "source_pages": [1], "source_row_indices": [1]},
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    assert res["content"]["header_analysis"]["status"] == "no_header_detected"


def test_p410b_06_single_tier_header_chain_p28_t0_unchanged():
    p28 = _load_real_table("p28_t0")
    before_ha = deepcopy(p28["content"]["header_analysis"])
    before_headers = deepcopy(p28["content"]["column_headers"])
    res = TableStructureAnalyzer().analyze(p28)
    assert res["content"]["header_analysis"] == before_ha
    assert res["content"]["column_headers"] == before_headers


def test_p410b_07_multi_tier_header_chain_p31_t0_unchanged():
    p31 = _load_real_table("p31_t0")
    before_ha = deepcopy(p31["content"]["header_analysis"])
    before_headers = deepcopy(p31["content"]["column_headers"])
    before_ca = deepcopy(p31["content"]["column_analysis"])
    res = TableStructureAnalyzer().analyze(p31)
    assert res["content"]["header_analysis"] == before_ha
    assert res["content"]["column_headers"] == before_headers
    assert res["content"]["column_analysis"] == before_ca


def test_p410b_08_existing_heuristic_header_hints_keep_original_detection_source():
    rows = [
        ["STT", "Mã ngành", "Chỉ tiêu", "Điểm chuẩn"],
        ["1", "7480201", "300", "26.5"],
    ]
    table = {
        "table_id": "hints_table",
        "page": 1,
        "content": {
            "rows_after_merge_resolution": deepcopy(rows),
            "merged_cells": [],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [1], "source_row_indices": [0]},
                {"row_index": 1, "is_header": False, "source_pages": [1], "source_row_indices": [1]},
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    assert res["content"]["header_analysis"]["status"] == "detected"
    assert res["content"]["header_analysis"]["detection_source"] == "extraction_position"


def test_p410b_09_empty_rows_and_malformed_merged_cells_handled_safely():
    rows = [
        ["Nhãn", "Mức A", "Mức B", "Mức C"],
        ["", "", "", ""],
        ["Chuẩn 1", "5.0", "6.0", "7.0"],
    ]
    malformed_merges = [
        None,
        "bad",
        {"row_index": "0", "column_span": 2, "merge_type": "horizontal"},
        {"row_index": 0, "column_span": "bad"},
        {"row_index": True, "column_span": True, "merge_type": "horizontal"},
    ]
    table = {
        "table_id": "malformed_merges",
        "page": 1,
        "content": {
            "rows_after_merge_resolution": deepcopy(rows),
            "merged_cells": malformed_merges,
            "row_metadata": [
                {"row_index": i, "is_header": (i == 0), "source_pages": [1], "source_row_indices": [i]}
                for i in range(len(rows))
            ],
        },
    }
    res = TableStructureAnalyzer().analyze(table)
    assert res["content"]["header_analysis"]["status"] == "detected"
    assert res["content"]["header_row_indices"] == [0]

    # Also test merged_cells = None without crashing.
    table_none = deepcopy(table)
    table_none["content"]["merged_cells"] = None
    res_none = TableStructureAnalyzer().analyze(table_none)
    assert res_none["content"]["header_analysis"]["status"] == "detected"


def test_p410b_10_immutability_and_real_chain_p27_t0_acceptance():
    from app.rag.v2.config import ChunkingConfig
    from app.rag.v2.chunking.context_builder import ContextBuilder
    from app.rag.v2.chunking.table_chunker import TableChunker
    from app.rag.v2.ingestion.analyzers.header_inheritance_analyzer import HeaderInheritanceAnalyzer

    p27 = _load_real_table("p27_t0")
    before_raw = deepcopy(p27["content"]["rows_raw"])
    before_norm = deepcopy(p27["content"]["rows_normalized"])
    before_merges = deepcopy(p27["content"]["merged_cells"])

    # Run P4.1-P4.4 -> P4.6.1 on real copy of chain_p27_t0
    TableStructureAnalyzer().analyze(p27)
    HeaderInheritanceAnalyzer().analyze([p27], [])

    assert p27["content"]["rows_raw"] == before_raw
    assert p27["content"]["rows_normalized"] == before_norm
    assert p27["content"]["merged_cells"] == before_merges

    assert p27["content"]["header_row_indices"] == [0]
    assert p27["content"]["header_analysis"]["status"] == "detected"
    assert p27["content"]["header_analysis"]["detection_source"] == "structural_contrast"
    assert p27["content"]["header_provenance"]["status"] == "local"
    assert len(p27["content"]["column_headers"]) == 10
    assert all(h.strip() for h in p27["content"]["column_headers"])
    assert p27["content"]["column_headers"][0] == "Bậc"

    # Idempotent re-run
    snap_ha = deepcopy(p27["content"]["header_analysis"])
    snap_hdrs = deepcopy(p27["content"]["column_headers"])
    TableStructureAnalyzer().analyze(p27)
    assert p27["content"]["header_analysis"] == snap_ha
    assert p27["content"]["column_headers"] == snap_hdrs

    # Chunk rendering verification
    chunker = TableChunker(
        config=ChunkingConfig(table_max_rows=12, table_max_chars=2500),
        context_builder=ContextBuilder(),
    )
    chunks = chunker.chunk_table(p27, document_id="doc2026", document_title="Đề án 2026")
    assert len(chunks) == 1
    assert chunks[0].content.startswith("Header: 1. Bậc |")
    assert "Các cột: Bậc |" in chunks[0].embedding_text
    assert "IELTS" in chunks[0].content
    assert "VSTEP" in chunks[0].content
    assert "Điểm quy đổi" in chunks[0].content
    assert chunks[0].metadata.row_start == 1
    assert chunks[0].metadata.row_end == 3

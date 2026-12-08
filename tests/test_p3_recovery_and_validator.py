from copy import deepcopy

from app.rag.v2.ingestion.resolvers.merged_cell_detector import MergedCellDetector
from app.rag.v2.ingestion.resolvers.merged_cell_resolver import MergedCellResolver
from app.rag.v2.ingestion.pdf_extractor import (
    merge_wrapped_rows_with_metadata,
    validate_table_structure,
)


def test_1_merged_cell_with_origin_value_preserves_behavior():
    table = {
        "table_id": "t1",
        "content": {
            "rows_raw_stitched": [
                ["STT", "Tổ hợp", "Ngành"],
                ["1.", "A00", "Ngành 1"],
                ["2.", "", "Ngành 2"],
            ],
            "merged_cells": [{
                "cell_id": "r1_c1",
                "row_index": 1,
                "column_index": 1,
                "row_span": 2,
                "column_span": 1,
                "merge_type": "vertical",
                "covered_cells": [[2, 1]],
                "bbox": [100, 10, 200, 50],
            }],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [1]},
                {"row_index": 1, "is_header": False, "source_pages": [1]},
                {"row_index": 2, "is_header": False, "source_pages": [1]},
            ],
        },
    }
    res = MergedCellResolver().resolve(table)
    assert res["content"]["rows_after_merge_resolution"][2][1] == "A00"
    assert res["content"]["merge_resolution_warnings"] == []


def test_2_cross_page_empty_origin_with_evidence_recovers_with_provenance():
    table = {
        "table_id": "p2_t0",
        "is_multipage": True,
        "content": {
            "rows_raw_stitched": [
                ["TT", "Môn thi HSG", "Ngành", "Mã"],
                ["1.", "Toán, Vật lý, Hóa học", "Ngành 1", "7510103"],
                ["2.", "", "Ngành 2", "7510104"],
                ["3.", "", "Ngành 3", "7510205A"],
            ],
            "merged_cells": [
                {
                    "cell_id": "r1_c1",
                    "row_index": 1,
                    "column_index": 1,
                    "row_span": 2,
                    "column_span": 1,
                    "merge_type": "vertical",
                    "covered_cells": [[2, 1]],
                    "bbox": [110.8, 637.2, 173.4, 784.2],
                },
                {
                    "cell_id": "r3_c1",
                    "row_index": 3,
                    "column_index": 1,
                    "row_span": 1,
                    "column_span": 1,
                    "merge_type": "vertical",
                    "covered_cells": [],
                    "bbox": [110.9, 93.4, 173.4, 200.0],
                },
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [2]},
                {"row_index": 1, "is_header": False, "source_pages": [2]},
                {"row_index": 2, "is_header": False, "source_pages": [2]},
                {"row_index": 3, "is_header": False, "source_pages": [3]},
            ],
        },
    }
    res = MergedCellResolver().resolve(table)
    assert res["content"]["rows_after_merge_resolution"][3][1] == "Toán, Vật lý, Hóa học"
    m = res["content"]["merged_cells"][1]
    assert m["recovery_status"] == "recovered"
    assert m["recovered_value"] == "Toán, Vật lý, Hóa học"
    assert m["recovery_source"]["origin_cell_id"] == "r1_c1"
    assert m["recovery_reason"] == "cross_page_vertical_merge_continuation"


def test_3_empty_origin_without_continuation_evidence_remains_unresolved():
    table = {
        "table_id": "t3",
        "content": {
            "rows_raw_stitched": [
                ["TT", "Nhóm", "Ngành"],
                ["1.", "", "Ngành 1"],
                ["2.", "", "Ngành 2"],
            ],
            "merged_cells": [{
                "cell_id": "r1_c1",
                "row_index": 1,
                "column_index": 1,
                "row_span": 2,
                "column_span": 1,
                "merge_type": "vertical",
                "covered_cells": [[2, 1]],
                "bbox": [100, 10, 200, 50],
            }],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [1]},
                {"row_index": 1, "is_header": False, "source_pages": [1]},
                {"row_index": 2, "is_header": False, "source_pages": [1]},
            ],
        },
    }
    res = MergedCellResolver().resolve(table)
    assert res["content"]["rows_after_merge_resolution"][1][1] == ""
    assert res["content"]["rows_after_merge_resolution"][2][1] == ""
    assert res["content"]["merged_cells"][0]["recovery_status"] == "unresolved"
    assert len(res["content"]["merge_resolution_warnings"]) == 1


def test_4_normal_blank_cell_is_not_filled():
    table = {
        "table_id": "t4",
        "content": {
            "rows_raw_stitched": [["STT", "Ghi chú"], ["1.", "Có"], ["2.", ""]],
            "merged_cells": [],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [1]},
                {"row_index": 1, "is_header": False, "source_pages": [1]},
                {"row_index": 2, "is_header": False, "source_pages": [1]},
            ],
        },
    }
    res = MergedCellResolver().resolve(table)
    assert res["content"]["rows_after_merge_resolution"][2][1] == ""


def test_5_horizontal_merged_cell_is_not_treated_as_vertical_continuation():
    table = {
        "table_id": "t5",
        "content": {
            "rows_raw_stitched": [
                ["TT", "Năm 2025", ""],
                ["1.", "Giá trị", "10"],
                ["2.", "", ""],
            ],
            "merged_cells": [
                {
                    "cell_id": "r1_c1",
                    "row_index": 1,
                    "column_index": 1,
                    "row_span": 1,
                    "column_span": 1,
                    "merge_type": "vertical",
                    "covered_cells": [],
                    "bbox": [100, 50, 200, 100],
                },
                {
                    "cell_id": "r2_c1",
                    "row_index": 2,
                    "column_index": 1,
                    "row_span": 1,
                    "column_span": 2,
                    "merge_type": "horizontal",
                    "covered_cells": [[2, 2]],
                    "bbox": [100, 10, 300, 40],
                },
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [1]},
                {"row_index": 1, "is_header": False, "source_pages": [1]},
                {"row_index": 2, "is_header": False, "source_pages": [2]},
            ],
        },
    }
    res = MergedCellResolver().resolve(table)
    assert res["content"]["rows_after_merge_resolution"][2][1] == ""
    assert res["content"]["merged_cells"][1]["recovery_status"] == "unresolved"


def test_6_two_different_groups_same_column_do_not_cross_recover():
    table = {
        "table_id": "t6",
        "content": {
            "rows_raw_stitched": [
                ["TT", "Nhóm", "Ngành"],
                ["1.", "Nhóm A", "Ngành A1"],
                ["2.", "", "Ngành A2"],
                ["1.", "", "Ngành B1"],  # STT resets -> different logical group
            ],
            "merged_cells": [
                {
                    "cell_id": "r1_c1",
                    "row_index": 1,
                    "column_index": 1,
                    "row_span": 2,
                    "column_span": 1,
                    "merge_type": "vertical",
                    "covered_cells": [[2, 1]],
                    "bbox": [100, 50, 200, 100],
                },
                {
                    "cell_id": "r3_c1",
                    "row_index": 3,
                    "column_index": 1,
                    "row_span": 1,
                    "column_span": 1,
                    "merge_type": "vertical",
                    "covered_cells": [],
                    "bbox": [100, 10, 200, 40],
                },
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [1]},
                {"row_index": 1, "is_header": False, "source_pages": [1]},
                {"row_index": 2, "is_header": False, "source_pages": [1]},
                {"row_index": 3, "is_header": False, "source_pages": [2]},
            ],
        },
    }
    res = MergedCellResolver().resolve(table)
    assert res["content"]["rows_after_merge_resolution"][3][1] == ""
    assert res["content"]["merged_cells"][1]["recovery_status"] == "unresolved"


def test_7_wrapped_row_preserves_existing_behavior():
    rows = [
        ["STT", "Tên ngành", "Mã ngành"],
        ["1.", "Công nghệ", "7480201"],
        ["", "thông tin", ""],
    ]
    meta = [
        {"row_index": 0, "is_header": True, "source_pages": [1]},
        {"row_index": 1, "is_header": False, "source_pages": [1]},
        {"row_index": 2, "is_header": False, "source_pages": [1]},
    ]
    merged_rows, merged_meta = merge_wrapped_rows_with_metadata(rows, meta)
    assert len(merged_rows) == 2
    assert merged_rows[1][1] == "Công nghệ thông tin"
    assert merged_meta[1]["source_row_indices"] == [1, 2]


def test_8_validator_allows_empty_stt_when_col0_merged():
    table = {
        "table_id": "t8",
        "content": {
            "rows_normalized": [
                ["STT", "Ngành", "Mã"],
                ["1.", "Ngành A", "7510101"],
                ["", "Ngành B", "7510102"],
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [1], "source_row_indices": [0]},
                {"row_index": 1, "is_header": False, "source_pages": [1], "source_row_indices": [1]},
                {"row_index": 2, "is_header": False, "source_pages": [1], "source_row_indices": [2]},
            ],
            "merged_cells": [{"cell_id": "r1_c0", "column_index": 0}],
            "cell_coverage": {"2_0": ["r1_c0"]},
        },
    }
    assert validate_table_structure(table) == []


def test_9_validator_warns_empty_stt_when_only_other_column_merged():
    table = {
        "table_id": "t9",
        "content": {
            "rows_normalized": [
                ["STT", "Nhóm", "Ngành"],
                ["1.", "Nhóm A", "Ngành 1"],
                ["", "Nhóm A", "Ngành 2"],
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [1], "source_row_indices": [0]},
                {"row_index": 1, "is_header": False, "source_pages": [1], "source_row_indices": [1]},
                {"row_index": 2, "is_header": False, "source_pages": [1], "source_row_indices": [2]},
            ],
            "merged_cells": [{"cell_id": "r1_c1", "column_index": 1}],
            "cell_coverage": {"2_1": ["r1_c1"]},
        },
    }
    errors = validate_table_structure(table)
    assert any("empty STT row 2" in e for e in errors)


def test_10_validator_maps_multiple_source_row_indices_correctly():
    table = {
        "table_id": "t10",
        "content": {
            "rows_normalized": [
                ["STT", "Ngành"],
                ["1.", "Ngành 1"],
                ["", "Ngành 2 mở rộng"],
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [1], "source_row_indices": [0]},
                {"row_index": 1, "is_header": False, "source_pages": [1], "source_row_indices": [1]},
                {"row_index": 2, "is_header": False, "source_pages": [1], "source_row_indices": [2, 3]},
            ],
            "merged_cells": [{"cell_id": "r1_c0", "column_index": 0}],
            "cell_coverage": {"2_0": ["r1_c0"]},
        },
    }
    assert validate_table_structure(table) == []


def test_11_raw_rows_and_raw_geometry_are_not_mutated():
    raw_rows = [["TT", "Nhóm", "Ngành"], ["1.", "A00", "Ngành 1"], ["2.", "", "Ngành 2"]]
    raw_geom = [
        [[0, 0, 10, 10], [10, 0, 50, 10], [50, 0, 100, 10]],
        [[0, 10, 10, 20], [10, 10, 50, 30], [50, 10, 100, 20]],
        [[0, 20, 10, 30], None, [50, 20, 100, 30]],
    ]
    table = {
        "table_id": "t11",
        "content": {
            "rows_raw_stitched": deepcopy(raw_rows),
            "cell_geometry_raw": deepcopy(raw_geom),
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [1]},
                {"row_index": 1, "is_header": False, "source_pages": [1]},
                {"row_index": 2, "is_header": False, "source_pages": [1]},
            ],
        },
    }
    MergedCellDetector().analyze(table)
    MergedCellResolver().resolve(table)
    assert table["content"]["rows_raw_stitched"] == raw_rows
    assert table["content"]["cell_geometry_raw"] == raw_geom


def test_12_validator_handles_invalid_row_type_without_crashing():
    table = {
        "table_id": "t12",
        "content": {
            "rows_normalized": [["STT", "Ngành"], None, "invalid"],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [1]},
                {"row_index": 1, "is_header": False, "source_pages": [1]},
                {"row_index": 2, "is_header": False, "source_pages": [1]},
            ],
        },
    }
    errors = validate_table_structure(table)
    assert any("invalid row type at 1" in e for e in errors)
    assert any("invalid row type at 2" in e for e in errors)


def _make_p24_ordinary_to_merged_table(
    *,
    src_stt: str = "8",
    src_group: str = "Thông tin-Điện tử-Viễn\nthông",
    dst_stt: str = "",
    dst_group: str = "",
    src_page: int = 25,
    dst_page: int = 26,
    src_geom_c0: list[float] | None = None,
    src_geom_c1: list[float] | None = None,
    include_geometry: bool = True,
    merge_type: str = "vertical",
) -> dict:
    if src_geom_c0 is None:
        src_geom_c0 = [84.384, 720.48, 111.02, 774.12]
    if src_geom_c1 is None:
        src_geom_c1 = [111.02, 720.48, 251.45, 774.12]

    content: dict = {
        "rows_raw_stitched": [
            ["TT", "Lĩnh vực thi khoa học kỹ thuật", "Ngành được xét tuyển thẳng", "Mã ngành"],
            [src_stt, src_group, "Công nghệ kỹ thuật điện, điện tử (ĐT)", "7510301A"],
            [dst_stt, dst_group, "Công nghệ kỹ thuật điện, điện tử (Đ)", "7510301B"],
            ["", "", "Công nghệ kỹ thuật điện tử - viễn thông", "7510302"],
            ["", "", "Thiết kế vi mạch bán dẫn", "7510302A"],
        ],
        "merged_cells": [
            {
                "cell_id": "r2_c0",
                "row_index": 2,
                "column_index": 0,
                "row_span": 3 if merge_type == "vertical" else 1,
                "column_span": 1 if merge_type == "vertical" else 2,
                "merge_type": merge_type,
                "covered_cells": [[3, 0], [4, 0]] if merge_type == "vertical" else [[2, 1]],
                "bbox": [84.384, 98.06, 109.772, 226.73],
            },
            {
                "cell_id": "r2_c1",
                "row_index": 2,
                "column_index": 1,
                "row_span": 3 if merge_type == "vertical" else 1,
                "column_span": 1 if merge_type == "vertical" else 2,
                "merge_type": merge_type,
                "covered_cells": [[3, 1], [4, 1]] if merge_type == "vertical" else [[2, 2]],
                "bbox": [109.772, 98.06, 251.45, 226.73],
            },
        ],
        "row_metadata": [
            {"row_index": 0, "is_header": True, "source_pages": [src_page]},
            {"row_index": 1, "is_header": False, "source_pages": [src_page]},
            {"row_index": 2, "is_header": False, "source_pages": [dst_page]},
            {"row_index": 3, "is_header": False, "source_pages": [dst_page]},
            {"row_index": 4, "is_header": False, "source_pages": [dst_page]},
        ],
    }

    if include_geometry:
        content["cell_geometry_raw"] = [
            [[84.384, 100.0, 111.02, 130.0], [111.02, 100.0, 251.45, 130.0], [251.45, 100.0, 465.58, 130.0], [465.58, 100.0, 539.04, 130.0]],
            [src_geom_c0, src_geom_c1, [251.45, 720.48, 465.58, 774.12], [465.58, 720.48, 539.04, 774.12]],
            [[84.384, 98.06, 109.772, 226.73], [109.772, 98.06, 251.45, 226.73], [251.45, 98.06, 465.58, 151.7], [465.58, 98.06, 539.04, 151.7]],
            [None, None, [251.45, 151.7, 465.58, 173.06], [465.58, 151.7, 539.04, 173.06]],
            [None, None, [251.45, 173.06, 465.58, 226.73], [465.58, 173.06, 539.04, 226.73]],
        ]

    return {"table_id": "p24_t1", "is_multipage": True, "content": content}


def test_13_p24_ordinary_source_recovers_stt_8():
    table = _make_p24_ordinary_to_merged_table()
    res = MergedCellResolver().resolve(table)
    rows = res["content"]["rows_after_merge_resolution"]

    assert rows[2][0] == "8"
    assert rows[3][0] == "8"
    assert rows[4][0] == "8"

    m0 = res["content"]["merged_cells"][0]
    assert m0["recovery_status"] == "recovered"
    assert m0["recovery_reason"] == "cross_page_ordinary_cell_continuation"
    assert m0["recovery_source"]["source_type"] == "ordinary_cell"
    assert m0["recovery_source"]["origin_row_index"] == 1
    assert m0["recovery_source"]["origin_column_index"] == 0
    assert m0["recovery_source"]["source_pages"] == [25]


def test_14_p24_ordinary_source_recovers_group_label():
    table = _make_p24_ordinary_to_merged_table()
    res = MergedCellResolver().resolve(table)
    rows = res["content"]["rows_after_merge_resolution"]

    expected = "Thông tin-Điện tử-Viễn\nthông"
    assert rows[2][1] == expected
    assert rows[3][1] == expected
    assert rows[4][1] == expected

    m1 = res["content"]["merged_cells"][1]
    assert m1["recovery_status"] == "recovered"
    assert m1["recovery_reason"] == "cross_page_ordinary_cell_continuation"
    assert m1["recovery_source"] == {
        "source_type": "ordinary_cell",
        "origin_row_index": 1,
        "origin_column_index": 1,
        "source_pages": [25],
    }


def test_15_p4_ordinary_source_recovers_stt_and_group():
    table = {
        "table_id": "p4_t0",
        "is_multipage": True,
        "content": {
            "rows_raw_stitched": [
                ["TT", "Lĩnh vực", "Ngành", "Mã ngành"],
                ["6", "Robot và máy thông\nminh", "Công nghệ kỹ thuật điều khiển và tự động hóa", "7510303"],
                ["", "", "Công nghệ kỹ thuật điều khiển (Kon Tum)", "7510303KT"],
                ["", "", "Công nghệ kỹ thuật ô tô (Ô tô điện)", "7510205A"],
            ],
            "merged_cells": [
                {
                    "cell_id": "r2_c0",
                    "row_index": 2,
                    "column_index": 0,
                    "row_span": 2,
                    "column_span": 1,
                    "merge_type": "vertical",
                    "covered_cells": [[3, 0]],
                    "bbox": [84.384, 98.06, 111.02, 189.14],
                },
                {
                    "cell_id": "r2_c1",
                    "row_index": 2,
                    "column_index": 1,
                    "row_span": 2,
                    "column_span": 1,
                    "merge_type": "vertical",
                    "covered_cells": [[3, 1]],
                    "bbox": [111.02, 98.06, 251.45, 189.14],
                },
            ],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [4]},
                {"row_index": 1, "is_header": False, "source_pages": [4]},
                {"row_index": 2, "is_header": False, "source_pages": [5]},
                {"row_index": 3, "is_header": False, "source_pages": [5]},
            ],
            "cell_geometry_raw": [
                [[84.384, 150.0, 111.02, 180.0], [111.02, 150.0, 251.45, 180.0], [251.45, 150.0, 465.58, 180.0], [465.58, 150.0, 539.04, 180.0]],
                [[84.384, 730.8, 111.02, 768.36], [111.02, 730.8, 251.45, 768.36], [251.45, 730.8, 465.58, 768.36], [465.58, 730.8, 539.04, 768.36]],
                [[84.384, 98.06, 111.02, 189.14], [111.02, 98.06, 251.45, 189.14], [251.45, 98.06, 465.58, 151.7], [465.58, 98.06, 539.11, 151.7]],
                [None, None, [251.45, 151.7, 465.58, 189.14], [465.58, 151.7, 539.11, 189.14]],
            ],
        },
    }
    res = MergedCellResolver().resolve(table)
    rows = res["content"]["rows_after_merge_resolution"]
    assert rows[2][0] == "6"
    assert rows[3][0] == "6"
    assert rows[2][1] == "Robot và máy thông\nminh"
    assert rows[3][1] == "Robot và máy thông\nminh"
    assert res["content"]["merged_cells"][0]["recovery_source"]["source_type"] == "ordinary_cell"
    assert res["content"]["merged_cells"][1]["recovery_source"]["source_type"] == "ordinary_cell"


def test_16_ordinary_source_geometry_mismatch_stays_unresolved():
    table = _make_p24_ordinary_to_merged_table(
        src_geom_c0=[84.384, 720.48, 130.0, 774.12],  # x1 differs by > 5.0
        src_geom_c1=[130.0, 720.48, 251.45, 774.12],  # x0 differs by > 5.0
    )
    res = MergedCellResolver().resolve(table)
    rows = res["content"]["rows_after_merge_resolution"]
    assert rows[2][0] == ""
    assert rows[2][1] == ""
    assert res["content"]["merged_cells"][0]["recovery_status"] == "unresolved"
    assert res["content"]["merged_cells"][1]["recovery_status"] == "unresolved"


def test_17_ordinary_source_empty_value_stays_unresolved():
    table = _make_p24_ordinary_to_merged_table(src_stt="", src_group="")
    res = MergedCellResolver().resolve(table)
    assert res["content"]["merged_cells"][0]["recovery_status"] == "unresolved"
    assert res["content"]["merged_cells"][1]["recovery_status"] == "unresolved"


def test_18_ordinary_source_non_consecutive_page_stays_unresolved():
    table = _make_p24_ordinary_to_merged_table(src_page=24, dst_page=26)
    res = MergedCellResolver().resolve(table)
    assert res["content"]["merged_cells"][0]["recovery_status"] == "unresolved"
    assert res["content"]["merged_cells"][1]["recovery_status"] == "unresolved"


def test_19_ordinary_source_stt_or_group_conflict_stays_unresolved():
    # Destination has a conflicting STT ("9" != "8") so col 1 group must NOT recover.
    table = _make_p24_ordinary_to_merged_table(src_stt="8", dst_stt="9")
    res = MergedCellResolver().resolve(table)
    assert res["content"]["rows_after_merge_resolution"][2][1] == ""
    assert res["content"]["merged_cells"][1]["recovery_status"] == "unresolved"

    # Destination has a conflicting group label so col 0 STT must NOT recover.
    table_group_conflict = _make_p24_ordinary_to_merged_table(
        src_stt="8",
        src_group="Nhóm A",
        dst_stt="",
        dst_group="Nhóm B",
    )
    res_group = MergedCellResolver().resolve(table_group_conflict)
    assert res_group["content"]["rows_after_merge_resolution"][2][0] == ""
    assert res_group["content"]["merged_cells"][0]["recovery_status"] == "unresolved"


def test_20_ordinary_source_horizontal_merge_not_recovered():
    table = _make_p24_ordinary_to_merged_table(merge_type="horizontal")
    res = MergedCellResolver().resolve(table)
    assert res["content"]["merged_cells"][0]["recovery_status"] == "unresolved"
    assert res["content"]["merged_cells"][1]["recovery_status"] == "unresolved"


def test_21_ordinary_source_without_geometry_stays_unresolved():
    table = _make_p24_ordinary_to_merged_table(include_geometry=False)
    res = MergedCellResolver().resolve(table)
    assert res["content"]["rows_after_merge_resolution"][2][0] == ""
    assert res["content"]["rows_after_merge_resolution"][2][1] == ""
    assert res["content"]["merged_cells"][0]["recovery_status"] == "unresolved"
    assert res["content"]["merged_cells"][1]["recovery_status"] == "unresolved"


def test_22_ordinary_source_in_covered_cells_of_other_merge_rejected():
    table = _make_p24_ordinary_to_merged_table()
    # Mark (1, 0) and (1, 1) as covered_cells of a previous horizontal/other merge.
    table["content"]["merged_cells"].insert(
        0,
        {
            "cell_id": "r0_c0_cover",
            "row_index": 0,
            "column_index": 0,
            "row_span": 2,
            "column_span": 1,
            "merge_type": "horizontal",
            "covered_cells": [[1, 0], [1, 1]],
            "bbox": [84.384, 100.0, 251.45, 774.12],
        },
    )
    res = MergedCellResolver().resolve(table)
    m_c0 = next(m for m in res["content"]["merged_cells"] if m["cell_id"] == "r2_c0")
    m_c1 = next(m for m in res["content"]["merged_cells"] if m["cell_id"] == "r2_c1")
    assert m_c0["recovery_status"] == "unresolved"
    assert m_c0["recovery_reason"] == "source_belongs_to_merged_cell"
    assert m_c1["recovery_status"] == "unresolved"
    assert m_c1["recovery_reason"] == "source_belongs_to_merged_cell"


def test_23_ordinary_source_as_origin_of_other_merge_rejected():
    table = _make_p24_ordinary_to_merged_table()
    # Make (1, 0) and (1, 1) origins of horizontal merges (cannot be ordinary sources).
    table["content"]["merged_cells"].insert(
        0,
        {
            "cell_id": "r1_c0_h",
            "row_index": 1,
            "column_index": 0,
            "row_span": 1,
            "column_span": 1,
            "merge_type": "horizontal",
            "covered_cells": [],
            "bbox": [84.384, 720.48, 111.02, 774.12],
        },
    )
    table["content"]["merged_cells"].insert(
        1,
        {
            "cell_id": "r1_c1_h",
            "row_index": 1,
            "column_index": 1,
            "row_span": 1,
            "column_span": 1,
            "merge_type": "horizontal",
            "covered_cells": [],
            "bbox": [111.02, 720.48, 251.45, 774.12],
        },
    )
    res = MergedCellResolver().resolve(table)
    m_c0 = next(m for m in res["content"]["merged_cells"] if m["cell_id"] == "r2_c0")
    m_c1 = next(m for m in res["content"]["merged_cells"] if m["cell_id"] == "r2_c1")
    assert m_c0["recovery_status"] == "unresolved"
    assert m_c0["recovery_reason"] == "source_belongs_to_merged_cell"
    assert m_c1["recovery_status"] == "unresolved"
    assert m_c1["recovery_reason"] == "source_belongs_to_merged_cell"


def test_24_p24_reversed_merged_cells_order_produces_identical_result():
    table_forward = _make_p24_ordinary_to_merged_table()
    table_reversed = _make_p24_ordinary_to_merged_table()
    table_reversed["content"]["merged_cells"].reverse()

    res_fwd = MergedCellResolver().resolve(table_forward)
    res_rev = MergedCellResolver().resolve(table_reversed)

    assert res_fwd["content"]["rows_after_merge_resolution"] == res_rev["content"]["rows_after_merge_resolution"]

    fwd_by_id = {m["cell_id"]: m for m in res_fwd["content"]["merged_cells"]}
    rev_by_id = {m["cell_id"]: m for m in res_rev["content"]["merged_cells"]}
    for cid in ("r2_c0", "r2_c1"):
        for field in ("recovery_status", "recovered_value", "recovery_reason", "recovery_source"):
            assert fwd_by_id[cid][field] == rev_by_id[cid][field]


def test_25_ordinary_source_insufficient_identity_evidence_unresolved():
    # Only col 0 is merged at row 2; col 1 at row 2 is empty and NOT merged -> insufficient evidence.
    table = _make_p24_ordinary_to_merged_table()
    table["content"]["merged_cells"] = [table["content"]["merged_cells"][0]]
    res = MergedCellResolver().resolve(table)
    assert res["content"]["rows_after_merge_resolution"][2][0] == ""
    assert res["content"]["merged_cells"][0]["recovery_status"] == "unresolved"
    assert res["content"]["merged_cells"][0]["recovery_reason"] == "insufficient_identity_evidence"

    # Only col 1 is merged at row 2; col 0 at row 2 is empty and NOT merged -> insufficient evidence.
    table2 = _make_p24_ordinary_to_merged_table()
    table2["content"]["merged_cells"] = [table2["content"]["merged_cells"][1]]
    res2 = MergedCellResolver().resolve(table2)
    assert res2["content"]["rows_after_merge_resolution"][2][1] == ""
    assert res2["content"]["merged_cells"][0]["recovery_status"] == "unresolved"
    assert res2["content"]["merged_cells"][0]["recovery_reason"] == "insufficient_identity_evidence"


def test_26_ordinary_source_group_identity_conflict_unresolved():
    table = _make_p24_ordinary_to_merged_table(
        src_stt="8",
        src_group="Nhóm A",
        dst_stt="",
        dst_group="Nhóm B",
    )
    table["content"]["merged_cells"] = [table["content"]["merged_cells"][0]]
    res = MergedCellResolver().resolve(table)
    assert res["content"]["rows_after_merge_resolution"][2][0] == ""
    assert res["content"]["merged_cells"][0]["recovery_status"] == "unresolved"
    assert res["content"]["merged_cells"][0]["recovery_reason"] == "group_identity_conflict"

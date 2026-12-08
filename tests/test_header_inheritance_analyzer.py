from copy import deepcopy

from app.rag.v2.ingestion.analyzers.header_inheritance_analyzer import (
    HeaderInheritanceAnalyzer,
)


def make_table(
    chain_id: str,
    headers: list[str],
    roles: list[str],
    *,
    has_local_header: bool,
) -> dict:
    count = len(headers)

    column_analysis = [
        {
            "column_index": i,
            "header": headers[i],
            "role": roles[i],
            "role_source": "header" if has_local_header else "none",
            "confidence": "high" if has_local_header else "low",
        }
        for i in range(count)
    ]

    content = {
        "column_headers": list(headers),
        "header_row_indices": [0] if has_local_header else [],
        "header_analysis": {
            "status": "detected" if has_local_header else "no_header_detected",
            "header_row_indices": [0] if has_local_header else [],
            "header_depth": 1 if has_local_header else 0,
            "detection_source": "extraction_position" if has_local_header else "none",
            "warnings": [],
        },
        "column_analysis": column_analysis,
        "rows_structured": [
            list(headers) if has_local_header else ["1"] * count
        ],
        "rows_after_merge_resolution": [["1"] * count],
        "merged_cells": [],
        "cell_geometry": [],
        "cell_coverage": [],
    }

    return {
        "chain_id": chain_id,
        "content": content,
    }


def make_group(*chain_ids: str) -> dict:
    return {
        "logical_table_id": "logical_table_001",
        "chain_ids": list(chain_ids),
        "chain_count": len(chain_ids),
    }


def test_p461_inherits_header_from_p5_to_p6():
    source = make_table(
        "chain_p5_t1",
        ["TT", "Lĩnh vực/\nNghề đoạt giải", "Ngành tuyển thẳng", "Mã ngành"],
        ["stt", "major_group", "major_name", "major_code"],
        has_local_header=True,
    )

    target = make_table(
        "chain_p6_t0",
        ["", "", "", ""],
        ["stt", "unknown", "unknown", "unknown"],
        has_local_header=False,
    )

    tables = [source, target]

    result = HeaderInheritanceAnalyzer().analyze(
        tables,
        [make_group("chain_p5_t1", "chain_p6_t0")],
    )

    source_content = result[0]["content"]
    target_content = result[1]["content"]

    assert target_content["effective_column_headers"] == [
        "TT",
        "Lĩnh vực/\nNghề đoạt giải",
        "Ngành tuyển thẳng",
        "Mã ngành",
    ]

    assert target_content["header_provenance"]["status"] == "inherited"
    assert target_content["header_provenance"]["source_chain_id"] == "chain_p5_t1"

    # Local P4.1 data must remain unchanged.
    assert target_content["column_headers"] == ["", "", "", ""]
    assert target_content["header_row_indices"] == []
    assert target_content["header_analysis"]["status"] == "no_header_detected"

    assert source_content["header_provenance"]["status"] == "local"


def test_p461_inherits_from_original_local_source_not_previous_target():
    source = make_table(
        "chain_p9_t0",
        ["TT", "Mã ngành", "Tên ngành", "Chỉ tiêu"],
        ["stt", "major_code", "major_name", "enrollment_count"],
        has_local_header=True,
    )

    target_1 = make_table(
        "chain_p13_t0",
        ["", "", "", ""],
        ["unknown"] * 4,
        has_local_header=False,
    )

    target_2 = make_table(
        "chain_p17_t0",
        ["", "", "", ""],
        ["unknown"] * 4,
        has_local_header=False,
    )

    tables = [source, target_1, target_2]

    HeaderInheritanceAnalyzer().analyze(
        tables,
        [make_group("chain_p9_t0", "chain_p13_t0", "chain_p17_t0")],
    )

    for table in tables[1:]:
        provenance = table["content"]["header_provenance"]

        assert provenance["status"] == "inherited"
        assert provenance["source_chain_id"] == "chain_p9_t0"


def test_p461_does_not_overwrite_destination_local_header():
    source = make_table(
        "chain_a",
        ["TT", "Mã ngành", "Tên ngành"],
        ["stt", "major_code", "major_name"],
        has_local_header=True,
    )

    target = make_table(
        "chain_b",
        ["STT", "Mã xét tuyển", "Ngành đào tạo"],
        ["stt", "admission_code", "major_name"],
        has_local_header=True,
    )

    original_headers = list(target["content"]["column_headers"])

    HeaderInheritanceAnalyzer().analyze(
        [source, target],
        [make_group("chain_a", "chain_b")],
    )

    content = target["content"]

    assert content["column_headers"] == original_headers
    assert content["effective_column_headers"] == original_headers
    assert content["header_provenance"]["status"] == "local"
    assert content["header_provenance"]["source_chain_id"] == "chain_b"


def test_p461_rejects_group_with_conflicting_local_schemas():
    source_a = make_table(
        "chain_a",
        ["TT", "Mã ngành", "Tên ngành"],
        ["stt", "major_code", "major_name"],
        has_local_header=True,
    )

    source_b = make_table(
        "chain_b",
        ["TT", "Học phí", "Ghi chú"],
        ["stt", "tuition", "note"],
        has_local_header=True,
    )

    target = make_table(
        "chain_c",
        ["", "", ""],
        ["unknown"] * 3,
        has_local_header=False,
    )

    HeaderInheritanceAnalyzer().analyze(
        [source_a, source_b, target],
        [make_group("chain_a", "chain_b", "chain_c")],
    )

    assert source_a["content"]["header_provenance"]["status"] == "local"
    assert source_b["content"]["header_provenance"]["status"] == "local"
    assert target["content"]["header_provenance"]["status"] == "unknown"
    assert target["content"]["effective_column_headers"] == []


def test_p461_rejects_different_column_count():
    source = make_table(
        "chain_a",
        ["TT", "Mã ngành", "Tên ngành"],
        ["stt", "major_code", "major_name"],
        has_local_header=True,
    )

    target = make_table(
        "chain_b",
        ["", "", "", ""],
        ["unknown"] * 4,
        has_local_header=False,
    )

    HeaderInheritanceAnalyzer().analyze(
        [source, target],
        [make_group("chain_a", "chain_b")],
    )

    assert target["content"]["header_provenance"]["status"] == "unknown"
    assert target["content"]["effective_column_headers"] == []


def test_p461_does_not_inherit_to_unassigned_chain():
    source = make_table(
        "chain_a",
        ["TT", "Mã ngành", "Tên ngành"],
        ["stt", "major_code", "major_name"],
        has_local_header=True,
    )

    target = make_table(
        "chain_b",
        ["", "", ""],
        ["unknown"] * 3,
        has_local_header=False,
    )

    HeaderInheritanceAnalyzer().analyze(
        [source, target],
        [],
    )

    assert source["content"]["header_provenance"]["status"] == "local"
    assert target["content"]["header_provenance"]["status"] == "unknown"


def test_p461_does_not_modify_p2_p3_or_local_analysis_data():
    source = make_table(
        "chain_a",
        ["TT", "Mã ngành", "Tên ngành"],
        ["stt", "major_code", "major_name"],
        has_local_header=True,
    )

    target = make_table(
        "chain_b",
        ["", "", ""],
        ["unknown"] * 3,
        has_local_header=False,
    )

    protected_fields = [
        "column_headers",
        "header_row_indices",
        "header_analysis",
        "column_analysis",
        "rows_structured",
        "rows_after_merge_resolution",
        "merged_cells",
        "cell_geometry",
        "cell_coverage",
    ]

    before = {
        table["chain_id"]: {
            field: deepcopy(table["content"].get(field))
            for field in protected_fields
        }
        for table in [source, target]
    }

    HeaderInheritanceAnalyzer().analyze(
        [source, target],
        [make_group("chain_a", "chain_b")],
    )

    for table in [source, target]:
        for field in protected_fields:
            assert table["content"].get(field) == before[table["chain_id"]][field]


def test_p461_is_idempotent():
    source = make_table(
        "chain_a",
        ["TT", "Mã ngành", "Tên ngành"],
        ["stt", "major_code", "major_name"],
        has_local_header=True,
    )

    target = make_table(
        "chain_b",
        ["", "", ""],
        ["unknown"] * 3,
        has_local_header=False,
    )

    analyzer = HeaderInheritanceAnalyzer()
    groups = [make_group("chain_a", "chain_b")]

    analyzer.analyze([source, target], groups)

    first_result = deepcopy(target["content"])

    analyzer.analyze([source, target], groups)

    second_result = target["content"]

    for field in analyzer.DERIVED_FIELDS:
        assert first_result[field] == second_result[field]
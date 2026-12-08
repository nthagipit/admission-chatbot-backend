from copy import deepcopy
from typing import Any

from app.rag.v2.ingestion.analyzers.group_context_analyzer import GroupContextAnalyzer
import app.rag.v2.ingestion.pdf_extractor as pdf_extractor_mod
from app.rag.v2.ingestion.pdf_extractor import _apply_document_level_table_analysis


def _default_column_analysis() -> list[dict[str, Any]]:
    return [
        {"column_index": 0, "header": "TT", "role": "stt", "confidence": "high"},
        {"column_index": 1, "header": "Lĩnh vực thi khoa học kỹ thuật", "role": "major_group", "confidence": "high"},
        {"column_index": 2, "header": "Ngành được xét tuyển thẳng", "role": "unknown", "confidence": "low"},
        {"column_index": 3, "header": "Mã ngành", "role": "major_code", "confidence": "high"},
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
        "rows_raw": deepcopy(rows),
        "rows_raw_stitched": deepcopy(rows),
        "rows_after_merge_resolution": deepcopy(rows),
        "rows_normalized": deepcopy(rows),
        "cell_geometry_raw": [
            [[10.0 * c, 10.0 * r, 10.0 * (c + 1), 10.0 * (r + 1)] for c in range(len(row))]
            for r, row in enumerate(rows)
        ],
        "row_metadata": deepcopy(row_metadata),
        "column_analysis": deepcopy(
            _default_column_analysis() if column_analysis is None else column_analysis
        ),
    }
    if effective_column_schema is not None:
        content["effective_column_schema"] = deepcopy(effective_column_schema)
    if header_provenance is not None:
        content["header_provenance"] = deepcopy(header_provenance)

    return {
        "type": "table",
        "table_id": "p24_t1",
        "chain_id": "chain_p24_t1",
        "content": content,
    }


def _make_p24_fixture() -> dict[str, Any]:
    rows = [
        ["TT", "Lĩnh vực thi khoa học kỹ thuật", "Ngành được xét tuyển thẳng", "Mã ngành"],
        ["3", "Phần mềm hệ thống", "Công nghệ thông tin", "7480201"],
        ["", "", "Sư phạm Kỹ thuật công nghiệp\n(chuyên ngành Công nghệ thông tin)", "7140214"],
        ["4", "Kỹ thuật Cơ khí", "Công nghệ kỹ thuật cơ khí", "7510201"],
    ]
    meta = [
        {"row_index": 0, "is_header": True, "row_role": "header", "entity_relation": "not_applicable", "source_pages": [24]},
        {"row_index": 1, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "stt": "3", "source_pages": [24]},
        {"row_index": 2, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "stt": "", "source_pages": [25]},
        {"row_index": 3, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "stt": "4", "source_pages": [25]},
    ]
    return _make_table(rows=rows, row_metadata=meta)


# ---------------- Positive cases (1-6) ----------------


def test_01_p24_cross_page_inheritance_with_sequential_lookahead_stt():
    table = _make_p24_fixture()
    res = GroupContextAnalyzer().analyze(table)
    meta = res["content"]["row_metadata"]

    gc_target = meta[2]["group_context"]
    assert gc_target["status"] == "inherited"
    assert gc_target["is_group_start"] is False
    assert gc_target["stt"] == "3"
    assert gc_target["major_group"] == "Phần mềm hệ thống"
    assert gc_target["confidence"] == "high"
    assert gc_target["provenance"]["source_row_index"] == 1
    assert gc_target["provenance"]["source_pages"] == [24]
    assert gc_target["provenance"]["schema_source"] == "local"
    assert gc_target["provenance"]["reason"] == "cross_page_group_continuation_confirmed_by_next_stt"
    assert "consecutive_page_boundary_24_to_25" in gc_target["provenance"]["evidence"]
    assert "next_stt_4_follows_previous_stt_3" in gc_target["provenance"]["evidence"]

    # Must NOT alter row_role or entity_relation.
    assert meta[2]["row_role"] == "data"
    assert meta[2]["entity_relation"] == "new_entity"


def test_02_cross_page_inheritance_without_lookahead_medium_confidence():
    rows = [
        ["TT", "Lĩnh vực", "Ngành", "Mã ngành"],
        ["3", "Phần mềm hệ thống", "Công nghệ thông tin", "7480201"],
        ["", "", "Sư phạm Kỹ thuật công nghiệp", "7140214"],
    ]
    meta = [
        {"row_index": 0, "is_header": True, "row_role": "header", "entity_relation": "not_applicable", "source_pages": [24]},
        {"row_index": 1, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "source_pages": [24]},
        {"row_index": 2, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "source_pages": [25]},
    ]
    res = GroupContextAnalyzer().analyze(_make_table(rows=rows, row_metadata=meta))
    gc = res["content"]["row_metadata"][2]["group_context"]
    assert gc["status"] == "inherited"
    assert gc["confidence"] == "medium"
    assert gc["stt"] == "3"
    assert gc["major_group"] == "Phần mềm hệ thống"
    assert gc["provenance"]["reason"] == "cross_page_group_continuation_without_lookahead"


def test_03_schema_from_effective_column_schema():
    rows = [
        ["3", "Phần mềm hệ thống", "Công nghệ thông tin", "7480201"],
        ["", "", "Sư phạm Kỹ thuật công nghiệp", "7140214"],
        ["4", "Kỹ thuật Cơ khí", "Cơ khí chế tạo", "7510201"],
    ]
    meta = [
        {"row_index": 0, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "source_pages": [5]},
        {"row_index": 1, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "source_pages": [6]},
        {"row_index": 2, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "source_pages": [6]},
    ]
    local_unknown = [
        {"column_index": i, "header": "", "role": "unknown", "confidence": "low"}
        for i in range(4)
    ]
    table = _make_table(
        rows=rows,
        row_metadata=meta,
        column_analysis=local_unknown,
        effective_column_schema=_default_column_analysis(),
        header_provenance={"status": "inherited", "source_chain_id": "chain_p5_t1"},
    )
    res = GroupContextAnalyzer().analyze(table)
    gc = res["content"]["row_metadata"][1]["group_context"]
    assert gc["status"] == "inherited"
    assert gc["provenance"]["schema_source"] == "effective_column_schema"
    assert gc["major_group"] == "Phần mềm hệ thống"


def test_04_schema_from_local_column_analysis():
    table = _make_p24_fixture()
    res = GroupContextAnalyzer().analyze(table)
    gc = res["content"]["row_metadata"][1]["group_context"]
    assert gc["status"] == "direct"
    assert gc["provenance"]["schema_source"] == "local"


def test_05_direct_group_context_start():
    table = _make_p24_fixture()
    res = GroupContextAnalyzer().analyze(table)
    gc = res["content"]["row_metadata"][1]["group_context"]
    assert gc["status"] == "direct"
    assert gc["is_group_start"] is True
    assert gc["stt"] == "3"
    assert gc["major_group"] == "Phần mềm hệ thống"
    assert gc["confidence"] == "high"
    assert gc["provenance"]["source_row_index"] == 1


def test_06_direct_group_context_repeated_not_group_start():
    rows = [
        ["TT", "Lĩnh vực", "Ngành", "Mã ngành"],
        ["2", "Hoá học, Khoa học vật liệu", "Công nghệ kỹ thuật hoá học", "7510401"],
        ["2", "Hoá học, Khoa học vật liệu", "Công nghệ vật liệu", "7510402"],
    ]
    meta = [
        {"row_index": 0, "is_header": True, "row_role": "header", "source_pages": [24]},
        {"row_index": 1, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "source_pages": [24]},
        {"row_index": 2, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "source_pages": [24]},
    ]
    res = GroupContextAnalyzer().analyze(_make_table(rows=rows, row_metadata=meta))
    assert res["content"]["row_metadata"][1]["group_context"]["is_group_start"] is True
    gc2 = res["content"]["row_metadata"][2]["group_context"]
    assert gc2["status"] == "direct"
    assert gc2["is_group_start"] is False
    assert gc2["stt"] == "2"
    assert gc2["major_group"] == "Hoá học, Khoa học vật liệu"


# ---------------- Negative cases (7-14) ----------------


def test_07_table_without_major_group_column_is_not_applicable():
    table = _make_p24_fixture()
    table["content"]["column_analysis"] = [
        {"column_index": 0, "header": "TT", "role": "stt"},
        {"column_index": 1, "header": "Mô tả", "role": "notes"},
        {"column_index": 2, "header": "Ngành", "role": "major_name"},
        {"column_index": 3, "header": "Mã ngành", "role": "major_code"},
    ]
    res = GroupContextAnalyzer().analyze(table)
    for m in res["content"]["row_metadata"]:
        assert m["group_context"]["status"] == "not_applicable"
        assert m["group_context"]["major_group"] is None


def test_08_mid_page_empty_row_not_inherited():
    rows = [
        ["TT", "Lĩnh vực", "Ngành", "Mã ngành"],
        ["3", "Phần mềm hệ thống", "Công nghệ thông tin", "7480201"],
        ["", "", "Sư phạm Kỹ thuật công nghiệp", "7140214"],
        ["4", "Kỹ thuật Cơ khí", "Cơ khí chế tạo", "7510201"],
    ]
    # All data rows on the SAME page 24 -> mid-page blank must NOT be forward-filled.
    meta = [
        {"row_index": 0, "is_header": True, "row_role": "header", "source_pages": [24]},
        {"row_index": 1, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "source_pages": [24]},
        {"row_index": 2, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "source_pages": [24]},
        {"row_index": 3, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "source_pages": [24]},
    ]
    res = GroupContextAnalyzer().analyze(_make_table(rows=rows, row_metadata=meta))
    gc = res["content"]["row_metadata"][2]["group_context"]
    assert gc["status"] == "unknown"
    assert gc["major_group"] is None
    assert gc["provenance"]["reason"] == "mid_page_empty_group_not_inherited"


def test_09_non_consecutive_pages_not_inherited():
    table = _make_p24_fixture()
    table["content"]["row_metadata"][2]["source_pages"] = [26]
    table["content"]["row_metadata"][3]["source_pages"] = [26]
    res = GroupContextAnalyzer().analyze(table)
    gc = res["content"]["row_metadata"][2]["group_context"]
    assert gc["status"] == "unknown"
    assert gc["provenance"]["reason"] == "non_consecutive_page_boundary"


def test_10_no_valid_source_row_returns_unknown():
    rows = [
        ["", "", "Sư phạm Kỹ thuật công nghiệp", "7140214"],
    ]
    meta = [
        {"row_index": 0, "is_header": False, "row_role": "data", "entity_relation": "new_entity", "source_pages": [25]},
    ]
    res = GroupContextAnalyzer().analyze(_make_table(rows=rows, row_metadata=meta))
    gc = res["content"]["row_metadata"][0]["group_context"]
    assert gc["status"] == "unknown"
    assert gc["provenance"]["reason"] == "no_valid_source_group_context"


def test_11_header_between_source_and_target_breaks_context():
    rows = [
        ["TT", "Lĩnh vực", "Ngành", "Mã ngành"],
        ["3", "Phần mềm hệ thống", "Công nghệ thông tin", "7480201"],
        ["TT", "Lĩnh vực", "Ngành", "Mã ngành"],
        ["", "", "Sư phạm Kỹ thuật công nghiệp", "7140214"],
    ]
    meta = [
        {"row_index": 0, "is_header": True, "row_role": "header", "source_pages": [24]},
        {"row_index": 1, "is_header": False, "row_role": "data", "source_pages": [24]},
        {"row_index": 2, "is_header": True, "row_role": "header", "source_pages": [25]},
        {"row_index": 3, "is_header": False, "row_role": "data", "source_pages": [25]},
    ]
    res = GroupContextAnalyzer().analyze(_make_table(rows=rows, row_metadata=meta))
    assert res["content"]["row_metadata"][2]["group_context"]["status"] == "not_applicable"
    assert res["content"]["row_metadata"][3]["group_context"]["status"] == "unknown"


def test_12_note_or_table_break_between_source_and_target_breaks_context():
    rows = [
        ["TT", "Lĩnh vực", "Ngành", "Mã ngành"],
        ["3", "Phần mềm hệ thống", "Công nghệ thông tin", "7480201"],
        ["Ghi chú: Áp dụng cho thí sinh đạt giải quốc gia", "", "", ""],
        ["", "", "Sư phạm Kỹ thuật công nghiệp", "7140214"],
    ]
    meta = [
        {"row_index": 0, "is_header": True, "row_role": "header", "source_pages": [24]},
        {"row_index": 1, "is_header": False, "row_role": "data", "source_pages": [24]},
        {"row_index": 2, "is_header": False, "row_role": "data", "source_pages": [24]},
        {"row_index": 3, "is_header": False, "row_role": "data", "source_pages": [25]},
    ]
    res = GroupContextAnalyzer().analyze(_make_table(rows=rows, row_metadata=meta))
    assert res["content"]["row_metadata"][2]["group_context"]["status"] == "not_applicable"
    assert res["content"]["row_metadata"][3]["group_context"]["status"] == "unknown"


def test_13_non_data_target_row_is_not_applicable():
    rows = [
        ["TT", "Lĩnh vực", "Ngành", "Mã ngành"],
        ["3", "Phần mềm hệ thống", "Công nghệ thông tin", "7480201"],
        ["", "", "(chuyên ngành Công nghệ thông tin)", ""],
    ]
    meta = [
        {"row_index": 0, "is_header": True, "row_role": "header", "source_pages": [24]},
        {"row_index": 1, "is_header": False, "row_role": "data", "source_pages": [24]},
        {"row_index": 2, "is_header": False, "row_role": "wrapped_continuation", "is_wrapped_continuation": True, "source_pages": [25]},
    ]
    res = GroupContextAnalyzer().analyze(_make_table(rows=rows, row_metadata=meta))
    assert res["content"]["row_metadata"][2]["group_context"]["status"] == "not_applicable"


def test_14_target_row_without_real_major_data_returns_unknown():
    rows = [
        ["TT", "Lĩnh vực", "Ngành", "Mã ngành"],
        ["3", "Phần mềm hệ thống", "Công nghệ thông tin", "7480201"],
        ["", "", "-", ""],
    ]
    meta = [
        {"row_index": 0, "is_header": True, "row_role": "header", "source_pages": [24]},
        {"row_index": 1, "is_header": False, "row_role": "data", "source_pages": [24]},
        {"row_index": 2, "is_header": False, "row_role": "data", "source_pages": [25]},
    ]
    res = GroupContextAnalyzer().analyze(_make_table(rows=rows, row_metadata=meta))
    gc = res["content"]["row_metadata"][2]["group_context"]
    assert gc["status"] == "unknown"
    assert gc["provenance"]["reason"] == "no_major_data_in_target_row"


# ---------------- Ambiguous cases (15-19) ----------------


def test_15_new_stt_with_empty_major_group_is_ambiguous():
    rows = [
        ["TT", "Lĩnh vực", "Ngành", "Mã ngành"],
        ["3", "Phần mềm hệ thống", "Công nghệ thông tin", "7480201"],
        ["4", "", "Kỹ thuật cơ khí", "7510201"],
    ]
    meta = [
        {"row_index": 0, "is_header": True, "row_role": "header", "source_pages": [24]},
        {"row_index": 1, "is_header": False, "row_role": "data", "source_pages": [24]},
        {"row_index": 2, "is_header": False, "row_role": "data", "source_pages": [25]},
    ]
    res = GroupContextAnalyzer().analyze(_make_table(rows=rows, row_metadata=meta))
    gc = res["content"]["row_metadata"][2]["group_context"]
    assert gc["status"] == "ambiguous"
    assert gc["stt"] == "4"
    assert gc["major_group"] is None
    assert gc["provenance"]["reason"] == "stt_present_without_major_group"


def test_16_lookahead_stt_reset_to_one_is_ambiguous():
    table = _make_p24_fixture()
    table["content"]["rows_after_merge_resolution"][3][0] = "1"
    res = GroupContextAnalyzer().analyze(table)
    gc = res["content"]["row_metadata"][2]["group_context"]
    assert gc["status"] == "ambiguous"
    assert gc["major_group"] is None
    assert gc["provenance"]["reason"] == "lookahead_stt_reset_to_one"


def test_17_lookahead_stt_decreased_is_ambiguous():
    table = _make_p24_fixture()
    table["content"]["rows_after_merge_resolution"][3][0] = "2"
    res = GroupContextAnalyzer().analyze(table)
    gc = res["content"]["row_metadata"][2]["group_context"]
    assert gc["status"] == "ambiguous"
    assert gc["major_group"] is None
    assert gc["provenance"]["reason"] == "lookahead_stt_decreased_or_non_increasing"


def test_18_direct_major_group_with_empty_stt_preserves_direct_without_inventing_stt():
    rows = [
        ["TT", "Lĩnh vực", "Ngành", "Mã ngành"],
        ["3", "Phần mềm hệ thống", "Công nghệ thông tin", "7480201"],
        ["", "Kỹ thuật Cơ khí", "Công nghệ kỹ thuật cơ khí", "7510201"],
    ]
    meta = [
        {"row_index": 0, "is_header": True, "row_role": "header", "source_pages": [24]},
        {"row_index": 1, "is_header": False, "row_role": "data", "source_pages": [24]},
        {"row_index": 2, "is_header": False, "row_role": "data", "source_pages": [25]},
    ]
    res = GroupContextAnalyzer().analyze(_make_table(rows=rows, row_metadata=meta))
    gc = res["content"]["row_metadata"][2]["group_context"]
    assert gc["status"] == "direct"
    assert gc["major_group"] == "Kỹ thuật Cơ khí"
    assert gc["stt"] is None
    assert gc["is_group_start"] is None


def test_19_ambiguous_boundary_stt_gap_or_lookahead_barrier():
    # Next STT jumps from 3 to 6 -> ambiguous boundary between continuation and new table.
    table = _make_p24_fixture()
    table["content"]["rows_after_merge_resolution"][3][0] = "6"
    res = GroupContextAnalyzer().analyze(table)
    gc = res["content"]["row_metadata"][2]["group_context"]
    assert gc["status"] == "ambiguous"
    assert gc["provenance"]["reason"] == "lookahead_stt_gap_ambiguous"


# ---------------- Immutability & Idempotency (20-28) ----------------


def _run_with_snapshot():
    table = _make_p24_fixture()
    table["content"]["effective_column_schema"] = deepcopy(_default_column_analysis())
    table["content"]["header_provenance"] = {"status": "local", "source_chain_id": "chain_p24_t1"}
    before = deepcopy(table)
    after = GroupContextAnalyzer().analyze(table)
    return before, after


def test_20_does_not_mutate_rows_raw():
    before, after = _run_with_snapshot()
    assert after["content"]["rows_raw"] == before["content"]["rows_raw"]


def test_21_does_not_mutate_rows_raw_stitched():
    before, after = _run_with_snapshot()
    assert after["content"]["rows_raw_stitched"] == before["content"]["rows_raw_stitched"]


def test_22_does_not_mutate_rows_after_merge_resolution():
    before, after = _run_with_snapshot()
    assert after["content"]["rows_after_merge_resolution"] == before["content"]["rows_after_merge_resolution"]


def test_23_does_not_mutate_rows_normalized():
    before, after = _run_with_snapshot()
    assert after["content"]["rows_normalized"] == before["content"]["rows_normalized"]


def test_24_does_not_mutate_cell_geometry_raw():
    before, after = _run_with_snapshot()
    assert after["content"]["cell_geometry_raw"] == before["content"]["cell_geometry_raw"]


def test_25_does_not_mutate_row_role():
    before, after = _run_with_snapshot()
    assert [m["row_role"] for m in after["content"]["row_metadata"]] == [
        m["row_role"] for m in before["content"]["row_metadata"]
    ]


def test_26_does_not_mutate_entity_relation():
    before, after = _run_with_snapshot()
    assert [m["entity_relation"] for m in after["content"]["row_metadata"]] == [
        m["entity_relation"] for m in before["content"]["row_metadata"]
    ]


def test_27_does_not_mutate_column_analysis_and_effective_column_schema():
    before, after = _run_with_snapshot()
    assert after["content"]["column_analysis"] == before["content"]["column_analysis"]
    assert after["content"]["effective_column_schema"] == before["content"]["effective_column_schema"]


def test_28_idempotent_when_run_twice():
    table = _make_p24_fixture()
    analyzer = GroupContextAnalyzer()
    analyzer.analyze(table)
    first_pass = deepcopy(table["content"]["row_metadata"])
    analyzer.analyze(table)
    second_pass = deepcopy(table["content"]["row_metadata"])
    assert first_pass == second_pass


# ---------------- Orchestration integration check ----------------


def test_29_orchestration_runs_p47a_and_isolates_per_table_error(monkeypatch, caplog):
    t1 = _make_p24_fixture()
    t2 = _make_p24_fixture()
    t2["table_id"] = "p24_t2"
    t2["chain_id"] = "chain_p24_t2"

    orig_analyze = GroupContextAnalyzer.analyze

    def _flaky_analyze(self, tbl: dict[str, Any]) -> dict[str, Any]:
        if tbl.get("table_id") == "p24_t1":
            raise RuntimeError("simulated p47a error")
        return orig_analyze(self, tbl)

    monkeypatch.setattr(pdf_extractor_mod.GroupContextAnalyzer, "analyze", _flaky_analyze)

    with caplog.at_level("ERROR"):
        _apply_document_level_table_analysis([t1, t2])

    # t1 failed cleanly with logged error; t2 still succeeded.
    assert "GroupContextAnalyzer failed for table_id=p24_t1" in caplog.text
    assert t2["content"]["row_metadata"][2]["group_context"]["status"] == "inherited"

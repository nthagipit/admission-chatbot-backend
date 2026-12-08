from app.rag.v2.ingestion.table_processing_pipeline import TableProcessingPipeline


def test_only_detected_merged_cells_are_filled():
    table = {
        "type": "table",
        "table_id": "sample",
        "section": "Học phí",
        "content": {
            "rows_raw_stitched": [
                ["STT", "Tên ngành", "Học phí"],
                ["1", "Công nghệ thông tin", "1.000.000"],
                ["", "", "1.200.000"],
            ],
            "cell_geometry_raw": [
                [[0, 0, 20, 10], [20, 0, 100, 10], [100, 0, 150, 10]],
                [[0, 10, 20, 20], [20, 10, 100, 30], [100, 10, 150, 20]],
                [None, None, [100, 20, 150, 30]],
            ],
            "merged_cells": [{
                "cell_id": "r1_c1",
                "row_index": 1,
                "column_index": 1,
                "row_span": 2,
                "column_span": 1,
                "merge_type": "vertical",
                "covered_cells": [[2, 1]],
                "bbox": [20, 10, 100, 30],
            }],
            "row_metadata": [
                {"row_index": 0, "is_header": True, "source_pages": [1]},
                {"row_index": 1, "is_header": False, "source_pages": [1]},
                {"row_index": 2, "is_header": False, "source_pages": [1]},
            ],
        },
    }

    result = TableProcessingPipeline().process(table)
    assert result["content"]["rows_normalized"][2][1] == "Công nghệ thông tin"
    assert result["content"]["cell_geometry_raw"][2][1] is None
    assert result["content"]["rows_raw_stitched"][2][1] == ""


def test_blank_without_merge_is_not_filled():
    table = {
        "type": "table",
        "content": {
            "rows_raw_stitched": [["A", "B"], ["value", ""]],
            "cell_geometry_raw": [
                [[0, 0, 10, 10], [10, 0, 20, 10]],
                [[0, 10, 10, 20], [10, 10, 20, 20]],
            ],
            "merged_cells": [],
            "row_metadata": [
                {"row_index": 0, "is_header": True},
                {"row_index": 1, "is_header": False},
            ],
        },
    }
    result = TableProcessingPipeline().process(table)
    assert result["content"]["rows_normalized"][1][1] == ""

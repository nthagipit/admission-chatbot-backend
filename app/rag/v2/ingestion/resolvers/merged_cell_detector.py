
from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any


BBox = tuple[float, float, float, float]


class MergedCellDetector:
    """
    Detect merged cells from pdfplumber cell geometry.

    Assumption verified on the current admission PDF:
    - A merged origin cell has a bbox spanning multiple rows
      and/or columns.
    - Covered positions are represented as None.
    - Normal empty cells still have their own bbox.

    This class only analyzes geometry. It never modifies table rows.
    """

    def __init__(self, tolerance: float = 1.5):
        self.tolerance = tolerance
    # 1. Read raw geometry
    @staticmethod
    def _to_bbox(value: Any) -> BBox | None:
        if not isinstance(value, (list, tuple)):
            return None

        if len(value) != 4:
            return None

        try:
            x0, top, x1, bottom = map(float, value)
        except (TypeError, ValueError):
            return None

        if x1 <= x0 or bottom <= top:
            return None

        return x0, top, x1, bottom

    def get_raw_geometry(
        self,
        table: dict[str, Any],
    ) -> list[list[BBox | None]]:

        content = table.get("content", {})

        geometry = (
            content.get("cell_geometry_raw")
            or content.get("cell_geometry")
            or []
        )

        return [
            [
                self._to_bbox(cell)
                for cell in row
            ]
            for row in geometry
        ]

    # 2. Infer row bands

    def infer_row_bands(
        self,
        geometry: list[list[BBox | None]],
    ) -> list[dict[str, float] | None]:
        """
        Infer the vertical interval of each physical row.

        Use the smallest bottom coordinate among cells in the
        row because some cells may span several physical rows.

        Example:
            Row 2:
                col 0 bottom = 534.1 (merged)
                col 5 bottom = 266.5 (normal)
            => row 2 bottom = 266.5
        """

        bands = []

        for row in geometry:
            boxes = [
                bbox
                for bbox in row
                if bbox is not None
            ]

            if not boxes:
                bands.append(None)
                continue

            top = min(bbox[1] for bbox in boxes)
            bottom = min(bbox[3] for bbox in boxes)

            if bottom <= top:
                bands.append(None)
                continue

            bands.append({
                "top": top,
                "bottom": bottom,
            })

        return bands

    # 3. Infer column bands


    def infer_column_bands(
        self,
        geometry: list[list[BBox | None]],
    ) -> list[dict[str, float] | None]:
        """
        Infer approximate horizontal interval of each column.

        Median coordinates reduce the influence of merged cells
        whose bbox extends across multiple columns.
        """

        max_cols = max(
            (len(row) for row in geometry),
            default=0,
        )

        bands = []

        for col_idx in range(max_cols):
            x0_values = []
            x1_values = []

            for row in geometry:
                if col_idx >= len(row):
                    continue

                bbox = row[col_idx]

                if bbox is None:
                    continue

                x0_values.append(bbox[0])
                x1_values.append(bbox[2])

            if not x0_values:
                bands.append(None)
                continue

            x0 = float(median(x0_values))
            x1 = float(median(x1_values))

            if x1 <= x0:
                bands.append(None)
                continue

            bands.append({
                "x0": x0,
                "x1": x1,
            })

        return bands

    # 4. Find consecutive row span
    def _get_row_span(
        self,
        origin_bbox,
        origin_row,
        origin_col,
        geometry,
        row_bands,
    ):
        _, origin_top, _, origin_bottom = origin_bbox

        covered_rows = [origin_row]

        for row_idx in range(origin_row + 1, len(geometry)):
            band = row_bands[row_idx]

            if band is None:
                break

            # Phải tồn tại vị trí tương ứng trong dòng.
            if origin_col >= len(geometry[row_idx]):
                break

            # Gặp cell có bbox riêng => bắt đầu một cell mới.
            # Không được tiếp tục kéo dài merge.
            if geometry[row_idx][origin_col] is not None:
                break

            is_inside = (
                band["top"] >= origin_top - self.tolerance
                and band["bottom"] <= origin_bottom + self.tolerance
            )

            if not is_inside:
                break

            covered_rows.append(row_idx)

        return covered_rows

    # 5. Find consecutive column span
    def _get_column_span(
        self,
        origin_bbox,
        origin_row,
        origin_col,
        geometry,
        column_bands,
    ):
        origin_x0, _, origin_x1, _ = origin_bbox

        covered_columns = [origin_col]

        if origin_row >= len(geometry):
            return covered_columns

        row = geometry[origin_row]

        for col_idx in range(origin_col + 1, len(column_bands)):
            band = column_bands[col_idx]

            if band is None:
                break

            if col_idx >= len(row):
                break

            # Gặp cell có bbox riêng => dừng.
            if row[col_idx] is not None:
                break

            is_inside = (
                band["x0"] >= origin_x0 - self.tolerance
                and band["x1"] <= origin_x1 + self.tolerance
            )

            if not is_inside:
                break

            covered_columns.append(col_idx)

        return covered_columns
    
    # 6. Validator
    def validate_merge_results(self, table):
        content = table.get("content", {})
        geometry = self.get_raw_geometry(table)
        merged_cells = content.get("merged_cells", [])

        errors = []
        coverage_owner = {}

        for merge in merged_cells:
            cell_id = merge["cell_id"]
            row_idx = merge["row_index"]
            col_idx = merge["column_index"]

            row_span = merge["row_span"]
            col_span = merge["column_span"]
            covered_cells = merge["covered_cells"]

            # 1. Kiểm tra số lượng covered cells
            expected_count = row_span * col_span - 1

            if len(covered_cells) != expected_count:
                errors.append(
                    f"{cell_id}: expected {expected_count} covered cells, "
                    f"got {len(covered_cells)}"
                )

            # 2. Kiểm tra vùng merge liên tục
            expected_cells = {
                (r, c)
                for r in range(row_idx, row_idx + row_span)
                for c in range(col_idx, col_idx + col_span)
                if (r, c) != (row_idx, col_idx)
            }

            actual_cells = {
                (r, c) for r, c in covered_cells
            }

            if expected_cells != actual_cells:
                errors.append(
                    f"{cell_id}: covered cells are not a complete rectangle"
                )

            # 3. Kiểm tra geometry của từng ô bị chiếm
            for target_row, target_col in covered_cells:
                if target_row >= len(geometry):
                    errors.append(
                        f"{cell_id}: row {target_row} out of range"
                    )
                    continue

                if target_col >= len(geometry[target_row]):
                    errors.append(
                        f"{cell_id}: column {target_col} out of range"
                    )
                    continue

                if geometry[target_row][target_col] is not None:
                    errors.append(
                        f"{cell_id}: covered cell "
                        f"({target_row}, {target_col}) has geometry"
                    )

                # 4. Kiểm tra overlap
                key = (target_row, target_col)

                if key in coverage_owner:
                    errors.append(
                        f"Overlapping coverage at {key}: "
                        f"{coverage_owner[key]} and {cell_id}"
                    )
                else:
                    coverage_owner[key] = cell_id

        return {
            "is_valid": len(errors) == 0,
            "error_count": len(errors),
            "errors": errors,
        }

    # 7. Detect merged cells

    def analyze(
        self,
        table: dict[str, Any],
    ) -> dict[str, Any]:

        content = table.get("content", {})

        geometry = self.get_raw_geometry(table)

        if not geometry:
            content["merged_cells"] = []
            content["cell_coverage"] = {}
            content["merge_analysis_status"] = "no_geometry"

            table["content"] = content
            return table

        row_bands = self.infer_row_bands(geometry)
        column_bands = self.infer_column_bands(geometry)

        merged_cells = []
        cell_coverage = {}

        for row_idx, row in enumerate(geometry):
            for col_idx, bbox in enumerate(row):

                if bbox is None:
                    continue

                covered_rows = self._get_row_span(
                    bbox,
                    row_idx,
                    col_idx,
                    geometry,
                    row_bands,
                )

                covered_columns = self._get_column_span(
                    bbox,
                    row_idx,
                    col_idx,
                    geometry,
                    column_bands,
                )

                row_span = len(covered_rows)
                column_span = len(covered_columns)

                if row_span == 1 and column_span == 1:
                    continue

                covered_cells = []

                for target_row in covered_rows:
                    for target_col in covered_columns:

                        # Do not include the origin cell.
                        if (
                            target_row == row_idx
                            and target_col == col_idx
                        ):
                            continue

                        target_row_geometry = geometry[target_row]

                        # Only classify None positions as covered.
                        if target_col >= len(target_row_geometry):
                            continue

                        if target_row_geometry[target_col] is not None:
                            continue

                        covered_cells.append([
                            target_row,
                            target_col,
                        ])

                # A large bbox alone is not enough.
                # Require at least one actual None position
                # to be covered by the inferred span.
                if not covered_cells:
                    continue

                if row_span > 1 and column_span > 1:
                    merge_type = "both"
                elif row_span > 1:
                    merge_type = "vertical"
                else:
                    merge_type = "horizontal"

                cell_id = f"r{row_idx}_c{col_idx}"

                merge_info = {
                    "cell_id": cell_id,
                    "row_index": row_idx,
                    "column_index": col_idx,
                    "row_span": row_span,
                    "column_span": column_span,
                    "merge_type": merge_type,
                    "covered_cells": covered_cells,
                    "bbox": list(bbox),
                }

                merged_cells.append(merge_info)

                for target_row, target_col in covered_cells:
                    key = f"{target_row}_{target_col}"

                    cell_coverage.setdefault(
                        key,
                        [],
                    ).append(cell_id)

        content["merged_cells"] = merged_cells
        content["cell_coverage"] = cell_coverage

        content["row_bands"] = row_bands
        content["column_bands"] = column_bands

        content["merge_analysis_status"] = "completed"

        table["content"] = content

        return table

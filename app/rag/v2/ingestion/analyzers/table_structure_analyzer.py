from __future__ import annotations

from typing import Any

from .column_role_analyzer import ColumnRoleAnalyzer
from .header_analyzer import HeaderAnalyzer
from .row_role_analyzer import RowRoleAnalyzer


class TableStructureAnalyzer:
    """
    P4 Orchestrator:
    1. Header provenance & hierarchical header analysis (P4.1 + P4.2)
    2. Column role analysis (P4.3)
    3. Row role classification (P4.4)

    Does NOT mutate rows_raw, rows_raw_stitched, rows_after_merge_resolution,
    rows_normalized, cell_geometry, merged_cells, or cell_coverage.
    """

    def __init__(self):
        self.header_analyzer = HeaderAnalyzer()
        self.column_analyzer = ColumnRoleAnalyzer()
        self.row_analyzer = RowRoleAnalyzer()

    def analyze(self, table: dict[str, Any]) -> dict[str, Any]:
        content = table.setdefault("content", {})
        source_rows = (
            content.get("rows_after_merge_resolution")
            or content.get("rows_normalized")
            or content.get("rows_raw_stitched")
            or content.get("rows_raw")
            or []
        )

        # Normalize local working copy for analysis only; do not alter P2/P3 fields.
        max_cols = max((len(row) for row in source_rows), default=0)
        rows = [
            list(row) + [""] * (max_cols - len(row))
            for row in source_rows
        ]
        metadata = [dict(meta) for meta in content.get("row_metadata", [])]

        updated_meta, header_indices, column_headers, header_analysis = (
            self.header_analyzer.analyze(table, rows, metadata)
        )

        column_analysis = self.column_analyzer.analyze(
            rows=rows,
            header_row_indices=header_indices,
            column_headers=column_headers,
        )

        updated_meta, row_warnings = self.row_analyzer.analyze(
            rows=rows,
            metadata=updated_meta,
            header_row_indices=header_indices,
            column_analysis=column_analysis,
            merged_cells=content.get("merged_cells", []),
        )

        structure_warnings = list(dict.fromkeys(
            list(header_analysis.get("warnings", [])) + row_warnings
        ))

        content["row_metadata"] = updated_meta
        content["header_row_indices"] = header_indices
        content["column_headers"] = column_headers
        content["header_analysis"] = header_analysis
        content["column_analysis"] = column_analysis
        content["structure_warnings"] = structure_warnings
        content["rows_structured"] = [list(r) for r in rows]
        table["content"] = content
        return table

    def reanalyze_rows_with_effective_schema(
        self,
        table: dict[str, Any],
    ) -> dict[str, Any]:
        """
        P4.6.2b: Re-run RowRoleAnalyzer only for tables whose header_provenance
        status is "inherited" and whose effective_column_schema is valid.

        Preserves all local header/column fields, P2/P3 data, and non-row
        warnings. Idempotent across repeated invocations.
        """
        content = table.get("content")
        if not isinstance(content, dict):
            return table

        header_provenance = content.get("header_provenance")
        if not isinstance(header_provenance, dict):
            return table
        if header_provenance.get("status") != "inherited":
            return table

        effective_schema = content.get("effective_column_schema")
        if not isinstance(effective_schema, list) or not effective_schema:
            return table

        source_rows = content.get("rows_after_merge_resolution")
        if not isinstance(source_rows, list) or not source_rows:
            return table

        header_indices = content.get("header_row_indices")
        local_column_analysis = content.get("column_analysis")
        if not isinstance(header_indices, list) or not isinstance(local_column_analysis, list):
            return table

        max_cols = max(
            (len(row) for row in source_rows if isinstance(row, list)),
            default=0,
        )
        rows = [
            list(row) + [""] * (max_cols - len(row))
            for row in source_rows
            if isinstance(row, list)
        ]
        if not rows:
            return table

        is_valid_schema, _, _ = self.row_analyzer._is_valid_inherited_schema(
            rows=rows,
            column_analysis=local_column_analysis,
            effective_column_schema=effective_schema,
            header_provenance=header_provenance,
        )
        if not is_valid_schema:
            return table

        metadata = [
            dict(meta) if isinstance(meta, dict) else {"row_index": idx}
            for idx, meta in enumerate(content.get("row_metadata", []))
        ]
        merged_cells = content.get("merged_cells", [])

        updated_meta, row_warnings = self.row_analyzer.analyze(
            rows=rows,
            metadata=metadata,
            header_row_indices=header_indices,
            column_analysis=local_column_analysis,
            merged_cells=merged_cells if isinstance(merged_cells, list) else [],
            effective_column_schema=effective_schema,
            header_provenance=header_provenance,
        )

        existing_warnings = content.get("structure_warnings", [])
        if not isinstance(existing_warnings, list):
            existing_warnings = []
        preserved_warnings = [
            w for w in existing_warnings
            if not str(w).startswith(("empty_row_at_", "schema_role_conflict_at_col_"))
        ]
        content["row_metadata"] = updated_meta
        content["structure_warnings"] = list(dict.fromkeys(preserved_warnings + row_warnings))
        return table

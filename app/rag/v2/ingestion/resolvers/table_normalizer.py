from __future__ import annotations

from typing import Any


class TableNormalizer:
    """
    Produce a rectangular, chunk-ready view while retaining all source data.
    Does not perform generic forward-fill. Merged-cell expansion must already
    have been done by MergedCellResolver.
    """

    def normalize(self, table: dict[str, Any]) -> dict[str, Any]:
        content = table.setdefault("content", {})
        source_rows = content.get("rows_structured") or content.get("rows_after_merge_resolution") or []
        rows = [list(r) for r in source_rows]
        width = max((len(r) for r in rows), default=0)
        rows = [r + [""] * (width - len(r)) for r in rows]

        metadata = [dict(m) for m in content.get("row_metadata", [])]
        while len(metadata) < len(rows):
            i = len(metadata)
            metadata.append({
                "row_index": i,
                "source_pages": [table.get("page")] if table.get("page") else [],
                "is_header": False,
                "row_role": "data",
            })

        # Explicit provenance mapping for any later row transformations.
        for i, meta in enumerate(metadata):
            meta["row_index"] = i
            meta.setdefault("source_row_indices", [i])
            meta.setdefault("source_pages", [])
            meta["source_row_indices"] = list(dict.fromkeys(meta["source_row_indices"]))

        content["rows_normalized"] = rows
        content["row_metadata"] = metadata
        content["row_count_normalized"] = len(rows)
        content["column_counts"] = [len(r) for r in rows]
        content["table_normalization_status"] = "completed"
        table["content"] = content
        return table

from __future__ import annotations

from typing import Any, Callable

from app.rag.v2.ingestion.resolvers.merged_cell_resolver import MergedCellResolver
from app.rag.v2.ingestion.analyzers.table_structure_analyzer import TableStructureAnalyzer
from app.rag.v2.ingestion.resolvers.table_normalizer import TableNormalizer


WrappedRowMerger = Callable[
    [dict[str, Any], list[list[str]], list[dict[str, Any]]],
    tuple[list[list[str]], list[dict[str, Any]]],
]


class TableProcessingPipeline:
    """
    Run after multipage stitching and before chunking.

    Requires MergedCellDetector.analyze(table) to have populated merged_cells.
    An optional wrapped_row_merger is run after merged-cell expansion and
    before header analysis, so provenance can be retained in its metadata.
    """

    def __init__(self):
        self.resolver = MergedCellResolver()
        self.analyzer = TableStructureAnalyzer()
        self.normalizer = TableNormalizer()

    def process(
        self,
        table: dict[str, Any],
        wrapped_row_merger: WrappedRowMerger | None = None,
    ) -> dict[str, Any]:
        table = self.resolver.resolve(table)
        content = table.setdefault("content", {})

        if wrapped_row_merger is not None:
            rows = content.get("rows_after_merge_resolution", [])
            metadata = content.get("row_metadata", [])
            rows, metadata = wrapped_row_merger(table, rows, metadata)
            content["rows_after_merge_resolution"] = rows
            content["row_metadata"] = metadata
            table["content"] = content

        table = self.analyzer.analyze(table)
        table = self.normalizer.normalize(table)
        return table

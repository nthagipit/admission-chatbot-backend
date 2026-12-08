from __future__ import annotations

import re
from copy import deepcopy
from typing import Any


class HeaderInheritanceAnalyzer:
    """
    P4.6.1 - Inherit local header/schema within confirmed logical table groups.

    This analyzer:
    - Uses only P4.5 confirmed logical_table_groups.
    - Uses only trusted local headers as inheritance sources.
    - Does not overwrite local header analysis.
    - Does not modify rows, merged cells, geometry, or P4.3 column_analysis.
    - Does not inherit from an already inherited schema.
    """

    DERIVED_FIELDS = (
        "effective_column_headers",
        "header_provenance",
        "effective_column_schema",
    )

    def analyze(
        self,
        tables: list[dict[str, Any]],
        logical_table_groups: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not tables:
            return tables

        table_by_chain_id: dict[str, dict[str, Any]] = {}

        # Clear previous derived results to make repeated execution idempotent.
        for table in tables:
            content = table.setdefault("content", {})

            for field in self.DERIVED_FIELDS:
                content.pop(field, None)

            chain_id = self._get_chain_id(table)
            if chain_id:
                table_by_chain_id[chain_id] = table

        # Initialize every table with its own local schema or unknown status.
        for chain_id, table in table_by_chain_id.items():
            local_header = self._get_valid_local_header(table)

            if local_header is not None:
                self._write_local_result(
                    table=table,
                    chain_id=chain_id,
                    local_header=local_header,
                    logical_table_id=None,
                )
            else:
                self._write_unknown_result(
                    table=table,
                    logical_table_id=None,
                )

        # Process only groups explicitly confirmed by P4.5.
        for group in logical_table_groups or []:
            logical_table_id = group.get("logical_table_id")
            chain_ids = group.get("chain_ids") or []

            if not logical_table_id or not isinstance(chain_ids, list):
                continue

            group_tables = [
                (chain_id, table_by_chain_id[chain_id])
                for chain_id in chain_ids
                if isinstance(chain_id, str)
                and chain_id in table_by_chain_id
            ]

            if len(group_tables) < 2:
                continue

            self._process_group(
                logical_table_id=logical_table_id,
                group_tables=group_tables,
            )

        return tables

    def _process_group(
        self,
        logical_table_id: str,
        group_tables: list[tuple[str, dict[str, Any]]],
    ) -> None:
        local_sources: list[dict[str, Any]] = []

        for chain_id, table in group_tables:
            local_header = self._get_valid_local_header(table)

            if local_header is not None:
                local_sources.append({
                    "chain_id": chain_id,
                    "table": table,
                    "header": local_header,
                })

        # No trusted local header exists in this group.
        if not local_sources:
            for _, table in group_tables:
                self._write_unknown_result(table, logical_table_id)
            return

        # All trusted local sources must be mutually compatible.
        reference_source = local_sources[0]
        compatible_sources = all(
            self._are_schemas_compatible(
                reference_source["header"],
                source["header"],
            )
            for source in local_sources[1:]
        )

        if not compatible_sources:
            # Preserve valid local schemas, but do not propagate
            # a potentially conflicting schema to headerless tables.
            for chain_id, table in group_tables:
                local_header = self._get_valid_local_header(table)

                if local_header is not None:
                    self._write_local_result(
                        table=table,
                        chain_id=chain_id,
                        local_header=local_header,
                        logical_table_id=logical_table_id,
                    )
                else:
                    self._write_unknown_result(
                        table,
                        logical_table_id,
                    )
            return

        source = reference_source
        source_chain_id = source["chain_id"]
        source_header = source["header"]

        for chain_id, table in group_tables:
            local_header = self._get_valid_local_header(table)

            if local_header is not None:
                # Local header always takes precedence.
                self._write_local_result(
                    table=table,
                    chain_id=chain_id,
                    local_header=local_header,
                    logical_table_id=logical_table_id,
                )
                continue

            target_column_count = self._get_column_count(table)

            if target_column_count != source_header["column_count"]:
                self._write_unknown_result(
                    table,
                    logical_table_id,
                )
                continue

            self._write_inherited_result(
                table=table,
                logical_table_id=logical_table_id,
                source_chain_id=source_chain_id,
                source_header=source_header,
            )

    def _get_valid_local_header(
        self,
        table: dict[str, Any],
    ) -> dict[str, Any] | None:
        content = table.get("content") or {}

        header_analysis = content.get("header_analysis") or {}
        if header_analysis.get("status") != "detected":
            return None

        headers = content.get("column_headers")
        header_indices = content.get("header_row_indices")
        column_analysis = content.get("column_analysis")

        if not isinstance(headers, list) or not headers:
            return None

        if not isinstance(header_indices, list) or not header_indices:
            return None

        if not isinstance(column_analysis, list) or not column_analysis:
            return None

        if not all(isinstance(header, str) for header in headers):
            return None

        column_count = self._get_column_count(table)

        if column_count is None:
            return None

        if len(headers) != column_count:
            return None

        if len(column_analysis) != column_count:
            return None

        if not any(self._normalize(header) for header in headers):
            return None

        return {
            "headers": list(headers),
            "header_row_indices": list(header_indices),
            "column_analysis": deepcopy(column_analysis),
            "column_count": column_count,
        }

    def _get_column_count(
        self,
        table: dict[str, Any],
    ) -> int | None:
        content = table.get("content") or {}

        candidates: list[int] = []

        headers = content.get("column_headers")
        if isinstance(headers, list) and headers:
            candidates.append(len(headers))

        column_analysis = content.get("column_analysis")
        if isinstance(column_analysis, list) and column_analysis:
            candidates.append(len(column_analysis))

        for field in (
            "rows_structured",
            "rows_after_merge_resolution",
            "rows_normalized",
            "rows_raw_stitched",
            "rows_raw",
        ):
            rows = content.get(field)

            if isinstance(rows, list):
                row_lengths = [
                    len(row)
                    for row in rows
                    if isinstance(row, (list, tuple))
                ]

                if row_lengths:
                    candidates.append(max(row_lengths))

        if not candidates:
            return None

        # A mismatch indicates inconsistent table metadata.
        if len(set(candidates)) != 1:
            return None

        return candidates[0]

    def _are_schemas_compatible(
        self,
        left: dict[str, Any],
        right: dict[str, Any],
    ) -> bool:
        if left["column_count"] != right["column_count"]:
            return False

        left_headers = left["headers"]
        right_headers = right["headers"]

        left_columns = left["column_analysis"]
        right_columns = right["column_analysis"]

        for index in range(left["column_count"]):
            left_role = self._get_column_role(left_columns[index])
            right_role = self._get_column_role(right_columns[index])

            # Two explicitly known, different roles are a hard conflict.
            if (
                left_role != "unknown"
                and right_role != "unknown"
                and left_role != right_role
            ):
                return False

            # If neither side has a known role, require matching labels.
            if left_role == "unknown" and right_role == "unknown":
                if (
                    self._normalize(left_headers[index])
                    != self._normalize(right_headers[index])
                ):
                    return False

        return True

    def _get_column_role(self, column: dict[str, Any]) -> str:
        if not isinstance(column, dict):
            return "unknown"

        role = column.get("role")

        if not role:
            role = column.get("header_role")

        return str(role or "unknown").strip().lower()

    def _write_local_result(
        self,
        table: dict[str, Any],
        chain_id: str,
        local_header: dict[str, Any],
        logical_table_id: str | None,
    ) -> None:
        content = table.setdefault("content", {})

        content["effective_column_headers"] = list(
            local_header["headers"]
        )

        content["effective_column_schema"] = (
            self._build_effective_schema(
                local_header,
                chain_id,
            )
        )

        content["header_provenance"] = {
            "status": "local",
            "logical_table_id": logical_table_id,
            "source_chain_id": chain_id,
            "source_header_row_indices": list(
                local_header["header_row_indices"]
            ),
        }

    def _write_inherited_result(
        self,
        table: dict[str, Any],
        logical_table_id: str,
        source_chain_id: str,
        source_header: dict[str, Any],
    ) -> None:
        content = table.setdefault("content", {})

        content["effective_column_headers"] = list(
            source_header["headers"]
        )

        content["effective_column_schema"] = (
            self._build_effective_schema(
                source_header,
                source_chain_id,
            )
        )

        content["header_provenance"] = {
            "status": "inherited",
            "logical_table_id": logical_table_id,
            "source_chain_id": source_chain_id,
            "source_header_row_indices": list(
                source_header["header_row_indices"]
            ),
        }

    def _write_unknown_result(
        self,
        table: dict[str, Any],
        logical_table_id: str | None,
    ) -> None:
        content = table.setdefault("content", {})

        content["effective_column_headers"] = []
        content["effective_column_schema"] = []

        content["header_provenance"] = {
            "status": "unknown",
            "logical_table_id": logical_table_id,
            "source_chain_id": None,
            "source_header_row_indices": [],
        }

    def _build_effective_schema(
        self,
        source_header: dict[str, Any],
        source_chain_id: str,
    ) -> list[dict[str, Any]]:
        result = []

        for index, column in enumerate(
            source_header["column_analysis"]
        ):
            item = deepcopy(column)

            item["column_index"] = index
            item["header"] = source_header["headers"][index]
            item["schema_source_chain_id"] = source_chain_id

            result.append(item)

        return result

    def _get_chain_id(
        self,
        table: dict[str, Any],
    ) -> str | None:
        content = table.get("content") or {}

        chain_id = table.get("chain_id") or content.get("chain_id")

        if chain_id is None:
            return None

        return str(chain_id)

    def _normalize(self, value: Any) -> str:
        text = str(value or "").lower()
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
        return re.sub(r"\s+", " ", text).strip()
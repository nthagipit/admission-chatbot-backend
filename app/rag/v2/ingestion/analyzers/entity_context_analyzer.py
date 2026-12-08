from __future__ import annotations

import re
from typing import Any


IDENTITY_ROLES = ("stt", "admission_code", "major_code", "major_name")
MAJOR_IDENTITY_ROLES = ("major_code", "major_name")
PAYLOAD_ROLES = (
    "admission_method",
    "quota",
    "enrollment_count",
    "admission_score",
    "cutoff_score",
    "tuition",
    "subject_group",
)
_NOTE_OR_BREAK_PREFIXES = (
    "ghi chú",
    "chú ý",
    "lưu ý",
    "(*)",
    "bảng ",
    "phụ lục ",
)


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).lower()


def _get_row_pages(meta: dict[str, Any]) -> list[int]:
    pages = meta.get("source_pages")
    if not isinstance(pages, list):
        return []
    return [p for p in pages if isinstance(p, int) and not isinstance(p, bool)]


def _is_note_or_break_row(row: list[str]) -> bool:
    non_empty = [cell.strip() for cell in row if cell.strip()]
    if len(non_empty) != 1:
        return False
    lowered = _norm(non_empty[0])
    return any(lowered.startswith(prefix) for prefix in _NOTE_OR_BREAK_PREFIXES)


def _is_meaningful_cell(value: str) -> bool:
    cleaned = value.strip()
    if not cleaned:
        return False
    return bool(re.search(r"[0-9A-Za-zÀ-ỹ]", cleaned))


class EntityContextAnalyzer:
    """
    P4.9b: Infer parent entity_context metadata for `continuation_of_previous_entity`
    rows without mutating table cell values, geometry, row_role, entity_relation,
    or P4.7 group_context.

    Runs after GroupContextAnalyzer in `_apply_document_level_table_analysis()`.
    """

    @staticmethod
    def _extract_schema(
        content: dict[str, Any],
        col_count: int,
    ) -> tuple[dict[int, str], list[int], str | None]:
        """
        Return (identity_col_roles, payload_cols, schema_source).
        Maps each identity column_index to its exact role (`stt`, `admission_code`,
        `major_code`, `major_name`), supporting multiple `major_name` columns.
        """
        header_prov = content.get("header_provenance")
        is_inherited = (
            isinstance(header_prov, dict)
            and header_prov.get("status") == "inherited"
        )
        effective_schema = content.get("effective_column_schema")
        local_schema = content.get("column_analysis")

        candidates: list[tuple[list[dict[str, Any]], str]] = []
        if is_inherited and isinstance(effective_schema, list) and effective_schema:
            candidates.append((effective_schema, "effective_column_schema"))
        if isinstance(local_schema, list) and local_schema:
            candidates.append((local_schema, "local"))
        if not is_inherited and isinstance(effective_schema, list) and effective_schema:
            candidates.append((effective_schema, "effective_column_schema"))

        for schema, source_name in candidates:
            identity_col_roles: dict[int, str] = {}
            payload_cols: list[int] = []

            for item in schema:
                if not isinstance(item, dict):
                    continue
                col_idx = item.get("column_index")
                if (
                    not isinstance(col_idx, int)
                    or isinstance(col_idx, bool)
                    or col_idx < 0
                    or (col_count > 0 and col_idx >= col_count)
                ):
                    continue
                role = str(item.get("role") or "unknown").strip().lower()
                if role in IDENTITY_ROLES:
                    identity_col_roles[col_idx] = role
                elif role in PAYLOAD_ROLES:
                    payload_cols.append(col_idx)

            if any(r in MAJOR_IDENTITY_ROLES for r in identity_col_roles.values()):
                return identity_col_roles, payload_cols, source_name

        return {}, [], None

    @staticmethod
    def _has_payload_data(
        row: list[str],
        identity_col_roles: dict[int, str],
        payload_cols: list[int],
    ) -> bool:
        if payload_cols:
            if any(
                col < len(row) and _is_meaningful_cell(row[col])
                for col in payload_cols
            ):
                return True
        for col_idx, cell in enumerate(row):
            if col_idx in identity_col_roles:
                continue
            if _is_meaningful_cell(cell):
                return True
        return False

    @staticmethod
    def _extract_row_identity(
        row: list[str],
        identity_col_roles: dict[int, str],
    ) -> tuple[dict[str, str], dict[str, str], set[str], bool]:
        """
        Return (column_values, entity_fields, major_codes_norm, has_major_identity).
        - `column_values`: {str(col_idx): cell_text} for non-empty identity cells only.
        - `entity_fields`: first non-empty value per role (`stt`, `admission_code`,
          `major_code`, `major_name`). Never copies `major_code` into `admission_code`.
        """
        column_values: dict[str, str] = {}
        entity_fields: dict[str, str] = {}
        major_codes: set[str] = set()
        has_major_id = False

        for col_idx in sorted(identity_col_roles.keys()):
            if col_idx >= len(row):
                continue
            val = row[col_idx].strip()
            if not val:
                continue
            role = identity_col_roles[col_idx]
            column_values[str(col_idx)] = val
            if role not in entity_fields:
                entity_fields[role] = val
            if role == "major_code":
                major_codes.add(_norm(val))
                has_major_id = True
            elif role == "major_name":
                has_major_id = True

        return column_values, entity_fields, major_codes, has_major_id

    @staticmethod
    def _make_context(
        *,
        status: str,
        is_entity_start: bool | None,
        entity_fields: dict[str, str],
        column_values: dict[str, str],
        source_row_index: int | None,
        source_pages: list[int],
        schema_source: str | None,
        reason: str,
        evidence: list[str],
        confidence: str,
    ) -> dict[str, Any]:
        return {
            "status": status,
            "is_entity_start": is_entity_start,
            "entity_fields": dict(entity_fields),
            "column_values": dict(column_values),
            "provenance": {
                "source_row_index": source_row_index,
                "source_pages": list(source_pages),
                "schema_source": schema_source,
                "reason": reason,
                "evidence": list(evidence),
            },
            "confidence": confidence,
        }

    def analyze(self, table: dict[str, Any]) -> dict[str, Any]:
        content = table.get("content")
        if not isinstance(content, dict):
            return table

        raw_metadata = content.get("row_metadata")
        if not isinstance(raw_metadata, list) or not raw_metadata:
            return table

        source_rows = (
            content.get("rows_after_merge_resolution")
            or content.get("rows_normalized")
            or content.get("rows_structured")
            or []
        )
        max_cols = max(
            (len(r) for r in source_rows if isinstance(r, list)),
            default=0,
        )
        rows = [
            ["" if cell is None else str(cell) for cell in row]
            + [""] * (max_cols - len(row))
            if isinstance(row, list)
            else [""] * max_cols
            for row in source_rows
        ]

        # Copy metadata dicts and clear any previous entity_context for idempotency.
        metadata: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_metadata):
            entry = dict(item) if isinstance(item, dict) else {"row_index": idx}
            entry.pop("entity_context", None)
            metadata.append(entry)

        identity_col_roles, payload_cols, schema_source = self._extract_schema(
            content, max_cols
        )

        if not identity_col_roles:
            for entry in metadata:
                entry["entity_context"] = self._make_context(
                    status="not_applicable",
                    is_entity_start=None,
                    entity_fields={},
                    column_values={},
                    source_row_index=None,
                    source_pages=[],
                    schema_source=None,
                    reason="no_major_identity_columns_in_schema",
                    evidence=[],
                    confidence="high",
                )
            content["row_metadata"] = metadata
            return table

        active_entity: dict[str, Any] | None = None

        for idx, entry in enumerate(metadata):
            row = rows[idx] if idx < len(rows) else [""] * max_cols
            role = str(entry.get("row_role") or "unknown").strip().lower()
            is_header = bool(entry.get("is_header"))
            is_wrapped = bool(entry.get("is_wrapped_continuation")) or role == "wrapped_continuation"
            curr_pages = _get_row_pages(entry)

            # Structural barriers reset active_entity.
            if is_header or role in ("header", "group"):
                active_entity = None
                entry["entity_context"] = self._make_context(
                    status="not_applicable",
                    is_entity_start=None,
                    entity_fields={},
                    column_values={},
                    source_row_index=None,
                    source_pages=curr_pages,
                    schema_source=schema_source,
                    reason="non_data_structural_row",
                    evidence=[f"row_role_{role}"],
                    confidence="high",
                )
                continue

            if role == "empty" or is_wrapped:
                entry["entity_context"] = self._make_context(
                    status="not_applicable",
                    is_entity_start=None,
                    entity_fields={},
                    column_values={},
                    source_row_index=None,
                    source_pages=curr_pages,
                    schema_source=schema_source,
                    reason="empty_or_wrapped_continuation_row",
                    evidence=[f"row_role_{role}"],
                    confidence="high",
                )
                continue

            if _is_note_or_break_row(row):
                active_entity = None
                entry["entity_context"] = self._make_context(
                    status="not_applicable",
                    is_entity_start=None,
                    entity_fields={},
                    column_values={},
                    source_row_index=None,
                    source_pages=curr_pages,
                    schema_source=schema_source,
                    reason="note_or_table_break_row",
                    evidence=["note_or_break_marker"],
                    confidence="high",
                )
                continue

            if role != "data":
                active_entity = None
                entry["entity_context"] = self._make_context(
                    status="not_applicable",
                    is_entity_start=None,
                    entity_fields={},
                    column_values={},
                    source_row_index=None,
                    source_pages=curr_pages,
                    schema_source=schema_source,
                    reason="non_data_row",
                    evidence=[f"row_role_{role}"],
                    confidence="high",
                )
                continue

            col_values, entity_fields, major_codes, has_major_id = (
                self._extract_row_identity(row, identity_col_roles)
            )
            entity_rel = str(entry.get("entity_relation") or "unknown").strip().lower()

            # A. new_entity
            if entity_rel == "new_entity":
                if has_major_id:
                    entry["entity_context"] = self._make_context(
                        status="direct",
                        is_entity_start=True,
                        entity_fields=entity_fields,
                        column_values=col_values,
                        source_row_index=idx,
                        source_pages=curr_pages,
                        schema_source=schema_source,
                        reason="direct_new_entity",
                        evidence=["row_role_data", "entity_relation_new_entity"],
                        confidence="high",
                    )
                    active_entity = {
                        "source_row_index": idx,
                        "source_pages": list(curr_pages),
                        "entity_fields": dict(entity_fields),
                        "column_values": dict(col_values),
                        "major_codes": set(major_codes),
                    }
                else:
                    active_entity = None
                    entry["entity_context"] = self._make_context(
                        status="unknown",
                        is_entity_start=None,
                        entity_fields={},
                        column_values={},
                        source_row_index=None,
                        source_pages=curr_pages,
                        schema_source=schema_source,
                        reason="new_entity_without_major_identity",
                        evidence=["entity_relation_new_entity", "missing_major_identity"],
                        confidence="low",
                    )
                continue

            # B. continuation_of_previous_entity
            if entity_rel == "continuation_of_previous_entity":
                if (
                    active_entity is not None
                    and major_codes
                    and active_entity["major_codes"]
                    and major_codes != active_entity["major_codes"]
                ):
                    entry["entity_context"] = self._make_context(
                        status="ambiguous",
                        is_entity_start=False,
                        entity_fields={},
                        column_values={},
                        source_row_index=None,
                        source_pages=curr_pages,
                        schema_source=schema_source,
                        reason="conflicting_major_code_with_active_entity",
                        evidence=[
                            "entity_relation_continuation_of_previous_entity",
                            "major_code_conflict",
                        ],
                        confidence="low",
                    )
                    continue

                if has_major_id:
                    entry["entity_context"] = self._make_context(
                        status="direct",
                        is_entity_start=False,
                        entity_fields=entity_fields,
                        column_values=col_values,
                        source_row_index=idx,
                        source_pages=curr_pages,
                        schema_source=schema_source,
                        reason="direct_continuation_with_existing_identity",
                        evidence=[
                            "row_role_data",
                            "entity_relation_continuation_of_previous_entity",
                            "direct_major_identity_present",
                        ],
                        confidence="high",
                    )
                    continue

                if active_entity is None:
                    entry["entity_context"] = self._make_context(
                        status="unknown",
                        is_entity_start=None,
                        entity_fields={},
                        column_values={},
                        source_row_index=None,
                        source_pages=curr_pages,
                        schema_source=schema_source,
                        reason="no_active_parent_entity",
                        evidence=[
                            "entity_relation_continuation_of_previous_entity",
                            "missing_active_parent",
                        ],
                        confidence="low",
                    )
                    continue

                if not self._has_payload_data(row, identity_col_roles, payload_cols):
                    entry["entity_context"] = self._make_context(
                        status="unknown",
                        is_entity_start=None,
                        entity_fields={},
                        column_values={},
                        source_row_index=None,
                        source_pages=curr_pages,
                        schema_source=schema_source,
                        reason="no_method_or_metric_data_in_continuation",
                        evidence=[
                            "entity_relation_continuation_of_previous_entity",
                            "empty_payload_columns",
                        ],
                        confidence="low",
                    )
                    continue

                entry["entity_context"] = self._make_context(
                    status="inherited",
                    is_entity_start=False,
                    entity_fields=active_entity["entity_fields"],
                    column_values=active_entity["column_values"],
                    source_row_index=active_entity["source_row_index"],
                    source_pages=active_entity["source_pages"],
                    schema_source=schema_source,
                    reason="entity_continuation_from_active_parent_entity",
                    evidence=[
                        "row_role_data",
                        "entity_relation_continuation_of_previous_entity",
                        "empty_identity_columns_with_method_or_metric_data",
                        f"active_parent_entity_row_{active_entity['source_row_index']}",
                    ],
                    confidence="high",
                )
                continue

            # C. Other/unknown entity_relation on a data row
            active_entity = None
            if has_major_id:
                entry["entity_context"] = self._make_context(
                    status="direct",
                    is_entity_start=None,
                    entity_fields=entity_fields,
                    column_values=col_values,
                    source_row_index=idx,
                    source_pages=curr_pages,
                    schema_source=schema_source,
                    reason="direct_identity_with_unknown_relation",
                    evidence=["row_role_data", "direct_major_identity_present"],
                    confidence="medium",
                )
            else:
                entry["entity_context"] = self._make_context(
                    status="unknown",
                    is_entity_start=None,
                    entity_fields={},
                    column_values={},
                    source_row_index=None,
                    source_pages=curr_pages,
                    schema_source=schema_source,
                    reason="unknown_entity_relation_without_identity",
                    evidence=["row_role_data", f"entity_relation_{entity_rel}"],
                    confidence="low",
                )

        content["row_metadata"] = metadata
        return table

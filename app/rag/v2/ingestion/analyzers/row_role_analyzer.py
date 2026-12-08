from __future__ import annotations

import re
from typing import Any


VALID_ROW_ROLES = (
    "header",
    "data",
    "group",
    "continuation",
    "wrapped_continuation",
    "empty",
    "unknown",
)

MAJOR_CODE_RE = re.compile(r"\b\d{7}[A-Z]{0,3}\b")


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).lower()


def _is_stt_number(value: Any) -> bool:
    return bool(re.fullmatch(r"\d{1,3}[.)]?", str(value or "").strip()))


def _is_numeric_like(value: Any) -> bool:
    norm = str(value or "").strip().replace(",", ".").replace("%", "")
    return bool(re.fullmatch(r"[-+]?\d+(?:\.\d+)?", norm))


class RowRoleAnalyzer:
    """
    P4.4 + P4.6.2a: Classify each row's role and entity relation without mutating row content.

    Tracks the nearest preceding valid data row (ignoring header, empty, and
    wrapped_continuation rows) with conservative identity matching:
    - Uses ONLY confirmed major_code columns as major identity (never treats
      admission_code as major_code).
    - Uses ONLY confirmed stt columns (never defaults to column 0 when no stt
      column exists).
    - Optionally consumes validated inherited `effective_column_schema` per column
      when local `column_analysis` has `unknown` role and `header_provenance`
      confirms `"inherited"` status.
    - Returns entity_relation="unknown" whenever both major_code and STT
      evidence are absent.
    """

    @staticmethod
    def _is_valid_inherited_schema(
        rows: list[list[str]],
        column_analysis: list[dict[str, Any]],
        effective_column_schema: list[dict[str, Any]] | None,
        header_provenance: dict[str, Any] | None,
    ) -> tuple[bool, str | None, dict[int, str]]:
        if not isinstance(header_provenance, dict):
            return False, None, {}
        if header_provenance.get("status") != "inherited":
            return False, None, {}

        source_chain_id = header_provenance.get("source_chain_id")
        if not isinstance(source_chain_id, str) or not source_chain_id.strip():
            return False, None, {}

        if not isinstance(effective_column_schema, list) or not effective_column_schema:
            return False, None, {}

        row_widths = [len(r) for r in rows if isinstance(r, list)]
        table_col_count = max(row_widths) if row_widths else len(column_analysis)
        if table_col_count <= 0:
            return False, None, {}

        if len(effective_column_schema) != table_col_count:
            return False, None, {}

        inherited_by_col: dict[int, str] = {}
        for item in effective_column_schema:
            if not isinstance(item, dict):
                return False, None, {}
            col_idx = item.get("column_index")
            if not isinstance(col_idx, int) or col_idx < 0 or col_idx >= table_col_count:
                return False, None, {}
            if col_idx in inherited_by_col:
                return False, None, {}
            role = str(item.get("role") or "unknown").strip().lower()
            inherited_by_col[col_idx] = role

        if set(inherited_by_col.keys()) != set(range(table_col_count)):
            return False, None, {}

        return True, source_chain_id, inherited_by_col

    @staticmethod
    def _resolve_column_roles(
        rows: list[list[str]],
        column_analysis: list[dict[str, Any]],
        effective_column_schema: list[dict[str, Any]] | None,
        header_provenance: dict[str, Any] | None,
    ) -> tuple[dict[int, str], str, str | None, list[str]]:
        warnings: list[str] = []
        local_by_col: dict[int, str] = {
            item["column_index"]: str(item.get("role") or "unknown").strip().lower()
            for item in (column_analysis or [])
            if isinstance(item, dict) and isinstance(item.get("column_index"), int)
        }

        is_inherited_eligible, source_chain_id, inherited_by_col = (
            RowRoleAnalyzer._is_valid_inherited_schema(
                rows=rows,
                column_analysis=column_analysis,
                effective_column_schema=effective_column_schema,
                header_provenance=header_provenance,
            )
        )

        if not is_inherited_eligible:
            return local_by_col, "local", None, warnings

        resolved_by_col: dict[int, str] = {}
        used_inherited = False
        all_cols = sorted(set(local_by_col.keys()) | set(inherited_by_col.keys()))

        for col_idx in all_cols:
            local_role = local_by_col.get(col_idx, "unknown")
            inherited_role = inherited_by_col.get(col_idx, "unknown")

            if local_role == "unknown":
                resolved_by_col[col_idx] = inherited_role
                if inherited_role != "unknown":
                    used_inherited = True
            elif inherited_role == "unknown" or local_role == inherited_role:
                resolved_by_col[col_idx] = local_role
            else:
                # Conflicting known roles -> safest conservative fallback + warning.
                resolved_by_col[col_idx] = "unknown"
                warnings.append(
                    f"schema_role_conflict_at_col_{col_idx}: "
                    f"local={local_role} vs inherited={inherited_role}"
                )

        if used_inherited:
            return resolved_by_col, "inherited", source_chain_id, warnings
        return resolved_by_col, "local", None, warnings

    def analyze(
        self,
        rows: list[list[str]],
        metadata: list[dict[str, Any]],
        header_row_indices: list[int],
        column_analysis: list[dict[str, Any]],
        merged_cells: list[dict[str, Any]] | None = None,
        effective_column_schema: list[dict[str, Any]] | None = None,
        header_provenance: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        warnings: list[str] = []
        header_set = set(header_row_indices)

        role_by_col, schema_source, schema_source_chain_id, schema_warnings = (
            self._resolve_column_roles(
                rows=rows,
                column_analysis=column_analysis,
                effective_column_schema=effective_column_schema,
                header_provenance=header_provenance,
            )
        )
        warnings.extend(schema_warnings)

        major_code_cols = sorted(
            col for col, role in role_by_col.items()
            if role == "major_code"
        )
        admission_code_cols = sorted(
            col for col, role in role_by_col.items()
            if role == "admission_code"
        )

        # Only confirmed major_code columns serve as major identity.
        identity_code_cols = major_code_cols
        all_code_cols = set(major_code_cols) | set(admission_code_cols)

        method_cols = {
            col for col, role in role_by_col.items()
            if role == "admission_method"
        }
        metric_cols = {
            col for col, role in role_by_col.items()
            if role in ("quota", "enrollment_count", "admission_score", "tuition")
        }
        stt_cols = {col for col, role in role_by_col.items() if role == "stt"}
        stt_col = min(stt_cols) if stt_cols else None

        has_identity_schema = bool(identity_code_cols) or (stt_col is not None)

        horizontal_wide_rows: set[int] = set()
        for m in (merged_cells or []):
            if (
                isinstance(m, dict)
                and m.get("merge_type") == "horizontal"
                and int(m.get("column_span", 1)) >= 3
            ):
                horizontal_wide_rows.add(int(m.get("row_index", -1)))

        # Track nearest preceding valid data row's identity.
        last_data_identity: dict[str, Any] | None = None

        updated_meta: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            meta = dict(metadata[idx]) if idx < len(metadata) else {"row_index": idx}
            nonempty_indices = [
                c_idx for c_idx, val in enumerate(row)
                if str(val or "").strip()
            ]

            if idx in header_set or meta.get("is_header") is True:
                role = "header"
                relation = "unknown"
                confidence = "high"
            elif not nonempty_indices:
                role = "empty"
                relation = "unknown"
                confidence = "high"
                warnings.append(f"empty_row_at_{idx}")
            elif meta.get("is_wrapped_continuation") is True:
                role = "wrapped_continuation"
                relation = "continuation_of_previous_entity"
                confidence = "high"
            else:
                if stt_col is not None and stt_col < len(row):
                    stt_raw = str(row[stt_col] or "").strip()
                    has_stt = _is_stt_number(stt_raw)
                    stt_norm = _norm(stt_raw).rstrip(".)") if has_stt else ""
                else:
                    has_stt = False
                    stt_norm = ""

                curr_codes = tuple(
                    _norm(row[c])
                    for c in identity_code_cols
                    if c < len(row) and _norm(row[c])
                )
                has_multi_code_cell = any(
                    len(MAJOR_CODE_RE.findall(str(row[c] or ""))) > 1
                    for c in identity_code_cols
                    if c < len(row)
                )

                has_any_code = any(c in all_code_cols for c in nonempty_indices)
                has_method = any(c in method_cols for c in nonempty_indices)
                has_metric = any(
                    c in metric_cols and _is_numeric_like(row[c])
                    for c in nonempty_indices
                )

                src_indices = meta.get("source_row_indices", [idx])
                is_wide_banner = (
                    any(si in horizontal_wide_rows for si in src_indices if isinstance(si, int))
                    and len(nonempty_indices) == 1
                    and not has_stt
                    and not has_metric
                )

                if is_wide_banner:
                    role = "group"
                    relation = "unknown"
                    confidence = "medium"
                elif has_stt or has_any_code or has_method or has_metric:
                    role = "data"
                    if not has_identity_schema:
                        # Table has neither major_code nor stt column -> cannot infer entity relation.
                        relation = "unknown"
                        confidence = "low"
                    elif last_data_identity is None:
                        if has_stt or curr_codes:
                            relation = "new_entity"
                            confidence = "high"
                        else:
                            relation = "unknown"
                            confidence = "low"
                    else:
                        prev_codes = last_data_identity["codes"]
                        prev_stt = last_data_identity["stt"]

                        if curr_codes and prev_codes:
                            if has_multi_code_cell or last_data_identity.get("has_multi_code"):
                                relation = "unknown"
                                confidence = "low"
                            elif stt_norm and prev_stt and stt_norm != prev_stt:
                                relation = "new_entity"
                                confidence = "high"
                            elif curr_codes == prev_codes:
                                relation = "continuation_of_previous_entity"
                                confidence = "high"
                            else:
                                relation = "new_entity"
                                confidence = "high"
                        elif stt_norm and prev_stt:
                            if stt_norm == prev_stt:
                                relation = "continuation_of_previous_entity"
                                confidence = "medium"
                            else:
                                relation = "new_entity"
                                confidence = "high"
                        elif (
                            not stt_norm
                            and not curr_codes
                            and (prev_stt or prev_codes)
                            and (has_method or has_metric)
                            and not has_any_code
                        ):
                            relation = "continuation_of_previous_entity"
                            confidence = "medium"
                        elif stt_norm and not prev_stt:
                            relation = "new_entity"
                            confidence = "high"
                        else:
                            relation = "unknown"
                            confidence = "low"

                    # Preserve prior identity context unless this row provides valid identity evidence.
                    if curr_codes or stt_norm:
                        same_codes = (
                            last_data_identity is not None
                            and curr_codes
                            and curr_codes == last_data_identity["codes"]
                        )
                        same_stt = (
                            last_data_identity is not None
                            and stt_norm
                            and stt_norm == last_data_identity["stt"]
                        )
                        last_data_identity = {
                            "codes": curr_codes if curr_codes else (
                                last_data_identity["codes"] if same_stt else ()
                            ),
                            "stt": stt_norm if stt_norm else (
                                last_data_identity["stt"] if same_codes else ""
                            ),
                            "has_multi_code": has_multi_code_cell,
                        }
                elif len(nonempty_indices) >= 2:
                    role = "data"
                    relation = "unknown"
                    confidence = "low"
                else:
                    role = "continuation"
                    has_continuation_evidence = bool(
                        meta.get("is_cross_page_spliced")
                        or meta.get("recovered_cells")
                    )
                    relation = (
                        "continuation_of_previous_entity"
                        if (has_continuation_evidence and last_data_identity is not None)
                        else "unknown"
                    )
                    confidence = "medium" if relation == "continuation_of_previous_entity" else "low"

            meta["row_index"] = idx
            meta["row_role"] = role
            meta["row_role_source"] = "p4_analysis"
            meta["classification_confidence"] = confidence
            meta["entity_relation"] = relation
            meta["row_role_schema_source"] = schema_source
            meta["row_role_schema_source_chain_id"] = schema_source_chain_id
            updated_meta.append(meta)

        return updated_meta, warnings

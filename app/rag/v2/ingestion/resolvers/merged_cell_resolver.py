from __future__ import annotations

import re
from typing import Any


def _parse_stt_int(value: Any) -> int | None:
    text = str(value or "").strip()
    match = re.fullmatch(r"(\d{1,4})[.)]?", text)
    return int(match.group(1)) if match else None


def _is_valid_bbox(bbox: Any) -> bool:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return False
    for coord in bbox:
        if isinstance(coord, bool) or not isinstance(coord, (int, float)):
            return False
    return float(bbox[2]) > float(bbox[0])


class MergedCellResolver:
    """
    Expand only cells explicitly reported by MergedCellDetector.
    Raw rows and raw geometry are never mutated.

    Supports conservative cross-page logical merged-cell recovery when a
    vertical merge starts at the top of a new page with an empty origin cell
    and directly continues a preceding vertical merge on the same column.
    """

    def __init__(self, x_tolerance: float = 5.0):
        self.x_tolerance = x_tolerance

    def _find_cross_page_continuation_source(
        self,
        *,
        merge: dict[str, Any],
        r0: int,
        c0: int,
        rows: list[list[str]],
        max_cols: int,
        row_metadata: list[dict[str, Any]],
        merges: list[dict[str, Any]],
    ) -> tuple[dict[str, Any] | None, str | None, str]:
        if merge.get("merge_type") != "vertical":
            return None, None, "not_vertical_merge"

        if r0 <= 0 or r0 >= len(row_metadata):
            return None, None, "no_preceding_row_at_boundary"

        curr_meta = row_metadata[r0]
        prev_meta = row_metadata[r0 - 1]

        if curr_meta.get("is_header") or prev_meta.get("is_header"):
            return None, None, "header_row_involved"

        curr_pages = [p for p in (curr_meta.get("source_pages") or []) if isinstance(p, int)]
        prev_pages = [p for p in (prev_meta.get("source_pages") or []) if isinstance(p, int)]
        if not curr_pages or not prev_pages:
            return None, None, "missing_source_pages"

        curr_page = curr_pages[0]
        prev_page = prev_pages[-1]
        if curr_page != prev_page + 1:
            return None, None, "not_consecutive_page_boundary"

        # Require both boundary rows to carry actual data outside column c0.
        prev_has_other_data = any(
            rows[r0 - 1][col].strip() for col in range(max_cols) if col != c0
        )
        curr_has_other_data = any(
            rows[r0][col].strip() for col in range(max_cols) if col != c0
        )
        if not (prev_has_other_data and curr_has_other_data):
            return None, None, "insufficient_boundary_row_data"

        # Verify sequential STT continuity when STT numbers are present.
        prev_stt = _parse_stt_int(rows[r0 - 1][0]) if max_cols > 0 else None
        curr_stt = _parse_stt_int(rows[r0][0]) if max_cols > 0 else None
        if prev_stt is not None and curr_stt is not None:
            if curr_stt != prev_stt + 1:
                return None, None, "non_sequential_stt_across_boundary"
        elif (prev_stt is None) != (curr_stt is None):
            return None, None, "mismatched_stt_structure"

        curr_bbox = merge.get("bbox")
        if not isinstance(curr_bbox, (list, tuple)) or len(curr_bbox) != 4:
            return None, None, "missing_current_bbox"

        # Find a vertical merge on the exact same column ending at r0 - 1.
        for candidate in merges:
            if candidate is merge:
                continue
            if candidate.get("merge_type") != "vertical":
                continue
            if int(candidate.get("column_index", -1)) != c0:
                continue

            cand_r0 = int(candidate["row_index"])
            cand_rows = [cand_r0] + [int(t[0]) for t in candidate.get("covered_cells", [])]
            if max(cand_rows) != r0 - 1:
                continue

            cand_bbox = candidate.get("bbox")
            if not isinstance(cand_bbox, (list, tuple)) or len(cand_bbox) != 4:
                continue

            x_aligned = (
                abs(float(cand_bbox[0]) - float(curr_bbox[0])) <= self.x_tolerance
                and abs(float(cand_bbox[2]) - float(curr_bbox[2])) <= self.x_tolerance
            )
            if not x_aligned:
                return None, None, "horizontal_geometry_mismatch"

            cand_value = rows[cand_r0][c0].strip() if 0 <= cand_r0 < len(rows) else ""
            if not cand_value:
                return None, None, "preceding_merge_origin_empty"

            return candidate, cand_value, "cross_page_vertical_merge_continuation"

        return None, None, "no_matching_preceding_vertical_merge"

    @staticmethod
    def _build_merge_occupancy(merges: list[dict[str, Any]]) -> set[tuple[int, int]]:
        occupied: set[tuple[int, int]] = set()
        for m in merges:
            r_idx = int(m["row_index"])
            c_idx = int(m["column_index"])
            occupied.add((r_idx, c_idx))
            for target in m.get("covered_cells", []):
                if isinstance(target, (list, tuple)) and len(target) >= 2:
                    occupied.add((int(target[0]), int(target[1])))
        return occupied

    def _has_aligned_vertical_merge_at(
        self,
        *,
        row_idx: int,
        col_idx: int,
        merges: list[dict[str, Any]],
        cell_geometry: list[Any],
        occupied_coords: set[tuple[int, int]],
    ) -> bool:
        if (row_idx - 1, col_idx) in occupied_coords:
            return False
        if (
            not isinstance(cell_geometry, list)
            or (row_idx - 1) >= len(cell_geometry)
            or not isinstance(cell_geometry[row_idx - 1], list)
            or col_idx >= len(cell_geometry[row_idx - 1])
        ):
            return False
        src_bbox = cell_geometry[row_idx - 1][col_idx]
        if not _is_valid_bbox(src_bbox):
            return False

        for m in merges:
            if (
                m.get("merge_type") == "vertical"
                and int(m.get("row_index", -1)) == row_idx
                and int(m.get("column_index", -1)) == col_idx
            ):
                dst_bbox = m.get("bbox")
                if not _is_valid_bbox(dst_bbox):
                    continue
                if (
                    abs(float(src_bbox[0]) - float(dst_bbox[0])) <= self.x_tolerance
                    and abs(float(src_bbox[2]) - float(dst_bbox[2])) <= self.x_tolerance
                ):
                    return True
        return False

    def _find_cross_page_ordinary_cell_source(
        self,
        *,
        merge: dict[str, Any],
        r0: int,
        c0: int,
        rows: list[list[str]],
        max_cols: int,
        row_metadata: list[dict[str, Any]],
        cell_geometry: list[Any],
        merges: list[dict[str, Any]],
        occupied_coords: set[tuple[int, int]],
    ) -> tuple[dict[str, Any] | None, str | None, str]:
        if merge.get("merge_type") != "vertical":
            return None, None, "not_vertical_merge"

        if r0 <= 0 or r0 >= len(row_metadata):
            return None, None, "no_preceding_row_at_boundary"

        if (r0 - 1, c0) in occupied_coords:
            return None, None, "source_belongs_to_merged_cell"

        curr_meta = row_metadata[r0]
        prev_meta = row_metadata[r0 - 1]

        if curr_meta.get("is_header") or prev_meta.get("is_header"):
            return None, None, "header_row_involved"

        curr_pages = [p for p in (curr_meta.get("source_pages") or []) if isinstance(p, int)]
        prev_pages = [p for p in (prev_meta.get("source_pages") or []) if isinstance(p, int)]
        if not curr_pages or not prev_pages:
            return None, None, "missing_source_pages"

        curr_page = curr_pages[0]
        prev_page = prev_pages[-1]
        if curr_page != prev_page + 1:
            return None, None, "not_consecutive_page_boundary"

        # Require both boundary rows to carry actual data outside column c0.
        prev_has_other_data = any(
            rows[r0 - 1][col].strip() for col in range(max_cols) if col != c0
        )
        curr_has_other_data = any(
            rows[r0][col].strip() for col in range(max_cols) if col != c0
        )
        if not (prev_has_other_data and curr_has_other_data):
            return None, None, "insufficient_boundary_row_data"

        curr_bbox = merge.get("bbox")
        if not _is_valid_bbox(curr_bbox):
            return None, None, "missing_current_bbox"

        if (
            not isinstance(cell_geometry, list)
            or (r0 - 1) >= len(cell_geometry)
            or not isinstance(cell_geometry[r0 - 1], list)
            or c0 >= len(cell_geometry[r0 - 1])
        ):
            return None, None, "missing_source_geometry"

        src_bbox = cell_geometry[r0 - 1][c0]
        if not _is_valid_bbox(src_bbox):
            return None, None, "missing_source_geometry"

        x_aligned = (
            abs(float(src_bbox[0]) - float(curr_bbox[0])) <= self.x_tolerance
            and abs(float(src_bbox[2]) - float(curr_bbox[2])) <= self.x_tolerance
        )
        if not x_aligned:
            return None, None, "horizontal_geometry_mismatch"

        src_value = rows[r0 - 1][c0].strip()
        if not src_value:
            return None, None, "ordinary_source_empty"

        # Verify STT and group identity consistency from initial snapshot only.
        prev_stt_raw = rows[r0 - 1][0].strip() if max_cols > 0 else ""
        curr_stt_raw = rows[r0][0].strip() if max_cols > 0 else ""
        prev_stt = _parse_stt_int(prev_stt_raw) if max_cols > 0 else None
        curr_stt = _parse_stt_int(curr_stt_raw) if max_cols > 0 else None

        if c0 == 0:
            if prev_stt is None or max_cols <= 1:
                return None, None, "insufficient_identity_evidence"
            prev_group = rows[r0 - 1][1].strip()
            curr_group = rows[r0][1].strip()
            if not prev_group:
                return None, None, "insufficient_identity_evidence"
            if curr_group:
                if curr_group != prev_group:
                    return None, None, "group_identity_conflict"
            elif not self._has_aligned_vertical_merge_at(
                row_idx=r0,
                col_idx=1,
                merges=merges,
                cell_geometry=cell_geometry,
                occupied_coords=occupied_coords,
            ):
                return None, None, "insufficient_identity_evidence"
        else:
            if prev_stt is None:
                return None, None, "insufficient_identity_evidence"
            if curr_stt is not None:
                if curr_stt != prev_stt:
                    return None, None, "stt_conflict_across_boundary"
            elif curr_stt_raw:
                return None, None, "stt_conflict_across_boundary"
            elif not self._has_aligned_vertical_merge_at(
                row_idx=r0,
                col_idx=0,
                merges=merges,
                cell_geometry=cell_geometry,
                occupied_coords=occupied_coords,
            ):
                return None, None, "insufficient_identity_evidence"

        source_info = {
            "source_type": "ordinary_cell",
            "origin_row_index": r0 - 1,
            "origin_column_index": c0,
            "source_pages": list(prev_pages),
        }
        return source_info, src_value, "cross_page_ordinary_cell_continuation"

    def resolve(self, table: dict[str, Any]) -> dict[str, Any]:
        content = table.setdefault("content", {})
        raw_rows = content.get("rows_raw_stitched") or content.get("rows_raw") or []
        if not raw_rows:
            raw_rows = content.get("rows_normalized") or []

        rows = [list(map(lambda x: "" if x is None else str(x), row)) for row in raw_rows]
        max_cols = max((len(row) for row in rows), default=0)
        rows = [row + [""] * (max_cols - len(row)) for row in rows]
        initial_rows = [list(row) for row in rows]

        cell_geometry = (
            content.get("cell_geometry_raw")
            or content.get("cell_geometry")
            or []
        )
        row_metadata = [dict(m) for m in content.get("row_metadata", [])]
        merges = [dict(m) for m in content.get("merged_cells", [])]
        occupied_coords = self._build_merge_occupancy(merges)
        resolved_log: list[dict[str, Any]] = []
        warnings: list[str] = []

        # Phase 1: Determine all recovery decisions strictly against initial_rows.
        recovery_decisions: dict[int, dict[str, Any]] = {}
        for idx, merge in enumerate(merges):
            r0 = int(merge["row_index"])
            c0 = int(merge["column_index"])
            if r0 < 0 or r0 >= len(initial_rows) or c0 < 0 or c0 >= max_cols:
                continue
            if initial_rows[r0][c0].strip():
                continue

            prev_merge, recovered_val, reason = self._find_cross_page_continuation_source(
                merge=merge,
                r0=r0,
                c0=c0,
                rows=initial_rows,
                max_cols=max_cols,
                row_metadata=row_metadata,
                merges=merges,
            )
            if prev_merge is not None and recovered_val:
                prev_r0 = int(prev_merge["row_index"])
                recovery_decisions[idx] = {
                    "recovered": True,
                    "value": recovered_val,
                    "reason": reason,
                    "log_status": "recovered_from_cross_page_merge",
                    "source": {
                        "origin_cell_id": prev_merge.get("cell_id"),
                        "origin_row_index": prev_r0,
                        "origin_column_index": c0,
                        "source_pages": (
                            row_metadata[prev_r0].get("source_pages", [])
                            if prev_r0 < len(row_metadata) else []
                        ),
                    },
                }
                continue

            ordinary_source, ordinary_val, ordinary_reason = (
                self._find_cross_page_ordinary_cell_source(
                    merge=merge,
                    r0=r0,
                    c0=c0,
                    rows=initial_rows,
                    max_cols=max_cols,
                    row_metadata=row_metadata,
                    cell_geometry=cell_geometry,
                    merges=merges,
                    occupied_coords=occupied_coords,
                )
            )
            if ordinary_source is not None and ordinary_val:
                recovery_decisions[idx] = {
                    "recovered": True,
                    "value": ordinary_val,
                    "reason": ordinary_reason,
                    "log_status": "recovered_from_cross_page_ordinary_cell",
                    "source": ordinary_source,
                }
            else:
                recovery_decisions[idx] = {
                    "recovered": False,
                    "reason": ordinary_reason,
                }

        # Phase 2: Apply recovery decisions and expand covered_cells.
        for idx, merge in enumerate(merges):
            r0 = int(merge["row_index"])
            c0 = int(merge["column_index"])

            if r0 < 0 or r0 >= len(rows) or c0 < 0 or c0 >= max_cols:
                continue

            value = initial_rows[r0][c0].strip()
            is_recovered = False
            recovery_source: dict[str, Any] | None = None
            recovery_reason: str | None = None

            if not value:
                decision = recovery_decisions.get(idx, {"recovered": False, "reason": "unresolved"})
                if not decision.get("recovered"):
                    reason = str(decision.get("reason") or "unresolved")
                    merge["recovery_status"] = "unresolved"
                    merge["recovered_value"] = None
                    merge["recovery_source"] = None
                    merge["recovery_reason"] = reason
                    warnings.append(
                        f"{table.get('table_id', 'unknown')}: unresolved empty merged cell "
                        f"{merge.get('cell_id')} ({reason})"
                    )
                    resolved_log.append({
                        "cell_id": merge.get("cell_id"),
                        "row_index": r0,
                        "column_index": c0,
                        "status": "unresolved_empty_merged_origin",
                        "recovery_status": "unresolved",
                        "recovery_reason": reason,
                    })
                    continue

                value = decision["value"]
                is_recovered = True
                recovery_source = decision["source"]
                recovery_reason = decision["reason"]
                log_status = decision["log_status"]

                rows[r0][c0] = value
                merge["recovery_status"] = "recovered"
                merge["recovered_value"] = value
                merge["recovery_source"] = recovery_source
                merge["recovery_reason"] = recovery_reason

                if r0 < len(row_metadata):
                    row_metadata[r0].setdefault("recovered_cells", []).append({
                        "column_index": c0,
                        "recovery_status": "recovered",
                        "recovered_value": value,
                        "recovery_source": recovery_source,
                        "recovery_reason": recovery_reason,
                    })

                resolved_log.append({
                    "cell_id": merge.get("cell_id"),
                    "row_index": r0,
                    "column_index": c0,
                    "status": log_status,
                    "recovery_status": "recovered",
                    "recovered_value": value,
                    "recovery_source": recovery_source,
                    "recovery_reason": recovery_reason,
                })

            for target in merge.get("covered_cells", []):
                r, c = int(target[0]), int(target[1])
                if not (0 <= r < len(rows) and 0 <= c < max_cols):
                    continue

                existing = rows[r][c].strip()
                if existing and existing != value:
                    resolved_log.append({
                        "cell_id": merge.get("cell_id"),
                        "row_index": r,
                        "column_index": c,
                        "status": "conflict_preserved",
                        "origin_value": value,
                        "existing_value": existing,
                    })
                    continue

                rows[r][c] = value
                log_entry: dict[str, Any] = {
                    "cell_id": merge.get("cell_id"),
                    "row_index": r,
                    "column_index": c,
                    "status": "filled_from_merged_origin",
                    "value": value,
                }
                if is_recovered:
                    log_entry["recovery_status"] = "recovered"
                    log_entry["recovery_source"] = recovery_source
                    log_entry["recovery_reason"] = recovery_reason
                    if r < len(row_metadata):
                        row_metadata[r].setdefault("recovered_cells", []).append({
                            "column_index": c,
                            "recovery_status": "recovered",
                            "recovered_value": value,
                            "recovery_source": recovery_source,
                            "recovery_reason": recovery_reason,
                        })
                resolved_log.append(log_entry)

        content["merged_cells"] = merges
        if row_metadata:
            content["row_metadata"] = row_metadata
        content["rows_after_merge_resolution"] = rows
        content["merge_resolution_log"] = resolved_log
        content["merge_resolution_warnings"] = warnings
        content["merge_resolution_status"] = "completed"
        table["content"] = content
        return table

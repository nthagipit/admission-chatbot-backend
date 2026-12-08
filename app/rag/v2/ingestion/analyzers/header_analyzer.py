from __future__ import annotations

import re
from typing import Any


HEADER_HINTS = (
    "stt",
    "tt",
    "số tt",
    "số thứ tự",
    "mã ngành",
    "mã xét tuyển",
    "mã chương trình",
    "tên ngành",
    "tên chương trình",
    "ngành đào tạo",
    "các ngành",
    "chỉ tiêu",
    "điểm chuẩn",
    "điểm trúng tuyển",
    "thang điểm",
    "học phí",
    "phương thức",
    "tổ hợp",
    "môn thi",
    "lĩnh vực",
    "năm",
    "số lượng",
    "số nhập học",
    "đối tượng",
    "tiêu chí",
    "điều kiện",
    "ghi chú",
    "mức điểm",
)


def _norm(value: Any) -> str:
    text = str(value or "").strip().lower()
    return re.sub(r"\s+", " ", text)


def _clean_header_label(value: Any) -> str:
    text = str(value or "").strip()
    return re.sub(r"[ \t]+", " ", text)


def _is_numeric_like(value: str) -> bool:
    normalized = _norm(value).replace(",", ".").replace("%", "")
    return bool(re.fullmatch(r"[-+]?\d+(?:\.\d+)?", normalized))


def _is_numeric_or_range_like(value: str) -> bool:
    if _is_numeric_like(value):
        return True
    normalized = _norm(value).replace(",", ".").replace("%", "")
    return bool(re.fullmatch(r"\d+(?:\.\d+)?\s*[-–—]\s*\d+(?:\.\d+)?", normalized))


STRUCTURAL_MIN_ROWS = 2
STRUCTURAL_MIN_HEADER_NONEMPTY_CELLS = 3
STRUCTURAL_HEADER_MIN_TEXT_RATIO = 1.0
STRUCTURAL_DATA_MIN_NUMERIC_RATIO = 0.5
STRUCTURAL_DATA_MIN_NUMERIC_ROWS_RATIO = 0.5
STRUCTURAL_MATRIX_STRONG_NUMERIC_RATIO = 0.7


def _is_stt_data_value(value: str) -> bool:
    return bool(re.fullmatch(r"\d{1,3}[.)]?", _norm(value)))


def _has_horizontal_header_merge(merged_cells: Any, row_idx: int) -> bool:
    if not isinstance(merged_cells, list):
        return False
    for merge in merged_cells:
        if not isinstance(merge, dict):
            continue
        if merge.get("merge_type") != "horizontal":
            continue
        r0 = merge.get("row_index")
        cspan = merge.get("column_span")
        if (
            isinstance(r0, int)
            and not isinstance(r0, bool)
            and r0 == row_idx
            and isinstance(cspan, int)
            and not isinstance(cspan, bool)
            and cspan >= 2
        ):
            return True
    return False


def _has_structural_header_evidence(
    rows: list[list[str]],
    merged_cells: Any,
    row_idx: int = 0,
) -> bool:
    """
    P4.10b structural fallback for matrix/conversion tables whose row 0 is a
    pure-text header without keywords from HEADER_HINTS.
    Requires all 4 gates:
      1. Valid candidate row 0 (table >= 2 rows, >= 3 non-empty cells, no STT/7-digit code).
      2. Pure-text header characteristics (text_ratio == 1.0 over non-empty cells).
      3. Strong numeric contrast in rows[1:] over columns 1..N-1.
      4. Structural evidence: horizontal merge on row 0 (column_span >= 2) OR
         matrix contrast (text row labels in col 0 with >= 0.7 numeric ratio in cols 1..N-1).
    """
    if row_idx != 0 or not isinstance(rows, list) or len(rows) < STRUCTURAL_MIN_ROWS:
        return False

    cand = rows[row_idx]
    if not isinstance(cand, list) or not cand:
        return False

    # Gate 1: Reject obvious data rows (STT number or 7-digit major/admission code).
    if _is_stt_data_value(cand[0]):
        return False
    if any(re.fullmatch(r"\d{7}[A-Z]{0,3}", str(v or "").strip()) for v in cand):
        return False

    # Gate 2: Text characteristics of row 0 over non-empty cells only.
    nonempty = [_norm(v) for v in cand if _norm(v)]
    if len(nonempty) < STRUCTURAL_MIN_HEADER_NONEMPTY_CELLS:
        return False
    numeric_in_cand = sum(1 for v in nonempty if _is_numeric_or_range_like(v))
    text_ratio = (len(nonempty) - numeric_in_cand) / len(nonempty)
    if text_ratio < STRUCTURAL_HEADER_MIN_TEXT_RATIO:
        return False

    # Gate 3: Numeric contrast in data rows (rows[1:]) over columns 1..N-1.
    row_num_ratios: list[float] = []
    has_text_row_label_col0 = False
    for data_row in rows[row_idx + 1:]:
        if not isinstance(data_row, list) or len(data_row) < 2:
            continue
        col0_val = _norm(data_row[0])
        if (
            col0_val
            and not _is_numeric_or_range_like(col0_val)
            and not _is_stt_data_value(col0_val)
        ):
            has_text_row_label_col0 = True

        value_cells = [_norm(v) for v in data_row[1:] if _norm(v)]
        if not value_cells:
            continue
        num_count = sum(1 for v in value_cells if _is_numeric_or_range_like(v))
        row_num_ratios.append(num_count / len(value_cells))

    if not row_num_ratios:
        return False

    avg_numeric_ratio = sum(row_num_ratios) / len(row_num_ratios)
    numeric_rows_ratio = (
        sum(1 for ratio in row_num_ratios if ratio >= STRUCTURAL_DATA_MIN_NUMERIC_RATIO)
        / len(row_num_ratios)
    )
    if (
        avg_numeric_ratio < STRUCTURAL_DATA_MIN_NUMERIC_RATIO
        or numeric_rows_ratio < STRUCTURAL_DATA_MIN_NUMERIC_ROWS_RATIO
    ):
        return False

    # Gate 4: Structural evidence (horizontal merge on row 0 OR strong matrix label/numeric contrast).
    has_h_merge = _has_horizontal_header_merge(merged_cells, row_idx)
    has_matrix_contrast = (
        has_text_row_label_col0
        and avg_numeric_ratio >= STRUCTURAL_MATRIX_STRONG_NUMERIC_RATIO
    )
    return has_h_merge or has_matrix_contrast


def _looks_like_header_row(row: list[str]) -> tuple[bool, int, float]:
    """
    Evaluate whether a row semantically looks like a table header.
    Returns (looks_like_header, hint_count, text_ratio).
    """
    nonempty = [_norm(v) for v in row if _norm(v)]
    if not nonempty:
        return False, 0, 0.0

    # A row starting with a numbered STT (e.g. "1.", "10", "19") is a data record.
    if row and _is_stt_data_value(row[0]):
        return False, 0, 0.0

    # Presence of 7-digit admission/major code strongly indicates a data row.
    if any(re.fullmatch(r"\d{7}[A-Z]{0,3}", str(v or "").strip()) for v in row):
        return False, 0, 0.0

    joined = " ".join(nonempty)
    hint_count = sum(1 for hint in HEADER_HINTS if hint in joined)
    numeric_count = sum(1 for v in nonempty if _is_numeric_like(v))
    text_ratio = (len(nonempty) - numeric_count) / len(nonempty)

    # Single-cell row without header hints is usually a title/banner, not a header.
    if len(nonempty) == 1 and hint_count == 0:
        return False, hint_count, text_ratio

    looks_header = (hint_count >= 1 and numeric_count == 0) or (
        len(nonempty) >= 2 and text_ratio == 1.0 and hint_count >= 1
    )
    return looks_header, hint_count, text_ratio


class HeaderAnalyzer:
    """
    P4.1 + P4.2:
    - Normalize header provenance and ensure idempotent re-runs.
    - Detect single-tier and multi-tier headers using merged_cells/cell_coverage
      mapped safely through source_row_indices.
    - Build column_headers in metadata without mutating table rows.
    """

    MAX_HEADER_DEPTH = 3

    def _build_raw_to_norm_map(
        self,
        metadata: list[dict[str, Any]],
        row_count: int,
    ) -> dict[int, int]:
        mapping: dict[int, int] = {}
        for norm_idx in range(row_count):
            meta = metadata[norm_idx] if norm_idx < len(metadata) else {}
            src_indices = meta.get("source_row_indices")
            if isinstance(src_indices, list) and src_indices:
                for src_idx in src_indices:
                    if isinstance(src_idx, int):
                        mapping[src_idx] = norm_idx
            else:
                mapping[norm_idx] = norm_idx
        return mapping

    def _reset_stale_provenance(
        self,
        metadata: list[dict[str, Any]],
        row_count: int,
        default_page: int | None,
    ) -> list[dict[str, Any]]:
        normalized_meta: list[dict[str, Any]] = []
        for idx in range(row_count):
            raw_meta = dict(metadata[idx]) if idx < len(metadata) else {}
            raw_meta["row_index"] = idx
            raw_meta.setdefault(
                "source_pages",
                [default_page] if default_page is not None else [],
            )
            raw_meta.setdefault("source_row_indices", [idx])

            prev_detection = raw_meta.get("header_detection")
            prev_source = raw_meta.get("header_source")

            # Never treat prior heuristic/structural guesses as authoritative on re-runs.
            if prev_detection == "heuristic" or prev_source in ("heuristic", "structural_contrast"):
                raw_meta["is_header"] = False
                raw_meta["header_source"] = "none"
                raw_meta["header_confidence"] = "low"
                raw_meta.pop("header_detection", None)
            elif raw_meta.get("is_header") is True:
                if prev_source in ("extraction_position", "merged_header_geometry", "legacy_unknown"):
                    raw_meta["header_source"] = prev_source
                else:
                    # Legacy JSON or extraction-only is_header=True without explicit source.
                    raw_meta["header_source"] = (
                        "extraction_position" if idx == 0 and prev_source is None and "row_role" not in raw_meta
                        else (prev_source or "legacy_unknown")
                    )
                raw_meta.setdefault("header_confidence", "low")
            else:
                raw_meta["is_header"] = False
                raw_meta.setdefault("header_source", "none")
                raw_meta.setdefault("header_confidence", "low")

            normalized_meta.append(raw_meta)
        return normalized_meta

    def analyze(
        self,
        table: dict[str, Any],
        rows: list[list[str]],
        metadata: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[int], list[str], dict[str, Any]]:
        content = table.get("content", {})
        warnings: list[str] = []

        if not rows:
            header_analysis = {
                "status": "no_header_detected",
                "header_row_indices": [],
                "header_depth": 0,
                "detection_source": "none",
                "warnings": ["empty_table_no_rows"],
            }
            return metadata, [], [], header_analysis

        default_page = table.get("page") if isinstance(table.get("page"), int) else None
        meta_list = self._reset_stale_provenance(metadata, len(rows), default_page)
        raw_to_norm = self._build_raw_to_norm_map(meta_list, len(rows))

        merged_cells = content.get("merged_cells", [])
        if not isinstance(merged_cells, list):
            merged_cells = []

        header_indices: set[int] = set()
        sources_used: set[str] = set()

        # Step 1: Evaluate row 0 (and any extraction/legacy candidate) semantically.
        for idx, meta in enumerate(meta_list):
            if meta.get("is_header") is True or idx == 0:
                looks_hdr, hint_count, text_ratio = _looks_like_header_row(rows[idx])
                prior_source = meta.get("header_source", "none")

                if looks_hdr:
                    header_indices.add(idx)
                    meta["is_header"] = True
                    if prior_source in ("extraction_position", "legacy_unknown"):
                        meta["header_source"] = prior_source
                    else:
                        meta["header_source"] = "heuristic"
                    meta["header_confidence"] = "high" if hint_count >= 2 else "medium"
                    sources_used.add(meta["header_source"])
                elif idx == 0 and _has_structural_header_evidence(rows, merged_cells, row_idx=0):
                    header_indices.add(idx)
                    meta["is_header"] = True
                    meta["header_source"] = "structural_contrast"
                    meta["header_confidence"] = "medium"
                    sources_used.add("structural_contrast")
                else:
                    # Do not blindly mark row 0 as header when data starts immediately.
                    if meta.get("is_header") is True:
                        warnings.append(
                            f"row_{idx}_marked_header_by_{prior_source}_rejected_as_data"
                        )
                    meta["is_header"] = False
                    meta["header_source"] = "none"
                    meta["header_confidence"] = "low"

        # Step 2: Use merged_cells geometry to expand multi-tier headers starting from confirmed header rows.
        if header_indices and merged_cells:
            confirmed_raw_headers = set()
            for norm_idx in header_indices:
                for raw_idx in meta_list[norm_idx].get("source_row_indices", [norm_idx]):
                    if isinstance(raw_idx, int):
                        confirmed_raw_headers.add(raw_idx)

            for merge in merged_cells:
                if not isinstance(merge, dict):
                    continue
                if merge.get("merge_type") != "vertical":
                    continue
                r0 = merge.get("row_index")
                if not isinstance(r0, int) or r0 not in confirmed_raw_headers:
                    continue
                for target in merge.get("covered_cells", []):
                    if not isinstance(target, (list, tuple)) or len(target) < 2:
                        continue
                    raw_target_row = target[0]
                    norm_target_row = raw_to_norm.get(raw_target_row)
                    if norm_target_row is None or norm_target_row >= len(rows):
                        continue
                    if norm_target_row - max(header_indices) > self.MAX_HEADER_DEPTH:
                        continue
                    # Ensure target row is not actually a data row with STT/codes.
                    if rows[norm_target_row] and _is_stt_data_value(rows[norm_target_row][0]):
                        continue
                    if norm_target_row not in header_indices:
                        header_indices.add(norm_target_row)
                        meta_list[norm_target_row]["is_header"] = True
                        meta_list[norm_target_row]["header_source"] = "merged_header_geometry"
                        meta_list[norm_target_row]["header_confidence"] = "high"
                        sources_used.add("merged_header_geometry")

        # Step 3: Check adjacent rows immediately after confirmed headers for additional sub-header tiers.
        if header_indices:
            max_hdr = max(header_indices)
            for idx in range(max_hdr + 1, min(len(rows), self.MAX_HEADER_DEPTH + 1)):
                if idx in header_indices:
                    continue
                looks_hdr, hint_count, _ = _looks_like_header_row(rows[idx])
                if looks_hdr and hint_count >= 1:
                    header_indices.add(idx)
                    meta_list[idx]["is_header"] = True
                    meta_list[idx]["header_source"] = "heuristic"
                    meta_list[idx]["header_confidence"] = "medium" if hint_count >= 2 else "low"
                    sources_used.add("heuristic")
                else:
                    break

        sorted_header_indices = sorted(header_indices)

        # Step 4: Build hierarchical column_headers in metadata without mutating rows.
        col_count = max((len(row) for row in rows), default=0)
        column_headers: list[str] = []

        if sorted_header_indices:
            for col in range(col_count):
                parts: list[str] = []
                for row_idx in sorted_header_indices:
                    if col < len(rows[row_idx]):
                        val = _clean_header_label(rows[row_idx][col])
                        if val and (not parts or _norm(parts[-1]) != _norm(val)):
                            parts.append(val)
                column_headers.append(" / ".join(parts))
        else:
            column_headers = [""] * col_count
            warnings.append("no_header_detected")

        if not sorted_header_indices:
            status = "no_header_detected"
            detection_source = "none"
        else:
            status = "detected"
            if len(sources_used) == 1:
                detection_source = next(iter(sources_used))
            elif sources_used:
                detection_source = "mixed"
            else:
                detection_source = "none"

        header_analysis = {
            "status": status,
            "header_row_indices": sorted_header_indices,
            "header_depth": len(sorted_header_indices),
            "detection_source": detection_source,
            "warnings": warnings,
        }

        return meta_list, sorted_header_indices, column_headers, header_analysis

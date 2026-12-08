from __future__ import annotations

from collections import Counter
import re
from typing import Any


WEIGHTS = {
    "same_section": 20,
    "consecutive_pages": 20,
    "same_column_count": 15,
    "similar_horizontal_bbox": 15,
    "header_compatibility": 10,
    "stt_continuity": 15,
    "entity_continuity": 5,
}

SAME_LOGICAL_TABLE_THRESHOLD = 80
UNKNOWN_THRESHOLD = 50


def _norm_text(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()


def _parse_stt_int(value: Any) -> int | None:
    text = str(value or "").strip()
    match = re.fullmatch(r"(\d{1,4})[.)]?", text)
    return int(match.group(1)) if match else None


class LogicalTableChainAnalyzer:
    """
    P4.5: Standalone analyzer that detects whether consecutive table chains
    belong to the same logical table using structural, geometric, and
    sequential evidence.

    Read-only: never mutates input chains, rows, metadata, or geometry, and
    never performs header or group-context inheritance.
    """

    def __init__(self, bbox_tolerance: float = 5.0):
        self.bbox_tolerance = bbox_tolerance

    @staticmethod
    def _get_chain_id(chain: dict[str, Any], fallback_idx: int) -> str:
        return str(
            chain.get("chain_id")
            or chain.get("table_id")
            or f"chain_idx_{fallback_idx}"
        )

    @staticmethod
    def _get_source_pages(chain: dict[str, Any]) -> list[int]:
        pages = chain.get("source_pages") or chain.get("chain_pages") or []
        valid = sorted({p for p in pages if isinstance(p, int) and p > 0})
        if not valid and isinstance(chain.get("page"), int) and chain["page"] > 0:
            valid = [chain["page"]]
        return valid

    @staticmethod
    def _get_rows(chain: dict[str, Any]) -> list[list[str]]:
        content = chain.get("content", {})
        if not isinstance(content, dict):
            return []
        rows = (
            content.get("rows_after_merge_resolution")
            or content.get("rows_normalized")
            or content.get("rows_raw_stitched")
            or content.get("rows_raw")
            or []
        )
        return rows if isinstance(rows, list) else []

    @staticmethod
    def _get_column_count(chain: dict[str, Any], rows: list[list[str]]) -> int | None:
        content = chain.get("content", {})
        if isinstance(content, dict):
            col_analysis = content.get("column_analysis")
            if isinstance(col_analysis, list) and col_analysis:
                return len(col_analysis)
            col_headers = content.get("column_headers")
            if isinstance(col_headers, list) and col_headers:
                return len(col_headers)
            col_counts = content.get("column_counts")
            if isinstance(col_counts, list):
                valid_counts = [c for c in col_counts if isinstance(c, int) and c > 0]
                if valid_counts:
                    return Counter(valid_counts).most_common(1)[0][0]
        if rows:
            lengths = [len(r) for r in rows if isinstance(r, list) and len(r) > 0]
            if lengths:
                return Counter(lengths).most_common(1)[0][0]
        return None

    @staticmethod
    def _get_horizontal_bbox(chain: dict[str, Any]) -> tuple[float, float] | None:
        bbox = chain.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            try:
                x0, _, x1, _ = map(float, bbox)
                if x1 > x0:
                    return x0, x1
            except (TypeError, ValueError):
                pass

        content = chain.get("content", {})
        if isinstance(content, dict):
            geom = content.get("cell_geometry_raw") or content.get("cell_geometry") or []
            if isinstance(geom, list):
                x0s: list[float] = []
                x1s: list[float] = []
                for row in geom[:5]:
                    if not isinstance(row, list):
                        continue
                    for cell in row:
                        if isinstance(cell, (list, tuple)) and len(cell) == 4:
                            try:
                                cx0, _, cx1, _ = map(float, cell)
                                if cx1 > cx0:
                                    x0s.append(cx0)
                                    x1s.append(cx1)
                            except (TypeError, ValueError):
                                continue
                if x0s and x1s:
                    return min(x0s), max(x1s)
        return None

    @staticmethod
    def _get_local_headers(
        chain: dict[str, Any],
        rows: list[list[str]],
    ) -> tuple[bool, list[int], list[str], list[dict[str, Any]]]:
        content = chain.get("content", {})
        if not isinstance(content, dict):
            return False, [], [], []

        header_analysis = content.get("header_analysis")
        row_metadata = content.get("row_metadata") or []
        col_analysis = content.get("column_analysis") or []

        if isinstance(header_analysis, dict):
            if header_analysis.get("status") == "no_header_detected":
                return False, [], [], col_analysis if isinstance(col_analysis, list) else []
            hdr_indices = [
                i for i in (header_analysis.get("header_row_indices") or [])
                if isinstance(i, int) and 0 <= i < len(rows)
            ]
        else:
            hdr_indices = [
                i for i in (content.get("header_row_indices") or [])
                if isinstance(i, int) and 0 <= i < len(rows)
            ]
            if not hdr_indices and isinstance(row_metadata, list):
                hdr_indices = [
                    i for i, m in enumerate(row_metadata)
                    if isinstance(m, dict) and m.get("is_header") is True and i < len(rows)
                ]

        if not hdr_indices:
            return False, [], [], col_analysis if isinstance(col_analysis, list) else []

        col_headers = content.get("column_headers")
        if not isinstance(col_headers, list) or not any(str(h or "").strip() for h in col_headers):
            width = max((len(rows[i]) for i in hdr_indices if isinstance(rows[i], list)), default=0)
            built: list[str] = []
            for col in range(width):
                parts: list[str] = []
                for hi in hdr_indices:
                    if isinstance(rows[hi], list) and col < len(rows[hi]):
                        val = str(rows[hi][col] or "").strip()
                        if val and (not parts or _norm_text(parts[-1]) != _norm_text(val)):
                            parts.append(val)
                built.append(" / ".join(parts))
            col_headers = built

        return True, hdr_indices, [str(h or "") for h in col_headers], (
            col_analysis if isinstance(col_analysis, list) else []
        )

    @staticmethod
    def _find_stt_column_index(features: dict[str, Any]) -> int | None:
        for item in features.get("column_analysis", []):
            if isinstance(item, dict) and item.get("role") == "stt":
                idx = item.get("column_index")
                if isinstance(idx, int):
                    return idx

        if features.get("has_local_header"):
            for idx, h in enumerate(features.get("column_headers", [])):
                tokens = re.findall(r"[^\W_]+", str(h or "").strip().lower())
                if "stt" in tokens or "tt" in tokens:
                    return idx

        return None

    @staticmethod
    def _extract_stt_bounds(
        rows: list[list[str]],
        row_metadata: list[dict[str, Any]],
        header_indices: list[int],
        stt_col: int | None,
    ) -> tuple[int | None, int | None]:
        if stt_col is None or not rows:
            return None, None

        header_set = set(header_indices)
        valid_stts: list[int] = []
        for idx, row in enumerate(rows):
            if idx in header_set or not isinstance(row, list):
                continue
            meta = row_metadata[idx] if idx < len(row_metadata) and isinstance(row_metadata[idx], dict) else {}
            if meta.get("is_header") is True:
                continue
            if meta.get("row_role") in ("header", "empty", "wrapped_continuation"):
                continue
            if meta.get("is_wrapped_continuation") is True:
                continue
            if not any(str(c or "").strip() for c in row):
                continue
            if stt_col < len(row):
                parsed = _parse_stt_int(row[stt_col])
                if parsed is not None:
                    valid_stts.append(parsed)

        if not valid_stts:
            return None, None
        return valid_stts[0], valid_stts[-1]

    @staticmethod
    def _get_major_code_columns(features: dict[str, Any]) -> list[int]:
        cols: list[int] = []
        for item in features.get("column_analysis", []):
            if isinstance(item, dict) and item.get("role") == "major_code":
                idx = item.get("column_index")
                if isinstance(idx, int):
                    cols.append(idx)
        return sorted(cols)

    def _extract_features(self, chain: dict[str, Any], idx: int) -> dict[str, Any]:
        rows = self._get_rows(chain)
        content = chain.get("content", {}) if isinstance(chain.get("content"), dict) else {}
        row_metadata = content.get("row_metadata") if isinstance(content.get("row_metadata"), list) else []
        pages = self._get_source_pages(chain)
        has_header, hdr_indices, col_headers, col_analysis = self._get_local_headers(chain, rows)
        col_count = self._get_column_count(chain, rows)
        h_bbox = self._get_horizontal_bbox(chain)

        section_raw = chain.get("section")
        section_norm = _norm_text(section_raw) if section_raw else ""

        features: dict[str, Any] = {
            "chain_id": self._get_chain_id(chain, idx),
            "source_pages": pages,
            "page_start": min(pages) if pages else None,
            "page_end": max(pages) if pages else None,
            "top": float(chain["top"]) if isinstance(chain.get("top"), (int, float)) else 0.0,
            "section_raw": section_raw,
            "section_norm": section_norm,
            "column_count": col_count,
            "horizontal_bbox": h_bbox,
            "has_local_header": has_header,
            "header_row_indices": hdr_indices,
            "column_headers": col_headers,
            "column_analysis": col_analysis,
            "rows": rows,
            "row_metadata": row_metadata,
        }
        stt_col = self._find_stt_column_index(features)
        features["stt_col"] = stt_col
        first_stt, last_stt = self._extract_stt_bounds(rows, row_metadata, hdr_indices, stt_col)
        features["first_stt"] = first_stt
        features["last_stt"] = last_stt
        features["major_code_cols"] = self._get_major_code_columns(features)
        return features

    def _compare_pair(
        self,
        prev_feat: dict[str, Any],
        curr_feat: dict[str, Any],
        inherited_stt_col: int | None = None,
    ) -> dict[str, Any]:
        score = 0
        matched: list[str] = []
        rejected: list[str] = []
        unknown: list[str] = []
        hard_conflicts: list[str] = []

        # A. Section
        sec_a = prev_feat["section_norm"]
        sec_b = curr_feat["section_norm"]
        if sec_a and sec_b:
            if sec_a == sec_b:
                score += WEIGHTS["same_section"]
                matched.append("same_section")
            else:
                rejected.append("different_section")
                hard_conflicts.append("different_section")
        else:
            unknown.append("section_missing")

        # B. Page continuity
        p_end_a = prev_feat["page_end"]
        p_start_b = curr_feat["page_start"]
        if p_end_a is not None and p_start_b is not None:
            if p_end_a + 1 == p_start_b:
                score += WEIGHTS["consecutive_pages"]
                matched.append("consecutive_pages")
            elif p_start_b <= p_end_a:
                rejected.append("overlapping_source_pages")
                hard_conflicts.append("overlapping_source_pages")
            else:
                rejected.append("non_consecutive_pages")
        else:
            unknown.append("page_continuity_missing")

        # C. Column count
        cols_a = prev_feat["column_count"]
        cols_b = curr_feat["column_count"]
        if cols_a is not None and cols_b is not None:
            if cols_a == cols_b:
                score += WEIGHTS["same_column_count"]
                matched.append("same_column_count")
            else:
                rejected.append("different_column_count")
                hard_conflicts.append("different_column_count")
        else:
            unknown.append("column_count_missing")

        # D. Horizontal bbox
        bbox_a = prev_feat["horizontal_bbox"]
        bbox_b = curr_feat["horizontal_bbox"]
        if bbox_a is not None and bbox_b is not None:
            diff_x0 = abs(bbox_a[0] - bbox_b[0])
            diff_x1 = abs(bbox_a[1] - bbox_b[1])
            if diff_x0 <= self.bbox_tolerance and diff_x1 <= self.bbox_tolerance:
                score += WEIGHTS["similar_horizontal_bbox"]
                matched.append("similar_horizontal_bbox")
            else:
                rejected.append("different_horizontal_bbox")
                hard_conflicts.append("different_horizontal_bbox")
        else:
            unknown.append("horizontal_bbox_missing")

        # E. Header compatibility
        has_hdr_a = prev_feat["has_local_header"]
        has_hdr_b = curr_feat["has_local_header"]
        if has_hdr_a and has_hdr_b:
            hdrs_a = [_norm_text(h) for h in prev_feat["column_headers"]]
            hdrs_b = [_norm_text(h) for h in curr_feat["column_headers"]]
            if len(hdrs_a) != len(hdrs_b):
                rejected.append("incompatible_local_headers")
                hard_conflicts.append("incompatible_local_headers")
            else:
                non_empty_pairs = [(a, b) for a, b in zip(hdrs_a, hdrs_b) if a or b]
                if not non_empty_pairs:
                    unknown.append("header_labels_empty")
                else:
                    matches = sum(1 for a, b in non_empty_pairs if a == b)
                    ratio = matches / len(non_empty_pairs)
                    if ratio >= 0.8:
                        score += WEIGHTS["header_compatibility"]
                        matched.append("header_compatibility")
                    elif ratio < 0.5:
                        rejected.append("incompatible_local_headers")
                        hard_conflicts.append("incompatible_local_headers")
                    else:
                        unknown.append("partial_header_overlap")
        elif has_hdr_a and not has_hdr_b:
            unknown.append("current_chain_has_no_local_header")
        else:
            unknown.append("header_compatibility_unknown")

        # F. STT continuity (may compare using validated predecessor STT col without mutating current chain)
        prev_stt_col = prev_feat["stt_col"] if prev_feat["stt_col"] is not None else inherited_stt_col
        prev_last_stt = prev_feat["last_stt"]
        if prev_last_stt is None and prev_stt_col is not None and (cols_a is None or prev_stt_col < cols_a):
            _, prev_last_stt = self._extract_stt_bounds(
                prev_feat["rows"],
                prev_feat["row_metadata"],
                prev_feat["header_row_indices"],
                prev_stt_col,
            )

        curr_stt_col = curr_feat["stt_col"]
        curr_first_stt = curr_feat["first_stt"]
        if curr_first_stt is None and not has_hdr_b and prev_stt_col is not None:
            if cols_a == cols_b and (cols_b is None or prev_stt_col < cols_b):
                curr_first_stt, _ = self._extract_stt_bounds(
                    curr_feat["rows"],
                    curr_feat["row_metadata"],
                    curr_feat["header_row_indices"],
                    prev_stt_col,
                )

        if prev_last_stt is not None and curr_first_stt is not None:
            if curr_first_stt == prev_last_stt + 1:
                score += WEIGHTS["stt_continuity"]
                matched.append("stt_continuity")
            else:
                rejected.append("non_sequential_stt")
        else:
            unknown.append("stt_continuity_unknown")

        # G. Entity continuity (only reliable existing major_code schema, never admission_code)
        major_a = prev_feat["major_code_cols"]
        major_b = curr_feat["major_code_cols"]
        if major_a and major_b:
            if major_a == major_b:
                score += WEIGHTS["entity_continuity"]
                matched.append("entity_continuity")
            else:
                rejected.append("different_major_code_schema")
        else:
            unknown.append("entity_continuity_unknown")

        # Decision & confidence
        if hard_conflicts:
            relation = "different_logical_table"
            confidence = "high"
            reason = f"hard_conflict: {', '.join(hard_conflicts)}"
        elif score >= SAME_LOGICAL_TABLE_THRESHOLD:
            relation = "same_logical_table"
            confidence = "high" if score >= 85 else "medium"
            reason = f"confirmed_by_evidence_score_{score}"
        elif score >= UNKNOWN_THRESHOLD:
            relation = "unknown"
            confidence = "low"
            reason = f"insufficient_evidence_score_{score}"
        else:
            relation = "different_logical_table"
            confidence = "medium" if score > 0 else "high"
            reason = f"low_evidence_score_{score}"

        return {
            "previous_chain_id": prev_feat["chain_id"],
            "current_chain_id": curr_feat["chain_id"],
            "relation": relation,
            "confidence": confidence,
            "score": score,
            "matched_evidence": matched,
            "rejected_evidence": rejected,
            "unknown_evidence": unknown,
            "reason": reason,
        }

    def analyze(self, chains: list[dict[str, Any]]) -> dict[str, Any]:
        if not chains:
            return {
                "pairwise_relations": [],
                "logical_table_groups": [],
                "unassigned_chains": [],
            }

        extracted = [self._extract_features(chain, idx) for idx, chain in enumerate(chains)]
        extracted.sort(
            key=lambda f: (
                f["page_start"] if f["page_start"] is not None else 10**9,
                f["page_end"] if f["page_end"] is not None else 10**9,
                f["top"],
                f["chain_id"],
            )
        )

        pairwise_relations: list[dict[str, Any]] = []
        confirmed_edges: dict[str, str] = {}
        active_stt_col: int | None = None

        for idx in range(len(extracted) - 1):
            prev_feat = extracted[idx]
            curr_feat = extracted[idx + 1]

            if prev_feat["stt_col"] is not None:
                active_stt_col = prev_feat["stt_col"]

            pair_result = self._compare_pair(
                prev_feat,
                curr_feat,
                inherited_stt_col=active_stt_col,
            )
            pairwise_relations.append(pair_result)

            if pair_result["relation"] == "same_logical_table":
                confirmed_edges[prev_feat["chain_id"]] = curr_feat["chain_id"]
            else:
                active_stt_col = curr_feat["stt_col"]

        # Build deterministic logical_table_groups only from confirmed same_logical_table edges.
        chain_ids = [f["chain_id"] for f in extracted]
        incoming = set(confirmed_edges.values())
        assigned: set[str] = set()
        logical_table_groups: list[dict[str, Any]] = []
        group_counter = 1

        for cid in chain_ids:
            if cid in assigned or cid in incoming or cid not in confirmed_edges:
                continue
            members = [cid]
            curr = cid
            while curr in confirmed_edges and confirmed_edges[curr] not in members:
                curr = confirmed_edges[curr]
                members.append(curr)

            if len(members) >= 2:
                assigned.update(members)
                logical_table_groups.append({
                    "logical_table_id": f"logical_table_{group_counter:03d}",
                    "chain_ids": members,
                    "chain_count": len(members),
                })
                group_counter += 1

        unassigned_chains = [cid for cid in chain_ids if cid not in assigned]

        return {
            "pairwise_relations": pairwise_relations,
            "logical_table_groups": logical_table_groups,
            "unassigned_chains": unassigned_chains,
        }

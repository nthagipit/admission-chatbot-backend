from __future__ import annotations

import re
from typing import Any


_STT_INT_RE = re.compile(r"^(\d{1,4})[.)]?$")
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


def _parse_stt_int(value: Any) -> int | None:
    text = str(value or "").strip()
    match = _STT_INT_RE.fullmatch(text)
    return int(match.group(1)) if match else None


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


class GroupContextAnalyzer:
    """
    P4.7a: Infer group_context metadata per row without mutating table cell
    values, geometry, row_role, entity_relation, or column schemas.

    Runs after P4.6.2b so both local `column_analysis` and inherited
    `effective_column_schema` are available.
    """

    @staticmethod
    def _extract_schema(
        content: dict[str, Any],
        col_count: int,
    ) -> tuple[int | None, int | None, list[int], str | None]:
        """
        Return (major_group_col, stt_col, major_identity_cols, schema_source).
        Priority:
        1. effective_column_schema when header_provenance.status == "inherited"
        2. local column_analysis
        3. fallback to effective_column_schema if local column_analysis is absent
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
            major_group_col: int | None = None
            stt_col: int | None = None
            major_identity_cols: list[int] = []
            valid_entries = 0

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
                valid_entries += 1
                role = str(item.get("role") or "unknown").strip().lower()
                if role == "major_group" and major_group_col is None:
                    major_group_col = col_idx
                elif role == "stt" and stt_col is None:
                    stt_col = col_idx
                elif role in ("major_code", "major_name"):
                    major_identity_cols.append(col_idx)

            if valid_entries > 0 and major_group_col is not None:
                return major_group_col, stt_col, major_identity_cols, source_name

        return None, None, [], None

    @staticmethod
    def _has_real_major_data(
        row: list[str],
        *,
        stt_col: int | None,
        major_group_col: int,
        major_identity_cols: list[int],
    ) -> bool:
        if major_identity_cols:
            if any(
                col < len(row) and _is_meaningful_cell(row[col])
                for col in major_identity_cols
            ):
                return True
        for col_idx, cell in enumerate(row):
            if col_idx == major_group_col or col_idx == stt_col:
                continue
            if _is_meaningful_cell(cell):
                return True
        return False

    @staticmethod
    def _make_context(
        *,
        status: str,
        is_group_start: bool | None,
        stt: str | None,
        major_group: str | None,
        source_row_index: int | None,
        source_pages: list[int],
        schema_source: str | None,
        reason: str,
        evidence: list[str],
        confidence: str,
    ) -> dict[str, Any]:
        return {
            "status": status,
            "is_group_start": is_group_start,
            "stt": stt,
            "major_group": major_group,
            "provenance": {
                "source_row_index": source_row_index,
                "source_pages": list(source_pages),
                "schema_source": schema_source,
                "reason": reason,
                "evidence": list(evidence),
            },
            "confidence": confidence,
        }

    @staticmethod
    def _find_lookahead_stt(
        *,
        start_idx: int,
        rows: list[list[str]],
        metadata: list[dict[str, Any]],
        stt_col: int | None,
        major_group_col: int,
        curr_page: int,
    ) -> tuple[int | None, str | None]:
        """
        Look ahead on the same page for the next data row with an explicit STT.
        Returns (next_stt_int, barrier_reason).
        """
        if stt_col is None:
            return None, None

        for j in range(start_idx + 1, len(metadata)):
            m = metadata[j]
            row = rows[j] if j < len(rows) else []
            role = str(m.get("row_role") or "unknown").strip().lower()

            if m.get("is_header") or role in ("header", "group"):
                return None, "lookahead_structural_barrier"
            if role in ("empty", "wrapped_continuation") or m.get("is_wrapped_continuation"):
                continue
            if _is_note_or_break_row(row):
                return None, "lookahead_note_or_break"

            pages = _get_row_pages(m)
            if pages and pages[0] != curr_page:
                return None, None

            if role != "data":
                return None, "lookahead_non_data_barrier"

            next_stt_raw = row[stt_col].strip() if stt_col < len(row) else ""
            next_group_raw = row[major_group_col].strip() if major_group_col < len(row) else ""
            next_stt_int = _parse_stt_int(next_stt_raw)
            if next_stt_int is not None:
                return next_stt_int, None
            if next_group_raw:
                return None, None

        return None, None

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

        # Copy metadata entries and drop stale group_context for idempotency.
        metadata: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_metadata):
            entry = dict(item) if isinstance(item, dict) else {"row_index": idx}
            entry.pop("group_context", None)
            metadata.append(entry)

        major_group_col, stt_col, major_identity_cols, schema_source = (
            self._extract_schema(content, max_cols)
        )

        if major_group_col is None:
            for entry in metadata:
                entry["group_context"] = self._make_context(
                    status="not_applicable",
                    is_group_start=None,
                    stt=None,
                    major_group=None,
                    source_row_index=None,
                    source_pages=[],
                    schema_source=None,
                    reason="no_major_group_column_in_schema",
                    evidence=[],
                    confidence="high",
                )
            content["row_metadata"] = metadata
            return table

        active_group: dict[str, Any] | None = None
        page_top_cluster_page: int | None = None
        seen_data_pages: set[int] = set()

        for idx, entry in enumerate(metadata):
            row = rows[idx] if idx < len(rows) else [""] * max_cols
            role = str(entry.get("row_role") or "unknown").strip().lower()
            is_header = bool(entry.get("is_header"))
            is_wrapped = bool(entry.get("is_wrapped_continuation")) or role == "wrapped_continuation"
            curr_pages = _get_row_pages(entry)

            # Non-data rows & structural barriers.
            if is_header or role in ("header", "group"):
                active_group = None
                page_top_cluster_page = None
                entry["group_context"] = self._make_context(
                    status="not_applicable",
                    is_group_start=None,
                    stt=None,
                    major_group=None,
                    source_row_index=None,
                    source_pages=curr_pages,
                    schema_source=schema_source,
                    reason="non_data_structural_row",
                    evidence=[f"row_role_{role}"],
                    confidence="high",
                )
                continue

            if role == "empty" or is_wrapped:
                entry["group_context"] = self._make_context(
                    status="not_applicable",
                    is_group_start=None,
                    stt=None,
                    major_group=None,
                    source_row_index=None,
                    source_pages=curr_pages,
                    schema_source=schema_source,
                    reason="empty_or_wrapped_continuation_row",
                    evidence=[f"row_role_{role}"],
                    confidence="high",
                )
                continue

            if _is_note_or_break_row(row):
                active_group = None
                page_top_cluster_page = None
                entry["group_context"] = self._make_context(
                    status="not_applicable",
                    is_group_start=None,
                    stt=None,
                    major_group=None,
                    source_row_index=None,
                    source_pages=curr_pages,
                    schema_source=schema_source,
                    reason="note_or_table_break_row",
                    evidence=["note_or_break_marker"],
                    confidence="high",
                )
                continue

            if role != "data":
                active_group = None
                page_top_cluster_page = None
                entry["group_context"] = self._make_context(
                    status="not_applicable",
                    is_group_start=None,
                    stt=None,
                    major_group=None,
                    source_row_index=None,
                    source_pages=curr_pages,
                    schema_source=schema_source,
                    reason="non_data_row",
                    evidence=[f"row_role_{role}"],
                    confidence="high",
                )
                continue

            curr_page = curr_pages[0] if curr_pages else None
            is_first_data_on_page = curr_page is not None and curr_page not in seen_data_pages

            curr_group = row[major_group_col].strip() if major_group_col < len(row) else ""
            curr_stt_raw = (
                row[stt_col].strip()
                if stt_col is not None and stt_col < len(row)
                else ""
            )
            curr_stt_int = _parse_stt_int(curr_stt_raw) if curr_stt_raw else None

            # Case 1: Direct major_group value present on current row.
            if curr_group:
                if curr_page is not None:
                    seen_data_pages.add(curr_page)
                page_top_cluster_page = None

                if stt_col is not None and not curr_stt_raw:
                    is_group_start: bool | None = None
                    reason = "direct_group_without_stt"
                    confidence = "medium"
                    evidence = ["direct_major_group_present", "stt_missing"]
                    stt_val: str | None = None
                else:
                    stt_val = curr_stt_raw or None
                    same_as_active = (
                        active_group is not None
                        and _norm(active_group["major_group"]) == _norm(curr_group)
                        and (stt_col is None or active_group["stt"] == stt_val)
                    )
                    if same_as_active:
                        is_group_start = False
                        reason = "direct_group_context_repeated"
                        evidence = ["direct_major_group_matches_previous_group"]
                    else:
                        is_group_start = True
                        reason = "direct_group_context_start"
                        evidence = ["direct_major_group_present"]
                        if stt_val is not None:
                            evidence.append("direct_stt_present")
                    confidence = "high"

                entry["group_context"] = self._make_context(
                    status="direct",
                    is_group_start=is_group_start,
                    stt=stt_val,
                    major_group=curr_group,
                    source_row_index=idx,
                    source_pages=curr_pages,
                    schema_source=schema_source,
                    reason=reason,
                    evidence=evidence,
                    confidence=confidence,
                )
                active_group = {
                    "row_index": idx,
                    "stt": stt_val,
                    "stt_int": curr_stt_int,
                    "major_group": curr_group,
                    "pages": list(curr_pages),
                }
                continue

            # Case 2: Explicit STT present, but major_group is empty -> ambiguous.
            if curr_stt_raw:
                if curr_page is not None:
                    seen_data_pages.add(curr_page)
                active_group = None
                page_top_cluster_page = None
                entry["group_context"] = self._make_context(
                    status="ambiguous",
                    is_group_start=None,
                    stt=curr_stt_raw,
                    major_group=None,
                    source_row_index=None,
                    source_pages=curr_pages,
                    schema_source=schema_source,
                    reason="stt_present_without_major_group",
                    evidence=["direct_stt_present", "major_group_empty"],
                    confidence="low",
                )
                continue

            # Case 3: Both STT and major_group are empty -> check inheritance hard gates.
            if not self._has_real_major_data(
                row,
                stt_col=stt_col,
                major_group_col=major_group_col,
                major_identity_cols=major_identity_cols,
            ):
                if curr_page is not None:
                    seen_data_pages.add(curr_page)
                active_group = None
                page_top_cluster_page = None
                entry["group_context"] = self._make_context(
                    status="unknown",
                    is_group_start=None,
                    stt=None,
                    major_group=None,
                    source_row_index=None,
                    source_pages=curr_pages,
                    schema_source=schema_source,
                    reason="no_major_data_in_target_row",
                    evidence=["empty_stt_and_major_group", "no_major_data"],
                    confidence="low",
                )
                continue

            if active_group is None:
                if curr_page is not None:
                    seen_data_pages.add(curr_page)
                page_top_cluster_page = None
                entry["group_context"] = self._make_context(
                    status="unknown",
                    is_group_start=None,
                    stt=None,
                    major_group=None,
                    source_row_index=None,
                    source_pages=curr_pages,
                    schema_source=schema_source,
                    reason="no_valid_source_group_context",
                    evidence=["empty_stt_and_major_group", "no_active_source_group"],
                    confidence="low",
                )
                continue

            src_pages = active_group["pages"]
            if curr_page is None or not src_pages:
                if curr_page is not None:
                    seen_data_pages.add(curr_page)
                active_group = None
                page_top_cluster_page = None
                entry["group_context"] = self._make_context(
                    status="unknown",
                    is_group_start=None,
                    stt=None,
                    major_group=None,
                    source_row_index=None,
                    source_pages=curr_pages,
                    schema_source=schema_source,
                    reason="missing_page_metadata",
                    evidence=["missing_source_pages"],
                    confidence="low",
                )
                continue

            src_page = src_pages[-1]
            in_page_top_cluster = (
                curr_page == src_page + 1
                and (is_first_data_on_page or page_top_cluster_page == curr_page)
            )
            if not in_page_top_cluster:
                if curr_page is not None:
                    seen_data_pages.add(curr_page)
                if curr_page == src_page:
                    fail_reason = "mid_page_empty_group_not_inherited"
                else:
                    fail_reason = "non_consecutive_page_boundary"
                active_group = None
                page_top_cluster_page = None
                entry["group_context"] = self._make_context(
                    status="unknown",
                    is_group_start=None,
                    stt=None,
                    major_group=None,
                    source_row_index=None,
                    source_pages=curr_pages,
                    schema_source=schema_source,
                    reason=fail_reason,
                    evidence=[f"source_page_{src_page}_target_page_{curr_page}"],
                    confidence="low",
                )
                continue

            # All hard gates satisfied; check lookahead STT as corroborating / conflict signal.
            next_stt_int, lookahead_barrier = self._find_lookahead_stt(
                start_idx=idx,
                rows=rows,
                metadata=metadata,
                stt_col=stt_col,
                major_group_col=major_group_col,
                curr_page=curr_page,
            )

            prev_stt_int = active_group["stt_int"]
            evidence = [
                f"consecutive_page_boundary_{src_page}_to_{curr_page}",
                "empty_stt_and_major_group_at_page_top",
                "previous_row_has_valid_group_context",
            ]

            if prev_stt_int is not None and next_stt_int is not None:
                if next_stt_int == 1:
                    seen_data_pages.add(curr_page)
                    active_group = None
                    page_top_cluster_page = None
                    entry["group_context"] = self._make_context(
                        status="ambiguous",
                        is_group_start=None,
                        stt=None,
                        major_group=None,
                        source_row_index=None,
                        source_pages=curr_pages,
                        schema_source=schema_source,
                        reason="lookahead_stt_reset_to_one",
                        evidence=evidence + ["next_stt_1_resets_sequence"],
                        confidence="low",
                    )
                    continue
                if next_stt_int <= prev_stt_int:
                    seen_data_pages.add(curr_page)
                    active_group = None
                    page_top_cluster_page = None
                    entry["group_context"] = self._make_context(
                        status="ambiguous",
                        is_group_start=None,
                        stt=None,
                        major_group=None,
                        source_row_index=None,
                        source_pages=curr_pages,
                        schema_source=schema_source,
                        reason="lookahead_stt_decreased_or_non_increasing",
                        evidence=evidence + [f"next_stt_{next_stt_int}_le_previous_stt_{prev_stt_int}"],
                        confidence="low",
                    )
                    continue
                if next_stt_int > prev_stt_int + 1:
                    seen_data_pages.add(curr_page)
                    active_group = None
                    page_top_cluster_page = None
                    entry["group_context"] = self._make_context(
                        status="ambiguous",
                        is_group_start=None,
                        stt=None,
                        major_group=None,
                        source_row_index=None,
                        source_pages=curr_pages,
                        schema_source=schema_source,
                        reason="lookahead_stt_gap_ambiguous",
                        evidence=evidence + [f"next_stt_{next_stt_int}_skips_after_{prev_stt_int}"],
                        confidence="low",
                    )
                    continue

                # next_stt_int == prev_stt_int + 1 -> strong confirmation.
                seen_data_pages.add(curr_page)
                page_top_cluster_page = curr_page
                entry["group_context"] = self._make_context(
                    status="inherited",
                    is_group_start=False,
                    stt=active_group["stt"],
                    major_group=active_group["major_group"],
                    source_row_index=active_group["row_index"],
                    source_pages=src_pages,
                    schema_source=schema_source,
                    reason="cross_page_group_continuation_confirmed_by_next_stt",
                    evidence=evidence + [f"next_stt_{next_stt_int}_follows_previous_stt_{prev_stt_int}"],
                    confidence="high",
                )
                continue

            if lookahead_barrier is not None:
                seen_data_pages.add(curr_page)
                active_group = None
                page_top_cluster_page = None
                entry["group_context"] = self._make_context(
                    status="ambiguous",
                    is_group_start=None,
                    stt=None,
                    major_group=None,
                    source_row_index=None,
                    source_pages=curr_pages,
                    schema_source=schema_source,
                    reason=lookahead_barrier,
                    evidence=evidence + [lookahead_barrier],
                    confidence="low",
                )
                continue

            # No lookahead STT (e.g., end of table), all hard gates satisfied -> medium confidence.
            seen_data_pages.add(curr_page)
            page_top_cluster_page = curr_page
            entry["group_context"] = self._make_context(
                status="inherited",
                is_group_start=False,
                stt=active_group["stt"],
                major_group=active_group["major_group"],
                source_row_index=active_group["row_index"],
                source_pages=src_pages,
                schema_source=schema_source,
                reason="cross_page_group_continuation_without_lookahead",
                evidence=evidence,
                confidence="medium",
            )

        content["row_metadata"] = metadata
        return table

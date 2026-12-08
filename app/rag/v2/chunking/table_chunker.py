from __future__ import annotations

from typing import Any
from uuid import uuid4

from app.rag.v2.schemas.chunk_schema import ChunkMetadata, ChunkRecord
from app.rag.v2.config import ChunkingConfig
from .context_builder import ContextBuilder


class TableChunker:
    def __init__(self, config: ChunkingConfig, context_builder: ContextBuilder):
        self.config = config
        self.context_builder = context_builder

    @staticmethod
    def _row_text(headers: list[str], row: list[Any]) -> str:
        pairs = []
        for idx, value in enumerate(row):
            value = str(value or "").strip()
            if not value:
                continue
            header = headers[idx].strip() if idx < len(headers) else f"Cột {idx + 1}"
            pairs.append(f"{header}: {value}" if header else value)
        return " | ".join(pairs)

    @staticmethod
    def _resolve_headers(
        content: dict[str, Any],
        rows: list[list[Any]],
        header_indices: set[int],
    ) -> list[str]:
        row_widths = [len(r) for r in rows if isinstance(r, (list, tuple))]
        expected_width = max(row_widths) if row_widths else None

        # Priority 1: Valid effective_column_headers for local or inherited provenance.
        provenance = content.get("header_provenance")
        effective_headers = content.get("effective_column_headers")
        if (
            isinstance(provenance, dict)
            and provenance.get("status") in ("local", "inherited")
            and isinstance(effective_headers, list)
            and len(effective_headers) > 0
            and all(isinstance(h, str) for h in effective_headers)
            and any(h.strip() for h in effective_headers)
            and (expected_width is None or len(effective_headers) == expected_width)
        ):
            return list(effective_headers)

        # Priority 2: Local column_headers.
        local_headers = content.get("column_headers")
        if (
            isinstance(local_headers, list)
            and len(local_headers) > 0
            and any(str(h or "").strip() for h in local_headers)
        ):
            return list(local_headers)

        # Priority 3: Fallback build from local header_row_indices.
        width = expected_width or 0
        header_parts: list[list[str]] = [[] for _ in range(width)]
        for hi in sorted(header_indices):
            if hi >= len(rows):
                continue
            for col, value in enumerate(rows[hi]):
                value = str(value or "").strip()
                if value and (not header_parts[col] or header_parts[col][-1] != value):
                    header_parts[col].append(value)
        return [" / ".join(parts) for parts in header_parts]

    @staticmethod
    def _resolve_group_context_columns(
        content: dict[str, Any],
        expected_width: int | None,
    ) -> dict[str, int]:
        """
        Resolve column indices for `stt` and `major_group` from schema only.
        Never hardcodes column indices.
        """
        header_prov = content.get("header_provenance")
        is_inherited = (
            isinstance(header_prov, dict)
            and header_prov.get("status") == "inherited"
        )
        effective_schema = content.get("effective_column_schema")
        local_schema = content.get("column_analysis")

        candidates: list[list[dict[str, Any]]] = []
        if is_inherited and isinstance(effective_schema, list) and effective_schema:
            candidates.append(effective_schema)
        if isinstance(local_schema, list) and local_schema:
            candidates.append(local_schema)
        if not is_inherited and isinstance(effective_schema, list) and effective_schema:
            candidates.append(effective_schema)

        for schema in candidates:
            mapping: dict[str, int] = {}
            for item in schema:
                if not isinstance(item, dict):
                    continue
                col_idx = item.get("column_index")
                if (
                    not isinstance(col_idx, int)
                    or isinstance(col_idx, bool)
                    or col_idx < 0
                    or (expected_width is not None and col_idx >= expected_width)
                ):
                    continue
                role = str(item.get("role") or "").strip().lower()
                if role in ("stt", "major_group") and role not in mapping:
                    mapping[role] = col_idx
            if mapping:
                return mapping

        return {}

    @staticmethod
    def _get_render_row(
        row: list[Any],
        row_meta: dict[str, Any] | None,
        role_columns: dict[str, int],
    ) -> list[Any]:
        """
        Return a shallow render copy of `row` enriched with:
        1. P4.7b inherited `group_context` for empty `stt` / `major_group` cells.
        2. P4.9c inherited `entity_context` (`column_values`) for empty identity cells.
        Never mutates the original row or overwrites non-empty cell values.
        """
        render_row = list(row)
        if not isinstance(row_meta, dict):
            return render_row

        # P4.7b: Apply inherited group_context.
        group_context = row_meta.get("group_context")
        if (
            role_columns
            and isinstance(group_context, dict)
            and group_context.get("status") == "inherited"
        ):
            for role_key in ("stt", "major_group"):
                col_idx = role_columns.get(role_key)
                if col_idx is None or col_idx < 0 or col_idx >= len(render_row):
                    continue
                if str(render_row[col_idx] or "").strip():
                    continue
                gc_val = group_context.get(role_key)
                if isinstance(gc_val, str) and gc_val.strip():
                    render_row[col_idx] = gc_val.strip()

        # P4.9c: Apply inherited entity_context column_values.
        entity_context = row_meta.get("entity_context")
        if (
            isinstance(entity_context, dict)
            and entity_context.get("status") == "inherited"
        ):
            col_values = entity_context.get("column_values")
            if isinstance(col_values, dict):
                for raw_key, raw_val in col_values.items():
                    if isinstance(raw_key, bool):
                        continue
                    try:
                        col_idx = int(raw_key)
                    except (TypeError, ValueError):
                        continue
                    if col_idx < 0 or col_idx >= len(render_row):
                        continue
                    if str(render_row[col_idx] or "").strip():
                        continue
                    if isinstance(raw_val, str) and raw_val.strip():
                        render_row[col_idx] = raw_val.strip()

        return render_row

    def chunk_table(self, table: dict[str, Any], *, document_id: str | None,
                    document_title: str | None, chunk_index_start: int = 0) -> list[ChunkRecord]:
        content = table.get("content", {})
        rows = content.get("rows_normalized") or content.get("rows_structured") or []
        metadata_rows = content.get("row_metadata") or []
        header_indices = set(content.get("header_row_indices") or [
            i for i, meta in enumerate(metadata_rows) if meta.get("is_header")
        ])
        headers = self._resolve_headers(content, rows, header_indices)
        row_widths = [len(r) for r in rows if isinstance(r, (list, tuple))]
        expected_width = max(row_widths) if row_widths else None
        role_columns = self._resolve_group_context_columns(content, expected_width)

        data_indices = [i for i in range(len(rows)) if i not in header_indices]
        if not data_indices:
            data_indices = list(range(len(rows)))

        section = table.get("section")
        table_id = table.get("table_id")
        source_table_ids = table.get("source_table_ids") or ([table_id] if table_id else [])
        source_pages = sorted(set(
            p for meta in metadata_rows for p in (meta.get("source_pages") or [])
            if isinstance(p, int)
        ))
        if not source_pages:
            source_pages = table.get("source_pages") or ([table["page"]] if isinstance(table.get("page"), int) else [])

        table_title = table.get("title") or table.get("table_title")
        context = self.context_builder.build(
            document_title=document_title,
            section=section,
            table_title=table_title,
            headers=headers,
        )

        header_text = " | ".join(
            f"{i + 1}. {h}" for i, h in enumerate(headers) if h
        )
        header_prefix = f"Header: {header_text}\n" if header_text else ""
        header_prefix_len = len(header_prefix)

        # Render each data row exactly once and reuse for both budgeting and final content.
        rendered_rows_by_index: dict[int, str] = {}
        for row_idx in data_indices:
            row_meta = metadata_rows[row_idx] if row_idx < len(metadata_rows) else None
            render_row = self._get_render_row(rows[row_idx], row_meta, role_columns)
            rendered_rows_by_index[row_idx] = self._row_text(headers, render_row)

        groups: list[list[int]] = []
        current: list[int] = []
        current_body_len = 0
        current_nonempty_count = 0

        for row_idx in data_indices:
            row_text = rendered_rows_by_index[row_idx]
            if row_text:
                sep_len = 1 if current_nonempty_count > 0 else 0
                candidate_body_len = current_body_len + sep_len + len(row_text)
            else:
                candidate_body_len = current_body_len
            candidate_content_len = header_prefix_len + candidate_body_len

            if current and (
                len(current) >= self.config.table_max_rows
                or candidate_content_len > self.config.table_max_chars
            ):
                groups.append(current)
                current = []
                current_body_len = 0
                current_nonempty_count = 0

            current.append(row_idx)
            if row_text:
                if current_nonempty_count > 0:
                    current_body_len += 1
                current_body_len += len(row_text)
                current_nonempty_count += 1

        if current:
            groups.append(current)

        records = []
        for offset, group in enumerate(groups):
            rendered_rows = [rendered_rows_by_index[idx] for idx in group]
            body = "\n".join(line for line in rendered_rows if line)
            content_text = (
                f"{header_prefix}{body}"
                if header_prefix else body
            ).strip()

            pages = sorted(set(
                p for idx in group
                for p in (
                    metadata_rows[idx].get("source_pages", [])
                    if idx < len(metadata_rows) else []
                )
                if isinstance(p, int)
            )) or source_pages

            records.append(ChunkRecord(
                chunk_id=str(uuid4()),
                document_id=document_id,
                chunk_index=chunk_index_start + offset,
                chunk_type="table",
                content=content_text,
                embedding_text=f"{context}\n\n{content_text}".strip(),
                metadata=ChunkMetadata(
                    document_id=document_id,
                    section=section,
                    page_start=min(pages) if pages else None,
                    page_end=max(pages) if pages else None,
                    source_pages=pages,
                    table_id=table_id,
                    source_table_ids=source_table_ids,
                    row_start=min(group),
                    row_end=max(group),
                    header_row_indices=sorted(header_indices),
                ),
            ))
        return records

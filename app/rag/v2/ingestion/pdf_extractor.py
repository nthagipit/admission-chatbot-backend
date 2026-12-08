from app.rag.v2.ingestion.analyzers.entity_context_analyzer import EntityContextAnalyzer
from app.rag.v2.ingestion.analyzers.group_context_analyzer import GroupContextAnalyzer
from app.rag.v2.ingestion.analyzers.header_inheritance_analyzer import HeaderInheritanceAnalyzer
from app.rag.v2.ingestion.analyzers.logical_table_chain_analyzer import LogicalTableChainAnalyzer
from app.rag.v2.ingestion.analyzers.table_structure_analyzer import TableStructureAnalyzer
from copy import deepcopy
import logging
from pathlib import Path
import pdfplumber
import re
from typing import Any

from app.rag.v2.ingestion.resolvers.merged_cell_detector import MergedCellDetector
from app.rag.v2.ingestion.table_processing_pipeline import TableProcessingPipeline


# HELPER
def build_normalized_geometry(
    metadata: list[dict[str, Any]],
    source_geometry: list[list],
    normalized_rows: list[list[str]],
) -> list[list]:
    """
    Map geometry từ các dòng nguồn sang dòng normalized.

    Một dòng normalized có thể chứa geometry của nhiều
    dòng nguồn nếu các dòng đó đã được gộp.
    """

    normalized_geometry = []

    for row_idx, row in enumerate(normalized_rows):
        meta = metadata[row_idx]

        source_indices = meta.get(
            "source_row_indices",
            [row_idx]
        )

        source_cells = []

        for source_idx in source_indices:
            if (
                isinstance(source_idx, int)
                and 0 <= source_idx < len(source_geometry)
            ):
                source_cells.append({
                    "source_row_index": source_idx,
                    "cells": source_geometry[source_idx],
                })

        normalized_geometry.append({
            "normalized_row_index": row_idx,
            "source_rows": source_cells,
        })

    return normalized_geometry

# CLEANING TEXT

def clean_text(value: str) -> str:
    """Remove whitespace leftover, nomalize newline characters."""
    if not value:
        return ""
    
    value = value.replace("\u00a0", " ") # Non-breaking space
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r" *\n *", "\n", value)
    return value.strip()

def clean_cell(value: str) -> str:
    """Clean cell in table and escape character pipe | avoid breaking Mardown."""
    if value is None:
        return ""
    
    # val = clean_text(value)
    # return val.replace("|", r"\|")
    return clean_text(value)

# EXTRACT TABLE BLOCKS

def extract_table_blocks(page, page_number: int) -> list[dict[str, Any]]:
    """
    Extract list table in a pdf page with coordinates and basic metadata
    In each table include:
        - rows_raw: Data raw from pdfplumber
        - rows_normalized: Initial by rows_raw (nomalized in part 2)
        - row_metadata: Mark heades and index in each table
    """
    table_blocks = []

    for table_index, table in enumerate(page.find_tables()):
        rows = table.extract() or []

        # Clean each cell of table
        rows_raw = [
            [clean_cell(cell) for cell in row]
            for row in rows
        ]
        cell_geometry = []

        for table_row in table.rows:
            geometry_row = []

            for cell_bbox in table_row.cells:
                if cell_bbox is None:
                    geometry_row.append(None)
                else:
                    geometry_row.append([
                        float(value)
                        for value in cell_bbox
                    ])

            cell_geometry.append(geometry_row)

        # Ignore if table doesn't contain any character
        if not any(cell for row in rows_raw for cell in row):
            continue

        x0, top, x1, bottom = table.bbox

        # Init row_metadata first
        row_metadata = []
        for r_idx, row in enumerate(rows_raw):
             row_metadata.append({
                "row_index": r_idx,
                "is_header": r_idx == 0,
                "header_source": "extraction_position" if r_idx == 0 else "none",
                "header_confidence": "medium" if r_idx == 0 else "low",
                "stt": row[0].strip() if row else "",
                "source_pages": [page_number],
                "is_cross_page_spliced": False,
                "is_wrapped_continuation": False,
            })
        
        table_blocks.append({
            "type": "table",
            "page": page_number,
            "top": float(top),
            "bottom": float(bottom),
            "bbox": [float(x0), float(top), float(x1), float(bottom)],
            "page_height": float(page.height),
            "table_index": table_index,
            "content": {
                "rows_raw": deepcopy(rows_raw),
                "rows_raw_stitched": deepcopy(rows_raw),
                "rows_normalized": deepcopy(rows_raw),
                "row_metadata": row_metadata,
                "cell_geometry_raw": deepcopy(cell_geometry),
                "cell_geometry": deepcopy(cell_geometry),
                "row_count": len(rows_raw),
                "column_counts": [len(row) for row in rows_raw],
            },
            "section": None,
            "table_id": f"p{page_number}_t{table_index}"   
        })

    return table_blocks

# EXTRACT TEXT PAGE ELEMENTS

def is_word_inside_tables(word: dict[str, Any], table_blocks: list[dict[str, Any]]) -> bool:
    """Check the center coordinates of one word has fall within any of the tables"""
    center_x = (word["x0"] + word["x1"]) / 2
    center_y = (word["top"] + word["bottom"]) / 2

    for table in table_blocks:
        x0, top, x1, bottom = table["bbox"]
        if x0 <= center_x <= x1 and top <= center_y <= bottom:
            return True
    return False

def extract_page_elements(page, page_number: int) -> list[dict[str, Any]]:
    """
    Collecting all elements on page(text and table) follow the coordinates appear in order from  top to bottom
    Text inside table will be removed to avoid duplicate  content
    """
    # 1. Extract the table first to obtain the restricted (bbox) area
    table_blocks = extract_table_blocks(page, page_number)

    # 2. Get list text outside the table
    words = page.extract_words() or []
    words.sort(key=lambda w: (w["top"], w["x0"]))
    outside_words = [w for w in words if not is_word_inside_tables(w, table_blocks)]

    # 3. Collect the words into text row by coordinate Y (top)
    text_blocks = []
    if outside_words:
        # Group words that are on the same line (Y-coordinate differnce <= 3px )  
        lines: list[list[dict]] = []
        for w in outside_words:
            if not lines:
                lines.append([w])
            else:
                last_line = lines[-1]
                avg_top = sum(item["top"] for item in last_line) / len(last_line)
                if abs(w["top"] - avg_top) <= 3.0:
                    last_line.append(w)
                else:
                    lines.append([w])
        
        for line in lines:
            #Ensure words are ordered from left to right
            line.sort(key=lambda w: w["x0"])

            line_text = clean_text(" ".join(w["text"] for w in line))
            if not line_text:
                continue

            line_top = min(w["top"] for w in line)
            line_bottom = max(w["bottom"] for w in line)

            text_blocks.append({
                "type": "text",
                "page": page_number,
                "top": float(line_top),
                "bottom": float(line_bottom),
                "content": line_text,
                "section": None
            })
    # 4. Merge text and table, sort by ascending top (natural order)
    all_elements = text_blocks + table_blocks
    all_elements.sort(key=lambda elem: elem["top"])

    return all_elements

# MERGE WRAPPED TABLE ROWS

ADMISSION_METRIC_KEYWORDS = (
    "số lượng", "số nhập học", "điểm trúng tuyển", "chỉ tiêu", "thang điểm", "điểm xét"
)

def is_stt_number(text: str) -> bool:
    """Check whether a cell contains a STT value"""
    if not text:
        return False
    return bool(re.fullmatch(r"\d{1,3}[.)]?", text.strip()))

def is_stt_header(header: list[str]) -> bool:
    """Check whether the first column is explicitly an STT column"""
    if not header:
        return False
    
    value = re.sub(r"\s+", " ", header[0]).strip().upper()

    return value in {"STT", "TT", "Số TT", "SỐ THỨ TỰ"}

def is_sub_header_row(row: list[str]) -> bool:
    """Detect a second-level table header"""
    if not row or row[0].strip():
        return False
    
    row_text = " ".join(row).lower()

    return any(
        keyword in row_text
        for keyword in ADMISSION_METRIC_KEYWORDS
    )

def find_code_columns(header: list[str]) -> set[int]:
    """Find columns that contain admission codes"""
    code_keywords = (
        "mã ngành",
        "mã xét tuyển",
        "mã chương trình",
        "mã ngành tuyển sinh"
    )

    result = set()

    for index, cell in enumerate(header):
        normalized = re.sub(r"\s+", " ", cell.lower()).strip()

        if any(keword in normalized for keword in code_keywords):
            result.add(index)
        
    return result

def is_numeric_value(value: str) -> bool:
    """Check common numeric values, including decimal and percentage."""
    if not value:
        return False

    normalized = (
        value.strip()
        .replace(",", ".")
        .replace("%", "")
    )

    return bool(
        re.fullmatch(r"-?\d+(?:\.\d+)?", normalized)
    )

def is_safe_wrapped_continuation(
    previous_row: list[str], 
    current_row: list[str], 
    code_columns: set[int]
) -> bool:
    """
    Determine whether a row is likely a wrapped continuation.
    Reject rows that contain:
    - A new admission code.
    - Independent numeric values.
    """
    if not current_row or current_row[0].strip():
        return False
    
    non_empty_cells = [
        (index, cell.strip())
        for index, cell in enumerate(current_row)
        if cell and cell.strip()
    ]

    if not non_empty_cells:
        return False
    
    # A new value in a code column indicates a new record
    for index, value in non_empty_cells:
        if index in code_columns:
            return False

    # A wrapped name/description should normally be text, not a new set of numeric measurements.
    if any(is_numeric_value(value) for _, value in non_empty_cells):
        return False

    # There must be a previous data row to extend
    if not previous_row:
        return False
    
    # Require at least one continuation cell to align with a column 
    # that already contains content in the previous row.
    has_matching_column = any(
        index < len(previous_row)
        and bool(previous_row[index].strip())
        for index, _ in non_empty_cells
    )

    return has_matching_column

def merge_wrapped_table_rows(rows: list[list[str]]) -> list[list[str]]:
    """
    Merge wrapped text rows in an STT table.

    Row 0: Main header
    Row 1: Preserve if it is a second-level header
    Remaining rows:
        - Numeric STT -> new record.
        - Empty  STT + safe text continuation -> merge.
        - Otherwise -> preserve as a separate row.
    """
    if len(rows) <= 1:
        return [row.copy() for row in  rows]

    # Only process tables with an explicit STT header.
    if not is_stt_header(rows[0]):
        return [row.copy() for row in rows]
    
    max_cols = max(len(row) for row in rows)

    padded_rows = [
        list(row) + [""] * (max_cols - len(row))
        for row in rows
    ]

    header = padded_rows[0]

    code_columns = find_code_columns(header)

    merged_rows = [header]

    # Preserve second-level header
    start_index = 1

    if len(padded_rows) > 1 and is_sub_header_row(padded_rows[1]):
        merged_rows.append(padded_rows[1])
        start_index = 2

    for row in padded_rows[start_index:]:
        stt_value = row[0].strip()

        # A valid STT starts a new record.
        if is_stt_number(stt_value):
            merged_rows.append(row)
            continue

        # Empty STT may be a wrapped continuation.
        if not stt_value and len(merged_rows) > 1:
            previous_row = merged_rows[-1]

            # Do not merge into a header or sub-header
            if previous_row is header or is_sub_header_row(previous_row):
                merged_rows.append(row)
                continue

            if is_safe_wrapped_continuation(previous_row, row, code_columns):
                for col_index, cell in enumerate(row):
                    value = cell.strip()

                    if not value:
                        continue

                    existing = previous_row[col_index].strip()

                    if existing:
                        previous_row[col_index] = existing + " " + value
                    else:
                        previous_row[col_index] = value
                
                continue
        
        # Preserve anything that cannot be safely merged.
        merged_rows.append(row)

    return merged_rows

# CLASSIFY TABLE BLOCKS

TABLE_DISTINGUISH_KEYWORDS = (
    "stt", "mã ngành", "mã xét tuyển", "tên ngành", "tổ hợp", 
    "chỉ tiêu", "điểm trúng tuyển", "học phí", "phương thức", "tiêu chí"
)

def has_admission_keywords(rows: list[list[str]]) -> bool:
    """Check admission-specific keywords in raw table content."""
    all_text = " ".join(
        cell.lower().strip()
        for row in rows
        for cell in row
        if cell
    )

    return any(
        keyword in all_text
        for keyword in TABLE_DISTINGUISH_KEYWORDS
    )

def has_dense_multi_column_data(
    rows: list[list[str]],
    min_columns: int = 3,
    min_data_rows: int = 2,
    min_density: float = 0.5,
) -> bool:
    """Check whether a table has sufficiently dense multi-column data."""
    if len(rows) < min_data_rows + 1:
        return False

    col_count = max(len(row) for row in rows)

    if col_count < min_columns:
        return False

    data_rows = rows[1:]
    total_cells = len(data_rows) * col_count

    if total_cells == 0:
        return False

    non_empty_cells = sum(
        1
        for row in data_rows
        for cell in row
        if cell and cell.strip()
    )

    density = non_empty_cells / total_cells

    return density >= min_density

def convert_layout_table_to_text(
    table_block: dict[str, Any],
) -> dict[str, Any]:
    """Convert a layout table into a text block without losing metadata."""
    content = table_block.get("content", {})

    rows = (
        content.get("rows_normalized")
        or content.get("rows_raw")
        or []
    )

    text_lines = []

    for row in rows:
        cells = [
            cell.strip()
            for cell in row
            if cell and cell.strip()
        ]

        if cells:
            text_lines.append(" - ".join(cells))

    return {
        "type": "text",
        "page": table_block.get("page"),
        "top": table_block.get("top"),
        "bottom": table_block.get("bottom"),
        "bbox": table_block.get("bbox"),
        "content": "\n".join(text_lines),
        "section": table_block.get("section"),
        "source_table_id": table_block.get("table_id"),
        "table_classification": "layout",
    }

def merge_wrapped_rows_with_metadata(
    rows: list[list[str]],
    metadata: list[dict[str, Any]],
) -> tuple[list[list[str]], list[dict[str, Any]]]:

    if not rows:
        return [], []

    max_cols = max(len(row) for row in rows)

    padded_rows = [
        list(row) + [""] * (max_cols - len(row))
        for row in rows
    ]

    padded_metadata = [
        dict(meta)
        for meta in metadata
    ]

    while len(padded_metadata) < len(padded_rows):
        idx = len(padded_metadata)

        padded_metadata.append({
            "row_index": idx,
            "is_header": idx == 0,
            "stt": "",
            "source_pages": [],
            "is_cross_page_spliced": False,
            "is_wrapped_continuation": False,
        })

    for idx, meta in enumerate(padded_metadata):
        meta.setdefault(
            "source_row_indices",
            [meta.get("row_index", idx)]
        )
    

    # Không có STT: không áp dụng quy tắc gộp dòng STT.
    if not is_stt_header(padded_rows[0]):
        return padded_rows, padded_metadata

    header = padded_rows[0]
    code_columns = find_code_columns(header)

    merged_rows = [header]
    merged_metadata = [padded_metadata[0]]

    start_index = 1

    if (
        len(padded_rows) > 1
        and is_sub_header_row(padded_rows[1])
    ):
        merged_rows.append(padded_rows[1])
        merged_metadata.append(padded_metadata[1])
        start_index = 2

    for idx in range(start_index, len(padded_rows)):

        row = padded_rows[idx]
        meta = padded_metadata[idx]

        stt = str(row[0] or "").strip()

        # Dòng có STT mới luôn bắt đầu một record mới.
        if is_stt_number(stt):
            merged_rows.append(row)
            merged_metadata.append(meta)
            continue

        previous_row = merged_rows[-1]
        previous_meta = merged_metadata[-1]

        # Chỉ thử gộp dòng không có STT.
        can_merge = (
            not stt
            and not previous_meta.get("is_header", False)
            and not is_sub_header_row(previous_row)
            and is_safe_wrapped_continuation(
                previous_row,
                row,
                code_columns,
            )
        )

        if not can_merge:
            merged_rows.append(row)
            merged_metadata.append(meta)
            continue

        # Tạo bản sao để không làm thay đổi dữ liệu nếu gặp xung đột.
        candidate = previous_row.copy()
        valid = True

        for col_idx, cell in enumerate(row):

            value = str(cell or "").strip()

            if not value:
                continue

            existing = str(candidate[col_idx] or "").strip()

            if not existing:
                candidate[col_idx] = value

            elif (
                not is_numeric_value(existing)
                and not is_numeric_value(value)
            ):
                candidate[col_idx] = f"{existing} {value}"

            else:
                valid = False
                break

        if not valid:
            merged_rows.append(row)
            merged_metadata.append(meta)
            continue

        # Chỉ cập nhật sau khi kiểm tra toàn bộ cell thành công.
        merged_rows[-1] = candidate

        # Lưu lại tất cả dòng nguồn đã được gộp.
        previous_meta.setdefault(
            "source_row_indices",
            [previous_meta.get("row_index")]
        )

        previous_meta["source_row_indices"] = list(
            dict.fromkeys(
                previous_meta["source_row_indices"]
                + meta.get(
                    "source_row_indices",
                    [meta.get("row_index")]
                )
            )
        )

        previous_pages = (
            previous_meta.get("source_pages") or []
        )

        current_pages = (
            meta.get("source_pages") or []
        )

        previous_meta["source_pages"] = list(
            dict.fromkeys(
                previous_pages + current_pages
            )
        )

        previous_meta["is_cross_page_spliced"] = (
            previous_meta.get("is_cross_page_spliced", False)
            or meta.get("is_cross_page_spliced", False)
        )

        previous_meta["is_wrapped_continuation"] = True

    for idx, meta in enumerate(merged_metadata):
        meta["row_index"] = idx
        meta.setdefault("source_pages", [])
        meta.setdefault("is_header", False)
        meta.setdefault("is_cross_page_spliced", False)
        meta.setdefault("is_wrapped_continuation", False)

    return merged_rows, merged_metadata

def classify_table_blocks(
    table_blocks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Classify stitched table blocks into:
    - real_tables
    - converted_text_blocks

    Classification happens after cross-page stitching
    but before wrapped-row merging.
    """
    real_tables = []
    converted_text_blocks = []

    for tbl in table_blocks:
        content = tbl.get("content", {})

        rows_source = (
            content.get("rows_normalized")
            or content.get("rows_raw")
            or []
        )

        if not rows_source:
            continue

        # Normalize row lengths without changing original data.
        max_cols = max(len(row) for row in rows_source)

        rows_padded = [
            list(row) + [""] * (max_cols - len(row))
            for row in rows_source
        ]

        source_metadata = content.get("row_metadata") or []

        # Fallback metadata only when original metadata is missing
        # or inconsistent.
        if len(source_metadata) != len(rows_source):
            source_metadata = [
                {
                    "row_index": idx,
                    "is_header": idx == 0,
                    "stt": str(row[0]).strip() if row else "",
                    "source_pages": [tbl.get("page")],
                    "is_cross_page_spliced": False,
                }
                for idx, row in enumerate(rows_source)
            ]

        # Criterion 1: Explicit STT header and numeric STT data.
        has_stt = (
            is_stt_header(rows_padded[0])
            and any(
                is_stt_number(row[0])
                for row in rows_padded[1:]
                if row
            )
        )

        # Criterion 2: Admission-specific keywords.
        has_keywords = has_admission_keywords(rows_padded)

        # Criterion 3: Dense multi-column data.
        has_dense_data = has_dense_multi_column_data(rows_padded)

        is_real = has_stt or has_keywords or has_dense_data

        if is_real:
            content["rows_normalized"] = [
                row.copy()
                for row in rows_padded
            ]

            content["row_metadata"] = [
                dict(meta)
                for meta in source_metadata
            ]

            content["row_count_normalized"] = len(
                rows_padded
            )

            content["column_counts"] = [
                len(row)
                for row in rows_padded
            ]

            tbl["content"] = content
            tbl["table_classification"] = "real"

            real_tables.append(tbl)

        else:
            converted_text_blocks.append(
                convert_layout_table_to_text(tbl)
            )

    return real_tables, converted_text_blocks

def normalize_text_for_comparison(text: str) -> str:
    """Chuẩn hóa chuỗi để so sánh header (loại bỏ dấu câu, khoảng trắng thừa)."""
    text = re.sub(r"\s+", " ", str(text or "")).strip().lower()
    return re.sub(r"[^\w\s]", "", text)

def detect_recurrent_header(row: list[str], reference_header: list[str] | None, threshold: float = 0.5) -> bool:
    """
    Detect repeated header by positional column similarity.
    Avoid classifying ordinary data rows as headers.
    """
    if not row or not reference_header:
        return False

    # A new STT indicates a new data record.
    stt = str(row[0] or "").strip()
    if is_stt_number(stt):
        return False
    
    max_cols = max(len(row), len(reference_header))
    current = list(row) + [""] * (max_cols - len(row))
    reference = list(reference_header) + [""] * (
        max_cols - len(reference_header)
    )

    comparable = []
    for idx in range(max_cols):
        ref = normalize_text_for_comparison(reference[idx])
        cur = normalize_text_for_comparison(current[idx])
        if ref:
            comparable.append((ref, cur))
        
    if not comparable:
        return False
    
    matched = 0

    for ref, cur in comparable:
        if not cur:
            continue
        if ref == cur or ref in cur or cur in ref:
            matched += 1
        
    ratio = matched / len(comparable)

    # Require at least two matching columns where possible.
    min_matches = min(2, len(comparable))

    return (ratio >= threshold and matched >= min_matches)

def get_table_rows(table: dict[str, Any]) -> list[list[str]]:
    """
    Get cell list that normalized in table.
    Priority rows_normalized, fallback about rows_raw
    """
    content = table.get("content", {})

    return (content.get("rows_normalized") or content.get("rows_raw") or [])

def check_cross_page_continuation(
    table_a: dict[str, Any],
    table_b: dict[str, Any],
    margin_bottom_threshold: float = 120.0,
    margin_top_threshold: float = 150.0,
) -> bool:
    """
    Determine whether table_b is a continuation of table_a.
    """

    if table_a.get("type") != "table":
        return False

    if table_b.get("type") != "table":
        return False

    page_a = table_a.get("page")
    page_b = table_b.get("page")

    if page_a is None or page_b != page_a + 1:
        return False

    height_a = table_a.get("page_height")
    height_b = table_b.get("page_height")

    if not height_a or not height_b:
        return False

    bottom_a = table_a.get("bottom", 0)
    top_b = table_b.get("top", float("inf"))

    # Table A must be close to the bottom of page A.
    if bottom_a < height_a - margin_bottom_threshold:
        return False

    # Table B must start near the top of page B.
    if top_b > margin_top_threshold:
        return False

    # Reject different sections.
    section_a = table_a.get("section")
    section_b = table_b.get("section")

    if (
        section_a is not None
        and section_b is not None
        and section_a != section_b
    ):
        return False

    rows_a = get_table_rows(table_a)
    rows_b = get_table_rows(table_b)

    if not rows_a or not rows_b:
        return False

    cols_a = max(len(row) for row in rows_a)
    cols_b = max(len(row) for row in rows_b)

    if cols_a == 0 or cols_b == 0:
        return False

    if abs(cols_a - cols_b) > 1:
        return False

    # Compare horizontal table alignment.
    bbox_a = table_a.get("bbox")
    bbox_b = table_b.get("bbox")

    if not bbox_a or not bbox_b:
        return False

    x0_a, _, x1_a, _ = bbox_a
    x0_b, _, x1_b, _ = bbox_b

    width_a = x1_a - x0_a
    width_b = x1_b - x0_b

    if width_a <= 0 or width_b <= 0:
        return False

    overlap = max(
        0,
        min(x1_a, x1_b) - max(x0_a, x0_b)
    )

    overlap_ratio = overlap / min(width_a, width_b)

    # Reject tables with substantially different horizontal positions.
    if overlap_ratio < 0.80:
        return False

    header_a = rows_a[0]
    first_row_b = rows_b[0]

    # Trường hợp 1: Header của bảng B lặp lại header bảng A.
    if detect_recurrent_header(
        first_row_b,
        header_a,
    ):
        return True

    # Trường hợp 2: Bảng B bắt đầu bằng một dòng tiếp nối.
    # Chỉ chấp nhận nếu dòng này có dấu hiệu là phần nội dung
    # bị tách từ record cuối cùng của bảng A.
    if (
        first_row_b
        and not str(first_row_b[0] or "").strip()
    ):

        last_data_row = None

        for row in reversed(rows_a):
            if row and any(
                str(cell or "").strip()
                for cell in row
            ):
                last_data_row = row
                break

        if last_data_row is not None:

            candidate_previous = list(last_data_row)

            if merge_cross_page_row(
                candidate_previous,
                first_row_b,
                find_code_columns(header_a),
            ):
                return True

    # Trường hợp 3: Bảng không lặp header nhưng có cấu trúc
    # tương đồng. Cần thêm bằng chứng từ các dòng dữ liệu.
    #
    # Không dùng cùng section + cùng số cột làm điều kiện duy nhất.
    if (
        section_a is not None
        and section_a == section_b
        and cols_a == cols_b
    ):

        first_row_has_content = any(
            str(cell or "").strip()
            for cell in first_row_b
        )

        first_row_has_stt = (
            bool(first_row_b)
            and is_stt_number(
                str(first_row_b[0] or "").strip()
            )
        )

        # Dòng đầu của bảng B là một record mới có STT:
        # chưa đủ bằng chứng để nối bảng.
        if first_row_has_stt:
            return False

        # Chỉ tiếp tục nếu có dữ liệu thực sự.
        # Không chấp nhận bảng rỗng hoặc bảng chỉ chứa ký tự rác.
        if first_row_has_content:
            return False

    return False

def merge_cross_page_row(
    previous_row: list[str],
    current_row: list[str],
    code_columns: set[int]
) -> bool:
    """
    Merge a row split across two consecutive pages.

    Important:
        Validate all cells before modifying previous_row.
        This prevents partial mutation when a conflict occurs.
    """

    if not previous_row or not current_row:
        return False

    if str(current_row[0] or "").strip():
        return False

    max_cols = max(len(previous_row), len(current_row))

    previous = (
        list(previous_row)
        + [""] * (max_cols - len(previous_row))
    )

    current = (
        list(current_row)
        + [""] * (max_cols - len(current_row))
    )

    non_empty_cells = [
        (idx, str(value).strip())
        for idx, value in enumerate(current)
        if str(value or "").strip()
    ]

    if not non_empty_cells:
        return False

    # A new admission code indicates a new record.
    for idx, value in non_empty_cells:
        if idx in code_columns:
            return False

    # Require at least one textual continuation.
    if not any(
        not is_numeric_value(value)
        for _, value in non_empty_cells
    ):
        return False

    # Require at least one overlapping populated column.
    has_matching_column = any(
        previous[idx].strip()
        for idx, _ in non_empty_cells
    )

    if not has_matching_column:
        return False

    # Build a candidate without mutating the original row.
    candidate = previous.copy()

    for idx, value in non_empty_cells:

        existing = candidate[idx].strip()

        if not existing:
            candidate[idx] = value
            continue

        if (
            normalize_text_for_comparison(existing)
            == normalize_text_for_comparison(value)
        ):
            continue

        # Join textual fragments only.
        if (
            not is_numeric_value(existing)
            and not is_numeric_value(value)
        ):
            candidate[idx] = f"{existing} {value}"
            continue

        # Numeric conflict: reject the entire merge.
        return False

    # Commit only after all validations succeed.
    previous_row[:] = candidate

    return True

def resolve_multipage_tables(
    blocks: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """
    Resolve raw tables spanning consecutive PDF pages.

    - Preserve all non-table blocks.
    - Preserve intervening header/footer text.
    - Remove repeated headers.
    - Merge split rows safely.
    - Preserve source geometry of spliced rows.
    - Keep cell_geometry aligned with normalized rows.
    - Support 3+ page table chains.
    """

    def is_ignorable_intervening_text(
        block: dict[str, Any]
    ) -> bool:

        if block.get("type") != "text":
            return False

        content = str(
            block.get("content", "")
        ).strip()

        if not content:
            return True

        normalized = content.lower()

        # Simple page number.
        if re.fullmatch(
            r"(?:trang\s*)?\d{1,4}",
            normalized
        ):
            return True

        # Short page header/footer text.
        top = block.get("top", 0)
        bottom = block.get("bottom", 0)
        page_height = block.get("page_height")

        if page_height and len(content) <= 100:

            near_top = top <= 60

            near_bottom = (
                bottom >= page_height - 45
            )

            if near_top or near_bottom:
                return True

        return False

    def normalize_row_metadata(
        metadata: dict[str, Any],
        row_index: int,
        page: int | None,
    ) -> dict[str, Any]:

        result = dict(metadata)

        result["row_index"] = row_index

        pages = result.get("source_pages") or (
            [page] if page is not None else []
        )

        result["source_pages"] = list(
            dict.fromkeys(pages)
        )

        result.setdefault("is_header", False)
        result.setdefault("is_cross_page_spliced", False)

        return result

    def get_last_data_row_index(
        rows: list[list[str]],
        metadata: list[dict[str, Any]]
    ) -> int | None:

        for idx in range(
            len(rows) - 1,
            -1,
            -1
        ):
            meta = (
                metadata[idx]
                if idx < len(metadata)
                else {}
            )

            if not meta.get("is_header", False):
                return idx

        return None

    def normalize_geometry(
        geometry: list,
        rows: list[list[str]]
    ) -> list[list]:

        """
        Ensure geometry has exactly one entry per row.

        Each geometry row should have the same number
        of cells as its corresponding data row.
        """

        result = [
            list(row) if row is not None else []
            for row in geometry
        ]

        result = result[:len(rows)]

        while len(result) < len(rows):

            row_index = len(result)

            result.append(
                [None] * len(rows[row_index])
            )

        # Normalize cell count for every row.
        for idx, row in enumerate(rows):

            while len(result[idx]) < len(row):
                result[idx].append(None)

            result[idx] = result[idx][:len(row)]

        return result

    resolved_blocks = []

    # Indices of tables already absorbed into another table.
    absorbed_indices = set()

    for i, current_block in enumerate(blocks):

        if i in absorbed_indices:
            continue

        if current_block.get("type") != "table":
            resolved_blocks.append(current_block)
            continue

        primary_table = current_block

        primary_content = primary_table.setdefault(
            "content", {}
        )

        primary_rows = [
            list(row)
            for row in get_table_rows(primary_table)
        ]

        primary_metadata = [
            dict(meta)
            for meta in primary_content.get(
                "row_metadata", []
            )
        ]

        # Ensure metadata count matches rows.
        while len(primary_metadata) < len(primary_rows):

            idx = len(primary_metadata)

            primary_metadata.append({
                "row_index": idx,
                "is_header": idx == 0,
                "stt": (
                    str(primary_rows[idx][0]).strip()
                    if primary_rows[idx]
                    else ""
                ),
                "source_pages": [
                    primary_table.get("page")
                ] if primary_table.get("page") is not None else [],
                "is_cross_page_spliced": False,
            })

        # Normalize metadata.
        primary_metadata = [
            normalize_row_metadata(
                meta,
                idx,
                primary_table.get("page")
            )
            for idx, meta in enumerate(primary_metadata)
        ]

        # Initialize primary raw geometry (do not truncate or pad).
        primary_geometry_raw = deepcopy(
            primary_content.get("cell_geometry_raw")
            or primary_content.get("cell_geometry")
            or []
        )

        source_pages = [
            primary_table.get("page")
        ]

        source_table_ids = [
            primary_table.get("table_id")
        ]

        # Reference header from the first table.
        reference_header = (
            primary_rows[0]
            if primary_rows
            else None
        )

        code_columns = (
            find_code_columns(reference_header)
            if reference_header
            else set()
        )

        last_table = primary_table

        j = i + 1

        while j < len(blocks):

            next_block = blocks[j]

            # Preserve intervening text blocks.
            # The outer loop will append them exactly once.
            if next_block.get("type") == "text":

                if is_ignorable_intervening_text(
                    next_block
                ):
                    j += 1
                    continue

                break

            if next_block.get("type") != "table":
                break

            if not check_cross_page_continuation(
                last_table,
                next_block
            ):
                break

            cont_page = next_block.get("page")

            cont_content = next_block.get(
                "content", {}
            )

            cont_rows = [
                list(row)
                for row in get_table_rows(next_block)
            ]

            cont_geometry_raw = deepcopy(
                cont_content.get("cell_geometry_raw")
                or cont_content.get("cell_geometry")
                or []
            )

            cont_metadata = [
                dict(meta)
                for meta in cont_content.get(
                    "row_metadata", []
                )
            ]

            if not cont_rows:

                absorbed_indices.add(j)

                if cont_page is not None:
                    source_pages.append(cont_page)

                table_id = next_block.get("table_id")

                if table_id:
                    source_table_ids.append(table_id)

                last_table = next_block
                j += 1
                continue

            # Ensure continuation metadata exists.
            while len(cont_metadata) < len(cont_rows):

                idx = len(cont_metadata)

                cont_metadata.append({
                    "row_index": idx,
                    "is_header": False,
                    "stt": (
                        str(cont_rows[idx][0]).strip()
                        if cont_rows[idx]
                        else ""
                    ),
                    "source_pages": (
                        [cont_page]
                        if cont_page is not None
                        else []
                    ),
                    "is_cross_page_spliced": False,
                })

            # Normalize continuation metadata.
            cont_metadata = [
                normalize_row_metadata(
                    meta,
                    idx,
                    cont_page
                )
                for idx, meta in enumerate(cont_metadata)
            ]

            # Remove repeated header.
            start_idx = 0

            if (
                reference_header
                and detect_recurrent_header(
                    cont_rows[0],
                    reference_header
                )
            ):
                start_idx = 1

                # Remove repeated second-level header.
                if start_idx < len(cont_rows):

                    second_row = cont_rows[start_idx]
                    second_meta = cont_metadata[start_idx]

                    if (
                        second_meta.get("is_header", False)
                        or is_sub_header_row(second_row)
                    ):
                        start_idx += 1

            # Try to merge a split row across pages.
            if (
                start_idx < len(cont_rows)
                and primary_rows
            ):

                previous_idx = get_last_data_row_index(
                    primary_rows,
                    primary_metadata
                )

                if previous_idx is not None:

                    previous_row = primary_rows[
                        previous_idx
                    ]

                    previous_meta = primary_metadata[
                        previous_idx
                    ]

                    current_row = cont_rows[start_idx]

                    if not previous_meta.get(
                        "is_header", False
                    ):

                        merged = merge_cross_page_row(
                            previous_row,
                            current_row,
                            code_columns
                        )

                        if merged:

                            previous_pages = (
                                previous_meta.get(
                                    "source_pages"
                                ) or []
                            )

                            if cont_page is not None:
                                previous_pages.append(
                                    cont_page
                                )

                            previous_meta["source_pages"] = (
                                list(dict.fromkeys(
                                    previous_pages
                                ))
                            )

                            previous_meta[
                                "is_cross_page_spliced"
                            ] = True

                            previous_meta["stt"] = (
                                str(previous_row[0]).strip()
                                if previous_row
                                else ""
                            )

                            # Preserve geometry of the spliced source row.
                            previous_meta.setdefault(
                                "cross_page_spliced_geometry",
                                []
                            ).append({
                                "page": cont_page,
                                "geometry": (
                                    cont_geometry_raw[start_idx]
                                    if start_idx < len(cont_geometry_raw)
                                    else None
                                )
                            })

                            start_idx += 1

            # Append remaining rows and their geometry.
            for row_idx in range(
                start_idx,
                len(cont_rows)
            ):

                row = cont_rows[row_idx]

                meta = normalize_row_metadata(
                    cont_metadata[row_idx],
                    len(primary_rows),
                    cont_page
                )

                primary_rows.append(row)
                primary_metadata.append(meta)

                if row_idx < len(cont_geometry_raw):
                    primary_geometry_raw.append(
                        cont_geometry_raw[row_idx]
                    )

            # Update chain information.
            if cont_page is not None:
                source_pages.append(cont_page)

            table_id = next_block.get("table_id")

            if table_id:
                source_table_ids.append(table_id)

            absorbed_indices.add(j)

            # Compare the next page against the latest table.
            last_table = next_block

            j += 1

        # Update merged table while preserving immutable raw stitched data.
        primary_content["rows_raw_stitched"] = deepcopy(
            primary_rows
        )

        primary_content["rows_normalized"] = (
            primary_rows
        )

        primary_content["row_metadata"] = (
            primary_metadata
        )

        primary_content["row_count_normalized"] = (
            len(primary_rows)
        )

        primary_content["column_counts"] = [
            len(row)
            for row in primary_rows
        ]

        primary_content["row_count_raw"] = len(
            primary_content.get("rows_raw", [])
        )

        primary_content["cell_geometry_raw"] = (
            primary_geometry_raw
        )

        primary_content["cell_geometry"] = deepcopy(
            primary_geometry_raw
        )

        assert (
            len(primary_content["rows_raw_stitched"])
            == len(primary_content["cell_geometry_raw"])
        ), (
            f"Raw stitched row/geometry mismatch in "
            f"{primary_table.get('table_id')}"
        )

        primary_table["content"] = primary_content

        source_pages = list(dict.fromkeys(
            page
            for page in source_pages
            if page is not None
        ))

        source_table_ids = list(dict.fromkeys(
            table_id
            for table_id in source_table_ids
            if table_id
        ))

        primary_table["source_pages"] = source_pages

        primary_table["source_table_ids"] = (
            source_table_ids
        )

        primary_table["is_multipage"] = (
            len(source_pages) > 1
        )

        primary_table["chain_pages"] = source_pages

        primary_table["chain_id"] = (
            f"chain_p{primary_table.get('page')}_"
            f"t{primary_table.get('table_index', 0)}"
        )

        resolved_blocks.append(primary_table)

    return resolved_blocks

# DETECT HEADER AND SEGMENT SECTION

ROMAN_HEADING_PATTERN = re.compile(
    r"^\s*(I|II|III|IV|V|VI|VII|VIII|IX|X)\.\s+([^\n]+)$",
    re.IGNORECASE
)
MULTI_LEVEL_NUMERIC_PATTERN = re.compile(
    r"^\s*(\d{1,2}(?:\.\d{1,2})+)\.?\s+(.+)$"
)
SINGLE_LEVEL_NUMERIC_PATTERN = re.compile(
    r"^\s*(\d{1,2})\.\s+(.+)$"
)
NON_HEADING_FIELD_PREFIXES = (
    "tên cơ sở", "mã cơ sở", "mã trường", "địa chỉ", "số điện thoại",
    "điện thoại", "email", "website", "trang thông tin", "đường link",
    "họ và tên", "quy mô đào tạo"
)

IDENTITY_COLUMN_KEYWORDS = (
    "mã ngành",
    "mã xét tuyển",
    "tên ngành",
    "ngành đào tạo",
    "mã chương trình",
    "tên chương trình",
    "chương trình đào tạo",
)

GROUP_COLUMN_KEYWORDS = (
    "môn thi HSG",
    "môn xét tuyển",
    "tổ hợp môn",
    "tổ hợp xét tuyển",
    "phương thức xét tuyển",
    "phương thức tuyển sinh",
    "nhóm ngành",
    "nhóm xét tuyển",
    "đối tượng xét tuyển",
    "khu vực tuyển sinh",
    "điều kiện xét tuyển",
    "tiêu chí xét tuyển",
    "hình thức xét tuyển",
    "lĩnh vực thi khoa học kỹ thuật"
)

def get_header_indices(
    metadata: list[dict[str, Any]],
    rows: list[list[str]]
) -> list[int]:
    """Get all rows marked as table headers."""

    indices = [
        idx
        for idx, meta in enumerate(metadata)
        if meta.get("is_header", False)
        and idx < len(rows)
    ]

    return indices or ([0] if rows else [])

def get_identity_columns(
    rows: list[list[str]],
    metadata: list[dict[str, Any]],
) -> set[int]:
    """
    Detect columns that contain identity information
    based on all header levels.
    """

    header_indices = get_header_indices(
        metadata,
        rows
    )

    if not header_indices:
        return set()

    max_cols = max(len(row) for row in rows)

    labels = []

    for col_idx in range(max_cols):

        parts = []

        for row_idx in header_indices:

            row = rows[row_idx]

            if col_idx < len(row):
                value = str(row[col_idx] or "").strip()

                if value:
                    parts.append(value)

        labels.append(
            normalize_text_for_comparison(
                " ".join(parts)
            )
        )

    identity_columns = set()

    for col_idx, label in enumerate(labels):

        if any(
            normalize_text_for_comparison(keyword)
            in label
            for keyword in IDENTITY_COLUMN_KEYWORDS
        ):
            identity_columns.add(col_idx)

    return identity_columns

def get_group_columns(
    rows: list[list[str]],
    metadata: list[dict[str, Any]],
) -> set[int]:
    """
    Detect columns containing group-level information.

    Example:
        Header: TT | Môn thi HSG | Các ngành xét tuyển | Mã xét tuyển

    Result:
        {1}
    """

    header_indices = get_header_indices(metadata, rows)

    if not header_indices:
        return set()

    max_cols = max(len(row) for row in rows)

    group_columns = set()

    for col_idx in range(max_cols):

        header_parts = []

        for row_idx in header_indices:

            if col_idx >= len(rows[row_idx]):
                continue

            value = str(
                rows[row_idx][col_idx] or ""
            ).strip()

            if value:
                header_parts.append(value)

        label = normalize_text_for_comparison(
            " ".join(header_parts)
        )

        if not label:
            continue

        if any(
            normalize_text_for_comparison(keyword) in label
            for keyword in GROUP_COLUMN_KEYWORDS
        ):
            group_columns.add(col_idx)

    return group_columns

def forward_fill_identity_columns(
    table: dict[str, Any],
    configured_columns: set[int] | None = None,
) -> dict[str, Any]:
    """
    Chỉ forward-fill các cột định danh đã được xác định từ header.

    Hỗ trợ:
    - Bảng có STT.
    - Bảng không có STT.
    - Header nhiều tầng.
    - Các dòng có ô định danh bị trống do gộp dọc.

    Không forward-fill các cột chỉ tiêu, điểm, học phí,
    số lượng, tổ hợp hoặc các giá trị số liệu.
    """

    content = table.get("content", {})

    rows = [
        list(row)
        for row in get_table_rows(table)
    ]

    metadata = [
        dict(meta)
        for meta in content.get("row_metadata", [])
    ]

    if not rows:
        return table

    max_cols = max(len(row) for row in rows)

    rows = [
        row + [""] * (max_cols - len(row))
        for row in rows
    ]

    while len(metadata) < len(rows):
        idx = len(metadata)

        metadata.append({
            "row_index": idx,
            "is_header": idx == 0,
            "source_pages": [],
            "is_cross_page_spliced": False,
        })

    identity_columns = (
        configured_columns
        if configured_columns is not None
        else get_identity_columns(rows, metadata)
    )

    if not identity_columns:
        return table

    header_indices = set(
        get_header_indices(metadata, rows)
    )

    # Không được xử lý các cột nằm ngoài bảng.
    identity_columns = {
        col
        for col in identity_columns
        if 0 <= col < max_cols
    }

    if not identity_columns:
        return table

    carry_values: dict[int, str] = {}

    has_stt = is_stt_header(rows[0])

    for row_idx, row in enumerate(rows):

        if row_idx in header_indices:
            continue

        if any(
            meta.get("is_header", False)
            for meta in [metadata[row_idx]]
        ):
            continue

        stt = str(row[0] or "").strip()

        # Bảng có STT: mỗi STT mới bắt đầu một nhóm mới.
        if has_stt and is_stt_number(stt):

            carry_values = {}

            for col_idx in identity_columns:
                value = str(row[col_idx] or "").strip()

                if value:
                    carry_values[col_idx] = value

            continue

        # Kiểm tra xem dòng hiện tại có identity mới không.
        current_identity_values = {
            col_idx: str(row[col_idx] or "").strip()
            for col_idx in identity_columns
            if str(row[col_idx] or "").strip()
        }

        has_new_identity = any(
            col_idx not in carry_values
            or normalize_text_for_comparison(value)
            != normalize_text_for_comparison(
                carry_values[col_idx]
            )
            for col_idx, value in current_identity_values.items()
        )

        if has_new_identity:
            # Không kế thừa identity cũ sang record mới.
            carry_values = current_identity_values.copy()
            continue

        # Chỉ xem xét các dòng có dữ liệu thực sự.
        has_other_data = any(
            str(value or "").strip()
            for col_idx, value in enumerate(row)
            if col_idx not in identity_columns
        )

        if not has_other_data:
            continue

        # Điền các cột định danh đang trống.
        for col_idx in identity_columns:

            current_value = str(
                row[col_idx] or ""
            ).strip()

            if current_value:
                carry_values[col_idx] = current_value
                continue

            previous_value = carry_values.get(col_idx)

            if previous_value:
                row[col_idx] = previous_value

    content["rows_normalized"] = rows
    content["row_metadata"] = metadata
    content["row_count_normalized"] = len(rows)
    content["column_counts"] = [
        len(row)
        for row in rows
    ]

    table["content"] = content

    return table

def forward_fill_group_columns(
    table: dict[str, Any],
    configured_columns: set[int] | None = None,
) -> dict[str, Any]:
    """
    Forward-fill các cột phân nhóm khi có dấu hiệu
    dữ liệu bị gộp dọc.

    Quy tắc:
    - Chỉ xử lý cột được nhận diện từ header.
    - STT mới KHÔNG làm reset group value.
    - Giá trị group mới sẽ thay thế group value cũ.
    - Chỉ điền khi dòng có dữ liệu ở các cột khác.
    - Không xử lý cột metric.
    """

    content = table.get("content", {})

    rows = [
        list(row)
        for row in get_table_rows(table)
    ]

    metadata = [
        dict(meta)
        for meta in content.get("row_metadata", [])
    ]

    if not rows:
        return table

    max_cols = max(len(row) for row in rows)

    rows = [
        row + [""] * (max_cols - len(row))
        for row in rows
    ]

    while len(metadata) < len(rows):

        idx = len(metadata)

        metadata.append({
            "row_index": idx,
            "is_header": idx == 0,
            "source_pages": [],
            "is_cross_page_spliced": False,
            "is_wrapped_continuation": False,
        })

    group_columns = (
        configured_columns
        if configured_columns is not None
        else get_group_columns(rows, metadata)
    )

    group_columns = {
        col
        for col in group_columns
        if 0 <= col < max_cols
    }

    if not group_columns:
        return table

    header_indices = set(
        get_header_indices(metadata, rows)
    )

    # Lưu giá trị hiện tại của từng cột group.
    carry_values: dict[int, str] = {}

    filled_cells = []

    for row_idx, row in enumerate(rows):

        meta = metadata[row_idx]

        # Không xử lý header.
        if (
            row_idx in header_indices
            or meta.get("is_header", False)
        ):
            continue

        # Không xử lý dòng hoàn toàn rỗng.
        if not any(
            str(cell or "").strip()
            for cell in row
        ):
            continue

        # Kiểm tra xem dòng có chứa dữ liệu ở các cột khác
        # hay không.
        has_other_data = any(
            str(value or "").strip()
            for col_idx, value in enumerate(row)
            if col_idx not in group_columns
        )

        if not has_other_data:
            continue

        for col_idx in group_columns:

            current_value = str(
                row[col_idx] or ""
            ).strip()

            # Có group value mới:
            # cập nhật giá trị hiện tại và không fill.
            if current_value:

                carry_values[col_idx] = current_value

                continue

            # Ô trống:
            # kế thừa group value gần nhất.
            previous_value = carry_values.get(
                col_idx
            )

            if previous_value:

                row[col_idx] = previous_value

                filled_cells.append({
                    "row_index": row_idx,
                    "column_index": col_idx,
                    "value": previous_value,
                    "source": "previous_group_value",
                })

    content["rows_normalized"] = rows
    content["row_metadata"] = metadata
    content["row_count_normalized"] = len(rows)
    content["column_counts"] = [
        len(row)
        for row in rows
    ]

    content["group_fill_log"] = filled_cells

    table["content"] = content

    return table

def parse_section_heading(text: str) -> str | None:
    """Identifying hierarchical(phân cấp) headings in admissions documentation (I., II., 1., 2.1...)."""
    cleaned = clean_text(text)
    if not cleaned or len(cleaned) < 4:
        return None

    # Bỏ qua nếu toàn bộ chỉ là các con số phân cách (ví dụ số cột bị lọt ra)
    if re.match(r"^[0-9\s\.\,]+$", cleaned):
        return None

    # 1. Cấp La Mã (I., II., ...)
    roman_match = ROMAN_HEADING_PATTERN.match(cleaned)
    if roman_match:
        roman_num, roman_title = roman_match.groups()
        return f"{roman_num.upper()}. {roman_title.strip()}"

    # 2. Cấp mục con đa cấp (2.1., 2.2., 10.1...)
    multi_match = MULTI_LEVEL_NUMERIC_PATTERN.match(cleaned)
    if multi_match:
        prefix, title = multi_match.groups()
        title_clean = title.strip()
        if len(title_clean) >= 3:
            return f"{prefix}. {title_clean}"

    # 3. Cấp số đơn (1., 2., 10...)
    single_match = SINGLE_LEVEL_NUMERIC_PATTERN.match(cleaned)
    if single_match:
        num, title = single_match.groups()
        title_clean = title.strip()
        lower_title = title_clean.lower()
        if any(lower_title.startswith(p) for p in NON_HEADING_FIELD_PREFIXES):
            return None
        if "http" in lower_title or "https" in lower_title:
            return None
        if len(title_clean) >= 3 and any(char.isalpha() for char in title_clean):
            return f"{num}. {title_clean}"

    return None

def should_merge_heading_line(
    heading_text: str,
    next_text: str,
) -> bool:
    """
    Determine whether next_text is a continuation
    of a previously detected heading.
    """

    previous = heading_text.strip()
    following = next_text.strip()

    if not previous or not following:
        return False

    # Do not merge another independently numbered heading.
    if parse_section_heading(following):
        return False

    # Heading likely continues after these characters.
    if re.search(r"[,;:–—\-…(]$", previous):
        return True

    # A lowercase continuation is a strong signal.
    if following[0].islower():
        return True

    # An uppercase next line can continue an uppercase heading.
    previous_letters = [
        c for c in previous if c.isalpha()
    ]

    following_letters = [
        c for c in following if c.isalpha()
    ]

    if previous_letters and following_letters:

        previous_upper_ratio = (
            sum(c.isupper() for c in previous_letters)
            / len(previous_letters)
        )

        following_upper_ratio = (
            sum(c.isupper() for c in following_letters)
            / len(following_letters)
        )

        if (
            previous_upper_ratio >= 0.7
            and following_upper_ratio >= 0.7
            and len(following) <= 100
        ):
            return True

    return False

def merge_multiline_heading_blocks(
    blocks: list[dict[str, Any]],
    max_vertical_gap: float = 12.0,
) -> list[dict[str, Any]]:
    """
    Merge adjacent text lines belonging to one heading.
    Only merge within the same page.
    """

    result = []
    i = 0

    while i < len(blocks):

        current = blocks[i]

        if current.get("type") != "text":
            result.append(current)
            i += 1
            continue

        current_text = str(
            current.get("content", "")
        ).strip()

        # Only start from a recognizable heading.
        if not parse_section_heading(current_text):
            result.append(current)
            i += 1
            continue

        merged = dict(current)
        merged_text = current_text

        j = i + 1

        while j < len(blocks):

            next_block = blocks[j]

            if next_block.get("type") != "text":
                break

            if (
                next_block.get("page")
                != current.get("page")
            ):
                break

            next_text = str(
                next_block.get("content", "")
            ).strip()

            if not next_text:
                break

            gap = (
                next_block.get("top", 0)
                - merged.get("bottom", 0)
            )

            if gap < 0 or gap > max_vertical_gap:
                break

            if not should_merge_heading_line(
                merged_text,
                next_text,
            ):
                break

            merged_text += " " + next_text

            merged["bottom"] = next_block.get(
                "bottom",
                merged.get("bottom")
            )

            j += 1

        merged["content"] = clean_text(
            merged_text
        )

        # Re-check the completed heading.
        if parse_section_heading(merged["content"]):
            result.append(merged)

            # Skip all merged lines.
            i = j
        else:
            result.append(current)
            i += 1

    return result

def assign_section_numbers(
    blocks: list[dict[str, Any]], 
    initial_section: str = "Thông tin chung"
) -> list[dict[str, Any]]:
    """Asign section folow by block, maintain section through the pages."""
    current_section = initial_section

    for block in blocks:
        if block.get("type") == "text":
            heading = parse_section_heading(block.get("content", ""))
            if heading:
                current_section = heading
                block["type"] = "heading"  # Mark this is heading

        block["section"] = current_section

    return blocks

def _is_stt_cell_confirmed_merged(
    meta: dict[str, Any],
    cell_coverage: dict[str, Any],
    merged_cells: list[dict[str, Any]],
) -> bool:
    """
    Verify using source_row_indices and col-0 coverage that an empty STT cell
    belongs to a confirmed merged STT cell (never infer from other columns).
    """
    source_indices = meta.get("source_row_indices")
    if not isinstance(source_indices, list) or not source_indices:
        return False

    valid_source_indices = [idx for idx in source_indices if isinstance(idx, int)]
    if not valid_source_indices:
        return False

    stt_merge_ids = {
        m.get("cell_id")
        for m in merged_cells
        if isinstance(m, dict) and m.get("column_index") == 0 and m.get("cell_id")
    }

    for src_idx in valid_source_indices:
        covering_ids = cell_coverage.get(f"{src_idx}_0")
        if not covering_ids:
            continue
        if stt_merge_ids:
            if any(cid in stt_merge_ids for cid in covering_ids):
                return True
        else:
            return True

    return False


def validate_table_structure(
    table: dict[str, Any],
) -> list[str]:

    errors = []

    content = table.get("content", {})

    rows = content.get("rows_normalized", [])
    metadata = content.get("row_metadata", [])
    cell_coverage = content.get("cell_coverage", {})
    merged_cells = content.get("merged_cells", [])

    table_id = table.get("table_id", "unknown")

    if len(rows) != len(metadata):
        errors.append(
            f"{table_id}: row/metadata count mismatch"
        )

    if not rows:
        return errors

    # Check row types BEFORE calling len(row).
    invalid_row_indices = set()
    for idx, row in enumerate(rows):
        if not isinstance(row, list):
            errors.append(
                f"{table_id}: invalid row type at {idx}"
            )
            invalid_row_indices.add(idx)

    valid_rows = [
        row for idx, row in enumerate(rows)
        if idx not in invalid_row_indices
    ]
    if not valid_rows:
        return errors

    max_cols = max(len(row) for row in valid_rows)

    for idx, row in enumerate(rows):
        if idx in invalid_row_indices:
            continue
        if len(row) != max_cols:
            errors.append(
                f"{table_id}: inconsistent columns at row {idx}"
            )

    # Kiểm tra metadata source_pages.
    for idx, meta in enumerate(metadata):
        if not isinstance(meta, dict):
            errors.append(
                f"{table_id}: invalid metadata at row {idx}"
            )
            continue

        pages = meta.get("source_pages", [])

        if not isinstance(pages, list):
            errors.append(
                f"{table_id}: invalid source_pages at row {idx}"
            )

        elif not pages:
            errors.append(
                f"{table_id}: missing source_pages at row {idx}"
            )

    # Phát hiện các dòng dữ liệu bất thường trong bảng có cột STT.
    if 0 not in invalid_row_indices and is_stt_header(rows[0]):

        for idx, row in enumerate(rows[1:], start=1):
            if idx in invalid_row_indices or not row:
                continue

            meta = metadata[idx] if idx < len(metadata) and isinstance(metadata[idx], dict) else {}
            if meta.get("is_header", False):
                continue

            has_any_content = any(str(cell or "").strip() for cell in row)
            if not has_any_content:
                errors.append(
                    f"{table_id}: empty row {idx} requires manual review"
                )
                continue

            stt = str(row[0] or "").strip()

            if stt and not is_stt_number(stt):
                continue

            if not stt:
                is_wrapped = bool(meta.get("is_wrapped_continuation", False))
                is_merged_stt = _is_stt_cell_confirmed_merged(
                    meta,
                    cell_coverage if isinstance(cell_coverage, dict) else {},
                    merged_cells if isinstance(merged_cells, list) else [],
                )
                if not is_wrapped and not is_merged_stt:
                    errors.append(
                        f"{table_id}: empty STT row {idx} "
                        "requires manual review"
                    )

    return errors

# PIPELINE ORCHESTRATOR


logger = logging.getLogger(__name__)


def _apply_document_level_table_analysis(
    final_blocks: list[dict[str, Any]],
) -> None:
    """
    Run P4.5 -> P4.6.1 -> P4.6.2b -> P4.7a across extracted table blocks in place.
    """
    table_blocks = [
        block for block in final_blocks
        if isinstance(block, dict) and block.get("type") == "table"
    ]
    if not table_blocks:
        return

    # P4.5: Logical table chain detection across the document's tables.
    chain_analyzer = LogicalTableChainAnalyzer()
    chain_analysis = chain_analyzer.analyze(table_blocks)
    logical_table_groups = chain_analysis.get("logical_table_groups", [])

    # P4.6.1: Header inheritance within confirmed logical table groups.
    inheritance_analyzer = HeaderInheritanceAnalyzer()
    inheritance_analyzer.analyze(table_blocks, logical_table_groups)

    # P4.6.2b: Reanalyze row roles only for tables with inherited headers.
    structure_analyzer = TableStructureAnalyzer()
    for table_block in table_blocks:
        content = table_block.get("content")
        if not isinstance(content, dict):
            continue
        header_provenance = content.get("header_provenance")
        if (
            isinstance(header_provenance, dict)
            and header_provenance.get("status") == "inherited"
        ):
            structure_analyzer.reanalyze_rows_with_effective_schema(
                table_block
            )

    # P4.7a: Group context inheritance per table after schema and row roles stabilize.
    group_context_analyzer = GroupContextAnalyzer()
    for table_block in table_blocks:
        content = table_block.get("content")
        if not isinstance(content, dict):
            continue
        try:
            group_context_analyzer.analyze(table_block)
        except Exception:
            logger.exception(
                "GroupContextAnalyzer failed for table_id=%s chain_id=%s",
                table_block.get("table_id"),
                table_block.get("chain_id"),
            )

    # P4.9b: Parent entity context inheritance for continuation rows.
    entity_context_analyzer = EntityContextAnalyzer()
    for table_block in table_blocks:
        content = table_block.get("content")
        if not isinstance(content, dict):
            continue
        try:
            entity_context_analyzer.analyze(table_block)
        except Exception:
            logger.exception(
                "EntityContextAnalyzer failed for table_id=%s chain_id=%s",
                table_block.get("table_id"),
                table_block.get("chain_id"),
            )


def extract_text_from_pdf(
    file_path: str | Path
) -> dict[str, Any]:
    """
    Extract PDF into structured blocks.

    Pipeline:
        1. Extract raw tables.
        2. Extract text outside raw tables.
        3. Merge multiline headings.
        4. Assign sections.
        5. Resolve raw multipage tables.
        6. Classify tables after stitching.
        7. Merge wrapped rows.
        8. Forward-fill identity columns.
    """

    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"File not found: {pdf_path}"
        )

    all_blocks: list[dict[str, Any]] = []

    current_section = "Thông tin chung"

    detector = MergedCellDetector()
    table_pipeline = TableProcessingPipeline()

    with pdfplumber.open(pdf_path) as pdf:

        total_pages = len(pdf.pages)

        for page_index, page in enumerate(pdf.pages):

            page_number = page_index + 1
            page_height = float(page.height)

            # 1. Extract all raw tables.
            raw_tables = extract_table_blocks(
                page,
                page_number
            )

            # 2. Extract words outside ALL raw tables.
            words = page.extract_words() or []

            words.sort(
                key=lambda w: (
                    w["top"],
                    w["x0"]
                )
            )

            outside_words = [
                word
                for word in words
                if not is_word_inside_tables(
                    word,
                    raw_tables
                )
            ]

            # 3. Group words into text lines.
            lines: list[list[dict[str, Any]]] = []

            for word in outside_words:

                if not lines:
                    lines.append([word])
                    continue

                last_line = lines[-1]

                avg_top = sum(
                    item["top"]
                    for item in last_line
                ) / len(last_line)

                if abs(word["top"] - avg_top) <= 3.0:
                    last_line.append(word)
                else:
                    lines.append([word])

            text_blocks = []

            for line in lines:

                line.sort(
                    key=lambda w: w["x0"]
                )

                line_text = clean_text(
                    " ".join(
                        word["text"]
                        for word in line
                    )
                )

                if not line_text:
                    continue

                text_blocks.append({
                    "type": "text",
                    "page": page_number,
                    "top": float(
                        min(w["top"] for w in line)
                    ),
                    "bottom": float(
                        max(w["bottom"] for w in line)
                    ),
                    "page_height": page_height,
                    "content": line_text,
                    "section": None,
                })

            # 4. Combine raw text and raw tables.
            page_blocks = (
                text_blocks + raw_tables
            )

            for block in page_blocks:
                block["page"] = page_number
                block["page_height"] = page_height

            page_blocks.sort(
                key=lambda block: block.get("top", 0)
            )

            # 5. Merge multiline headings before section assignment.
            page_blocks = merge_multiline_heading_blocks(
                page_blocks
            )

            # 6. Assign sections.
            page_blocks = assign_section_numbers(
                page_blocks,
                initial_section=current_section
            )

            if page_blocks:
                current_section = (
                    page_blocks[-1].get("section")
                    or current_section
                )

            all_blocks.extend(page_blocks)

     # 7. Nối bảng qua nhiều trang trước khi phân loại.
    all_blocks = resolve_multipage_tables(all_blocks)

    final_blocks = []

    # 8. Phân loại từng bảng.
    for block in all_blocks:

        if block.get("type") != "table":
            final_blocks.append(block)
            continue

        real_tables, converted_texts = classify_table_blocks(
            [block]
        )

        if not real_tables:
            final_blocks.extend(converted_texts)
            continue

        table = real_tables[0]

        content = table.get("content", {})

        rows = (
            content.get("rows_raw_stitched")
            or content.get("rows_normalized")
            or []
        )
        metadata = content.get("row_metadata", [])
        content["rows_before_wrapped_merge"] = [
            row.copy() for row in rows
        ]

        content["metadata_before_wrapped_merge"] = [
            dict(meta) for meta in metadata
        ]

        content["geometry_before_wrapped_merge"] = [
            row.copy()
            for row in (
                content.get("cell_geometry_raw")
                or content.get("cell_geometry")
                or []
            )
        ]

        # 1. Detect merged cells trên geometry raw.
        table = detector.analyze(table)

        # 2-5. Resolve merged cells -> Merge wrapped rows -> Analyze headers -> Normalize table.
        def wrapped_merger(_tbl, current_rows, current_metadata):
            return merge_wrapped_rows_with_metadata(
                current_rows,
                current_metadata,
            )

        table = table_pipeline.process(
            table,
            wrapped_row_merger=wrapped_merger,
        )

        content = table.get("content", {})
        source_geometry = (
            content.get("cell_geometry_raw")
            or content.get("cell_geometry")
            or []
        )
        content["normalized_row_geometry"] = (
            build_normalized_geometry(
                content.get("row_metadata", []),
                source_geometry,
                content.get("rows_normalized", []),
            )
        )
        table["content"] = content

        final_blocks.append(table)

    # 12. Sắp xếp lại theo thứ tự tài liệu.
    final_blocks.sort(
        key=lambda block: (
            block.get("page", 0),
            block.get("top", 0),
        )
    )

    # 13. P4.5 + P4.6.1 + P4.6.2b: Document-level table analysis.
    _apply_document_level_table_analysis(final_blocks)

    return {
        "source_file": pdf_path.name,
        "total_pages": total_pages,
        "blocks": final_blocks,
    }

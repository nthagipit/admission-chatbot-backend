from __future__ import annotations

import json
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

_XLSX_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_T_TAG = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"

_REQUIRED_COLUMNS = (
    "question_id",
    "category",
    "question",
    "expected_answer",
    "answerability",
    "source_document",
    "source_pages",
    "expected_keywords",
    "expected_chunk_ids",
    "notes",
)


def parse_source_pages(raw_pages: str) -> list[int]:
    """
    Parse chuỗi source_pages (hỗ trợ en-dash '–', em-dash '—', hyphen '-', dấu phẩy ',')
    thành danh sách số trang nguyên dương duy nhất, giữ nguyên phạm vi gốc (không tự thu hẹp).
    """
    if not isinstance(raw_pages, str) or not raw_pages.strip():
        return []

    pages: list[int] = []
    seen: set[int] = set()

    for segment in raw_pages.split(","):
        token = segment.strip()
        if not token:
            continue

        range_match = re.fullmatch(r"(\d+)\s*[–—-]\s*(\d+)", token)
        if range_match:
            start = int(range_match.group(1))
            end = int(range_match.group(2))
            if start < 1 or end < start:
                raise ValueError(f"Invalid page range {token!r} in source_pages {raw_pages!r}.")
            for p in range(start, end + 1):
                if p not in seen:
                    seen.add(p)
                    pages.append(p)
            continue

        single_match = re.fullmatch(r"\d+", token)
        if single_match:
            page = int(token)
            if page < 1:
                raise ValueError(f"Invalid page number {token!r} in source_pages {raw_pages!r}.")
            if page not in seen:
                seen.add(page)
                pages.append(page)
            continue

        raise ValueError(f"Unsupported page token {token!r} in source_pages {raw_pages!r}.")

    return pages


def parse_expected_keywords(raw_keywords: str) -> list[str]:
    """Tách chuỗi expected_keywords phân tách bởi ';' thành list sạch (giữ thứ tự)."""
    if not isinstance(raw_keywords, str) or not raw_keywords.strip():
        return []
    return [part.strip() for part in raw_keywords.split(";") if part.strip()]


def _read_xlsx_sheet_rows(xlsx_path: Path, sheet_name: str) -> list[dict[str, str]]:
    """Đọc một sheet từ file .xlsx bằng thư viện chuẩn Python (read-only)."""
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall("m:si", _XLSX_NS):
                shared_strings.append("".join(t.text or "" for t in si.iter(_T_TAG)))

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels_root}

        target_path: str | None = None
        for sheet in wb_root.findall(".//m:sheet", _XLSX_NS):
            if sheet.attrib.get("name") == sheet_name:
                rid = sheet.attrib[
                    "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
                ]
                raw_target = rel_map[rid].lstrip("/")
                target_path = raw_target if raw_target.startswith("xl/") else f"xl/{raw_target}"
                break

        if target_path is None:
            raise ValueError(f"Sheet {sheet_name!r} not found in {xlsx_path}.")

        sheet_root = ET.fromstring(zf.read(target_path))
        raw_rows: list[dict[str, str]] = []
        for row in sheet_root.findall(".//m:sheetData/m:row", _XLSX_NS):
            row_cells: dict[str, str] = {}
            for cell in row.findall("m:c", _XLSX_NS):
                col_ref = "".join(ch for ch in cell.attrib["r"] if ch.isalpha())
                cell_type = cell.attrib.get("t")
                v_elem = cell.find("m:v", _XLSX_NS)
                if cell_type == "s" and v_elem is not None and v_elem.text is not None:
                    val = shared_strings[int(v_elem.text)]
                elif cell_type == "inlineStr":
                    val = "".join(t.text or "" for t in cell.iter(_T_TAG))
                else:
                    val = v_elem.text if v_elem is not None and v_elem.text is not None else ""
                row_cells[col_ref] = val.strip()
            if any(row_cells.values()):
                raw_rows.append(row_cells)

    if not raw_rows:
        return []

    header_row = raw_rows[0]
    col_to_header = {col: name for col, name in header_row.items() if name}
    records: list[dict[str, str]] = []
    for data_row in raw_rows[1:]:
        record = {header: data_row.get(col, "") for col, header in col_to_header.items()}
        records.append(record)
    return records


def convert_ground_truth_xlsx_to_v2_dataset(
    xlsx_path: str | Path,
    *,
    sheet_name: str = "GroundTruth_100",
) -> dict[str, Any]:
    """
    Chuyển đổi Ground Truth Excel gốc (READ-ONLY) sang cấu trúc dataset V2.
    - Giữ nguyên toàn bộ trường gốc.
    - Parse source_pages thành source_pages_parsed (list[int]), không tự thu hẹp dải trang.
    - Không tự điền expected_chunk_ids (đặt None để tránh nhầm với chunk_id thật).
    """
    source_path = Path(xlsx_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Ground truth file not found: {source_path}")

    rows = _read_xlsx_sheet_rows(source_path, sheet_name)
    if not rows:
        raise ValueError(f"Sheet {sheet_name!r} has no data rows.")

    missing_cols = [col for col in _REQUIRED_COLUMNS if col not in rows[0]]
    if missing_cols:
        raise ValueError(f"Missing required columns in {sheet_name!r}: {missing_cols}")

    items: list[dict[str, Any]] = []
    category_counts: dict[str, int] = {}
    answerability_counts: dict[str, int] = {}

    for row in rows:
        category = row["category"]
        answerability = row["answerability"]
        category_counts[category] = category_counts.get(category, 0) + 1
        answerability_counts[answerability] = answerability_counts.get(answerability, 0) + 1

        items.append(
            {
                "question_id": row["question_id"],
                "category": category,
                "question": row["question"],
                "expected_answer": row["expected_answer"],
                "answerability": answerability,
                "source_document": row["source_document"],
                "source_pages": row["source_pages"],
                "source_pages_parsed": parse_source_pages(row["source_pages"]),
                "expected_keywords": row["expected_keywords"],
                "expected_keywords_parsed": parse_expected_keywords(row["expected_keywords"]),
                "expected_chunk_ids": None,
                "notes": row["notes"],
            }
        )

    return {
        "schema_version": "v2.eval.dataset.1",
        "source_file": source_path.name,
        "source_sheet": sheet_name,
        "total_questions": len(items),
        "category_distribution": category_counts,
        "answerability_distribution": answerability_counts,
        "questions": items,
    }


def export_v2_dataset_json(
    xlsx_path: str | Path,
    output_path: str | Path,
    *,
    sheet_name: str = "GroundTruth_100",
) -> Path:
    """Chuyển đổi và ghi dataset V2 ra file JSON UTF-8."""
    dataset = convert_ground_truth_xlsx_to_v2_dataset(xlsx_path, sheet_name=sheet_name)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return out

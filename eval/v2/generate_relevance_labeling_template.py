from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
from typing import Any

DEFAULT_DATASET_PATH = Path("eval/v2/dataset_v2.json")
DEFAULT_RAW_RETRIEVAL_PATH = Path("eval/v2/runs/baseline_20261206_171504_raw_retrievals.json")
DEFAULT_JSON_OUTPUT_PATH = Path("eval/v2/relevance_labels_template.json")
DEFAULT_MD_OUTPUT_PATH = Path("eval/v2/relevance_labeling_view.md")
SCHEMA_VERSION = "v2.eval.relevance_labels.1"

CATEGORY_ORDER: tuple[str, ...] = (
    "Học phí",
    "Điểm chuẩn",
    "Mã ngành",
    "Chỉ tiêu",
    "Phương thức xét tuyển",
    "Tổng hợp đa tài liệu",
)


def _atomic_write_utf8(content: str, output_path: Path) -> Path:
    """Ghi file UTF-8 an toàn theo kiểu atomic (.tmp -> os.replace)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=str(output_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        os.replace(tmp_path, output_path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return output_path


def _has_human_entered_labels(json_path: Path) -> bool:
    """
    Kiểm tra xem file JSON đích đã chứa bất kỳ nhãn nào do con người nhập hay chưa.
    Nếu file không parse được JSON hợp lệ, trả True để bảo vệ an toàn không tự ghi đè.
    """
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return True

    if not isinstance(data, dict):
        return True

    labels = data.get("labels")
    if not isinstance(labels, list):
        return True

    for item in labels:
        if not isinstance(item, dict):
            return True
        if item.get("labeling_status") not in (None, "pending"):
            return True
        if item.get("evidence_availability") is not None:
            return True
        if item.get("evidence_groups"):
            return True
        if item.get("reviewed_by") is not None:
            return True
        if isinstance(item.get("notes"), str) and item["notes"].strip():
            return True
        for cl in item.get("chunk_labels", []):
            if not isinstance(cl, dict):
                return True
            if cl.get("relevance") is not None:
                return True
            if cl.get("evidence_group_id") is not None:
                return True
            if isinstance(cl.get("reason"), str) and cl["reason"].strip():
                return True

    return False


def validate_and_align_inputs(
    dataset_data: dict[str, Any],
    raw_retrieval_data: dict[str, Any],
    *,
    expected_question_count: int = 100,
    expected_chunks_per_question: int = 10,
) -> tuple[str, str, list[tuple[dict[str, Any], dict[str, Any]]]]:
    """
    Validate đầy đủ dataset JSON và raw retrieval JSON trước khi sinh output.
    Trả về (document_id, raw_run_id, danh sách cặp (dataset_question, raw_result)).
    """
    if not isinstance(dataset_data, dict) or not isinstance(dataset_data.get("questions"), list):
        raise ValueError("dataset_data must be a dict containing a 'questions' list.")
    if not isinstance(raw_retrieval_data, dict) or not isinstance(raw_retrieval_data.get("results"), list):
        raise ValueError("raw_retrieval_data must be a dict containing a 'results' list.")

    document_id = raw_retrieval_data.get("document_id")
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("raw_retrieval_data.document_id must be a non-empty string.")

    raw_run_id = raw_retrieval_data.get("run_id")
    if not isinstance(raw_run_id, str) or not raw_run_id.strip():
        raise ValueError("raw_retrieval_data.run_id must be a non-empty string.")

    ds_questions: list[dict[str, Any]] = dataset_data["questions"]
    raw_results: list[dict[str, Any]] = raw_retrieval_data["results"]

    if len(ds_questions) != expected_question_count:
        raise ValueError(
            f"Dataset question count mismatch: expected {expected_question_count}, got {len(ds_questions)}."
        )
    if len(raw_results) != expected_question_count:
        raise ValueError(
            f"Raw retrieval result count mismatch: expected {expected_question_count}, got {len(raw_results)}."
        )

    # Validate unique question_id trong dataset
    ds_ids: set[str] = set()
    for idx, q in enumerate(ds_questions):
        qid = q.get("question_id") if isinstance(q, dict) else None
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"Dataset question at index {idx} has missing/empty question_id.")
        if qid in ds_ids:
            raise ValueError(f"Duplicate question_id in dataset: {qid!r}")
        ds_ids.add(qid)

    # Validate unique question_id trong raw retrieval
    raw_by_id: dict[str, dict[str, Any]] = {}
    for idx, r in enumerate(raw_results):
        qid = r.get("question_id") if isinstance(r, dict) else None
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"Raw retrieval record at index {idx} has missing/empty question_id.")
        if qid in raw_by_id:
            raise ValueError(f"Duplicate question_id in raw retrieval: {qid!r}")
        raw_by_id[qid] = r

    missing_in_raw = sorted(ds_ids - set(raw_by_id.keys()))
    if missing_in_raw:
        raise ValueError(f"Missing question_ids in raw retrieval: {missing_in_raw[:5]}")

    extra_in_raw = sorted(set(raw_by_id.keys()) - ds_ids)
    if extra_in_raw:
        raise ValueError(f"Unexpected question_ids in raw retrieval: {extra_in_raw[:5]}")

    aligned: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for ds_q in ds_questions:
        qid = ds_q["question_id"]
        raw_r = raw_by_id[qid]

        for field in ("question", "category", "answerability"):
            if ds_q.get(field) != raw_r.get(field):
                raise ValueError(
                    f"Field mismatch for {qid} on '{field}': "
                    f"dataset={ds_q.get(field)!r} != raw={raw_r.get(field)!r}."
                )

        if raw_r.get("document_id") != document_id:
            raise ValueError(
                f"Document ID mismatch for {qid}: "
                f"expected {document_id!r}, got {raw_r.get('document_id')!r}."
            )

        chunks = raw_r.get("retrieved_chunks")
        if not isinstance(chunks, list) or len(chunks) != expected_chunks_per_question:
            actual_len = len(chunks) if isinstance(chunks, list) else type(chunks).__name__
            raise ValueError(
                f"Question {qid} must have exactly {expected_chunks_per_question} retrieved chunks, "
                f"got {actual_len}."
            )

        seen_chunk_ids: set[str] = set()
        for expected_rank, chunk in enumerate(chunks, start=1):
            if not isinstance(chunk, dict):
                raise ValueError(f"Question {qid} chunk at rank {expected_rank} must be a dict.")

            cid = chunk.get("chunk_id")
            if not isinstance(cid, str) or not cid.strip():
                raise ValueError(f"Question {qid} chunk at rank {expected_rank} has empty chunk_id.")
            if cid in seen_chunk_ids:
                raise ValueError(f"Duplicate chunk_id in {qid}: {cid!r}")
            seen_chunk_ids.add(cid)

            if chunk.get("rank") != expected_rank:
                raise ValueError(
                    f"Non-sequential rank in {qid}: expected {expected_rank}, got {chunk.get('rank')!r}."
                )

            meta = chunk.get("metadata") or {}
            meta_doc_id = meta.get("document_id")
            if meta_doc_id is not None and meta_doc_id != document_id:
                raise ValueError(
                    f"Chunk metadata document_id mismatch in {qid} ({cid}): "
                    f"expected {document_id!r}, got {meta_doc_id!r}."
                )

        aligned.append((ds_q, raw_r))

    return document_id, raw_run_id, aligned


def build_relevance_labels_template(
    *,
    dataset_path: str | Path,
    document_id: str,
    raw_run_id: str,
    aligned_records: list[tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    """Tạo cấu trúc JSON template gán nhãn (100% pending, relevance=null, không tự gán nhãn)."""
    labels: list[dict[str, Any]] = []

    for ds_q, raw_r in aligned_records:
        chunk_labels: list[dict[str, Any]] = []
        for chunk in raw_r["retrieved_chunks"]:
            chunk_labels.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "chunk_index": chunk["chunk_index"],
                    "rank": chunk["rank"],
                    "page_number": chunk.get("page_number"),
                    "source_pages": list(chunk.get("source_pages") or []),
                    "section": chunk.get("section") or "",
                    "content_type": chunk.get("content_type") or "text",
                    "content": chunk["content"],
                    "relevance": None,
                    "evidence_group_id": None,
                    "reason": "",
                }
            )

        labels.append(
            {
                "question_id": ds_q["question_id"],
                "question": ds_q["question"],
                "category": ds_q["category"],
                "answerability": ds_q["answerability"],
                "expected_answer": ds_q.get("expected_answer", ""),
                "source_pages": ds_q.get("source_pages", ""),
                "labeling_status": "pending",
                "evidence_availability": None,
                "evidence_groups": [],
                "chunk_labels": chunk_labels,
                "notes": "",
                "reviewed_by": None,
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "document_id": document_id,
        "raw_run_id": raw_run_id,
        "dataset_path": str(Path(dataset_path).as_posix()),
        "total_questions": len(labels),
        "labeling_progress": {
            "pending": len(labels),
            "labeled": 0,
            "needs_review": 0,
        },
        "labels": labels,
    }


def _blockquote_verbatim(text: str) -> str:
    """Bọc nội dung chunk nguyên bản trong blockquote Markdown (không cắt ngắn hay viết lại)."""
    lines = text.splitlines()
    if not lines:
        return ">"
    return "\n".join(f"> {line}" if line else ">" for line in lines)


def build_markdown_review_view(
    *,
    document_id: str,
    raw_run_id: str,
    aligned_records: list[tuple[dict[str, Any], dict[str, Any]]],
) -> str:
    """
    Sinh tài liệu Markdown phục vụ review & gán nhãn thủ công.
    - Chia theo 6 category cố định, giữ nguyên thứ tự câu hỏi trong mỗi category.
    - Tuyệt đối KHÔNG hiển thị similarity hay embedding_text.
    - Không tự phân loại relevance hay tự tạo evidence_groups.
    """
    lines: list[str] = [
        "# RAG V2 Retrieval — Manual Relevance Labeling Review View",
        "",
        "> **LƯU Ý QUAN TRỌNG:** Đây là tài liệu **review thủ công** giúp đọc nội dung chunks thuận tiện hơn JSON.",
        "> Điểm similarity và `embedding_text` đã được ẩn hoàn toàn để tránh thiên lệch khi gán nhãn.",
        "> Mọi thay đổi/ghi chú trong file Markdown này **không** tự động cập nhật file JSON; nhãn chính thức cần được lưu trong `eval/v2/relevance_labels_template.json`.",
        "",
        f"- **Document ID (V2):** `{document_id}`",
        f"- **Raw Run ID:** `{raw_run_id}`",
        f"- **Tổng số câu hỏi:** `{len(aligned_records)}`",
        "",
    ]

    # Xác định thứ tự category: ưu tiên 6 category chuẩn, sau đó các category khác (nếu có) theo thứ tự xuất hiện
    grouped: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {
        cat: [] for cat in CATEGORY_ORDER
    }
    extra_categories: list[str] = []
    for ds_q, raw_r in aligned_records:
        cat = ds_q["category"]
        if cat not in grouped:
            grouped[cat] = []
            extra_categories.append(cat)
        grouped[cat].append((ds_q, raw_r))

    ordered_categories = list(CATEGORY_ORDER) + extra_categories

    for cat_idx, category in enumerate(ordered_categories, start=1):
        items = grouped[category]
        if not items:
            continue
        lines.append(f"## {cat_idx}. {category} ({len(items)} câu)")
        lines.append("")

        for ds_q, raw_r in items:
            qid = ds_q["question_id"]
            lines.extend(
                [
                    "---",
                    "",
                    f"### {qid} — [{category}]",
                    "",
                    f"**Question:** {ds_q['question']}",
                    "",
                    f"**Answerability:** {ds_q['answerability']}",
                    "",
                    f"**Expected answer:** {ds_q.get('expected_answer', '')}",
                    "",
                    f"**Source pages:** {ds_q.get('source_pages', '')}",
                    "",
                    "#### Retrieved chunks",
                    "",
                ]
            )

            for chunk in raw_r["retrieved_chunks"]:
                meta = chunk.get("metadata") or {}
                table_id = meta.get("table_id")
                source_pages = chunk.get("source_pages") or []
                pages_str = ", ".join(str(p) for p in source_pages) if source_pages else "N/A"
                page_num = chunk.get("page_number")
                page_str = str(page_num) if page_num is not None else "N/A"

                lines.append(f"**Rank {chunk['rank']} — Chunk ID: `{chunk['chunk_id']}`**")
                lines.append("")
                lines.append(f"- Page: {page_str} (source_pages: [{pages_str}])")
                lines.append(f"- Section: {chunk.get('section') or 'N/A'}")
                lines.append(f"- Type: {chunk.get('content_type') or 'text'}")
                if table_id:
                    lines.append(f"- Table ID: {table_id}")
                lines.append("")
                lines.append("**Content:**")
                lines.append("")
                lines.append(_blockquote_verbatim(chunk["content"]))
                lines.append("")
                lines.append("**Human label:** [Chưa gán nhãn]")
                lines.append("")
                lines.append("**Reason:** [Chưa nhập]")
                lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def generate_relevance_labeling_artifacts(
    *,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    raw_retrieval_path: str | Path = DEFAULT_RAW_RETRIEVAL_PATH,
    json_output_path: str | Path = DEFAULT_JSON_OUTPUT_PATH,
    md_output_path: str | Path = DEFAULT_MD_OUTPUT_PATH,
    expected_question_count: int = 100,
    expected_chunks_per_question: int = 10,
    force: bool = False,
) -> tuple[Path, Path, dict[str, Any]]:
    """
    Validate input, kiểm tra bảo vệ chống ghi đè, và sinh đồng thời:
    1. JSON relevance labeling template
    2. Markdown human review view
    """
    ds_path = Path(dataset_path)
    raw_path = Path(raw_retrieval_path)
    json_out = Path(json_output_path)
    md_out = Path(md_output_path)

    if not ds_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {ds_path}")
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw retrieval file not found: {raw_path}")

    # Bảo vệ chống ghi đè file đã tồn tại / đã có nhãn con người
    existing_targets = [p for p in (json_out, md_out) if p.exists()]
    if existing_targets:
        if not force:
            joined = ", ".join(str(p) for p in existing_targets)
            raise FileExistsError(
                f"Output file(s) already exist: {joined}. "
                "Refusing to overwrite without explicit confirmation (--force)."
            )
        if json_out.exists() and _has_human_entered_labels(json_out):
            raise RuntimeError(
                f"Refusing to overwrite {json_out}: file already contains human-entered relevance labels."
            )

    dataset_data = json.loads(ds_path.read_text(encoding="utf-8"))
    raw_retrieval_data = json.loads(raw_path.read_text(encoding="utf-8"))

    document_id, raw_run_id, aligned = validate_and_align_inputs(
        dataset_data,
        raw_retrieval_data,
        expected_question_count=expected_question_count,
        expected_chunks_per_question=expected_chunks_per_question,
    )

    template_payload = build_relevance_labels_template(
        dataset_path=ds_path,
        document_id=document_id,
        raw_run_id=raw_run_id,
        aligned_records=aligned,
    )
    markdown_text = build_markdown_review_view(
        document_id=document_id,
        raw_run_id=raw_run_id,
        aligned_records=aligned,
    )

    json_text = json.dumps(template_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"

    _atomic_write_utf8(json_text, json_out)
    _atomic_write_utf8(markdown_text, md_out)

    return json_out, md_out, template_payload


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate manual relevance labeling JSON template and Markdown review view for RAG V2."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--raw-retrieval", type=Path, default=DEFAULT_RAW_RETRIEVAL_PATH)
    parser.add_argument("--json-output", type=Path, default=DEFAULT_JSON_OUTPUT_PATH)
    parser.add_argument("--md-output", type=Path, default=DEFAULT_MD_OUTPUT_PATH)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting existing output files ONLY if JSON contains no human-entered labels.",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    json_out, md_out, payload = generate_relevance_labeling_artifacts(
        dataset_path=args.dataset,
        raw_retrieval_path=args.raw_retrieval,
        json_output_path=args.json_output,
        md_output_path=args.md_output,
        force=args.force,
    )
    print(
        f"GENERATED | questions={payload['total_questions']} "
        f"| pending={payload['labeling_progress']['pending']} "
        f"| json={json_out.as_posix()} | md={md_out.as_posix()}"
    )


if __name__ == "__main__":
    main()

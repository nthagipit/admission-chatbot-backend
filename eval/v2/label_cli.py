from __future__ import annotations

import argparse
from collections.abc import Callable
import copy
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

DEFAULT_TEMPLATE_PATH = Path("eval/v2/relevance_labels_template.json")
DEFAULT_OUTPUT_PATH = Path("eval/v2/relevance_labels.json")

VALID_RELEVANCE = frozenset({"relevant", "partially_relevant", "irrelevant"})
VALID_STATUSES = frozenset({"pending", "labeled", "needs_review"})
VALID_AVAILABILITIES = frozenset(
    {
        "evidence_in_document",
        "partial_evidence_in_document",
        "no_evidence_in_document",
    }
)
AVAILABILITY_MENU: tuple[tuple[str, str, str], ...] = (
    ("1", "evidence_in_document", "Tài liệu gốc có đủ bằng chứng để trả lời."),
    ("2", "partial_evidence_in_document", "Tài liệu gốc chỉ có một phần bằng chứng."),
    ("3", "no_evidence_in_document", "Tài liệu gốc không chứa bằng chứng cần thiết."),
)
PREFERRED_CATEGORY_ORDER: tuple[str, ...] = (
    "Học phí",
    "Điểm chuẩn",
    "Mã ngành",
    "Chỉ tiêu",
    "Phương thức xét tuyển",
    "Tổng hợp đa tài liệu",
)


def atomic_write_json(data: dict[str, Any], output_path: Path, *, create_backup: bool = False) -> Path:
    """Ghi UTF-8 JSON an toàn theo cơ chế atomic (.tmp -> os.replace), không escape tiếng Việt."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if create_backup and output_path.exists():
        backup_path = output_path.with_suffix(output_path.suffix + ".bak")
        shutil.copy2(output_path, backup_path)

    serialized = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=str(output_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(serialized)
        os.replace(tmp_path, output_path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return output_path


def validate_labels_payload(data: Any) -> dict[str, Any]:
    """Validate cấu trúc schema thực tế của file relevance labels JSON."""
    if not isinstance(data, dict):
        raise ValueError("Labels JSON root must be a JSON object.")

    for req_key in ("schema_version", "document_id", "raw_run_id", "labels"):
        if req_key not in data:
            raise ValueError(f"Missing required top-level field: {req_key!r}")

    labels = data.get("labels")
    if not isinstance(labels, list) or not labels:
        raise ValueError("'labels' must be a non-empty list.")

    seen_qids: set[str] = set()
    for idx, item in enumerate(labels):
        if not isinstance(item, dict):
            raise ValueError(f"labels[{idx}] must be an object.")
        qid = item.get("question_id")
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"labels[{idx}] missing valid 'question_id'.")
        if qid in seen_qids:
            raise ValueError(f"Duplicate question_id: {qid!r}")
        seen_qids.add(qid)

        for req_q_field in ("question", "category", "answerability", "chunk_labels", "evidence_groups"):
            if req_q_field not in item:
                raise ValueError(f"Question {qid!r} missing field {req_q_field!r}.")

        status = item.get("labeling_status")
        if status not in VALID_STATUSES:
            raise ValueError(f"Question {qid!r} has invalid labeling_status: {status!r}")

        avail = item.get("evidence_availability")
        if avail is not None and avail not in VALID_AVAILABILITIES:
            raise ValueError(f"Question {qid!r} has invalid evidence_availability: {avail!r}")

        chunk_labels = item["chunk_labels"]
        if not isinstance(chunk_labels, list) or len(chunk_labels) != 10:
            raise ValueError(f"Question {qid!r} must have exactly 10 chunk_labels.")

        valid_chunk_ids: set[str] = set()
        for expected_rank, cl in enumerate(chunk_labels, start=1):
            if not isinstance(cl, dict):
                raise ValueError(f"Question {qid!r} chunk_labels[{expected_rank - 1}] must be an object.")
            cid = cl.get("chunk_id")
            if not isinstance(cid, str) or not cid.strip():
                raise ValueError(f"Question {qid!r} rank {expected_rank} missing valid chunk_id.")
            if cid in valid_chunk_ids:
                raise ValueError(f"Question {qid!r} has duplicate chunk_id: {cid!r}")
            valid_chunk_ids.add(cid)

            if cl.get("rank") != expected_rank:
                raise ValueError(
                    f"Question {qid!r} expected rank {expected_rank}, got {cl.get('rank')!r}."
                )
            rel = cl.get("relevance")
            if rel is not None and rel not in VALID_RELEVANCE:
                raise ValueError(f"Question {qid!r} rank {expected_rank} has invalid relevance: {rel!r}")

        evidence_groups = item["evidence_groups"]
        if not isinstance(evidence_groups, list):
            raise ValueError(f"Question {qid!r} 'evidence_groups' must be a list.")
        for g_idx, grp in enumerate(evidence_groups):
            if not isinstance(grp, dict):
                raise ValueError(f"Question {qid!r} evidence_groups[{g_idx}] must be an object.")
            for id_field in ("relevant_chunk_ids", "optional_chunk_ids"):
                cids = grp.get(id_field, [])
                if not isinstance(cids, list):
                    raise ValueError(f"Question {qid!r} evidence_groups[{g_idx}].{id_field} must be a list.")
                for cid in cids:
                    if cid not in valid_chunk_ids:
                        raise ValueError(
                            f"Question {qid!r} evidence_groups[{g_idx}] references unknown chunk_id {cid!r}."
                        )

    return data


def recompute_progress(data: dict[str, Any]) -> dict[str, int]:
    """Tính lại thống kê labeling_progress từ trạng thái thực tế của tất cả câu hỏi."""
    counts = {"pending": 0, "labeled": 0, "needs_review": 0}
    for item in data["labels"]:
        status = item.get("labeling_status", "pending")
        if status in counts:
            counts[status] += 1
    data["labeling_progress"] = counts
    data["total_questions"] = len(data["labels"])
    return counts


def load_or_initialize_working_file(
    *,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """
    Đọc file làm việc (output_path) nếu đã tồn tại; nếu chưa tồn tại thì đọc từ
    template_path (read-only) mà KHÔNG bao giờ ghi đè template_path.
    """
    if output_path.resolve() == template_path.resolve():
        raise ValueError(
            "output_path must be different from template_path so the original template is never overwritten."
        )

    source = output_path if output_path.exists() else template_path
    if not source.exists():
        raise FileNotFoundError(f"Input labels file not found: {source}")

    raw = json.loads(source.read_text(encoding="utf-8"))
    data = validate_labels_payload(raw)
    recompute_progress(data)
    return data


def select_pilot_question_ids(
    data: dict[str, Any],
    *,
    per_category: int = 5,
) -> list[str]:
    """
    Chọn danh sách pilot 30 câu (5 câu mỗi nhóm trong 6 category) hoàn toàn deterministic.
    Nếu đã lưu 'pilot_question_ids' trong file JSON thì tái sử dụng nguyên danh sách đó.
    """
    existing = data.get("pilot_question_ids")
    all_qids = {item["question_id"] for item in data["labels"]}
    if (
        isinstance(existing, list)
        and existing
        and all(isinstance(qid, str) and qid in all_qids for qid in existing)
    ):
        return list(existing)

    by_category: dict[str, list[dict[str, Any]]] = {}
    for item in data["labels"]:
        by_category.setdefault(item["category"], []).append(item)

    ordered_categories = [c for c in PREFERRED_CATEGORY_ORDER if c in by_category]
    for cat in by_category:
        if cat not in ordered_categories:
            ordered_categories.append(cat)

    selected: list[str] = []
    for cat in ordered_categories:
        cat_items = sorted(by_category[cat], key=lambda x: x["question_id"])
        n = len(cat_items)
        if n <= per_category:
            chosen = cat_items
        else:
            # Chọn đều theo vị trí (deterministic, không random) để đại diện toàn nhóm
            indices = [round(i * (n - 1) / (per_category - 1)) for i in range(per_category)]
            chosen = [cat_items[idx] for idx in indices]
        selected.extend(item["question_id"] for item in chosen)

    data["pilot_question_ids"] = selected
    return selected


def parse_rank_tokens(tokens: list[str], *, max_rank: int = 10) -> list[int]:
    """Parse danh sách rank từ lệnh (hỗ trợ '2 5' hoặc '2,5')."""
    if not tokens:
        raise ValueError("Vui lòng nhập ít nhất một rank (1–10).")

    ranks: list[int] = []
    for raw_tok in tokens:
        for part in raw_tok.split(","):
            part = part.strip()
            if not part:
                continue
            if not part.isdigit():
                raise ValueError(f"Rank không hợp lệ: {part!r}. Chỉ chấp nhận số nguyên 1–{max_rank}.")
            rank = int(part)
            if rank < 1 or rank > max_rank:
                raise ValueError(f"Rank {rank} nằm ngoài phạm vi 1–{max_rank}.")
            if rank not in ranks:
                ranks.append(rank)

    if not ranks:
        raise ValueError(f"Vui lòng nhập ít nhất một rank (1–{max_rank}).")
    return ranks


def parse_batch_label_tokens(tokens: list[str], *, max_rank: int = 10) -> list[tuple[str, list[int]]]:
    """
    Hỗ trợ nhập nhiều nhãn trong cùng 1 lệnh, ví dụ:
      r 2 5
      r 2 p 3 i 4 6
    """
    cmd_map = {"r": "relevant", "p": "partially_relevant", "i": "irrelevant"}
    parsed: list[tuple[str, list[int]]] = []
    current_label: str | None = None
    current_tokens: list[str] = []

    for tok in tokens:
        low = tok.lower()
        if low in cmd_map:
            if current_label is not None:
                parsed.append((current_label, parse_rank_tokens(current_tokens, max_rank=max_rank)))
            current_label = cmd_map[low]
            current_tokens = []
        else:
            if current_label is None:
                raise ValueError(f"Lệnh không hợp lệ: {tok!r}.")
            current_tokens.append(tok)

    if current_label is not None:
        parsed.append((current_label, parse_rank_tokens(current_tokens, max_rank=max_rank)))

    return parsed


def format_question_screen(
    item: dict[str, Any],
    *,
    progress_text: str,
) -> str:
    """
    Hiển thị đầy đủ câu hỏi và 10 retrieved chunks.
    Tuyệt đối KHÔNG hiển thị similarity hoặc embedding_text, không cắt ngắn content.
    """
    lines: list[str] = [
        "=" * 60,
        "E1 RELEVANCE LABELING",
        "=" * 60,
        f"Progress: {progress_text}",
        f"Question ID: {item['question_id']} | Status: {item['labeling_status']}",
        f"Category: {item['category']} | Answerability: {item['answerability']}",
        f"Source pages (tham khảo): {item.get('source_pages') or 'N/A'}",
        f"Evidence availability: {item.get('evidence_availability') or '[Chưa chọn]'}",
        "",
        "Question:",
        item["question"],
        "",
        "Expected answer:",
        item.get("expected_answer") or "",
        "",
        "Retrieved chunks (Top 10):",
    ]

    for cl in item["chunk_labels"]:
        pages = cl.get("source_pages") or []
        pages_str = ", ".join(str(p) for p in pages) if pages else "N/A"
        label_str = cl.get("relevance") or "chưa gán"
        grp_str = f" | Group: {cl['evidence_group_id']}" if cl.get("evidence_group_id") else ""
        lines.extend(
            [
                "-" * 60,
                f"[{cl['rank']}] ID: {cl['chunk_id']} | Label: {label_str}{grp_str}",
                f"Page: {cl.get('page_number')} (source_pages: [{pages_str}]) | Type: {cl.get('content_type')} | Section: {cl.get('section') or 'N/A'}",
                "Content:",
                cl["content"],
            ]
        )

    lines.extend(
        [
            "-" * 60,
            "Commands:",
            "  r <ranks>        Gán relevant (vd: r 2 hoặc r 2 5 hoặc r 2 p 3 i 4)",
            "  p <ranks>        Gán partially_relevant",
            "  i <ranks>        Gán irrelevant",
            "  reason <r> <txt> Ghi lý do cho chunk ở rank <r>",
            "  none             Đánh dấu toàn bộ Top 10 là irrelevant (KHÔNG tự đặt no_evidence_in_document)",
            "  availability     Chọn evidence_availability",
            "  group            Quản lý evidence_groups (add/edit/delete/list)",
            "  show             Xem lại trạng thái nhãn hiện tại",
            "  detail <rank>    Xem toàn bộ nội dung chi tiết của 1 chunk (1–10)",
            "  finish           Kiểm tra đủ điều kiện, xác nhận và hoàn tất câu",
            "  skip             Đánh dấu needs_review, lưu và chuyển câu tiếp theo",
            "  quit             Lưu tiến độ hiện tại và thoát",
        ]
    )
    return "\n".join(lines)


def format_current_labels(item: dict[str, Any]) -> str:
    """Hiển thị tóm tắt các nhãn, availability và evidence_groups hiện có của câu hỏi."""
    lines: list[str] = [
        f"--- Trạng thái hiện tại của {item['question_id']} ---",
        f"labeling_status      : {item['labeling_status']}",
        f"evidence_availability: {item.get('evidence_availability') or '[Chưa chọn]'}",
    ]
    unlabeled: list[int] = []
    for cl in item["chunk_labels"]:
        rel = cl.get("relevance")
        if rel is None:
            unlabeled.append(cl["rank"])
        reason_part = f" | reason: {cl['reason']}" if cl.get("reason") else ""
        grp_part = f" | group: {cl['evidence_group_id']}" if cl.get("evidence_group_id") else ""
        lines.append(
            f"  Rank {cl['rank']:2d} ({cl['chunk_id'][:8]}): {rel or '[CHƯA GÁN]'}{grp_part}{reason_part}"
        )

    if unlabeled:
        lines.append(f"Chunks chưa gán nhãn: {unlabeled}")
    else:
        lines.append("Tất cả 10/10 chunks đã được gán nhãn.")

    groups = item.get("evidence_groups", [])
    lines.append(f"Evidence groups ({len(groups)}):")
    for grp in groups:
        lines.append(
            f"  - {grp['evidence_group_id']}: {grp.get('requirement', '')!r} "
            f"| relevant={grp.get('relevant_chunk_ids', [])} "
            f"| optional={grp.get('optional_chunk_ids', [])}"
        )
    return "\n".join(lines)

def format_chunk_detail(item: dict[str, Any], rank: int) -> str:
    """
    Hiển thị đầy đủ thông tin và toàn bộ content (không truncate) của 1 chunk theo rank.
    - Không hiển thị similarity hay embedding_text.
    - Không thay đổi bất kỳ trạng thái nào của item.
    """
    if isinstance(rank, bool) or not isinstance(rank, int) or not 1 <= rank <= 10:
        raise ValueError(f"Rank {rank!r} nằm ngoài phạm vi 1–10.")

    target = next(
        (cl for cl in item.get("chunk_labels", []) if cl.get("rank") == rank),
        None,
    )
    if target is None:
        raise ValueError(f"Không tìm thấy chunk ở rank {rank} cho câu {item.get('question_id', '?')}.")

    source_pages = target.get("source_pages") or []
    source_pages_str = ", ".join(str(p) for p in source_pages) if source_pages else "N/A"
    page_num = target.get("page_number")
    page_str = str(page_num) if page_num is not None else "N/A"

    # Tương thích schema hiện tại (chunk_labels chưa lưu table_id) lẫn trường hợp có table_id/metadata
    meta = target.get("metadata") if isinstance(target.get("metadata"), dict) else {}
    table_id = target.get("table_id") or meta.get("table_id")

    lines: list[str] = [
        "=" * 60,
        f"CHUNK DETAIL - RANK {rank}",
        "=" * 60,
        f"Chunk ID       : {target['chunk_id']}",
        f"Chunk Index    : {target.get('chunk_index')}",
        f"Page           : {page_str}",
        f"Source Pages   : [{source_pages_str}]",
        f"Section        : {target.get('section') or 'N/A'}",
        f"Content Type   : {target.get('content_type') or 'text'}",
    ]
    if table_id:
        lines.append(f"Table ID       : {table_id}")

    lines.extend(
        [
            "",
            "-------------------- FULL CONTENT --------------------",
            "",
            target["content"],
            "",
            "=" * 60,
        ]
    )
    return "\n".join(lines)

def _resolve_chunk_refs_to_ids(
    raw_input: str,
    chunk_labels: list[dict[str, Any]],
) -> list[str]:
    """Chuyển chuỗi rank (1..10) hoặc chunk_id sang danh sách chunk_id hợp lệ thuộc câu hỏi."""
    rank_to_id = {cl["rank"]: cl["chunk_id"] for cl in chunk_labels}
    valid_ids = set(rank_to_id.values())

    resolved: list[str] = []
    for part in raw_input.replace(",", " ").split():
        token = part.strip()
        if not token:
            continue
        if token.isdigit():
            rank = int(token)
            if rank not in rank_to_id:
                raise ValueError(f"Rank {rank} không tồn tại trong 1–10.")
            cid = rank_to_id[rank]
        else:
            if token not in valid_ids:
                raise ValueError(f"Chunk ID {token!r} không thuộc danh sách 10 chunks của câu hỏi này.")
            cid = token
        if cid not in resolved:
            resolved.append(cid)
    return resolved


def _sync_chunk_group_links(item: dict[str, Any]) -> None:
    """Đồng bộ evidence_group_id trên chunk_labels theo evidence_groups hiện tại."""
    cid_to_group: dict[str, str] = {}
    for grp in item["evidence_groups"]:
        gid = grp["evidence_group_id"]
        for cid in grp.get("relevant_chunk_ids", []):
            cid_to_group.setdefault(cid, gid)
    for cl in item["chunk_labels"]:
        cl["evidence_group_id"] = cid_to_group.get(cl["chunk_id"])


def manage_evidence_groups(
    item: dict[str, Any],
    *,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> None:
    """Menu tương tác để thêm/sửa/xóa/xem evidence_groups cho 1 câu hỏi."""
    while True:
        output_fn("Quản lý Evidence Groups: [add | edit | delete | list | done]")
        sub = input_fn("group> ").strip().lower()
        if sub in ("done", "back", "q", ""):
            break

        if sub == "list":
            groups = item["evidence_groups"]
            if not groups:
                output_fn("  (Chưa có evidence group nào)")
            for grp in groups:
                output_fn(
                    f"  {grp['evidence_group_id']}: {grp.get('requirement', '')} | "
                    f"relevant={grp.get('relevant_chunk_ids', [])} | "
                    f"optional={grp.get('optional_chunk_ids', [])}"
                )
            continue

        if sub == "add":
            default_gid = f"G{len(item['evidence_groups']) + 1}"
            gid = input_fn(f"  evidence_group_id (mặc định {default_gid}): ").strip() or default_gid
            if any(g["evidence_group_id"] == gid for g in item["evidence_groups"]):
                output_fn(f"  Lỗi: group {gid!r} đã tồn tại.")
                continue
            requirement = input_fn("  requirement (mô tả bằng chứng bắt buộc): ").strip()
            rel_raw = input_fn("  relevant ranks (1–10) hoặc chunk_ids (cách nhau bởi dấu cách): ").strip()
            opt_raw = input_fn("  optional ranks/chunk_ids (Enter để bỏ qua): ").strip()
            notes = input_fn("  notes (Enter để bỏ qua): ").strip()
            try:
                rel_ids = _resolve_chunk_refs_to_ids(rel_raw, item["chunk_labels"])
                opt_ids = _resolve_chunk_refs_to_ids(opt_raw, item["chunk_labels"]) if opt_raw else []
            except ValueError as exc:
                output_fn(f"  Lỗi: {exc}")
                continue
            item["evidence_groups"].append(
                {
                    "evidence_group_id": gid,
                    "requirement": requirement,
                    "relevant_chunk_ids": rel_ids,
                    "optional_chunk_ids": opt_ids,
                    "notes": notes,
                }
            )
            _sync_chunk_group_links(item)
            output_fn(f"  Đã thêm group {gid!r}.")
            continue

        if sub == "edit":
            gid = input_fn("  Nhập evidence_group_id cần sửa: ").strip()
            target = next((g for g in item["evidence_groups"] if g["evidence_group_id"] == gid), None)
            if target is None:
                output_fn(f"  Không tìm thấy group {gid!r}.")
                continue
            new_req = input_fn(f"  requirement mới (Enter giữ nguyên '{target.get('requirement', '')}'): ").strip()
            rel_raw = input_fn("  relevant ranks/chunk_ids mới (Enter giữ nguyên): ").strip()
            opt_raw = input_fn("  optional ranks/chunk_ids mới (Enter giữ nguyên, '-' để xóa rỗng): ").strip()
            new_notes = input_fn("  notes mới (Enter giữ nguyên): ").strip()
            try:
                if rel_raw:
                    target["relevant_chunk_ids"] = _resolve_chunk_refs_to_ids(rel_raw, item["chunk_labels"])
                if opt_raw == "-":
                    target["optional_chunk_ids"] = []
                elif opt_raw:
                    target["optional_chunk_ids"] = _resolve_chunk_refs_to_ids(opt_raw, item["chunk_labels"])
            except ValueError as exc:
                output_fn(f"  Lỗi: {exc}")
                continue
            if new_req:
                target["requirement"] = new_req
            if new_notes:
                target["notes"] = new_notes
            _sync_chunk_group_links(item)
            output_fn(f"  Đã cập nhật group {gid!r}.")
            continue

        if sub == "delete":
            gid = input_fn("  Nhập evidence_group_id cần xóa: ").strip()
            before = len(item["evidence_groups"])
            item["evidence_groups"] = [g for g in item["evidence_groups"] if g["evidence_group_id"] != gid]
            if len(item["evidence_groups"]) == before:
                output_fn(f"  Không tìm thấy group {gid!r}.")
            else:
                _sync_chunk_group_links(item)
                output_fn(f"  Đã xóa group {gid!r}.")
            continue

        output_fn("  Lệnh không hợp lệ. Dùng: add | edit | delete | list | done")


def validate_question_for_completion(item: dict[str, Any]) -> list[str]:
    """Kiểm tra đủ điều kiện chuyển câu hỏi sang labeling_status='labeled'."""
    errors: list[str] = []

    if item.get("evidence_availability") not in VALID_AVAILABILITIES:
        errors.append("Chưa chọn evidence_availability (dùng lệnh 'availability').")

    missing_ranks = [cl["rank"] for cl in item["chunk_labels"] if cl.get("relevance") not in VALID_RELEVANCE]
    if missing_ranks:
        errors.append(
            f"Vẫn còn {len(missing_ranks)} chunk chưa gán nhãn ở các rank: {missing_ranks}. "
            "(Không tự động gán nhãn mặc định; hãy gán đầy đủ hoặc dùng 'skip' để đánh dấu needs_review.)"
        )

    valid_ids = {cl["chunk_id"] for cl in item["chunk_labels"]}
    for grp in item.get("evidence_groups", []):
        gid = grp.get("evidence_group_id", "?")
        for cid in grp.get("relevant_chunk_ids", []) + grp.get("optional_chunk_ids", []):
            if cid not in valid_ids:
                errors.append(f"Evidence group {gid!r} chứa chunk_id không hợp lệ: {cid!r}.")

    return errors


def format_progress_summary(data: dict[str, Any]) -> str:
    """In bảng tiến độ tổng thể và theo pilot 30 câu."""
    counts = recompute_progress(data)
    pilot_ids = set(select_pilot_question_ids(data))
    pilot_labeled = sum(
        1 for it in data["labels"] if it["question_id"] in pilot_ids and it["labeling_status"] == "labeled"
    )
    pilot_review = sum(
        1 for it in data["labels"] if it["question_id"] in pilot_ids and it["labeling_status"] == "needs_review"
    )
    lines = [
        "=== PROGRESS SUMMARY ===",
        f"Total questions : {data['total_questions']}",
        f"  labeled       : {counts['labeled']}",
        f"  needs_review  : {counts['needs_review']}",
        f"  pending       : {counts['pending']}",
        f"Pilot (30 câu)  : {pilot_labeled}/{len(pilot_ids)} labeled ({pilot_review} needs_review)",
    ]
    return "\n".join(lines)


def run_labeling_session(
    *,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    mode: str = "pilot",
    question_id: str | None = None,
    reviewer: str = "student",
    include_needs_review: bool = False,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Vòng lặp gán nhãn tương tác chính (injectable I/O để dễ unit test offline)."""
    data = load_or_initialize_working_file(
        template_path=template_path,
        output_path=output_path,
    )
    pilot_ids = select_pilot_question_ids(data)
    pilot_set = set(pilot_ids)

    # Xác định danh sách câu cần làm
    if question_id is not None:
        queue = [it for it in data["labels"] if it["question_id"] == question_id]
        if not queue:
            raise ValueError(f"Không tìm thấy question_id {question_id!r}.")
    else:
        allowed_statuses = {"pending", "needs_review"} if include_needs_review else {"pending"}
        if mode == "pilot":
            id_order = {qid: idx for idx, qid in enumerate(pilot_ids)}
            queue = sorted(
                [
                    it
                    for it in data["labels"]
                    if it["question_id"] in pilot_set and it["labeling_status"] in allowed_statuses
                ],
                key=lambda x: id_order[x["question_id"]],
            )
        elif mode == "all":
            queue = [it for it in data["labels"] if it["labeling_status"] in allowed_statuses]
        else:
            raise ValueError(f"Chế độ không hợp lệ: {mode!r}. Dùng 'pilot' hoặc 'all'.")

    if not queue:
        output_fn("Không còn câu hỏi nào cần gán nhãn trong chế độ đã chọn.")
        output_fn(format_progress_summary(data))
        return data

    # Nếu working file chưa tồn tại, lưu bản khởi tạo (kèm pilot_question_ids)
    if not output_path.exists():
        atomic_write_json(data, output_path, create_backup=False)

    for item in queue:
        # Bảo vệ chống ghi đè âm thầm nếu câu đã từng được gán nhãn (labeled)
        if item["labeling_status"] == "labeled":
            ans = input_fn(
                f"Câu {item['question_id']} đã ở trạng thái 'labeled'. Bạn có chắc muốn sửa lại không? (y/n): "
            ).strip().lower()
            if ans != "y":
                output_fn(f"Giữ nguyên câu {item['question_id']}.")
                continue

        # Làm việc trên bản sao tạm cho tới khi user lưu/skip/quit để không hỏng dữ liệu giữa chừng
        working = copy.deepcopy(item)

        def _current_progress_str() -> str:
            recompute_progress(data)
            if mode == "pilot":
                done_p = sum(
                    1
                    for it in data["labels"]
                    if it["question_id"] in pilot_set and it["labeling_status"] == "labeled"
                )
                return f"{done_p}/{len(pilot_ids)} pilot questions labeled"
            return f"{data['labeling_progress']['labeled']}/{data['total_questions']} total questions labeled"

        output_fn(format_question_screen(working, progress_text=_current_progress_str()))

        should_exit = False
        while True:
            raw_cmd = input_fn(f"[{working['question_id']}]> ").strip()
            if not raw_cmd:
                continue

            parts = raw_cmd.split()
            cmd = parts[0].lower()

            if cmd in ("r", "p", "i"):
                try:
                    batch = parse_batch_label_tokens(parts, max_rank=len(working["chunk_labels"]))
                except ValueError as exc:
                    output_fn(f"Lỗi: {exc}")
                    continue
                for rel_value, ranks in batch:
                    for rank in ranks:
                        working["chunk_labels"][rank - 1]["relevance"] = rel_value
                    output_fn(f"Đã gán {rel_value} cho rank {ranks}.")
                continue

            if cmd == "reason":
                if len(parts) < 3:
                    output_fn("Cú pháp: reason <rank> <nội dung lý do>")
                    continue
                try:
                    rank = parse_rank_tokens([parts[1]], max_rank=len(working["chunk_labels"]))[0]
                except ValueError as exc:
                    output_fn(f"Lỗi: {exc}")
                    continue
                working["chunk_labels"][rank - 1]["reason"] = raw_cmd.split(None, 2)[2].strip()
                output_fn(f"Đã lưu reason cho rank {rank}.")
                continue

            if cmd == "none":
                # CHỈ đánh dấu 10 chunks trong Top 10 là irrelevant; TUYỆT ĐỐI không tự đặt no_evidence_in_document
                for cl in working["chunk_labels"]:
                    cl["relevance"] = "irrelevant"
                output_fn(
                    "Đã gán 'irrelevant' cho cả 10 chunks trong Top 10. "
                    "LƯU Ý: Chưa tự đặt evidence_availability — hãy dùng 'availability' sau khi đối chiếu PDF "
                    "hoặc dùng 'skip' để đánh dấu needs_review."
                )
                continue

            if cmd in ("availability", "avail"):
                if len(parts) == 2:
                    matched_inline = next(
                        (key for num, key, _ in AVAILABILITY_MENU if parts[1] in (num, key)),
                        None,
                    )
                    if matched_inline is not None:
                        working["evidence_availability"] = matched_inline
                        output_fn(f"Đã đặt evidence_availability = {matched_inline}.")
                        continue
                output_fn("Chọn evidence_availability:")
                for num, key, desc in AVAILABILITY_MENU:
                    output_fn(f"  {num}. {key} — {desc}")
                choice = input_fn("availability (1/2/3 hoặc tên)> ").strip()
                matched = next(
                    (key for num, key, _ in AVAILABILITY_MENU if choice in (num, key)),
                    None,
                )
                if matched is None:
                    output_fn("Lựa chọn không hợp lệ.")
                else:
                    working["evidence_availability"] = matched
                    output_fn(f"Đã đặt evidence_availability = {matched}.")
                continue

            if cmd == "group":
                manage_evidence_groups(working, input_fn=input_fn, output_fn=output_fn)
                continue

            if cmd == "show":
                output_fn(format_current_labels(working))
                continue

            if cmd == "detail":
                if len(parts) != 2:
                    output_fn("Cú pháp: detail <rank> (vd: detail 1, rank từ 1–10)")
                    continue
                try:
                    rank = parse_rank_tokens([parts[1]], max_rank=10)[0]
                    output_fn(format_chunk_detail(working, rank))
                except ValueError as exc:
                    output_fn(f"Lỗi: {exc}")
                continue

            if cmd == "finish":
                errors = validate_question_for_completion(working)
                if errors:
                    output_fn("Chưa thể hoàn tất câu hỏi:")
                    for err in errors:
                        output_fn(f"  - {err}")
                    continue
                confirm = input_fn(
                    f"Xác nhận hoàn tất {working['question_id']} (availability={working['evidence_availability']})? (y/n): "
                ).strip().lower()
                if confirm != "y":
                    output_fn("Đã hủy finish, tiếp tục chỉnh sửa.")
                    continue
                working["labeling_status"] = "labeled"
                working["reviewed_by"] = reviewer
                item.clear()
                item.update(working)
                recompute_progress(data)
                atomic_write_json(data, output_path, create_backup=True)
                output_fn(f"Đã lưu hoàn tất {item['question_id']} -> {output_path.as_posix()}")
                break

            if cmd == "skip":
                working["labeling_status"] = "needs_review"
                working["reviewed_by"] = reviewer
                item.clear()
                item.update(working)
                recompute_progress(data)
                atomic_write_json(data, output_path, create_backup=True)
                output_fn(f"Đã đánh dấu needs_review cho {item['question_id']} và lưu.")
                break

            if cmd in ("quit", "exit"):
                # Lưu lại mọi thao tác đang làm dở của câu hiện tại (vẫn giữ trạng thái hiện có, không mất dữ liệu)
                item.clear()
                item.update(working)
                recompute_progress(data)
                atomic_write_json(data, output_path, create_backup=True)
                output_fn(f"Đã lưu tiến độ tại {output_path.as_posix()} và thoát.")
                should_exit = True
                break

            output_fn("Lệnh không hợp lệ. Dùng: r | p | i | reason | none | availability | group | show | detail | finish | skip | quit")

        if should_exit:
            break

    return data


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive CLI for manual RAG V2 relevance labeling (offline, stdlib-only)."
    )
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--mode", choices=("pilot", "all"), default="pilot")
    parser.add_argument("--question", type=str, default=None, help="Chấm/sửa trực tiếp 1 question_id (vd: Q001)")
    parser.add_argument("--reviewer", type=str, default="student")
    parser.add_argument(
        "--include-needs-review",
        action="store_true",
        help="Bao gồm cả các câu đang ở trạng thái needs_review.",
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Chỉ hiển thị tiến độ hiện tại rồi thoát.",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    if args.progress:
        data = load_or_initialize_working_file(
            template_path=args.template,
            output_path=args.output,
        )
        print(format_progress_summary(data))
        return

    run_labeling_session(
        template_path=args.template,
        output_path=args.output,
        mode=args.mode,
        question_id=args.question,
        reviewer=args.reviewer,
        include_needs_review=args.include_needs_review,
    )


if __name__ == "__main__":
    main()

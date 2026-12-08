from __future__ import annotations

import json
from pathlib import Path
import pytest

from eval.v2.label_cli import (
    PREFERRED_CATEGORY_ORDER,
    atomic_write_json,
    format_question_screen,
    load_or_initialize_working_file,
    parse_batch_label_tokens,
    parse_rank_tokens,
    run_labeling_session,
    select_pilot_question_ids,
    validate_labels_payload, format_chunk_detail,
)


def _build_template_payload(num_per_category: int = 6) -> dict:
    """Tạo template giả lập đủ 6 category × num_per_category câu (mỗi câu 10 chunks)."""
    labels = []
    q_num = 1
    for cat in PREFERRED_CATEGORY_ORDER:
        for j in range(num_per_category):
            qid = f"Q{q_num:03d}"
            q_num += 1
            chunk_labels = [
                {
                    "chunk_id": f"{qid}-chunk-{rank}",
                    "chunk_index": rank - 1,
                    "rank": rank,
                    "page_number": 28,
                    "source_pages": [28, 29],
                    "section": f"Section {cat}",
                    "content_type": "table" if rank == 1 else "text",
                    "content": f"Nội dung đầy đủ tiếng Việt cho {qid} rank {rank}.",
                    "relevance": None,
                    "evidence_group_id": None,
                    "reason": "",
                }
                for rank in range(1, 11)
            ]
            labels.append(
                {
                    "question_id": qid,
                    "question": f"Câu hỏi {qid} về {cat}?",
                    "category": cat,
                    "answerability": "insufficient_evidence" if j == num_per_category - 1 else "answerable",
                    "expected_answer": f"Đáp án tham chiếu {qid}.",
                    "source_pages": "28–29",
                    "labeling_status": "pending",
                    "evidence_availability": None,
                    "evidence_groups": [],
                    "chunk_labels": chunk_labels,
                    "notes": "",
                    "reviewed_by": None,
                }
            )
    return {
        "schema_version": "v2.eval.relevance_labels.1",
        "document_id": "doc-v2-test",
        "raw_run_id": "baseline_test",
        "dataset_path": "eval/v2/dataset_v2.json",
        "total_questions": len(labels),
        "labeling_progress": {"pending": len(labels), "labeled": 0, "needs_review": 0},
        "labels": labels,
    }


def _write_template(tmp_path: Path, payload: dict | None = None) -> tuple[Path, Path]:
    tpl = tmp_path / "relevance_labels_template.json"
    out = tmp_path / "relevance_labels.json"
    data = payload if payload is not None else _build_template_payload()
    tpl.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return tpl, out


def _make_io(commands: list[str]):
    iterator = iter(commands)
    outputs: list[str] = []

    def fake_input(prompt: str) -> str:
        try:
            return next(iterator)
        except StopIteration:
            return "quit"

    def fake_output(text: str) -> None:
        outputs.append(text)

    return fake_input, fake_output, outputs


# ---------------------------------------------------------------------------
# 1 & 2. Đọc JSON hợp lệ & phát hiện JSON sai schema
# ---------------------------------------------------------------------------
def test_load_valid_json_and_reject_invalid_schema(tmp_path: Path):
    tpl, out = _write_template(tmp_path)
    data = load_or_initialize_working_file(template_path=tpl, output_path=out)
    assert data["total_questions"] == 36
    assert data["labeling_progress"]["pending"] == 36

    with pytest.raises(ValueError, match="Missing required top-level field"):
        validate_labels_payload({"labels": []})

    bad = _build_template_payload(num_per_category=1)
    bad["labels"][0]["chunk_labels"].pop()  # chỉ còn 9 chunks
    with pytest.raises(ValueError, match="exactly 10 chunk_labels"):
        validate_labels_payload(bad)

    bad_rel = _build_template_payload(num_per_category=1)
    bad_rel["labels"][0]["chunk_labels"][0]["relevance"] = "super_relevant"
    with pytest.raises(ValueError, match="invalid relevance"):
        validate_labels_payload(bad_rel)


# ---------------------------------------------------------------------------
# 3. Hiển thị KHÔNG chứa similarity hay embedding_text
# ---------------------------------------------------------------------------
def test_display_hides_similarity_and_embedding_text():
    payload = _build_template_payload(num_per_category=1)
    item = payload["labels"][0]
    screen = format_question_screen(item, progress_text="0/30 pilot questions labeled")

    assert "similarity" not in screen.lower()
    assert "embedding_text" not in screen.lower()
    assert "Nội dung đầy đủ tiếng Việt cho Q001 rank 1." in screen
    assert "Q001" in screen


# ---------------------------------------------------------------------------
# 4, 5, 6, 11. Gán từng loại relevance, KHÔNG tự gán phần còn lại, chặn rank ngoài 1-10 & finish sớm
# ---------------------------------------------------------------------------
def test_manual_labeling_does_not_auto_label_remaining_and_blocks_incomplete_finish(tmp_path: Path):
    tpl, out = _write_template(tmp_path)
    orig_tpl_bytes = tpl.read_bytes()

    cmds = [
        "r 1 2",          # chỉ gán rank 1, 2
        "p 3",            # gán rank 3
        "i 11",           # rank ngoài phạm vi 1-10 -> phải bị từ chối
        "availability",
        "1",              # evidence_in_document
        "finish",         # phải bị chặn vì rank 4..10 vẫn là None!
        "i 4 5 6 7 8 9 10",
        "finish",
        "y",
        "quit",
    ]
    fake_in, fake_out, logs = _make_io(cmds)
    data = run_labeling_session(
        template_path=tpl,
        output_path=out,
        mode="pilot",
        input_fn=fake_in,
        output_fn=fake_out,
    )

    joined_logs = "\n".join(logs)
    assert "nằm ngoài phạm vi 1–10" in joined_logs
    assert "Vẫn còn 7 chunk chưa gán nhãn" in joined_logs

    q1 = data["labels"][0]
    assert q1["labeling_status"] == "labeled"
    assert q1["evidence_availability"] == "evidence_in_document"
    assert q1["chunk_labels"][0]["relevance"] == "relevant"
    assert q1["chunk_labels"][1]["relevance"] == "relevant"
    assert q1["chunk_labels"][2]["relevance"] == "partially_relevant"
    assert all(q1["chunk_labels"][idx]["relevance"] == "irrelevant" for idx in range(3, 10))
    # Template gốc không đổi 1 byte nào
    assert tpl.read_bytes() == orig_tpl_bytes


def test_parse_rank_tokens_and_batch_parser():
    assert parse_rank_tokens(["2", "5"]) == [2, 5]
    assert parse_rank_tokens(["2,5"]) == [2, 5]
    assert parse_batch_label_tokens(["r", "2", "p", "3", "i", "4", "6"]) == [
        ("relevant", [2]),
        ("partially_relevant", [3]),
        ("irrelevant", [4, 6]),
    ]
    with pytest.raises(ValueError):
        parse_rank_tokens(["0"])
    with pytest.raises(ValueError):
        parse_rank_tokens(["11"])


# ---------------------------------------------------------------------------
# 7 & 8. Tạo/sửa/xóa evidence groups & từ chối chunk_id không thuộc câu hỏi
# ---------------------------------------------------------------------------
def test_evidence_groups_add_edit_delete_and_reject_foreign_chunk_id(tmp_path: Path):
    tpl, out = _write_template(tmp_path)
    cmds = [
        "r 1 2 i 3 4 5 6 7 8 9 10",
        "availability",
        "1",
        "group",
        "add",
        "G1",
        "Mức học phí nhóm 2",
        "FOREIGN-CHUNK-ID-999",  # phải bị từ chối!
        "",
        "",
        "add",
        "G1",
        "Mức học phí nhóm 2",
        "1 2",
        "",
        "Trang 28-29",
        "edit",
        "G1",
        "Học phí CNTT 2026",
        "1",
        "2",
        "Đã cập nhật",
        "add",
        "G_TMP",
        "Group tạm",
        "2",
        "",
        "",
        "delete",
        "G_TMP",
        "done",
        "finish",
        "y",
        "quit",
    ]
    fake_in, fake_out, logs = _make_io(cmds)
    data = run_labeling_session(
        template_path=tpl,
        output_path=out,
        mode="pilot",
        input_fn=fake_in,
        output_fn=fake_out,
    )

    assert "không thuộc danh sách 10 chunks" in "\n".join(logs)
    q1 = data["labels"][0]
    assert len(q1["evidence_groups"]) == 1
    grp = q1["evidence_groups"][0]
    assert grp["evidence_group_id"] == "G1"
    assert grp["requirement"] == "Học phí CNTT 2026"
    assert grp["relevant_chunk_ids"] == ["Q001-chunk-1"]
    assert grp["optional_chunk_ids"] == ["Q001-chunk-2"]
    assert q1["chunk_labels"][0]["evidence_group_id"] == "G1"


# ---------------------------------------------------------------------------
# 9 & 10. Evidence availability độc lập Top 10; 'none' KHÔNG tự đặt no_evidence_in_document
# ---------------------------------------------------------------------------
def test_none_marks_top10_irrelevant_without_auto_setting_no_evidence(tmp_path: Path):
    tpl, out = _write_template(tmp_path)
    cmds = [
        "none",     # chỉ gán 10 chunks = irrelevant, availability vẫn là None!
        "finish",   # phải bị chặn vì chưa chọn availability
        "availability",
        "1",        # chứng minh có thể chọn evidence_in_document dù Top-10 toàn irrelevant (retrieval failure!)
        "finish",
        "y",
        "quit",
    ]
    fake_in, fake_out, logs = _make_io(cmds)
    data = run_labeling_session(
        template_path=tpl,
        output_path=out,
        mode="pilot",
        input_fn=fake_in,
        output_fn=fake_out,
    )

    assert "Chưa chọn evidence_availability" in "\n".join(logs)
    q1 = data["labels"][0]
    assert q1["labeling_status"] == "labeled"
    assert q1["evidence_availability"] == "evidence_in_document"
    assert all(cl["relevance"] == "irrelevant" for cl in q1["chunk_labels"])


# ---------------------------------------------------------------------------
# 12, 13, 14, 15. Skip -> needs_review, lưu sau mỗi câu, atomic write, resume
# ---------------------------------------------------------------------------
def test_skip_saves_needs_review_and_resumes_from_next_question(tmp_path: Path):
    tpl, out = _write_template(tmp_path)

    # Phiên 1: skip Q001 -> needs_review, rồi quit ở câu tiếp theo
    in1, out1, _ = _make_io(["skip", "quit"])
    run_labeling_session(
        template_path=tpl,
        output_path=out,
        mode="pilot",
        input_fn=in1,
        output_fn=out1,
    )
    saved1 = json.loads(out.read_text(encoding="utf-8"))
    assert saved1["labels"][0]["labeling_status"] == "needs_review"
    assert saved1["labeling_progress"]["needs_review"] == 1
    assert list(tmp_path.glob("*.tmp")) == []

    # Phiên 2: mở lại -> phải tự bỏ qua Q001 (đã needs_review) và chấm tiếp câu thứ 2 của pilot
    pilot_ids = saved1["pilot_question_ids"]
    second_pilot_qid = pilot_ids[1]

    in2, out2, logs2 = _make_io(["none", "availability", "3", "finish", "y", "quit"])
    data2 = run_labeling_session(
        template_path=tpl,
        output_path=out,
        mode="pilot",
        input_fn=in2,
        output_fn=out2,
    )
    assert f"Question ID: {second_pilot_qid}" in "\n".join(logs2)
    q_second = next(it for it in data2["labels"] if it["question_id"] == second_pilot_qid)
    assert q_second["labeling_status"] == "labeled"
    assert q_second["evidence_availability"] == "no_evidence_in_document"


def test_atomic_write_leaves_no_partial_file_on_nan(tmp_path: Path):
    target = tmp_path / "atomic.json"
    with pytest.raises(ValueError):
        atomic_write_json({"bad": float("nan")}, target)
    assert not target.exists()
    assert list(tmp_path.glob("*.tmp")) == []


# ---------------------------------------------------------------------------
# 16. Pilot 30 câu deterministic (5 câu × 6 categories)
# ---------------------------------------------------------------------------
def test_pilot_30_selection_is_deterministic_and_balanced():
    p1 = _build_template_payload(num_per_category=10)
    p2 = _build_template_payload(num_per_category=10)

    ids1 = select_pilot_question_ids(p1, per_category=5)
    ids2 = select_pilot_question_ids(p2, per_category=5)

    assert len(ids1) == 30
    assert ids1 == ids2
    assert len(set(ids1)) == 30

    # Đúng 5 câu mỗi category
    cat_map = {it["question_id"]: it["category"] for it in p1["labels"]}
    for cat in PREFERRED_CATEGORY_ORDER:
        assert sum(1 for qid in ids1 if cat_map[qid] == cat) == 5


# ---------------------------------------------------------------------------
# 17 & 18. Không ghi đè nhãn đã có nếu user không xác nhận & không ghi đè template
# ---------------------------------------------------------------------------
def test_refuses_in_place_template_overwrite_and_confirms_before_editing_labeled(tmp_path: Path):
    tpl, out = _write_template(tmp_path)

    with pytest.raises(ValueError, match="must be different from template_path"):
        load_or_initialize_working_file(template_path=tpl, output_path=tpl)

    # Chấm xong Q001
    in1, out1, _ = _make_io(["none", "availability", "3", "finish", "y", "quit"])
    run_labeling_session(
        template_path=tpl,
        output_path=out,
        question_id="Q001",
        input_fn=in1,
        output_fn=out1,
    )

    # Mở lại Q001 và trả lời 'n' -> giữ nguyên nhãn cũ không bị ghi đè
    in2, out2, logs2 = _make_io(["n"])
    data2 = run_labeling_session(
        template_path=tpl,
        output_path=out,
        question_id="Q001",
        input_fn=in2,
        output_fn=out2,
    )
    assert "Giữ nguyên câu Q001" in "\n".join(logs2)
    assert data2["labels"][0]["evidence_availability"] == "no_evidence_in_document"

def test_format_chunk_detail_displays_full_long_content_and_validates_rank():
    payload = _build_template_payload(num_per_category=1)
    item = payload["labels"][0]
    long_content = "Dòng bảng tiếng Việt có dấu — học phí 753.900 đồng/tín chỉ.\n" * 120
    item["chunk_labels"][0]["content"] = long_content
    item["chunk_labels"][0]["table_id"] = "p28_t0"

    detail = format_chunk_detail(item, 1)

    assert "CHUNK DETAIL - RANK 1" in detail
    assert "Chunk ID       : Q001-chunk-1" in detail
    assert "Chunk Index    : 0" in detail
    assert "Page           : 28" in detail
    assert "Source Pages   : [28, 29]" in detail
    assert "Content Type   : table" in detail
    assert "Table ID       : p28_t0" in detail
    # Toàn bộ nội dung dài không bị cắt
    assert long_content in detail
    # Không lộ similarity hay embedding_text
    assert "similarity" not in detail.lower()
    assert "embedding_text" not in detail.lower()

    # Rank ngoài phạm vi
    with pytest.raises(ValueError, match="nằm ngoài phạm vi 1–10"):
        format_chunk_detail(item, 0)
    with pytest.raises(ValueError, match="nằm ngoài phạm vi 1–10"):
        format_chunk_detail(item, 11)

    # Rank hợp lệ nhưng không tìm thấy chunk trong danh sách
    item["chunk_labels"] = [cl for cl in item["chunk_labels"] if cl["rank"] != 5]
    with pytest.raises(ValueError, match="Không tìm thấy chunk ở rank 5"):
        format_chunk_detail(item, 5)


def test_detail_command_validation_and_does_not_mutate_labeling_state(tmp_path: Path):
    tpl, out = _write_template(tmp_path)
    cmds = [
        "detail",        # thiếu rank -> hiện hướng dẫn sử dụng
        "detail abc",    # không phải số nguyên -> báo lỗi
        "detail 0",      # ngoài phạm vi -> báo lỗi
        "detail 11",     # ngoài phạm vi -> báo lỗi
        "detail 1",      # hợp lệ -> in toàn bộ nội dung
        "quit",
    ]
    fake_in, fake_out, logs = _make_io(cmds)
    data = run_labeling_session(
        template_path=tpl,
        output_path=out,
        mode="pilot",
        input_fn=fake_in,
        output_fn=fake_out,
    )

    joined = "\n".join(logs)
    assert "Cú pháp: detail <rank>" in joined
    assert "Rank không hợp lệ: 'abc'" in joined
    assert "Rank 0 nằm ngoài phạm vi 1–10" in joined
    assert "Rank 11 nằm ngoài phạm vi 1–10" in joined
    assert "CHUNK DETAIL - RANK 1" in joined
    assert "Nội dung đầy đủ tiếng Việt cho Q001 rank 1." in joined

    # Xác nhận detail KHÔNG làm thay đổi bất kỳ trạng thái labeling nào
    q1 = data["labels"][0]
    assert q1["labeling_status"] == "pending"
    assert q1["evidence_availability"] is None
    assert q1["evidence_groups"] == []
    assert all(cl["relevance"] is None for cl in q1["chunk_labels"])
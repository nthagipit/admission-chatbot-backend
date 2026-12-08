from __future__ import annotations

import copy
import json
from pathlib import Path
import pytest

from eval.v2.generate_relevance_labeling_template import (
    CATEGORY_ORDER,
    generate_relevance_labeling_artifacts,
)


def _build_synthetic_inputs(
    *,
    num_questions: int = 100,
    chunks_per_q: int = 10,
    doc_id: str = "doc-v2-synthetic",
    run_id: str = "baseline_synthetic_01",
) -> tuple[dict, dict]:
    questions = []
    results = []
    for i in range(1, num_questions + 1):
        qid = f"Q{i:03d}"
        category = CATEGORY_ORDER[(i - 1) % len(CATEGORY_ORDER)]
        answerability = "insufficient_evidence" if i % 4 == 0 else "answerable"
        q_text = f"Câu hỏi tiếng Việt về {category} số {i}?"
        questions.append(
            {
                "question_id": qid,
                "category": category,
                "question": q_text,
                "expected_answer": f"Đáp án tham chiếu cho {qid} (có dấu tiếng Việt).",
                "answerability": answerability,
                "source_document": "PDF Tuyển sinh 2026",
                "source_pages": "28–29",
                "source_pages_parsed": [28, 29],
                "expected_keywords": "học phí",
                "expected_keywords_parsed": ["học phí"],
                "expected_chunk_ids": None,
                "notes": "",
            }
        )

        chunks = []
        for rank in range(1, chunks_per_q + 1):
            chunks.append(
                {
                    "chunk_id": f"{qid}-chunk-{rank}",
                    "chunk_index": rank - 1,
                    "rank": rank,
                    "similarity": 0.91234567 - rank * 0.01,
                    "content": f"Nội dung gốc tiếng Việt {qid} rank {rank}: 753.900 đồng/tín chỉ.",
                    "embedding_text": f"SECRET_EMBEDDING_TEXT_{qid}_{rank}",
                    "page_number": 28,
                    "source_pages": [28, 29],
                    "section": "10.1. Thông tin về học phí",
                    "content_type": "table" if rank == 1 else "text",
                    "metadata": {
                        "document_id": doc_id,
                        "pipeline_version": "v2",
                        "table_id": "p28_t0" if rank == 1 else None,
                    },
                }
            )
        results.append(
            {
                "question_id": qid,
                "question": q_text,
                "category": category,
                "answerability": answerability,
                "query": q_text,
                "document_id": doc_id,
                "top_k": chunks_per_q,
                "status": "ok",
                "error": None,
                "total_candidates": chunks_per_q,
                "latency_ms": 120.0,
                "retrieved_chunks": chunks,
            }
        )

    dataset = {
        "schema_version": "v2.eval.dataset.1",
        "total_questions": len(questions),
        "questions": questions,
    }
    raw = {
        "schema_version": "v2.eval.raw_retrieval.1",
        "run_id": run_id,
        "document_id": doc_id,
        "results": results,
    }
    return dataset, raw


def _write_pair(tmp_path: Path, dataset: dict, raw: dict) -> tuple[Path, Path]:
    ds_path = tmp_path / "dataset.json"
    raw_path = tmp_path / "raw.json"
    ds_path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    return ds_path, raw_path


# ---------------------------------------------------------------------------
# 1–10 & 19–20. Happy path, schema invariants, Markdown rules, UTF-8, idempotency
# ---------------------------------------------------------------------------
def test_generate_valid_100_questions_and_markdown_rules(tmp_path: Path):
    ds, raw = _build_synthetic_inputs(num_questions=100, chunks_per_q=10)
    ds_path, raw_path = _write_pair(tmp_path, ds, raw)
    json_out = tmp_path / "template.json"
    md_out = tmp_path / "view.md"

    _, _, payload = generate_relevance_labeling_artifacts(
        dataset_path=ds_path,
        raw_retrieval_path=raw_path,
        json_output_path=json_out,
        md_output_path=md_out,
    )

    assert payload["total_questions"] == 100
    assert payload["labeling_progress"] == {"pending": 100, "labeled": 0, "needs_review": 0}
    assert len(payload["labels"]) == 100

    for item in payload["labels"]:
        assert item["labeling_status"] == "pending"
        assert item["evidence_availability"] is None
        assert item["evidence_groups"] == []
        assert item["reviewed_by"] is None
        assert len(item["chunk_labels"]) == 10
        for cl in item["chunk_labels"]:
            assert cl["relevance"] is None
            assert cl["evidence_group_id"] is None
            assert cl["reason"] == ""
            assert "similarity" not in cl
            assert "embedding_text" not in cl
            assert cl["content"].startswith("Nội dung gốc tiếng Việt")

    # Kiểm tra UTF-8 tiếng Việt không bị escape \uXXXX trong file JSON
    raw_json_str = json_out.read_text(encoding="utf-8")
    assert "Học phí" in raw_json_str
    assert "\\u" not in raw_json_str

    # Kiểm tra Markdown view: ẩn similarity & embedding_text, đủ 6 category đúng thứ tự
    md_text = md_out.read_text(encoding="utf-8")
    assert "0.90234567" not in md_text
    assert "similarity" not in md_text.lower().replace("điểm similarity và `embedding_text` đã được ẩn", "")
    assert "SECRET_EMBEDDING_TEXT" not in md_text
    assert "Table ID: p28_t0" in md_text
    assert "Nội dung gốc tiếng Việt Q001 rank 1: 753.900 đồng/tín chỉ." in md_text

    cat_positions = [md_text.index(f"## {i}. {cat}") for i, cat in enumerate(CATEGORY_ORDER, start=1)]
    assert cat_positions == sorted(cat_positions)

    # Giữ đúng thứ tự câu hỏi trong category "Học phí" (Q001, Q007, Q013, ...)
    assert md_text.index("### Q001 — [Học phí]") < md_text.index("### Q007 — [Học phí]")
    assert md_text.index("### Q007 — [Học phí]") < md_text.index("### Q013 — [Học phí]")


def test_idempotency_produces_byte_identical_outputs(tmp_path: Path):
    ds, raw = _build_synthetic_inputs(num_questions=12, chunks_per_q=10)
    ds_path, raw_path = _write_pair(tmp_path, ds, raw)

    j1, m1, _ = generate_relevance_labeling_artifacts(
        dataset_path=ds_path,
        raw_retrieval_path=raw_path,
        json_output_path=tmp_path / "run1.json",
        md_output_path=tmp_path / "run1.md",
        expected_question_count=12,
    )
    j2, m2, _ = generate_relevance_labeling_artifacts(
        dataset_path=ds_path,
        raw_retrieval_path=raw_path,
        json_output_path=tmp_path / "run2.json",
        md_output_path=tmp_path / "run2.md",
        expected_question_count=12,
    )
    assert j1.read_bytes() == j2.read_bytes()
    assert m1.read_bytes() == m2.read_bytes()


# ---------------------------------------------------------------------------
# 11–16. Validation failures prevent writing any output file
# ---------------------------------------------------------------------------
def test_validation_detects_missing_or_duplicate_question_id(tmp_path: Path):
    ds, raw = _build_synthetic_inputs(num_questions=6, chunks_per_q=10)
    raw_dup = copy.deepcopy(raw)
    raw_dup["results"][1]["question_id"] = "Q001"
    ds_path, raw_path = _write_pair(tmp_path, ds, raw_dup)
    j_out, m_out = tmp_path / "t.json", tmp_path / "v.md"

    with pytest.raises(ValueError, match="Duplicate question_id"):
        generate_relevance_labeling_artifacts(
            dataset_path=ds_path,
            raw_retrieval_path=raw_path,
            json_output_path=j_out,
            md_output_path=m_out,
            expected_question_count=6,
        )
    assert not j_out.exists() and not m_out.exists()

    # Missing question_id (thay Q002 bằng Q999)
    raw_miss = copy.deepcopy(raw)
    raw_miss["results"][1]["question_id"] = "Q999"
    ds_path2, raw_path2 = _write_pair(tmp_path / "sub", ds, raw_miss) if False else (ds_path, tmp_path / "raw2.json")
    raw_path2.write_text(json.dumps(raw_miss, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing question_ids"):
        generate_relevance_labeling_artifacts(
            dataset_path=ds_path2,
            raw_retrieval_path=raw_path2,
            json_output_path=j_out,
            md_output_path=m_out,
            expected_question_count=6,
        )
    assert not j_out.exists() and not m_out.exists()


@pytest.mark.parametrize("field", ["question", "category", "answerability"])
def test_validation_detects_field_mismatch(tmp_path: Path, field: str):
    ds, raw = _build_synthetic_inputs(num_questions=6, chunks_per_q=10)
    raw["results"][0][field] = "MISMATCHED_VALUE"
    ds_path, raw_path = _write_pair(tmp_path, ds, raw)
    j_out, m_out = tmp_path / "t.json", tmp_path / "v.md"

    with pytest.raises(ValueError, match=f"on '{field}'"):
        generate_relevance_labeling_artifacts(
            dataset_path=ds_path,
            raw_retrieval_path=raw_path,
            json_output_path=j_out,
            md_output_path=m_out,
            expected_question_count=6,
        )
    assert not j_out.exists() and not m_out.exists()


def test_validation_detects_duplicate_chunk_id_bad_rank_and_wrong_doc_id(tmp_path: Path):
    ds, raw = _build_synthetic_inputs(num_questions=6, chunks_per_q=10)
    j_out, m_out = tmp_path / "t.json", tmp_path / "v.md"

    # Duplicate chunk_id
    r1 = copy.deepcopy(raw)
    r1["results"][0]["retrieved_chunks"][1]["chunk_id"] = r1["results"][0]["retrieved_chunks"][0]["chunk_id"]
    p_ds, p_r1 = _write_pair(tmp_path, ds, r1)
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        generate_relevance_labeling_artifacts(
            dataset_path=p_ds, raw_retrieval_path=p_r1, json_output_path=j_out, md_output_path=m_out, expected_question_count=6
        )

    # Non-sequential rank
    r2 = copy.deepcopy(raw)
    r2["results"][0]["retrieved_chunks"][2]["rank"] = 99
    p_r2 = tmp_path / "r2.json"
    p_r2.write_text(json.dumps(r2, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="Non-sequential rank"):
        generate_relevance_labeling_artifacts(
            dataset_path=p_ds, raw_retrieval_path=p_r2, json_output_path=j_out, md_output_path=m_out, expected_question_count=6
        )

    # Wrong document_id
    r3 = copy.deepcopy(raw)
    r3["results"][0]["document_id"] = "wrong-doc-id"
    p_r3 = tmp_path / "r3.json"
    p_r3.write_text(json.dumps(r3, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="Document ID mismatch"):
        generate_relevance_labeling_artifacts(
            dataset_path=p_ds, raw_retrieval_path=p_r3, json_output_path=j_out, md_output_path=m_out, expected_question_count=6
        )

    assert not j_out.exists() and not m_out.exists()


# ---------------------------------------------------------------------------
# 17 & 18. No-overwrite protection (default & --force with human labels) + atomic write
# ---------------------------------------------------------------------------
def test_no_overwrite_by_default_and_protects_human_labels_even_with_force(tmp_path: Path):
    ds, raw = _build_synthetic_inputs(num_questions=6, chunks_per_q=10)
    ds_path, raw_path = _write_pair(tmp_path, ds, raw)
    j_out, m_out = tmp_path / "t.json", tmp_path / "v.md"

    generate_relevance_labeling_artifacts(
        dataset_path=ds_path,
        raw_retrieval_path=raw_path,
        json_output_path=j_out,
        md_output_path=m_out,
        expected_question_count=6,
    )

    # Mặc định (force=False) phải từ chối ghi đè
    with pytest.raises(FileExistsError):
        generate_relevance_labeling_artifacts(
            dataset_path=ds_path,
            raw_retrieval_path=raw_path,
            json_output_path=j_out,
            md_output_path=m_out,
            expected_question_count=6,
            force=False,
        )

    # force=True khi chưa có nhãn người dùng -> cho phép ghi đè sạch
    generate_relevance_labeling_artifacts(
        dataset_path=ds_path,
        raw_retrieval_path=raw_path,
        json_output_path=j_out,
        md_output_path=m_out,
        expected_question_count=6,
        force=True,
    )

    # Giả lập người dùng đã gán 1 nhãn -> kể cả force=True cũng PHẢI chặn để không mất công chấm!
    edited = json.loads(j_out.read_text(encoding="utf-8"))
    edited["labels"][0]["chunk_labels"][0]["relevance"] = "relevant"
    j_out.write_text(json.dumps(edited, ensure_ascii=False, indent=2), encoding="utf-8")

    with pytest.raises(RuntimeError, match="human-entered relevance labels"):
        generate_relevance_labeling_artifacts(
            dataset_path=ds_path,
            raw_retrieval_path=raw_path,
            json_output_path=j_out,
            md_output_path=m_out,
            expected_question_count=6,
            force=True,
        )

    # Không để lại file .tmp
    assert list(tmp_path.glob("*.tmp")) == []

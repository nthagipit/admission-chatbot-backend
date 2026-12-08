from __future__ import annotations

import pytest

from eval.v2.evaluate_retrieval import evaluate_retrieval_labels, render_markdown_report


def _make_pair() -> tuple[dict, dict]:
    """Tạo 3 câu test: Q1 hit@1 + đủ 2 groups, Q2 miss hoàn toàn + 1 group thiếu, Q3 no_evidence."""
    raw = {
        "run_id": "run_test",
        "document_id": "doc-v2",
        "results": [
            {
                "question_id": "Q001",
                "retrieved_chunks": [
                    {"chunk_id": f"q1-c{r}", "rank": r, "similarity": 0.90 - r * 0.02}
                    for r in range(1, 11)
                ],
            },
            {
                "question_id": "Q002",
                "retrieved_chunks": [
                    {"chunk_id": f"q2-c{r}", "rank": r, "similarity": 0.75 - r * 0.02}
                    for r in range(1, 11)
                ],
            },
            {
                "question_id": "Q003",
                "retrieved_chunks": [
                    {"chunk_id": f"q3-c{r}", "rank": r, "similarity": 0.65 - r * 0.02}
                    for r in range(1, 11)
                ],
            },
        ],
    }

    labels = {
        "schema_version": "v2.eval.relevance_labels.1",
        "document_id": "doc-v2",
        "raw_run_id": "run_test",
        "pilot_question_ids": ["Q001", "Q002", "Q003"],
        "labels": [
            {
                "question_id": "Q001",
                "question": "Học phí CNTT?",
                "category": "Học phí",
                "answerability": "answerable",
                "labeling_status": "labeled",
                "evidence_availability": "evidence_in_document",
                "evidence_groups": [
                    {"evidence_group_id": "G1", "relevant_chunk_ids": ["q1-c1"], "optional_chunk_ids": []},
                    {"evidence_group_id": "G2", "relevant_chunk_ids": ["q1-c4"], "optional_chunk_ids": []},
                ],
                "chunk_labels": [
                    {
                        "chunk_id": f"q1-c{r}",
                        "rank": r,
                        "relevance": "relevant" if r in (1, 4) else "irrelevant",
                    }
                    for r in range(1, 11)
                ],
            },
            {
                "question_id": "Q002",
                "question": "Điểm chuẩn THPT?",
                "category": "Điểm chuẩn",
                "answerability": "answerable",
                "labeling_status": "needs_review",
                "evidence_availability": "evidence_in_document",
                "evidence_groups": [
                    {"evidence_group_id": "G1", "relevant_chunk_ids": [], "optional_chunk_ids": []},
                ],
                "chunk_labels": [
                    {
                        "chunk_id": f"q2-c{r}",
                        "rank": r,
                        "relevance": "partially_relevant" if r == 2 else "irrelevant",
                    }
                    for r in range(1, 11)
                ],
            },
            {
                "question_id": "Q003",
                "question": "Ngành AI?",
                "category": "Mã ngành",
                "answerability": "insufficient_evidence",
                "labeling_status": "labeled",
                "evidence_availability": "no_evidence_in_document",
                "evidence_groups": [],
                "chunk_labels": [
                    {"chunk_id": f"q3-c{r}", "rank": r, "relevance": "irrelevant"}
                    for r in range(1, 11)
                ],
            },
        ],
    }
    return labels, raw


def test_evaluate_retrieval_separates_no_evidence_and_handles_misses_and_groups():
    labels, raw = _make_pair()
    summary = evaluate_retrieval_labels(labels, raw, scope="pilot", include_needs_review=True)

    assert summary["evaluated_total"] == 3
    assert summary["evidence_bearing_count"] == 2
    assert summary["no_evidence_count"] == 1

    # Strict: Q001 (Hit@3=1, Hit@5=1, MRR@10=1.0, P@5=2/5=0.4); Q002 (all 0.0)
    s = summary["overall"]["strict"]
    assert s["@3"]["hit"] == pytest.approx(0.5)
    assert s["@5"]["hit"] == pytest.approx(0.5)
    assert s["@10"]["mrr"] == pytest.approx(0.5)
    assert s["@5"]["precision"] == pytest.approx(0.2)

    # Lenient: Q002 có partially_relevant ở rank 2 -> Hit@3=1.0, MRR@3=0.5 -> avg MRR@3 = (1.0 + 0.5)/2 = 0.75
    l = summary["overall"]["lenient"]
    assert l["@3"]["hit"] == pytest.approx(1.0)
    assert l["@3"]["mrr"] == pytest.approx(0.75)

    # Evidence groups: Q001 (@3: 1/2, @5: 2/2 full=1.0), Q002 (@3/@5/@10: 0/1 full=0.0)
    eg = summary["overall"]["evidence_groups_subset"]
    assert eg["count"] == 2
    assert eg["metrics"]["@3"]["multi_recall"] == pytest.approx(0.25)
    assert eg["metrics"]["@5"]["multi_recall"] == pytest.approx(0.5)
    assert eg["metrics"]["@5"]["full_coverage"] == pytest.approx(0.5)

    # Similarity stats tách riêng no_evidence (Q003 top1=0.63)
    assert summary["similarity_comparison"]["no_evidence_top1"]["count"] == 1
    assert summary["similarity_comparison"]["no_evidence_top1"]["mean"] == pytest.approx(0.63)

    # Failure cases ghi nhận Q002 là complete_miss_top10
    assert len(summary["failure_cases"]) == 1
    assert summary["failure_cases"][0]["question_id"] == "Q002"
    assert summary["failure_cases"][0]["failure_type"] == "complete_miss_top10"

    md = render_markdown_report(summary)
    assert "RAG V2 Vector Retrieval Baseline — Evaluation Report" in md
    assert "Q002" in md

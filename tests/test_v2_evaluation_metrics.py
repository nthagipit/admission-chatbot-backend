from __future__ import annotations

import json
from pathlib import Path
import pytest

from app.rag.v2.evaluation.dataset import (
    convert_ground_truth_xlsx_to_v2_dataset,
    parse_expected_keywords,
    parse_source_pages,
)
from app.rag.v2.evaluation.metrics import (
    MultiEvidenceMetrics,
    SimilarityDistributionStats,
    compute_insufficient_evidence_similarity_stats,
    compute_mrr_at_k,
    compute_multi_evidence_metrics,
    compute_precision_at_k,
    compute_recall_at_k,
)


# ---------------------------------------------------------------------------
# 1. Chunk-level Recall@K, MRR@K, Context Precision@K
# ---------------------------------------------------------------------------
def test_recall_mrr_precision_normal_cases():
    retrieved = ["c1", "c2", "c3", "c4", "c5"]
    relevant = {"c2", "c4", "c9"}

    # top-3 = [c1, c2, c3] -> 1 hit (c2 ở rank 2) / 3 relevant
    assert compute_recall_at_k(retrieved, relevant, k=3) == pytest.approx(1 / 3)
    assert compute_mrr_at_k(retrieved, relevant, k=3) == pytest.approx(0.5)
    assert compute_precision_at_k(retrieved, relevant, k=3) == pytest.approx(1 / 3)

    # top-5 = [c1, c2, c3, c4, c5] -> 2 hits (c2, c4) / 3 relevant
    assert compute_recall_at_k(retrieved, relevant, k=5) == pytest.approx(2 / 3)
    assert compute_mrr_at_k(retrieved, relevant, k=5) == pytest.approx(0.5)
    assert compute_precision_at_k(retrieved, relevant, k=5) == pytest.approx(2 / 5)


def test_metrics_preserve_unrounded_floats():
    # 1/3 không được làm tròn bên trong hàm
    val = compute_recall_at_k(["c1", "c2", "c3"], {"c1", "c9", "c10"}, k=3)
    assert val == 1 / 3
    assert val != 0.33 and val != 0.3333


def test_metrics_no_relevant_chunk_in_top_k():
    retrieved = ["c1", "c2", "c3"]
    relevant = {"c9", "c10"}

    assert compute_recall_at_k(retrieved, relevant, k=3) == 0.0
    assert compute_mrr_at_k(retrieved, relevant, k=3) == 0.0
    assert compute_precision_at_k(retrieved, relevant, k=3) == 0.0


def test_metrics_empty_retrieval_results():
    relevant = {"c1", "c2"}

    assert compute_recall_at_k([], relevant, k=5) == 0.0
    assert compute_mrr_at_k([], relevant, k=5) == 0.0
    assert compute_precision_at_k([], relevant, k=5) == 0.0


def test_metrics_when_k_exceeds_retrieved_count():
    # Chỉ có 2 kết quả nhưng K=5 -> Precision@5 vẫn chia cho 5 (= 2/5 = 0.4)
    retrieved = ["c1", "c2"]
    relevant = {"c1", "c2"}

    assert compute_recall_at_k(retrieved, relevant, k=5) == 1.0
    assert compute_mrr_at_k(retrieved, relevant, k=5) == 1.0
    assert compute_precision_at_k(retrieved, relevant, k=5) == pytest.approx(2 / 5)


def test_metrics_reject_duplicate_retrieved_chunk_ids():
    retrieved = ["c1", "c1", "c2"]
    relevant = {"c1"}

    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        compute_recall_at_k(retrieved, relevant, k=3)
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        compute_mrr_at_k(retrieved, relevant, k=3)
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        compute_precision_at_k(retrieved, relevant, k=3)


@pytest.mark.parametrize(
    "retrieved,relevant,k",
    [
        (["c1"], {"c1"}, 0),
        (["c1"], {"c1"}, -1),
        (["c1"], {"c1"}, True),
        (["c1"], set(), 3),  # ground truth rỗng
        (["  "], {"c1"}, 3),
        (["c1"], {"  "}, 3),
        ("c1", {"c1"}, 3),  # str thay vì sequence
        (["c1"], "c1", 3),  # str thay vì collection
    ],
)
def test_single_metrics_reject_invalid_inputs(retrieved, relevant, k):
    with pytest.raises(ValueError):
        compute_recall_at_k(retrieved, relevant, k=k)
    with pytest.raises(ValueError):
        compute_mrr_at_k(retrieved, relevant, k=k)
    with pytest.raises(ValueError):
        compute_precision_at_k(retrieved, relevant, k=k)


# ---------------------------------------------------------------------------
# 2. Multi-Evidence Metrics (Evidence-group Recall & Full-Coverage)
# ---------------------------------------------------------------------------
def test_multi_evidence_all_groups_found():
    # 2 nhóm: nhóm học phí {hp1, hp2} và nhóm chỉ tiêu {ct1}
    groups = [{"hp1", "hp2"}, {"ct1"}]
    retrieved = ["x1", "hp2", "ct1", "x2"]

    res = compute_multi_evidence_metrics(retrieved, groups, k=3)
    assert isinstance(res, MultiEvidenceMetrics)
    assert res.k == 3
    assert res.total_groups == 2
    assert res.retrieved_groups == 2
    assert res.multi_recall_at_k == 1.0
    assert res.full_coverage_at_k == 1.0


def test_multi_evidence_multiple_chunks_same_group_count_as_one_group():
    # Cả hp1 và hp2 đều nằm trong top-3, nhưng nhóm ct1 bị thiếu -> chỉ tính 1/2 group!
    groups = [{"hp1", "hp2"}, {"ct1"}]
    retrieved = ["hp1", "hp2", "x1"]

    res = compute_multi_evidence_metrics(retrieved, groups, k=3)
    assert res.total_groups == 2
    assert res.retrieved_groups == 1
    assert res.multi_recall_at_k == 0.5
    assert res.full_coverage_at_k == 0.0


def test_multi_evidence_missing_one_group_and_empty_retrieval():
    groups = [{"g1"}, {"g2"}, {"g3"}]

    res_partial = compute_multi_evidence_metrics(["g1", "g3", "x1"], groups, k=3)
    assert res_partial.retrieved_groups == 2
    assert res_partial.multi_recall_at_k == pytest.approx(2 / 3)
    assert res_partial.full_coverage_at_k == 0.0

    res_empty = compute_multi_evidence_metrics([], groups, k=5)
    assert res_empty.retrieved_groups == 0
    assert res_empty.multi_recall_at_k == 0.0
    assert res_empty.full_coverage_at_k == 0.0


def test_multi_evidence_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        compute_multi_evidence_metrics(["c1", "c1"], [{"c1"}], k=2)
    with pytest.raises(ValueError, match="must not be empty"):
        compute_multi_evidence_metrics(["c1"], [], k=2)
    with pytest.raises(ValueError, match="must not be empty"):
        compute_multi_evidence_metrics(["c1"], [{"c1"}, set()], k=2)
    with pytest.raises(ValueError):
        compute_multi_evidence_metrics(["c1"], [{"c1"}], k=0)
    with pytest.raises(ValueError):
        compute_multi_evidence_metrics(["c1"], ["c1"], k=2)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. Insufficient-Evidence Similarity Distribution Stats (US03)
# ---------------------------------------------------------------------------
def test_similarity_stats_empty_input():
    stats = compute_insufficient_evidence_similarity_stats([])
    assert stats == SimilarityDistributionStats(
        count=0,
        mean=None,
        median=None,
        p90=None,
        max=None,
    )


def test_similarity_stats_single_and_small_dataset():
    # n = 1
    one = compute_insufficient_evidence_similarity_stats([0.42])
    assert one.count == 1
    assert one.mean == 0.42
    assert one.median == 0.42
    assert one.p90 == 0.42
    assert one.max == 0.42

    # n = 4 (unsorted input): sorted = [0.1, 0.2, 0.5, 0.8]
    # mean = 1.6 / 4 = 0.4
    # median = (0.2 + 0.5) / 2 = 0.35
    # p90: pos = 0.9 * 3 = 2.7 -> 0.5 + 0.7 * (0.8 - 0.5) = 0.71
    # max = 0.8
    four = compute_insufficient_evidence_similarity_stats([0.5, 0.1, 0.8, 0.2])
    assert four.count == 4
    assert four.mean == pytest.approx(0.4)
    assert four.median == pytest.approx(0.35)
    assert four.p90 == pytest.approx(0.71)
    assert four.max == pytest.approx(0.8)


@pytest.mark.parametrize(
    "bad_values",
    [
        [0.5, float("nan")],
        [0.5, float("inf")],
        [0.5, True],
        "0.5",
    ],
)
def test_similarity_stats_rejects_invalid_inputs(bad_values):
    with pytest.raises(ValueError):
        compute_insufficient_evidence_similarity_stats(bad_values)


# ---------------------------------------------------------------------------
# 4. Dataset Parser & Generated eval/v2/dataset_v2.json Integrity
# ---------------------------------------------------------------------------
def test_parse_source_pages_handles_endash_commas_and_ranges():
    assert parse_source_pages("28–29") == [28, 29]
    assert parse_source_pages("9, 28–29, 32") == [9, 28, 29, 32]
    assert parse_source_pages("9-11, 10–12") == [9, 10, 11, 12]  # không trùng lặp
    assert parse_source_pages("") == []


def test_parse_source_pages_rejects_invalid_tokens():
    with pytest.raises(ValueError):
        parse_source_pages("29–28")  # ngược khoảng
    with pytest.raises(ValueError):
        parse_source_pages("trang 5")


def test_parse_expected_keywords():
    assert parse_expected_keywords("7480201; 160; 753.900 đồng/tín chỉ") == [
        "7480201",
        "160",
        "753.900 đồng/tín chỉ",
    ]


def test_exported_v2_dataset_json_matches_ground_truth_rules():
    dataset_path = Path("eval/v2/dataset_v2.json")
    assert dataset_path.exists()

    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert data["total_questions"] == 100
    assert data["answerability_distribution"] == {
        "answerable": 50,
        "partially_answerable": 25,
        "insufficient_evidence": 25,
    }
    assert len(data["questions"]) == 100

    # Không tự điền expected_chunk_ids và parse đầy đủ source_pages (không tự thu hẹp)
    for item in data["questions"]:
        assert item["expected_chunk_ids"] is None
        assert len(item["source_pages_parsed"]) >= 1
        assert len(item["expected_keywords_parsed"]) >= 1

    # Kiểm tra Q001 cụ thể
    q1 = data["questions"][0]
    assert q1["question_id"] == "Q001"
    assert q1["source_pages"] == "28–29"
    assert q1["source_pages_parsed"] == [28, 29]

    # Xác nhận hàm convert đọc trực tiếp từ Excel khớp 100% với JSON đã xuất (khi file Excel có mặt ở local)
    excel_candidates = [
        Path("data/ground_truth_100_cau_hoi_tuyen_sinh_2026.xlsx"),
        Path("ground_truth_100_cau_hoi_tuyen_sinh_2026.xlsx"),
    ]
    excel_path = next((p for p in excel_candidates if p.exists()), None)
    if excel_path is not None:
        live = convert_ground_truth_xlsx_to_v2_dataset(excel_path)
        assert live == data

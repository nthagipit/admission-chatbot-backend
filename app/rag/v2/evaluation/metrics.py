from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class MultiEvidenceMetrics:
    """Kết quả đánh giá cho câu hỏi cần nhiều nhóm bằng chứng (evidence groups)."""

    k: int
    total_groups: int
    retrieved_groups: int
    multi_recall_at_k: float
    full_coverage_at_k: float


@dataclass(frozen=True)
class SimilarityDistributionStats:
    """Thống kê phân phối top-1 similarity cho nhóm insufficient_evidence (US03)."""

    count: int
    mean: float | None
    median: float | None
    p90: float | None
    max: float | None


def _validate_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")
    return k


def _validate_retrieved_chunk_ids(retrieved_chunk_ids: Sequence[str]) -> list[str]:
    if not isinstance(retrieved_chunk_ids, Sequence) or isinstance(
        retrieved_chunk_ids, (str, bytes, bytearray)
    ):
        raise ValueError("retrieved_chunk_ids must be a sequence of chunk ID strings.")

    validated: list[str] = []
    seen: set[str] = set()
    for idx, cid in enumerate(retrieved_chunk_ids):
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError(f"retrieved_chunk_ids[{idx}] must be a non-empty string.")
        if cid in seen:
            raise ValueError(f"Duplicate chunk_id detected in retrieved_chunk_ids: {cid!r}")
        seen.add(cid)
        validated.append(cid)
    return validated


def _validate_relevant_chunk_ids(relevant_chunk_ids: Collection[str]) -> set[str]:
    if not isinstance(relevant_chunk_ids, Collection) or isinstance(
        relevant_chunk_ids, (str, bytes, bytearray)
    ):
        raise ValueError("relevant_chunk_ids must be a collection of chunk ID strings.")

    if not relevant_chunk_ids:
        raise ValueError("relevant_chunk_ids must not be empty.")

    validated: set[str] = set()
    for cid in relevant_chunk_ids:
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError("Each item in relevant_chunk_ids must be a non-empty string.")
        validated.add(cid)
    return validated


def compute_recall_at_k(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: Collection[str],
    k: int,
) -> float:
    """
    Tính chunk-level Recall@K = |top_k ∩ relevant| / |relevant|.

    Lưu ý:
    - Đo tỷ lệ chunk relevant xuất hiện trong top-K.
    - KHÔNG làm tròn kết quả.
    - Dùng compute_multi_evidence_metrics() nếu cần đánh giá theo evidence group.
    """
    _validate_k(k)
    retrieved = _validate_retrieved_chunk_ids(retrieved_chunk_ids)
    relevant = _validate_relevant_chunk_ids(relevant_chunk_ids)

    top_k = retrieved[:k]
    hits = sum(1 for cid in top_k if cid in relevant)
    return hits / len(relevant)


def compute_mrr_at_k(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: Collection[str],
    k: int,
) -> float:
    """
    Tính MRR@K (Reciprocal Rank cho 1 câu hỏi) = 1 / rank_1 nếu có chunk relevant
    trong top-K, ngược lại bằng 0.0.
    """
    _validate_k(k)
    retrieved = _validate_retrieved_chunk_ids(retrieved_chunk_ids)
    relevant = _validate_relevant_chunk_ids(relevant_chunk_ids)

    for rank, cid in enumerate(retrieved[:k], start=1):
        if cid in relevant:
            return 1.0 / rank
    return 0.0


def compute_precision_at_k(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: Collection[str],
    k: int,
) -> float:
    """
    Tính Context Precision@K = |top_k ∩ relevant| / k.

    Quy ước: mẫu số luôn là k (kể cả khi số kết quả trả về < k) để không
    làm tăng giả tạo Precision@K khi retriever trả ít hơn k chunks.
    """
    _validate_k(k)
    retrieved = _validate_retrieved_chunk_ids(retrieved_chunk_ids)
    relevant = _validate_relevant_chunk_ids(relevant_chunk_ids)

    top_k = retrieved[:k]
    hits = sum(1 for cid in top_k if cid in relevant)
    return hits / k


def compute_multi_evidence_metrics(
    retrieved_chunk_ids: Sequence[str],
    evidence_groups: Sequence[Collection[str]],
    k: int,
) -> MultiEvidenceMetrics:
    """
    Tính MultiRecall@K và Full-Coverage@K theo từng evidence group bắt buộc.

    Quy tắc:
    - Mỗi evidence group chứa các chunk_id có thể thay thế nhau cho cùng một mảnh bằng chứng.
    - Một group được tính là retrieved nếu có ÍT NHẤT 1 chunk thuộc group xuất hiện trong top-K.
    - Nhiều chunk cùng thuộc 1 group trong top-K chỉ tính là 1 group (không cộng dồn).
    - multi_recall_at_k = retrieved_groups / total_groups.
    - full_coverage_at_k = 1.0 nếu retrieved_groups == total_groups, ngược lại 0.0.
    """
    _validate_k(k)
    retrieved = _validate_retrieved_chunk_ids(retrieved_chunk_ids)

    if not isinstance(evidence_groups, Sequence) or isinstance(
        evidence_groups, (str, bytes, bytearray)
    ):
        raise ValueError("evidence_groups must be a non-empty sequence of chunk ID collections.")
    if not evidence_groups:
        raise ValueError("evidence_groups must not be empty.")

    validated_groups: list[set[str]] = []
    for group_idx, group in enumerate(evidence_groups):
        if not isinstance(group, Collection) or isinstance(group, (str, bytes, bytearray)):
            raise ValueError(f"evidence_groups[{group_idx}] must be a collection of chunk IDs.")
        if not group:
            raise ValueError(f"evidence_groups[{group_idx}] must not be empty.")
        group_set: set[str] = set()
        for cid in group:
            if not isinstance(cid, str) or not cid.strip():
                raise ValueError(
                    f"Each chunk_id in evidence_groups[{group_idx}] must be a non-empty string."
                )
            group_set.add(cid)
        validated_groups.append(group_set)

    top_k_set = set(retrieved[:k])
    retrieved_group_count = sum(
        1 for group_set in validated_groups if any(cid in top_k_set for cid in group_set)
    )
    total_groups = len(validated_groups)

    return MultiEvidenceMetrics(
        k=k,
        total_groups=total_groups,
        retrieved_groups=retrieved_group_count,
        multi_recall_at_k=retrieved_group_count / total_groups,
        full_coverage_at_k=1.0 if retrieved_group_count == total_groups else 0.0,
    )


def _linear_percentile(sorted_values: list[float], percentile: float) -> float:
    """Tính phân vị theo nội suy tuyến tính chuẩn (tương đương numpy.percentile method='linear')."""
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    pos = percentile * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    weight = pos - lo
    return sorted_values[lo] + weight * (sorted_values[hi] - sorted_values[lo])


def compute_insufficient_evidence_similarity_stats(
    top1_similarities: Sequence[float],
) -> SimilarityDistributionStats:
    """
    Thống kê phân phối top-1 similarity cho nhóm câu hỏi insufficient_evidence (US03):
    mean, median, p90, max. Không làm tròn bên trong hàm.
    """
    if not isinstance(top1_similarities, Sequence) or isinstance(
        top1_similarities, (str, bytes, bytearray)
    ):
        raise ValueError("top1_similarities must be a sequence of finite numbers.")

    if not top1_similarities:
        return SimilarityDistributionStats(
            count=0,
            mean=None,
            median=None,
            p90=None,
            max=None,
        )

    cleaned: list[float] = []
    for idx, val in enumerate(top1_similarities):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"top1_similarities[{idx}] must be a finite number.")
        cleaned.append(float(val))

    sorted_vals = sorted(cleaned)
    n = len(sorted_vals)
    mean_val = sum(sorted_vals) / n
    median_val = _linear_percentile(sorted_vals, 0.5)
    p90_val = _linear_percentile(sorted_vals, 0.9)
    max_val = sorted_vals[-1]

    return SimilarityDistributionStats(
        count=n,
        mean=mean_val,
        median=median_val,
        p90=p90_val,
        max=max_val,
    )

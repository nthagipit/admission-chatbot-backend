from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

# Ensure project root is importable when executed as a standalone script
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.rag.v2.evaluation.metrics import (
    compute_insufficient_evidence_similarity_stats,
    compute_mrr_at_k,
    compute_multi_evidence_metrics,
    compute_precision_at_k,
    compute_recall_at_k,
)

DEFAULT_LABELS_PATH = Path("eval/v2/relevance_labels.json")
DEFAULT_RAW_RETRIEVAL_PATH = Path("eval/v2/runs/baseline_20261206_171504_raw_retrievals.json")
DEFAULT_JSON_SUMMARY_PATH = Path("eval/v2/runs/baseline_pilot30_eval_summary.json")
DEFAULT_MD_REPORT_PATH = Path("eval/v2/runs/baseline_pilot30_eval_report.md")
SCHEMA_VERSION = "v2.eval.retrieval_report.1"
KS: tuple[int, ...] = (3, 5, 10)


def _atomic_write_utf8(content: str, output_path: Path) -> Path:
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


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _compute_single_question_metrics(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    *,
    ks: tuple[int, ...] = KS,
) -> dict[str, dict[str, float]]:
    """
    Tính Hit@K, Recall@K (trên Top-10 pool), MRR@K, Precision@K cho 1 câu có bằng chứng.
    Nếu relevant_ids rỗng (retrieval miss hoàn toàn trong Top-10), mọi metric = 0.0.
    """
    out: dict[str, dict[str, float]] = {}
    for k in ks:
        if not relevant_ids:
            out[str(k)] = {
                "hit": 0.0,
                "recall": 0.0,
                "mrr": 0.0,
                "precision": 0.0,
            }
        else:
            recall = compute_recall_at_k(retrieved_ids, relevant_ids, k=k)
            mrr = compute_mrr_at_k(retrieved_ids, relevant_ids, k=k)
            precision = compute_precision_at_k(retrieved_ids, relevant_ids, k=k)
            out[str(k)] = {
                "hit": 1.0 if mrr > 0.0 else 0.0,
                "recall": recall,
                "mrr": mrr,
                "precision": precision,
            }
    return out


def _compute_group_metrics_with_missing_groups(
    retrieved_ids: list[str],
    evidence_groups: list[dict[str, Any]],
    *,
    ks: tuple[int, ...] = KS,
) -> dict[str, dict[str, float]] | None:
    """
    Tính MultiRecall@K và Full-Coverage@K cho các câu có evidence_groups.
    Xử lý minh bạch trường hợp một group bắt buộc không có chunk nào trong Top-10
    (relevant_chunk_ids == []): group đó được tính là chưa retrieved (0) trong tử số
    nhưng vẫn giữ trong tổng số groups ở mẫu số.
    """
    if not evidence_groups:
        return None

    total_groups = len(evidence_groups)
    non_empty_groups = [
        set(grp.get("relevant_chunk_ids") or [])
        for grp in evidence_groups
        if grp.get("relevant_chunk_ids")
    ]

    out: dict[str, dict[str, float]] = {}
    for k in ks:
        if not non_empty_groups:
            retrieved_groups = 0
        else:
            # Dùng compute_multi_evidence_metrics trên các nhóm có chunk_id,
            # sau đó chia cho total_groups (bao gồm cả nhóm thiếu trong Top-10)
            partial_res = compute_multi_evidence_metrics(
                retrieved_ids, non_empty_groups, k=k
            )
            retrieved_groups = partial_res.retrieved_groups

        out[str(k)] = {
            "total_groups": float(total_groups),
            "retrieved_groups": float(retrieved_groups),
            "multi_recall": retrieved_groups / total_groups,
            "full_coverage": 1.0 if retrieved_groups == total_groups else 0.0,
        }
    return out


def evaluate_retrieval_labels(
    labels_data: dict[str, Any],
    raw_retrieval_data: dict[str, Any],
    *,
    scope: str = "pilot",
    include_needs_review: bool = True,
) -> dict[str, Any]:
    """
    Đánh giá Retrieval Baseline V2 từ human relevance labels + raw retrieval output.
    - Tách biệt rõ:
      1) Evidence-bearing questions (`evidence_in_document` + `partial_evidence_in_document`)
         -> Hit@K, Pool-Recall@K, MRR@K, Context Precision@K (Strict & Lenient)
         -> MultiRecall@K & Full-Coverage@K (trên các câu có evidence_groups)
      2) No-evidence questions (`no_evidence_in_document`)
         -> Thống kê phân phối top-1 similarity (US03), KHÔNG đưa vào Recall/MRR/Precision.
    """
    raw_by_qid = {r["question_id"]: r for r in raw_retrieval_data["results"]}
    pilot_ids = set(labels_data.get("pilot_question_ids") or [])

    allowed_statuses = {"labeled", "needs_review"} if include_needs_review else {"labeled"}

    selected_items: list[dict[str, Any]] = []
    for item in labels_data["labels"]:
        if scope == "pilot" and pilot_ids and item["question_id"] not in pilot_ids:
            continue
        if item.get("labeling_status") not in allowed_statuses:
            continue
        # Bỏ qua nếu vẫn còn chunk chưa gán nhãn hoặc chưa có availability
        if item.get("evidence_availability") is None:
            continue
        if any(cl.get("relevance") is None for cl in item["chunk_labels"]):
            continue
        selected_items.append(item)

    if not selected_items:
        raise ValueError("No eligible fully-labeled questions found for evaluation.")

    evidence_bearing_records: list[dict[str, Any]] = []
    no_evidence_records: list[dict[str, Any]] = []
    evidence_bearing_top1_sims: list[float] = []
    no_evidence_top1_sims: list[float] = []

    for item in selected_items:
        qid = item["question_id"]
        raw_r = raw_by_qid.get(qid)
        if raw_r is None:
            raise ValueError(f"Question {qid!r} missing from raw retrieval JSON.")

        retrieved_chunks = raw_r["retrieved_chunks"]
        retrieved_ids = [c["chunk_id"] for c in retrieved_chunks]
        top1_sim = float(retrieved_chunks[0]["similarity"]) if retrieved_chunks else None

        strict_rel = {
            cl["chunk_id"] for cl in item["chunk_labels"] if cl.get("relevance") == "relevant"
        }
        lenient_rel = {
            cl["chunk_id"]
            for cl in item["chunk_labels"]
            if cl.get("relevance") in ("relevant", "partially_relevant")
        }

        avail = item["evidence_availability"]
        if avail == "no_evidence_in_document":
            if top1_sim is not None:
                no_evidence_top1_sims.append(top1_sim)
            no_evidence_records.append(
                {
                    "question_id": qid,
                    "category": item["category"],
                    "labeling_status": item["labeling_status"],
                    "top1_similarity": top1_sim,
                    "partially_relevant_count": len(lenient_rel - strict_rel),
                    "relevant_count": len(strict_rel),
                }
            )
            continue

        if top1_sim is not None:
            evidence_bearing_top1_sims.append(top1_sim)

        strict_metrics = _compute_single_question_metrics(retrieved_ids, strict_rel)
        lenient_metrics = _compute_single_question_metrics(retrieved_ids, lenient_rel)
        group_metrics = _compute_group_metrics_with_missing_groups(
            retrieved_ids, item.get("evidence_groups") or []
        )

        # Tìm rank đầu tiên của strict relevant chunk (nếu có)
        first_rel_rank = next(
            (idx for idx, cid in enumerate(retrieved_ids, start=1) if cid in strict_rel),
            None,
        )

        evidence_bearing_records.append(
            {
                "question_id": qid,
                "question": item["question"],
                "category": item["category"],
                "answerability": item["answerability"],
                "labeling_status": item["labeling_status"],
                "evidence_availability": avail,
                "top1_similarity": top1_sim,
                "strict_relevant_count": len(strict_rel),
                "partially_relevant_count": len(lenient_rel - strict_rel),
                "first_relevant_rank": first_rel_rank,
                "strict": strict_metrics,
                "lenient": lenient_metrics,
                "evidence_groups": group_metrics,
            }
        )

    def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
        agg: dict[str, Any] = {"count": len(records), "strict": {}, "lenient": {}}
        for mode in ("strict", "lenient"):
            for k in KS:
                ks_str = str(k)
                agg[mode][f"@{k}"] = {
                    "hit": _mean([r[mode][ks_str]["hit"] for r in records]),
                    "recall": _mean([r[mode][ks_str]["recall"] for r in records]),
                    "mrr": _mean([r[mode][ks_str]["mrr"] for r in records]),
                    "precision": _mean([r[mode][ks_str]["precision"] for r in records]),
                }

        with_groups = [r for r in records if r["evidence_groups"] is not None]
        agg["evidence_groups_subset"] = {
            "count": len(with_groups),
            "metrics": {
                f"@{k}": {
                    "multi_recall": _mean(
                        [r["evidence_groups"][str(k)]["multi_recall"] for r in with_groups]
                    ),
                    "full_coverage": _mean(
                        [r["evidence_groups"][str(k)]["full_coverage"] for r in with_groups]
                    ),
                }
                for k in KS
            },
        }
        return agg

    by_category_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in evidence_bearing_records:
        by_category_raw[rec["category"]].append(rec)

    by_category = {cat: _aggregate(recs) for cat, recs in by_category_raw.items()}

    no_ev_stats = compute_insufficient_evidence_similarity_stats(no_evidence_top1_sims)
    ev_stats = compute_insufficient_evidence_similarity_stats(evidence_bearing_top1_sims)

    # Danh sách failure cases (Hit@10 == 0 hoặc Full-Coverage@10 == 0)
    failure_cases = [
        {
            "question_id": r["question_id"],
            "category": r["category"],
            "question": r["question"],
            "labeling_status": r["labeling_status"],
            "strict_relevant_count": r["strict_relevant_count"],
            "partially_relevant_count": r["partially_relevant_count"],
            "first_relevant_rank": r["first_relevant_rank"],
            "top1_similarity": r["top1_similarity"],
            "failure_type": (
                "complete_miss_top10"
                if r["strict_relevant_count"] == 0
                else (
                    "missing_evidence_group"
                    if (
                        r["evidence_groups"] is not None
                        and r["evidence_groups"]["10"]["full_coverage"] < 1.0
                    )
                    else "low_rank_outside_top3"
                )
            ),
        }
        for r in evidence_bearing_records
        if (
            r["strict_relevant_count"] == 0
            or (
                r["evidence_groups"] is not None
                and r["evidence_groups"]["10"]["full_coverage"] < 1.0
            )
            or (r["first_relevant_rank"] is not None and r["first_relevant_rank"] > 3)
        )
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "document_id": labels_data["document_id"],
        "raw_run_id": labels_data["raw_run_id"],
        "scope": scope,
        "include_needs_review": include_needs_review,
        "evaluated_total": len(selected_items),
        "evidence_bearing_count": len(evidence_bearing_records),
        "no_evidence_count": len(no_evidence_records),
        "overall": _aggregate(evidence_bearing_records),
        "by_category": by_category,
        "similarity_comparison": {
            "evidence_bearing_top1": {
                "count": ev_stats.count,
                "mean": ev_stats.mean,
                "median": ev_stats.median,
                "p90": ev_stats.p90,
                "max": ev_stats.max,
            },
            "no_evidence_top1": {
                "count": no_ev_stats.count,
                "mean": no_ev_stats.mean,
                "median": no_ev_stats.median,
                "p90": no_ev_stats.p90,
                "max": no_ev_stats.max,
            },
        },
        "failure_cases": failure_cases,
        "per_question_evidence_bearing": evidence_bearing_records,
        "per_question_no_evidence": no_evidence_records,
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    def _fmt(v: float | None) -> str:
        return f"{v:.4f}" if v is not None else "N/A"

    ov = summary["overall"]
    lines: list[str] = [
        "# RAG V2 Vector Retrieval Baseline — Evaluation Report (Pilot 30)",
        "",
        f"- **Document ID (V2):** `{summary['document_id']}`",
        f"- **Raw Run ID:** `{summary['raw_run_id']}`",
        f"- **Tổng câu đánh giá:** `{summary['evaluated_total']}` (`{summary['evidence_bearing_count']}` có bằng chứng, `{summary['no_evidence_count']}` `no_evidence_in_document`)",
        "",
        "## 1. Overall Metrics (Evidence-Bearing Questions)",
        "",
        "| Mode | K | Hit@K | Pool-Recall@K | MRR@K | Context Precision@K |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode in ("strict", "lenient"):
        for k in KS:
            m = ov[mode][f"@{k}"]
            lines.append(
                f"| `{mode}` | {k} | {_fmt(m['hit'])} | {_fmt(m['recall'])} | {_fmt(m['mrr'])} | {_fmt(m['precision'])} |"
            )

    eg = ov["evidence_groups_subset"]
    lines.extend(
        [
            "",
            f"## 2. Evidence-Group Coverage (n = {eg['count']} câu có `evidence_groups`)",
            "",
            "| K | MultiRecall@K | Full-Coverage@K |",
            "|---:|---:|---:|",
        ]
    )
    for k in KS:
        m = eg["metrics"][f"@{k}"]
        lines.append(f"| {k} | {_fmt(m['multi_recall'])} | {_fmt(m['full_coverage'])} |")

    lines.extend(
        [
            "",
            "## 3. Breakdown by Category (Strict — `relevant` only)",
            "",
            "| Category | n | Hit@3 | Hit@5 | Hit@10 | MRR@10 | Precision@5 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cat, data in summary["by_category"].items():
        s = data["strict"]
        lines.append(
            f"| {cat} | {data['count']} | {_fmt(s['@3']['hit'])} | {_fmt(s['@5']['hit'])} | "
            f"{_fmt(s['@10']['hit'])} | {_fmt(s['@10']['mrr'])} | {_fmt(s['@5']['precision'])} |"
        )

    sim_cmp = summary["similarity_comparison"]
    lines.extend(
        [
            "",
            "## 4. Top-1 Similarity Distribution (US03 Abstention Signal)",
            "",
            "| Group | n | Mean | Median | P90 | Max |",
            "|---|---:|---:|---:|---:|---:|",
            f"| Evidence-bearing | {sim_cmp['evidence_bearing_top1']['count']} | {_fmt(sim_cmp['evidence_bearing_top1']['mean'])} | {_fmt(sim_cmp['evidence_bearing_top1']['median'])} | {_fmt(sim_cmp['evidence_bearing_top1']['p90'])} | {_fmt(sim_cmp['evidence_bearing_top1']['max'])} |",
            f"| No-evidence (`no_evidence_in_document`) | {sim_cmp['no_evidence_top1']['count']} | {_fmt(sim_cmp['no_evidence_top1']['mean'])} | {_fmt(sim_cmp['no_evidence_top1']['median'])} | {_fmt(sim_cmp['no_evidence_top1']['p90'])} | {_fmt(sim_cmp['no_evidence_top1']['max'])} |",
            "",
            f"## 5. Failure & Low-Rank Cases ({len(summary['failure_cases'])} câu)",
            "",
            "| ID | Category | Failure Type | First Rank | Rel / Part | Top-1 Sim |",
            "|---|---|---|---:|---|---:|",
        ]
    )
    for fc in summary["failure_cases"]:
        rank_str = str(fc["first_relevant_rank"]) if fc["first_relevant_rank"] is not None else "MISS"
        lines.append(
            f"| {fc['question_id']} | {fc['category']} | `{fc['failure_type']}` | {rank_str} | "
            f"{fc['strict_relevant_count']} / {fc['partially_relevant_count']} | {_fmt(fc['top1_similarity'])} |"
        )

    return "\n".join(lines).rstrip() + "\n"


def run_evaluation(
    *,
    labels_path: Path = DEFAULT_LABELS_PATH,
    raw_retrieval_path: Path = DEFAULT_RAW_RETRIEVAL_PATH,
    json_output_path: Path = DEFAULT_JSON_SUMMARY_PATH,
    md_output_path: Path = DEFAULT_MD_REPORT_PATH,
    scope: str = "pilot",
    include_needs_review: bool = True,
) -> tuple[dict[str, Any], Path, Path]:
    labels_data = json.loads(labels_path.read_text(encoding="utf-8"))
    raw_data = json.loads(raw_retrieval_path.read_text(encoding="utf-8"))

    summary = evaluate_retrieval_labels(
        labels_data,
        raw_data,
        scope=scope,
        include_needs_review=include_needs_review,
    )
    md_report = render_markdown_report(summary)

    _atomic_write_utf8(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        json_output_path,
    )
    _atomic_write_utf8(md_report, md_output_path)
    return summary, json_output_path, md_output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG V2 Retrieval Baseline from human labels.")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH)
    parser.add_argument("--raw-retrieval", type=Path, default=DEFAULT_RAW_RETRIEVAL_PATH)
    parser.add_argument("--json-output", type=Path, default=DEFAULT_JSON_SUMMARY_PATH)
    parser.add_argument("--md-output", type=Path, default=DEFAULT_MD_REPORT_PATH)
    parser.add_argument("--scope", choices=("pilot", "all"), default="pilot")
    parser.add_argument("--labeled-only", action="store_true")
    args = parser.parse_args()

    summary, j_out, m_out = run_evaluation(
        labels_path=args.labels,
        raw_retrieval_path=args.raw_retrieval,
        json_output_path=args.json_output,
        md_output_path=args.md_output,
        scope=args.scope,
        include_needs_review=not args.labeled_only,
    )
    ov_strict = summary["overall"]["strict"]
    print(
        f"EVAL DONE | total={summary['evaluated_total']} (ev={summary['evidence_bearing_count']}, no_ev={summary['no_evidence_count']}) "
        f"| Hit@3={ov_strict['@3']['hit']:.4f} | Hit@5={ov_strict['@5']['hit']:.4f} | Hit@10={ov_strict['@10']['hit']:.4f} "
        f"| MRR@10={ov_strict['@10']['mrr']:.4f} | P@5={ov_strict['@5']['precision']:.4f}"
    )
    print(f"OUTPUTS | json={j_out.as_posix()} | md={m_out.as_posix()}")


if __name__ == "__main__":
    main()

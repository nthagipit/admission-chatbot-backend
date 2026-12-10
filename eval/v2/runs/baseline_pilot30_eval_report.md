# RAG V2 Vector Retrieval Baseline — Evaluation Report (Pilot 30)

- **Document ID (V2):** `7327c32d-e085-4382-bdaf-7d7ccdadb8ca`
- **Raw Run ID:** `baseline_20261206_171504`
- **Tổng câu đánh giá:** `30` (`27` có bằng chứng, `3` `no_evidence_in_document`)

## 1. Overall Metrics (Evidence-Bearing Questions)

| Mode | K | Hit@K | Pool-Recall@K | MRR@K | Context Precision@K |
|---|---:|---:|---:|---:|---:|
| `strict` | 3 | 0.5926 | 0.4511 | 0.4815 | 0.2840 |
| `strict` | 5 | 0.6667 | 0.5882 | 0.4981 | 0.2370 |
| `strict` | 10 | 0.7778 | 0.7778 | 0.5149 | 0.1667 |
| `lenient` | 3 | 0.9630 | 0.4679 | 0.8765 | 0.6543 |
| `lenient` | 5 | 0.9630 | 0.6281 | 0.8765 | 0.5704 |
| `lenient` | 10 | 1.0000 | 1.0000 | 0.8812 | 0.4815 |

## 2. Evidence-Group Coverage (n = 20 câu có `evidence_groups`)

| K | MultiRecall@K | Full-Coverage@K |
|---:|---:|---:|
| 3 | 0.7333 | 0.6000 |
| 5 | 0.8750 | 0.8500 |
| 10 | 0.9000 | 0.8500 |

## 3. Breakdown by Category (Strict — `relevant` only)

| Category | n | Hit@3 | Hit@5 | Hit@10 | MRR@10 | Precision@5 |
|---|---:|---:|---:|---:|---:|---:|
| Học phí | 5 | 0.8000 | 0.8000 | 1.0000 | 0.7000 | 0.2400 |
| Điểm chuẩn | 4 | 0.5000 | 0.5000 | 0.7500 | 0.5357 | 0.1000 |
| Mã ngành | 4 | 0.5000 | 0.7500 | 0.7500 | 0.3833 | 0.3000 |
| Chỉ tiêu | 5 | 0.8000 | 0.8000 | 0.8000 | 0.6000 | 0.3600 |
| Phương thức xét tuyển | 5 | 0.4000 | 0.4000 | 0.6000 | 0.4286 | 0.1200 |
| Tổng hợp đa tài liệu | 4 | 0.5000 | 0.7500 | 0.7500 | 0.3958 | 0.3000 |

## 4. Top-1 Similarity Distribution (US03 Abstention Signal)

| Group | n | Mean | Median | P90 | Max |
|---|---:|---:|---:|---:|---:|
| Evidence-bearing | 27 | 0.7344 | 0.7388 | 0.7660 | 0.7818 |
| No-evidence (`no_evidence_in_document`) | 3 | 0.6928 | 0.6868 | 0.7058 | 0.7106 |

## 5. Failure & Low-Rank Cases (12 câu)

| ID | Category | Failure Type | First Rank | Rel / Part | Top-1 Sim |
|---|---|---|---:|---|---:|
| Q001 | Học phí | `low_rank_outside_top3` | 6 | 2 / 4 | 0.7704 |
| Q023 | Điểm chuẩn | `complete_miss_top10` | MISS | 0 / 1 | 0.7242 |
| Q030 | Điểm chuẩn | `missing_evidence_group` | 7 | 3 / 4 | 0.6720 |
| Q041 | Mã ngành | `low_rank_outside_top3` | 5 | 2 / 1 | 0.7249 |
| Q045 | Mã ngành | `complete_miss_top10` | MISS | 0 / 10 | 0.7415 |
| Q050 | Chỉ tiêu | `missing_evidence_group` | 2 | 2 / 3 | 0.7106 |
| Q053 | Chỉ tiêu | `complete_miss_top10` | MISS | 0 / 10 | 0.7309 |
| Q061 | Phương thức xét tuyển | `complete_miss_top10` | MISS | 0 / 10 | 0.7818 |
| Q066 | Phương thức xét tuyển | `complete_miss_top10` | MISS | 0 / 6 | 0.6868 |
| Q080 | Phương thức xét tuyển | `low_rank_outside_top3` | 7 | 1 / 3 | 0.6942 |
| Q095 | Tổng hợp đa tài liệu | `complete_miss_top10` | MISS | 0 / 2 | 0.7623 |
| Q100 | Tổng hợp đa tài liệu | `low_rank_outside_top3` | 4 | 1 / 4 | 0.7643 |

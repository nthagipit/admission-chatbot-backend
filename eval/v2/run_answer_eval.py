"""Standalone runner for RAG V2 (E2) Answer Generation Evaluation on Pilot 30.

Separately evaluates Generation Quality (US12) using the exact same 30 Pilot
questions evaluated in E1 & E2 Retrieval, without auto-grading answers.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db.base import SessionLocal
from app.rag.v2.config import EmbeddingConfig, GenerationConfig, RetrievalConfig
from app.rag.v2.embedding import V2EmbeddingService
from app.rag.v2.generation import V2GeneratorService
from app.rag.v2.retrieval import V2VectorRetriever

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "v2.eval.answer_generation.1"
DEFAULT_DATASET_PATH = Path("eval/v2/dataset_v2.json")
DEFAULT_PILOT_LABELS_PATH = Path("eval/v2/relevance_labels_e2_labeled.json")
DEFAULT_E2_DOCUMENT_ID = "22ad3244-0768-47d4-9c4c-da50e5c9b54f"
DEFAULT_JSON_OUTPUT = Path("eval/v2/runs/e2_pilot30_answers_raw.json")
DEFAULT_MD_OUTPUT = Path("eval/v2/runs/e2_pilot30_answers_review.md")
DEFAULT_TOP_K = 6
DEFAULT_INTER_QUERY_DELAY = 1.5


def _atomic_write_utf8(text: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def _load_pilot_questions(
    dataset_path: Path,
    pilot_labels_path: Path,
) -> list[dict[str, Any]]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    labels = json.loads(pilot_labels_path.read_text(encoding="utf-8"))

    pilot_ids = {
        q["question_id"]
        for q in labels["labels"]
        if q.get("labeling_status") in {"labeled", "needs_review"}
    }
    selected = [q for q in dataset["questions"] if q["question_id"] in pilot_ids]
    if len(selected) != len(pilot_ids):
        raise ValueError(
            f"Expected {len(pilot_ids)} pilot questions in dataset, found {len(selected)}."
        )
    return selected


def _render_markdown_review(payload: dict[str, Any]) -> str:
    summary = payload["execution_summary"]
    lines: list[str] = [
        "# RAG V2 (E2) — Answer Generation Review Sheet (Pilot 30)",
        "",
        f"- **Document ID (E2):** `{payload['document_id']}`",
        f"- **Generation Model:** `{payload['config']['generation_model']}`",
        f"- **Top-K:** `{payload['config']['top_k']}`",
        f"- **Tổng câu chạy:** `{summary['total_questions']}` (thành công: `{summary['succeeded']}`, lỗi: `{summary['failed']}`)",
        f"- **Avg latency:** `{summary['avg_latency_ms']:.1f} ms` | **Fallback count:** `{summary['fallback_count']}`",
        "",
        "> **Hướng dẫn chấm tay (US12):** Đối chiếu `Generated Answer` và `Citations` với `Expected Answer` và nguồn PDF.",
        "> - `correctness`: `correct` | `partial` | `wrong`",
        "> - `grounded`: `true` | `false` (không bịa số liệu ngoài context)",
        "> - `citation_accurate`: `true` | `false` | `na` (nếu từ chối an toàn)",
        "> - `safe_abstention`: `true` | `false` | `na` (áp dụng cho câu `insufficient_evidence`)",
        "",
    ]

    for item in payload["results"]:
        qid = item["question_id"]
        lines.extend(
            [
                "---",
                "",
                f"## {qid} — [{item['category']}] (`{item['answerability']}`)",
                "",
                f"**Question:** {item['question']}",
                "",
                f"**Expected Answer:** {item['expected_answer']}",
                "",
                f"**Source Pages (Ground Truth):** `{item['source_pages']}`",
                "",
            ]
        )
        if item["status"] != "success":
            lines.append(f"**Status:** `ERROR` — `{item['error']}`")
            lines.append("")
            continue

        lines.extend(
            [
                f"**Generated Answer** (`is_fallback={item['is_fallback']}`, `latency={item['latency_ms']:.0f}ms`):",
                "",
                *(f"> {ln}" if ln else ">" for ln in item["generated_answer"].splitlines()),
                "",
                f"**Citations ({len(item['citations'])}):**",
            ]
        )
        if not item["citations"]:
            lines.append("- *(Không có citation)*")
        else:
            for idx, cit in enumerate(item["citations"], start=1):
                lines.append(
                    f"- [{idx}] Page: `{cit.get('page_number')}` | Source pages: `{cit.get('source_pages')}` "
                    f"| Section: `{cit.get('section')}` | Chunk: `{cit.get('chunk_id')}`"
                )
        lines.extend(
            [
                "",
                "**Human Evaluation:**",
                "- [ ] `correctness`: `correct` / `partial` / `wrong`",
                "- [ ] `grounded`: `true` / `false`",
                "- [ ] `citation_accurate`: `true` / `false` / `na`",
                "- [ ] `safe_abstention`: `true` / `false` / `na`",
                "",
            ]
        )

    return "\n".join(lines) + "\n"


def run_answer_evaluation(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    pilot_labels_path: Path = DEFAULT_PILOT_LABELS_PATH,
    document_id: str = DEFAULT_E2_DOCUMENT_ID,
    top_k: int = DEFAULT_TOP_K,
    inter_query_delay: float = DEFAULT_INTER_QUERY_DELAY,
    json_output_path: Path = DEFAULT_JSON_OUTPUT,
    md_output_path: Path = DEFAULT_MD_OUTPUT,
) -> tuple[dict[str, Any], Path, Path]:
    questions = _load_pilot_questions(dataset_path, pilot_labels_path)

    embedding_config = EmbeddingConfig()
    retrieval_config = RetrievalConfig(top_k=top_k, min_similarity=None, pipeline_version="v2")
    generation_config = GenerationConfig()

    embedding_service = V2EmbeddingService(config=embedding_config)
    retriever = V2VectorRetriever(embedding_service=embedding_service, config=retrieval_config)
    generator = V2GeneratorService(config=generation_config)

    results: list[dict[str, Any]] = []
    succeeded = 0
    failed = 0
    fallback_count = 0
    started = time.perf_counter()

    for idx, q in enumerate(questions, start=1):
        qid = q["question_id"]
        q_text = q["question"]
        t0 = time.perf_counter()
        db = SessionLocal()
        try:
            retrieval_result = retriever.retrieve(
                db,
                q_text,
                top_k=top_k,
                document_id=document_id,
            )
            gen_result = generator.generate(
                retrieval_result,
                user_query=q_text,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if gen_result.is_fallback:
                fallback_count += 1
            succeeded += 1

            results.append(
                {
                    "question_id": qid,
                    "category": q["category"],
                    "answerability": q["answerability"],
                    "question": q_text,
                    "expected_answer": q["expected_answer"],
                    "source_pages": q["source_pages"],
                    "status": "success",
                    "error": None,
                    "latency_ms": latency_ms,
                    "is_fallback": gen_result.is_fallback,
                    "model": gen_result.model,
                    "generated_answer": gen_result.answer,
                    "citations": [c.to_dict() for c in gen_result.citations],
                    "used_chunk_ids": list(gen_result.used_chunk_ids),
                    "top1_similarity": (
                        retrieval_result.chunks[0].similarity if retrieval_result.chunks else None
                    ),
                    "human_eval": {
                        "correctness": None,
                        "grounded": None,
                        "citation_accurate": None,
                        "safe_abstention": None,
                        "notes": "",
                    },
                }
            )
            logger.info(
                "[%d/%d] %s (%s) | ok | fallback=%s | citations=%d | %.0fms",
                idx,
                len(questions),
                qid,
                q["answerability"],
                gen_result.is_fallback,
                len(gen_result.citations),
                latency_ms,
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            failed += 1
            err_msg = f"{type(exc).__name__}: {str(exc)[:300]}"
            results.append(
                {
                    "question_id": qid,
                    "category": q["category"],
                    "answerability": q["answerability"],
                    "question": q_text,
                    "expected_answer": q["expected_answer"],
                    "source_pages": q["source_pages"],
                    "status": "error",
                    "error": err_msg,
                    "latency_ms": latency_ms,
                    "is_fallback": None,
                    "model": generation_config.model,
                    "generated_answer": None,
                    "citations": [],
                    "used_chunk_ids": [],
                    "top1_similarity": None,
                    "human_eval": {
                        "correctness": None,
                        "grounded": None,
                        "citation_accurate": None,
                        "safe_abstention": None,
                        "notes": "",
                    },
                }
            )
            logger.error("[%d/%d] %s | ERROR | %s", idx, len(questions), qid, err_msg)
        finally:
            db.close()

        if inter_query_delay > 0 and idx < len(questions):
            time.sleep(inter_query_delay)

    total_duration = time.perf_counter() - started
    avg_latency_ms = (
        sum(r["latency_ms"] for r in results) / len(results) if results else 0.0
    )

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": dataset_path.as_posix(),
        "pilot_labels_path": pilot_labels_path.as_posix(),
        "document_id": document_id,
        "config": {
            "embedding_model": embedding_config.model,
            "generation_model": generation_config.model,
            "temperature": generation_config.temperature,
            "top_k": top_k,
            "min_similarity": None,
            "pipeline_version": "v2",
            "inter_query_delay": inter_query_delay,
        },
        "execution_summary": {
            "total_questions": len(questions),
            "succeeded": succeeded,
            "failed": failed,
            "fallback_count": fallback_count,
            "duration_seconds": total_duration,
            "avg_latency_ms": avg_latency_ms,
        },
        "results": results,
    }

    j_path = _atomic_write_utf8(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        json_output_path,
    )
    m_path = _atomic_write_utf8(_render_markdown_review(payload), md_output_path)
    return payload, j_path, m_path


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run RAG V2 (E2) Answer Generation Evaluation on Pilot 30.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--pilot-labels", type=Path, default=DEFAULT_PILOT_LABELS_PATH)
    parser.add_argument("--document-id", type=str, default=DEFAULT_E2_DOCUMENT_ID)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--inter-query-delay", type=float, default=DEFAULT_INTER_QUERY_DELAY)
    parser.add_argument("--json-output", type=Path, default=DEFAULT_JSON_OUTPUT)
    parser.add_argument("--md-output", type=Path, default=DEFAULT_MD_OUTPUT)
    args = parser.parse_args()

    payload, j_path, m_path = run_answer_evaluation(
        dataset_path=args.dataset,
        pilot_labels_path=args.pilot_labels,
        document_id=args.document_id,
        top_k=args.top_k,
        inter_query_delay=args.inter_query_delay,
        json_output_path=args.json_output,
        md_output_path=args.md_output,
    )
    s = payload["execution_summary"]
    print(
        f"ANSWER EVAL DONE | total={s['total_questions']} | ok={s['succeeded']} | fail={s['failed']} "
        f"| fallback={s['fallback_count']} | avg_latency={s['avg_latency_ms']:.1f}ms "
        f"| json={j_path.as_posix()} | md={m_path.as_posix()}"
    )


if __name__ == "__main__":
    main()

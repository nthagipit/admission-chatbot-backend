from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
from typing import Sequence

# Ensure repository root is importable when invoked as `python scripts/run_rag_v2_local.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.rag.v2.pipeline import (  # noqa: E402
    V2PipelineError,
    run_v2_pipeline,
    write_v2_artifacts,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone RAG V2 local runner (offline: no PostgreSQL, no Supabase, no Gemini). "
            "Runs PDF Extractor V2 + Structural Analysis + V2 ChunkingService and exports JSON artifacts."
        )
    )
    parser.add_argument(
        "--pdf",
        required=True,
        help="Path to a local PDF file.",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Directory where 01_extracted.json, 02_chunks.json, and 03_summary.json will be written.",
    )
    parser.add_argument(
        "--document-id",
        default=None,
        help="Optional document_id to attach to generated ChunkRecords.",
    )
    parser.add_argument(
        "--document-title",
        default=None,
        help="Optional document_title for ContextBuilder (defaults to PDF filename).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    pdf_path = Path(args.pdf)
    out_dir = Path(args.out_dir)

    print(f"[1/3] Validating & extracting PDF (V2): {pdf_path}")
    try:
        result = run_v2_pipeline(
            pdf_path=pdf_path,
            document_id=args.document_id,
            document_title=args.document_title,
        )
        print(
            f"[2/3] Extraction & V2 chunking complete: "
            f"pages={result.total_pages}, "
            f"blocks={result.summary['total_blocks']} "
            f"(text={result.summary['total_text_blocks']}, table={result.summary['total_table_blocks']}), "
            f"chunks={result.summary['total_chunks']} "
            f"(text={result.summary['text_chunk_count']}, table={result.summary['table_chunk_count']})"
        )

        print(f"[3/3] Writing JSON artifacts to: {out_dir}")
        artifact_paths = write_v2_artifacts(result, out_dir)
    except V2PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: Unexpected failure ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1

    print("Artifacts exported:")
    print(f"  - extracted : {artifact_paths['extracted']}")
    print(f"  - chunks    : {artifact_paths['chunks']}")
    print(f"  - summary   : {artifact_paths['summary']}")
    if args.verbose and result.summary.get("warnings"):
        print(f"Warnings ({len(result.summary['warnings'])}):")
        for warn in result.summary["warnings"]:
            print(f"  * {warn}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

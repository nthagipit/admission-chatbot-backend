from __future__ import annotations

import json
import os
from pathlib import Path
import sys

from alembic import command
from alembic.config import Config
from sqlalchemy import text

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tests.postgres_test_config import (  # noqa: E402
    create_test_engine,
    get_validated_test_postgres_url,
)


def run_test_migrations() -> dict:
    test_url = get_validated_test_postgres_url(required=True)
    assert test_url is not None

    engine = create_test_engine(test_url)
    try:
        with engine.begin() as conn:
            db_name = conn.execute(text("SELECT current_database()")).scalar()
            pg_version = conn.execute(text("SELECT version()")).scalar()
            if db_name != "admission_chatbot_concurrency_test":
                raise RuntimeError(
                    f"Connected to unexpected database {db_name!r}; aborting migration."
                )
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

        alembic_ini = ROOT_DIR / "alembic.ini"
        alembic_cfg = Config(str(alembic_ini))
        alembic_cfg.set_main_option("sqlalchemy.url", test_url)
        command.upgrade(alembic_cfg, "head")

        with engine.connect() as conn:
            alembic_version = conn.execute(
                text("SELECT version_num FROM alembic_version")
            ).scalars().all()
            ext_vector = conn.execute(
                text("SELECT extname, extversion FROM pg_extension WHERE extname = 'vector'")
            ).mappings().all()
            file_hash_idx = conn.execute(
                text("""
                    SELECT indexname, indexdef
                    FROM pg_indexes
                    WHERE schemaname = 'public'
                      AND tablename = 'knowledge_documents'
                      AND indexname = 'ix_knowledge_documents_file_hash'
                """)
            ).mappings().all()
            chunk_cols = conn.execute(
                text("""
                    SELECT a.attname AS column_name,
                           pg_catalog.format_type(a.atttypid, a.atttypmod) AS full_type,
                           NOT a.attnotnull AS is_nullable
                    FROM pg_catalog.pg_attribute a
                    JOIN pg_catalog.pg_class c ON a.attrelid = c.oid
                    JOIN pg_catalog.pg_namespace n ON c.relnamespace = n.oid
                    WHERE n.nspname = 'public'
                      AND c.relname = 'document_chunks'
                      AND a.attname IN ('embedding', 'embedding_text')
                      AND a.attnum > 0 AND NOT a.attisdropped
                    ORDER BY a.attname
                """)
            ).mappings().all()
            chunk_constraints = conn.execute(
                text("""
                    SELECT conname, contype, pg_get_constraintdef(c.oid) AS definition
                    FROM pg_constraint c
                    JOIN pg_class t ON c.conrelid = t.oid
                    JOIN pg_namespace n ON t.relnamespace = n.oid
                    WHERE n.nspname = 'public'
                      AND t.relname = 'document_chunks'
                      AND conname IN ('document_chunks_document_id_fkey', 'uq_document_chunk_index')
                    ORDER BY conname
                """)
            ).mappings().all()

        return {
            "database": db_name,
            "pg_version": pg_version,
            "alembic_version": alembic_version,
            "vector_extension": [dict(r) for r in ext_vector],
            "file_hash_unique_index": [dict(r) for r in file_hash_idx],
            "document_chunks_verified_columns": [dict(r) for r in chunk_cols],
            "document_chunks_verified_constraints": [dict(r) for r in chunk_constraints],
        }
    finally:
        engine.dispose()


if __name__ == "__main__":
    if not os.getenv("TEST_POSTGRES_URL"):
        env_test_path = ROOT_DIR / ".env.test"
        if env_test_path.exists():
            from dotenv import dotenv_values

            val = dotenv_values(env_test_path).get("TEST_POSTGRES_URL")
            if val:
                os.environ["TEST_POSTGRES_URL"] = val
    summary = run_test_migrations()
    print(json.dumps(summary, ensure_ascii=False, indent=2))

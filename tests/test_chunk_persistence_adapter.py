from __future__ import annotations

from copy import deepcopy
import math
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from sqlalchemy import (
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

import app.rag.v2.adapters.chunk_persistence_adapter as adapter_mod
from app.models.document_chunk_model import DocumentChunk
from app.rag.v2.schemas.chunk_schema import ChunkMetadata, ChunkRecord, ChunkingResult
from app.rag.v2.adapters.chunk_persistence_adapter import ChunkPersistenceAdapter


# ---------------------------------------------------------------------------
# Helpers & SQLite test-only ORM (never modifies production ORM)
# ---------------------------------------------------------------------------

def _make_vector(seed: float = 0.1, dim: int = 768) -> list[float]:
    return [seed + (i * 1e-4) for i in range(dim)]


def _make_record(
    *,
    chunk_id: str | None = None,
    document_id: str | None = "doc-1",
    chunk_index: int = 0,
    chunk_type: str = "table",
    content: str = "Header: Ngành | Học phí\nCNTT | 20 triệu",
    embedding_text: str = "Tài liệu: Đề án 2026\nMục: Học phí\n\nHeader: Ngành | Học phí\nCNTT | 20 triệu",
    metadata_kwargs: dict[str, Any] | None = None,
) -> ChunkRecord:
    meta_data: dict[str, Any] = {
        "document_id": document_id,
        "section": "Học phí",
        "subsection": "Đào tạo chính quy",
        "page_start": 10,
        "page_end": 11,
        "source_pages": [10, 11],
        "table_id": "t_p10_0",
        "source_table_ids": ["t_p10_0", "t_p11_0"],
        "row_start": 1,
        "row_end": 5,
        "academic_year": "2026",
        "parent_id": "parent-1",
        "header_row_indices": [0],
    }
    if metadata_kwargs is not None:
        meta_data.update(metadata_kwargs)

    return ChunkRecord(
        chunk_id=chunk_id if chunk_id is not None else str(uuid4()),
        document_id=document_id,
        chunk_index=chunk_index,
        chunk_type=chunk_type,  # type: ignore[arg-type]
        content=content,
        embedding_text=embedding_text,
        metadata=ChunkMetadata(**meta_data),
    )


class _TestBase(DeclarativeBase):
    pass


class _TestKnowledgeDocument(_TestBase):
    __tablename__ = "knowledge_documents"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)


class _TestDocumentChunk(_TestBase):
    __tablename__ = "document_chunks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("knowledge_documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    embedding: Mapped[list] = mapped_column(JSON, nullable=False)
    chunk_metadata: Mapped[dict] = mapped_column("metadata", JSON, nullable=False)

    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_document_chunk_index"),
    )


@pytest.fixture()
def sqlite_session() -> Session:
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    _TestBase.metadata.create_all(engine)
    SessionFactory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = SessionFactory()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


# ---------------------------------------------------------------------------
# A. Mapping tests (1–15)
# ---------------------------------------------------------------------------

def test_01_to_05_full_mapping_preserves_content_embedding_text_order_and_standard_fields():
    adapter = ChunkPersistenceAdapter()
    cid0, cid1 = str(uuid4()), str(uuid4())
    r0 = _make_record(chunk_id=cid0, chunk_index=0, chunk_type="text", content="Nội dung 0", embedding_text="Ngữ cảnh 0\n\nNội dung 0")
    r1 = _make_record(chunk_id=cid1, chunk_index=1, chunk_type="table", content="Nội dung 1", embedding_text="Ngữ cảnh 1\n\nNội dung 1")
    v0 = _make_vector(0.1)
    v1 = _make_vector(0.5)

    result = ChunkingResult(
        document_id="doc-1",
        chunks=[r0, r1],
        total_chunks=2,
        text_chunks=1,
        table_chunks=1,
        warnings=[],
    )

    orm_chunks = adapter.build_orm_chunks(
        document_id="doc-1",
        chunks=result,
        embeddings=[v0, v1],
    )

    assert len(orm_chunks) == 2
    assert isinstance(orm_chunks[0], DocumentChunk)
    assert isinstance(orm_chunks[1], DocumentChunk)

    # 1, 2, 3, 4, 13, 14
    assert orm_chunks[0].id == cid0
    assert orm_chunks[0].document_id == "doc-1"
    assert orm_chunks[0].chunk_index == 0
    assert orm_chunks[0].content == "Nội dung 0"
    assert orm_chunks[0].embedding_text == "Ngữ cảnh 0\n\nNội dung 0"
    assert orm_chunks[0].embedding == v0

    assert orm_chunks[1].id == cid1
    assert orm_chunks[1].document_id == "doc-1"
    assert orm_chunks[1].chunk_index == 1
    assert orm_chunks[1].content == "Nội dung 1"
    assert orm_chunks[1].embedding_text == "Ngữ cảnh 1\n\nNội dung 1"
    assert orm_chunks[1].embedding == v1

    # 5. All standard metadata fields preserved
    meta = orm_chunks[1].chunk_metadata
    assert meta["document_id"] == "doc-1"
    assert meta["section"] == "Học phí"
    assert meta["subsection"] == "Đào tạo chính quy"
    assert meta["page_start"] == 10
    assert meta["page_end"] == 11
    assert meta["source_pages"] == [10, 11]
    assert meta["table_id"] == "t_p10_0"
    assert meta["source_table_ids"] == ["t_p10_0", "t_p11_0"]
    assert meta["row_start"] == 1
    assert meta["row_end"] == 5
    assert meta["academic_year"] == "2026"
    assert meta["parent_id"] == "parent-1"
    assert meta["header_row_indices"] == [0]


def test_06_metadata_preserves_extra_fields():
    adapter = ChunkPersistenceAdapter()
    rec = _make_record(
        metadata_kwargs={
            "chain_id": "chain_p31_t0",
            "page": 31,
            "custom_nested": {"tier": 2, "flags": ["a", "b"]},
        }
    )
    meta = adapter.build_metadata(rec, "doc-1")
    assert meta["chain_id"] == "chain_p31_t0"
    assert meta["page"] == 31
    assert meta["custom_nested"] == {"tier": 2, "flags": ["a", "b"]}


def test_07_page_number_from_page_start():
    adapter = ChunkPersistenceAdapter()
    rec = _make_record(metadata_kwargs={"page_start": 12, "page_end": 14, "source_pages": [12, 13, 14]})
    meta = adapter.build_metadata(rec, "doc-1")
    assert meta["page_number"] == 12


def test_08_page_number_fallback_to_source_pages():
    adapter = ChunkPersistenceAdapter()
    rec = _make_record(metadata_kwargs={"page_start": None, "page_end": None, "source_pages": [0, -1, 7, 8]})
    meta = adapter.build_metadata(rec, "doc-1")
    assert meta["page_number"] == 7


def test_09_page_number_none_when_source_pages_empty():
    adapter = ChunkPersistenceAdapter()
    rec = _make_record(metadata_kwargs={"page_start": None, "page_end": None, "source_pages": []})
    meta = adapter.build_metadata(rec, "doc-1")
    assert "page_number" in meta
    assert meta["page_number"] is None


def test_10_existing_page_number_not_overwritten():
    adapter = ChunkPersistenceAdapter()
    rec = _make_record(metadata_kwargs={"page_start": 10, "page_number": 99})
    meta = adapter.build_metadata(rec, "doc-1")
    assert meta["page_number"] == 99


def test_11_existing_content_type_not_overwritten():
    adapter = ChunkPersistenceAdapter()
    rec = _make_record(chunk_type="table", metadata_kwargs={"content_type": "custom_table"})
    meta = adapter.build_metadata(rec, "doc-1")
    assert meta["content_type"] == "custom_table"


def test_12_chunk_id_and_pipeline_version_and_none_metadata_document_id():
    adapter = ChunkPersistenceAdapter(pipeline_version="v2")
    cid = str(uuid4())
    rec = _make_record(
        chunk_id=cid,
        document_id=None,
        chunk_type="text",
        metadata_kwargs={"document_id": None, "section": None},
    )
    meta = adapter.build_metadata(rec, "doc-assigned")
    assert meta["document_id"] == "doc-assigned"
    assert meta["section"] is None
    assert meta["content_type"] == "text"
    assert meta["chunk_id"] == cid
    assert meta["pipeline_version"] == "v2"


def test_15_input_records_and_metadata_not_mutated():
    adapter = ChunkPersistenceAdapter()
    rec = _make_record(
        document_id=None,
        metadata_kwargs={"document_id": None, "chain_id": "c1"},
    )
    snapshot = deepcopy(rec.model_dump())

    _ = adapter.build_orm_chunks(
        document_id="doc-99",
        chunks=[rec],
        embeddings=[_make_vector(0.2)],
    )

    assert rec.model_dump() == snapshot


def test_numpy_like_array_vector_supported_without_requiring_numpy():
    class _FakeArray:
        def __init__(self, data):
            self._data = data

        def tolist(self):
            return list(self._data)

    adapter = ChunkPersistenceAdapter()
    rec = _make_record()
    raw = _make_vector(0.3)
    orm_chunks = adapter.build_orm_chunks(
        document_id="doc-1",
        chunks=[rec],
        embeddings=_FakeArray([_FakeArray(raw)]),
    )
    assert orm_chunks[0].embedding == raw
    assert isinstance(orm_chunks[0].embedding, list)
    assert all(type(x) is float for x in orm_chunks[0].embedding)


# ---------------------------------------------------------------------------
# B. Validation tests (16–35)
# ---------------------------------------------------------------------------

def test_16_empty_chunks_rejected():
    adapter = ChunkPersistenceAdapter()
    with pytest.raises(ValueError, match="chunks"):
        adapter.build_orm_chunks(document_id="doc-1", chunks=[], embeddings=[_make_vector()])

    empty_res = ChunkingResult(document_id="doc-1", chunks=[], total_chunks=0)
    with pytest.raises(ValueError, match="chunks"):
        adapter.build_orm_chunks(document_id="doc-1", chunks=empty_res, embeddings=[_make_vector()])


@pytest.mark.parametrize("bad_doc_id", ["", "   ", None, 123])
def test_17_invalid_document_id_rejected(bad_doc_id):
    adapter = ChunkPersistenceAdapter()
    with pytest.raises(ValueError, match="document_id"):
        adapter.build_orm_chunks(
            document_id=bad_doc_id,  # type: ignore[arg-type]
            chunks=[_make_record(document_id=None, metadata_kwargs={"document_id": None})],
            embeddings=[_make_vector()],
        )


def test_18_record_document_id_mismatch_rejected():
    adapter = ChunkPersistenceAdapter()
    rec = _make_record(document_id="doc-other", metadata_kwargs={"document_id": None})
    with pytest.raises(ValueError, match="document_id"):
        adapter.build_orm_chunks(
            document_id="doc-1",
            chunks=[rec],
            embeddings=[_make_vector()],
        )


def test_19_metadata_document_id_mismatch_rejected():
    adapter = ChunkPersistenceAdapter()
    rec = _make_record(document_id="doc-1", metadata_kwargs={"document_id": "doc-other"})
    with pytest.raises(ValueError, match="document_id"):
        adapter.build_orm_chunks(
            document_id="doc-1",
            chunks=[rec],
            embeddings=[_make_vector()],
        )


@pytest.mark.parametrize("bad_uuid", ["not-a-uuid", "", "   ", "12345"])
def test_20_invalid_uuid_chunk_id_rejected(bad_uuid):
    adapter = ChunkPersistenceAdapter()
    rec = _make_record(chunk_id=bad_uuid)
    with pytest.raises(ValueError, match="UUID"):
        adapter.build_orm_chunks(
            document_id="doc-1",
            chunks=[rec],
            embeddings=[_make_vector()],
        )


@pytest.mark.parametrize("bad_content", ["", "   \n\t  "])
def test_21_empty_content_rejected(bad_content):
    adapter = ChunkPersistenceAdapter()
    rec = _make_record(content=bad_content)
    with pytest.raises(ValueError, match="empty content"):
        adapter.build_orm_chunks(
            document_id="doc-1",
            chunks=[rec],
            embeddings=[_make_vector()],
        )


@pytest.mark.parametrize("bad_emb_text", ["", "   \n  "])
def test_22_empty_embedding_text_rejected(bad_emb_text):
    adapter = ChunkPersistenceAdapter()
    rec = _make_record(embedding_text=bad_emb_text)
    with pytest.raises(ValueError, match="empty embedding_text"):
        adapter.build_orm_chunks(
            document_id="doc-1",
            chunks=[rec],
            embeddings=[_make_vector()],
        )


def test_23_duplicate_chunk_index_rejected():
    adapter = ChunkPersistenceAdapter()
    r0 = _make_record(chunk_index=0)
    r1 = _make_record(chunk_index=0)
    with pytest.raises(ValueError, match="Duplicate chunk_index"):
        adapter.build_orm_chunks(
            document_id="doc-1",
            chunks=[r0, r1],
            embeddings=[_make_vector(0.1), _make_vector(0.2)],
        )


def test_24_empty_embeddings_rejected():
    adapter = ChunkPersistenceAdapter()
    with pytest.raises(ValueError, match="embeddings"):
        adapter.build_orm_chunks(
            document_id="doc-1",
            chunks=[_make_record()],
            embeddings=[],
        )


def test_25_and_35_embedding_count_mismatch_rejected_no_silent_truncate():
    adapter = ChunkPersistenceAdapter()
    r0 = _make_record(chunk_index=0)
    r1 = _make_record(chunk_index=1)

    # Fewer embeddings than chunks
    with pytest.raises(ValueError, match="Embedding count"):
        adapter.build_orm_chunks(
            document_id="doc-1",
            chunks=[r0, r1],
            embeddings=[_make_vector(0.1)],
        )

    # More embeddings than chunks
    with pytest.raises(ValueError, match="Embedding count"):
        adapter.build_orm_chunks(
            document_id="doc-1",
            chunks=[r0],
            embeddings=[_make_vector(0.1), _make_vector(0.2)],
        )


def test_26_vector_dimension_767_rejected():
    adapter = ChunkPersistenceAdapter()
    with pytest.raises(ValueError, match="dimension 767"):
        adapter.build_orm_chunks(
            document_id="doc-1",
            chunks=[_make_record()],
            embeddings=[_make_vector(dim=767)],
        )


def test_27_vector_dimension_769_rejected():
    adapter = ChunkPersistenceAdapter()
    with pytest.raises(ValueError, match="dimension 769"):
        adapter.build_orm_chunks(
            document_id="doc-1",
            chunks=[_make_record()],
            embeddings=[_make_vector(dim=769)],
        )


def test_28_vector_with_nan_rejected():
    adapter = ChunkPersistenceAdapter()
    vec = _make_vector()
    vec[10] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        adapter.build_orm_chunks(
            document_id="doc-1",
            chunks=[_make_record()],
            embeddings=[vec],
        )


def test_29_vector_with_pos_inf_rejected():
    adapter = ChunkPersistenceAdapter()
    vec = _make_vector()
    vec[5] = math.inf
    with pytest.raises(ValueError, match="non-finite"):
        adapter.build_orm_chunks(
            document_id="doc-1",
            chunks=[_make_record()],
            embeddings=[vec],
        )


def test_30_vector_with_neg_inf_rejected():
    adapter = ChunkPersistenceAdapter()
    vec = _make_vector()
    vec[5] = -math.inf
    with pytest.raises(ValueError, match="non-finite"):
        adapter.build_orm_chunks(
            document_id="doc-1",
            chunks=[_make_record()],
            embeddings=[vec],
        )


def test_31_vector_with_bool_rejected():
    adapter = ChunkPersistenceAdapter()
    vec: list[Any] = _make_vector()
    vec[0] = True
    with pytest.raises(ValueError, match="invalid type bool"):
        adapter.build_orm_chunks(
            document_id="doc-1",
            chunks=[_make_record()],
            embeddings=[vec],
        )


@pytest.mark.parametrize(
    "bad_vec",
    [
        "not-a-vector",
        None,
        {"a": 1},
        ["0.1"] * 768,
        [None] * 768,
    ],
)
def test_32_invalid_vector_types_rejected(bad_vec):
    adapter = ChunkPersistenceAdapter()
    with pytest.raises(ValueError):
        adapter.build_orm_chunks(
            document_id="doc-1",
            chunks=[_make_record()],
            embeddings=[bad_vec],  # type: ignore[list-item]
        )


def test_33_metadata_with_non_json_serializable_object_rejected():
    adapter = ChunkPersistenceAdapter()
    rec = _make_record(metadata_kwargs={"bad_obj": object()})
    with pytest.raises(ValueError, match="JSON"):
        adapter.build_metadata(rec, "doc-1")


@pytest.mark.parametrize("bad_float", [float("nan"), float("inf"), float("-inf")])
def test_34_metadata_with_nan_or_infinity_rejected(bad_float):
    adapter = ChunkPersistenceAdapter()
    rec = _make_record(metadata_kwargs={"score": bad_float})
    with pytest.raises(ValueError, match="JSON"):
        adapter.build_metadata(rec, "doc-1")


# ---------------------------------------------------------------------------
# C. Persistence & Transaction tests (36–44)
# ---------------------------------------------------------------------------

def test_36_to_38_replace_order_delete_flush_add_all_flush_no_commit_no_rollback():
    adapter = ChunkPersistenceAdapter()
    events: list[str] = []

    mock_db = MagicMock()
    mock_query = MagicMock()
    mock_filter = MagicMock()
    mock_db.query.return_value = mock_query
    mock_query.filter.return_value = mock_filter

    def _on_delete(**kwargs):
        events.append("delete")
        return 2

    def _on_flush():
        events.append("flush")

    def _on_add_all(objs):
        events.append(f"add_all:{len(objs)}")

    mock_filter.delete.side_effect = _on_delete
    mock_db.flush.side_effect = _on_flush
    mock_db.add_all.side_effect = _on_add_all

    r0 = _make_record(chunk_index=0)
    r1 = _make_record(chunk_index=1)
    v0, v1 = _make_vector(0.1), _make_vector(0.9)

    inserted = adapter.replace_document_chunks(
        mock_db,
        document_id="doc-1",
        chunks=[r0, r1],
        embeddings=[v0, v1],
    )

    assert events == ["delete", "flush", "add_all:2", "flush"]
    mock_db.commit.assert_not_called()
    mock_db.rollback.assert_not_called()
    assert [c.chunk_index for c in inserted] == [0, 1]
    assert inserted[0].embedding == v0
    assert inserted[1].embedding == v1


def test_39_validation_failure_makes_zero_db_calls():
    adapter = ChunkPersistenceAdapter()
    mock_db = MagicMock()

    with pytest.raises(ValueError, match="dimension 767"):
        adapter.replace_document_chunks(
            mock_db,
            document_id="doc-1",
            chunks=[_make_record()],
            embeddings=[_make_vector(dim=767)],
        )

    mock_db.query.assert_not_called()
    mock_db.add_all.assert_not_called()
    mock_db.flush.assert_not_called()
    mock_db.commit.assert_not_called()
    mock_db.rollback.assert_not_called()


def test_40_integrity_error_propagated_on_unique_constraint(
    sqlite_session: Session,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(adapter_mod, "DocumentChunk", _TestDocumentChunk)
    adapter = ChunkPersistenceAdapter(expected_embedding_dim=4)

    sqlite_session.add(_TestKnowledgeDocument(id="doc-1", title="Doc 1"))
    sqlite_session.commit()

    # Pre-insert a conflicting chunk owned by another doc with the SAME PK id
    shared_id = str(uuid4())
    sqlite_session.add(_TestKnowledgeDocument(id="doc-2", title="Doc 2"))
    sqlite_session.flush()
    sqlite_session.add(
        _TestDocumentChunk(
            id=shared_id,
            document_id="doc-2",
            chunk_index=0,
            content="Existing",
            embedding_text="Existing",
            embedding=[0.1, 0.2, 0.3, 0.4],
            chunk_metadata={"page_number": 1},
        )
    )
    sqlite_session.commit()

    with pytest.raises(IntegrityError):
        adapter.replace_document_chunks(
            sqlite_session,
            document_id="doc-1",
            chunks=[_make_record(chunk_id=shared_id, document_id="doc-1", chunk_index=0)],
            embeddings=[[0.5, 0.6, 0.7, 0.8]],
        )
    sqlite_session.rollback()


def test_41_foreign_key_error_propagated(
    sqlite_session: Session,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(adapter_mod, "DocumentChunk", _TestDocumentChunk)
    adapter = ChunkPersistenceAdapter(expected_embedding_dim=4)

    with pytest.raises(IntegrityError):
        adapter.replace_document_chunks(
            sqlite_session,
            document_id="non-existent-doc",
            chunks=[_make_record(document_id="non-existent-doc", chunk_index=0)],
            embeddings=[[0.1, 0.2, 0.3, 0.4]],
        )
    sqlite_session.rollback()


def test_42_to_44_atomic_replacement_and_rollback_restores_old_chunks(
    sqlite_session: Session,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(adapter_mod, "DocumentChunk", _TestDocumentChunk)
    adapter = ChunkPersistenceAdapter(expected_embedding_dim=4)

    # Seed document + 2 old chunks
    sqlite_session.add(_TestKnowledgeDocument(id="doc-1", title="Doc 1"))
    sqlite_session.flush()
    old_id_0, old_id_1 = str(uuid4()), str(uuid4())
    sqlite_session.add_all([
        _TestDocumentChunk(
            id=old_id_0,
            document_id="doc-1",
            chunk_index=0,
            content="OLD_0",
            embedding_text=None,
            embedding=[1.0, 0.0, 0.0, 0.0],
            chunk_metadata={"page_number": 1},
        ),
        _TestDocumentChunk(
            id=old_id_1,
            document_id="doc-1",
            chunk_index=1,
            content="OLD_1",
            embedding_text=None,
            embedding=[0.0, 1.0, 0.0, 0.0],
            chunk_metadata={"page_number": 2},
        ),
    ])
    sqlite_session.commit()

    # Case 1: Error after DELETE before COMMIT -> rollback restores old chunks
    sqlite_session.add(_TestKnowledgeDocument(id="doc-other", title="Other"))
    sqlite_session.flush()
    conflict_pk = str(uuid4())
    sqlite_session.add(
        _TestDocumentChunk(
            id=conflict_pk,
            document_id="doc-other",
            chunk_index=0,
            content="OTHER",
            embedding_text="OTHER",
            embedding=[0.0, 0.0, 1.0, 0.0],
            chunk_metadata={"page_number": 1},
        )
    )
    sqlite_session.commit()

    with pytest.raises(IntegrityError):
        adapter.replace_document_chunks(
            sqlite_session,
            document_id="doc-1",
            chunks=[
                _make_record(document_id="doc-1", chunk_index=0, content="NEW_0"),
                _make_record(chunk_id=conflict_pk, document_id="doc-1", chunk_index=1, content="NEW_1"),
            ],
            embeddings=[[0.2, 0.2, 0.2, 0.2], [0.3, 0.3, 0.3, 0.3]],
        )

    # Caller rolls back transaction
    sqlite_session.rollback()

    restored = (
        sqlite_session.query(_TestDocumentChunk)
        .filter(_TestDocumentChunk.document_id == "doc-1")
        .order_by(_TestDocumentChunk.chunk_index.asc())
        .all()
    )
    assert [c.id for c in restored] == [old_id_0, old_id_1]
    assert [c.content for c in restored] == ["OLD_0", "OLD_1"]

    # Case 2: Successful replacement + caller commit preserves order & embeddings
    new_id_0, new_id_1, new_id_2 = str(uuid4()), str(uuid4()), str(uuid4())
    new_vecs = [
        [0.1, 0.2, 0.3, 0.4],
        [0.5, 0.6, 0.7, 0.8],
        [0.9, 0.8, 0.7, 0.6],
    ]
    adapter.replace_document_chunks(
        sqlite_session,
        document_id="doc-1",
        chunks=[
            _make_record(chunk_id=new_id_0, document_id="doc-1", chunk_index=0, content="V2_0", embedding_text="E2_0"),
            _make_record(chunk_id=new_id_1, document_id="doc-1", chunk_index=1, content="V2_1", embedding_text="E2_1"),
            _make_record(chunk_id=new_id_2, document_id="doc-1", chunk_index=2, content="V2_2", embedding_text="E2_2"),
        ],
        embeddings=new_vecs,
    )
    sqlite_session.commit()

    persisted = (
        sqlite_session.query(_TestDocumentChunk)
        .filter(_TestDocumentChunk.document_id == "doc-1")
        .order_by(_TestDocumentChunk.chunk_index.asc())
        .all()
    )
    assert [c.id for c in persisted] == [new_id_0, new_id_1, new_id_2]
    assert [c.chunk_index for c in persisted] == [0, 1, 2]
    assert [c.content for c in persisted] == ["V2_0", "V2_1", "V2_2"]
    assert [c.embedding_text for c in persisted] == ["E2_0", "E2_1", "E2_2"]
    assert [c.embedding for c in persisted] == new_vecs


# ---------------------------------------------------------------------------
# D. P5b.3.2 — Contract Gap Completion Tests (A1, A2, B1, B2, B3)
# ---------------------------------------------------------------------------

def test_a1_chunking_result_document_id_mismatch_zero_db_calls_and_immutable():
    adapter = ChunkPersistenceAdapter()
    rec = _make_record(document_id=None, metadata_kwargs={"document_id": None})
    result = ChunkingResult(
        document_id="document-A",
        chunks=[rec],
        total_chunks=1,
        text_chunks=0,
        table_chunks=1,
        warnings=[],
    )
    snapshot = deepcopy(result.model_dump())
    mock_db = MagicMock()

    with pytest.raises(ValueError, match="ChunkingResult\\.document_id.*does not match document_id"):
        adapter.replace_document_chunks(
            mock_db,
            document_id="document-B",
            chunks=result,
            embeddings=[_make_vector(0.1)],
        )

    mock_db.query.assert_not_called()
    mock_db.flush.assert_not_called()
    mock_db.add_all.assert_not_called()
    mock_db.commit.assert_not_called()
    mock_db.rollback.assert_not_called()
    assert result.model_dump() == snapshot


def test_a2_chunking_result_document_id_none_allowed_and_immutable():
    adapter = ChunkPersistenceAdapter()
    rec = _make_record(document_id=None, metadata_kwargs={"document_id": None})
    result = ChunkingResult(
        document_id=None,
        chunks=[rec],
        total_chunks=1,
        text_chunks=0,
        table_chunks=1,
        warnings=[],
    )
    snapshot = deepcopy(result.model_dump())

    orm_chunks = adapter.build_orm_chunks(
        document_id="document-B",
        chunks=result,
        embeddings=[_make_vector(0.2)],
    )

    assert len(orm_chunks) == 1
    assert orm_chunks[0].document_id == "document-B"
    assert orm_chunks[0].chunk_metadata["document_id"] == "document-B"
    assert result.document_id is None
    assert result.model_dump() == snapshot


def test_b1_duplicate_chunk_id_rejected_and_immutable():
    adapter = ChunkPersistenceAdapter()
    dup_uuid = str(uuid4())
    r0 = _make_record(chunk_id=dup_uuid, chunk_index=0)
    r1 = _make_record(chunk_id=dup_uuid, chunk_index=1)
    snap0 = deepcopy(r0.model_dump())
    snap1 = deepcopy(r1.model_dump())

    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        adapter.build_orm_chunks(
            document_id="doc-1",
            chunks=[r0, r1],
            embeddings=[_make_vector(0.1), _make_vector(0.2)],
        )

    assert r0.model_dump() == snap0
    assert r1.model_dump() == snap1


def test_b2_duplicate_chunk_id_case_insensitive_uuid_rejected():
    adapter = ChunkPersistenceAdapter()
    base_uuid = str(uuid4())
    r0 = _make_record(chunk_id=base_uuid.lower(), chunk_index=0)
    r1 = _make_record(chunk_id=base_uuid.upper(), chunk_index=1)
    snap0 = deepcopy(r0.model_dump())
    snap1 = deepcopy(r1.model_dump())
    mock_db = MagicMock()

    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        adapter.replace_document_chunks(
            mock_db,
            document_id="doc-1",
            chunks=[r0, r1],
            embeddings=[_make_vector(0.1), _make_vector(0.2)],
        )

    mock_db.query.assert_not_called()
    mock_db.flush.assert_not_called()
    mock_db.add_all.assert_not_called()
    mock_db.commit.assert_not_called()
    mock_db.rollback.assert_not_called()
    assert r0.model_dump() == snap0
    assert r1.model_dump() == snap1


def test_b3_duplicate_chunk_id_replace_zero_db_calls():
    adapter = ChunkPersistenceAdapter()
    dup_uuid = str(uuid4())
    r0 = _make_record(chunk_id=dup_uuid, chunk_index=0)
    r1 = _make_record(chunk_id=dup_uuid, chunk_index=1)
    mock_db = MagicMock()

    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        adapter.replace_document_chunks(
            mock_db,
            document_id="doc-1",
            chunks=[r0, r1],
            embeddings=[_make_vector(0.1), _make_vector(0.2)],
        )

    mock_db.query.assert_not_called()
    mock_db.flush.assert_not_called()
    mock_db.add_all.assert_not_called()
    mock_db.commit.assert_not_called()
    mock_db.rollback.assert_not_called()

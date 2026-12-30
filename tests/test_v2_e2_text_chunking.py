"""Unit tests for E2.2 — Text Block Cleaning, Coalescing, and Per-Chunk Page Provenance."""

from app.rag.v2.chunking.block_preprocessor import ChunkingPreprocessor
from app.rag.v2.chunking.chunking_service import ChunkingService
from app.rag.v2.config import ChunkingConfig


def test_1_filters_standalone_page_number_matching_page():
    preprocessor = ChunkingPreprocessor()
    blocks = [
        {"type": "heading", "content": "I. THÔNG TIN CHUNG", "page": 2},
        {"type": "text", "content": "Nội dung tuyển sinh trang 2.", "page": 2},
        {"type": "text", "content": "2", "page": 2},
        {"type": "text", "content": "  29 ", "page": 29},
    ]

    prepared = preprocessor.process(blocks)
    text_blocks = [b for b in prepared if b.get("type") == "text"]

    assert len(text_blocks) == 1
    assert text_blocks[0]["content"] == "Nội dung tuyển sinh trang 2."


def test_2_preserves_valid_admissions_numbers_not_matching_page():
    preprocessor = ChunkingPreprocessor()
    blocks = [
        {"type": "heading", "content": "II. CHỈ TIÊU VÀ MÃ NGÀNH", "page": 5},
        {"type": "text", "content": "7480201", "page": 5},
        {"type": "text", "content": "24.5", "page": 5},
        {"type": "text", "content": "120", "page": 5},
        {"type": "text", "content": "29", "page": 5},  # khác số trang 5 -> giữ nguyên
    ]

    prepared = preprocessor.process(blocks)
    text_blocks = [b for b in prepared if b.get("type") == "text"]

    assert len(text_blocks) == 1
    content = text_blocks[0]["content"]
    assert "7480201" in content
    assert "24.5" in content
    assert "120" in content
    assert "29" in content


def test_3_coalesces_consecutive_text_blocks_within_same_section():
    preprocessor = ChunkingPreprocessor()
    blocks = [
        {"type": "heading", "content": "I. THÔNG TIN CHUNG", "page": 1},
        {"type": "text", "content": "Địa chỉ trụ sở chính (trực thuộc Trung ương và phân", "page": 1},
        {"type": "text", "content": "hiệu)", "page": 1},
        {"type": "text", "content": "- Cơ sở 1: 48 Cao Thắng, Đà Nẵng.", "page": 1},
    ]

    prepared = preprocessor.process(blocks)
    text_blocks = [b for b in prepared if b.get("type") == "text"]

    assert len(text_blocks) == 1
    assert text_blocks[0]["content"] == (
        "Địa chỉ trụ sở chính (trực thuộc Trung ương và phân\n"
        "hiệu)\n"
        "- Cơ sở 1: 48 Cao Thắng, Đà Nẵng."
    )


def test_4_does_not_merge_across_heading_table_or_different_section():
    preprocessor = ChunkingPreprocessor()
    blocks = [
        {"type": "heading", "content": "Mục 1", "page": 1},
        {"type": "text", "content": "Đoạn 1A", "page": 1},
        {"type": "text", "content": "Đoạn 1B", "page": 1},
        {"type": "table", "headers": ["Ngành", "Chỉ tiêu"], "rows": [["CNTT", "200"]], "page": 1},
        {"type": "text", "content": "Đoạn 1C sau bảng", "page": 1},
        {"type": "heading", "content": "Mục 2", "page": 2},
        {"type": "text", "content": "Đoạn 2A", "page": 2},
        {"type": "text", "content": "Đoạn khác section tường minh", "section": "Mục 3", "page": 2},
    ]

    prepared = preprocessor.process(blocks)
    text_blocks = [b for b in prepared if b.get("type") == "text"]

    assert [b["content"] for b in text_blocks] == [
        "Đoạn 1A\nĐoạn 1B",
        "Đoạn 1C sau bảng",
        "Đoạn 2A",
        "Đoạn khác section tường minh",
    ]


def test_5_does_not_merge_blocks_with_missing_or_blank_section():
    preprocessor = ChunkingPreprocessor()
    blocks = [
        {"type": "text", "content": "Đoạn không có section 1", "page": 1},
        {"type": "text", "content": "Đoạn không có section 2", "section": None, "page": 1},
        {"type": "text", "content": "Đoạn section rỗng", "section": "   ", "page": 1},
    ]

    prepared = preprocessor.process(blocks)
    text_blocks = [b for b in prepared if b.get("type") == "text"]

    assert len(text_blocks) == 3
    assert [b["content"] for b in text_blocks] == [
        "Đoạn không có section 1",
        "Đoạn không có section 2",
        "Đoạn section rỗng",
    ]


def test_6_joining_blocks_preserves_word_boundaries_and_content():
    preprocessor = ChunkingPreprocessor()
    blocks = [
        {"type": "heading", "content": "Học phí", "page": 28},
        {"type": "text", "content": "Học phí dự kiến năm học", "page": 28},
        {"type": "text", "content": "2026-2027 là 753.900 đồng/tín chỉ.", "page": 29},
    ]

    prepared = preprocessor.process(blocks)
    text_blocks = [b for b in prepared if b.get("type") == "text"]

    assert len(text_blocks) == 1
    assert "học2026" not in text_blocks[0]["content"]
    assert text_blocks[0]["content"] == (
        "Học phí dự kiến năm học\n2026-2027 là 753.900 đồng/tín chỉ."
    )


def test_7_preserves_source_pages_page_start_and_page_end_across_pages():
    service = ChunkingService(ChunkingConfig(text_chunk_size=1200, text_chunk_overlap=200))
    extraction = {
        "source_file": "tuyen_sinh_2026.pdf",
        "blocks": [
            {"type": "heading", "content": "Học phí", "page": 28},
            {"type": "text", "content": "Nội dung trang 28.", "page": 28},
            {"type": "text", "content": "Nội dung trang 29.", "page": 29},
            {"type": "text", "content": "29", "page": 29},
        ],
    }

    result = service.chunk_document(extraction, document_id="doc-e2", document_title="TS 2026")

    assert result.total_chunks == 1
    chunk = result.chunks[0]
    assert chunk.metadata.page_start == 28
    assert chunk.metadata.page_end == 29
    assert chunk.metadata.source_pages == [28, 29]


def test_8_per_chunk_page_metadata_accurate_after_split_without_and_with_overlap():
    page5_text = "A" * 60 + "."
    page6_text = "B" * 60 + "."
    page7_text = "C" * 60 + "."

    extraction = {
        "source_file": "tuyen_sinh_2026.pdf",
        "blocks": [
            {"type": "heading", "content": "Quy định xét tuyển", "page": 5},
            {"type": "text", "content": page5_text, "page": 5},
            {"type": "text", "content": page6_text, "page": 6},
            {"type": "text", "content": page7_text, "page": 7},
        ],
    }

    # Case A: overlap=0 -> Chunk 1 covers pages [5, 6], Chunk 2 covers ONLY [7]
    service_no_overlap = ChunkingService(ChunkingConfig(text_chunk_size=130, text_chunk_overlap=0))
    res_no_overlap = service_no_overlap.chunk_document(extraction, document_id="doc-1")

    assert len(res_no_overlap.chunks) == 2
    assert res_no_overlap.chunks[0].metadata.source_pages == [5, 6]
    assert res_no_overlap.chunks[0].metadata.page_start == 5
    assert res_no_overlap.chunks[0].metadata.page_end == 6
    assert res_no_overlap.chunks[1].metadata.source_pages == [7]
    assert res_no_overlap.chunks[1].metadata.page_start == 7
    assert res_no_overlap.chunks[1].metadata.page_end == 7

    # Case B: overlap=20 -> Chunk 2 overlaps tail of page 6 + page 7 => [6, 7], NOT [5, 6, 7]
    service_overlap = ChunkingService(ChunkingConfig(text_chunk_size=130, text_chunk_overlap=20))
    res_overlap = service_overlap.chunk_document(extraction, document_id="doc-2")

    assert len(res_overlap.chunks) == 2
    assert res_overlap.chunks[0].metadata.source_pages == [5, 6]
    assert res_overlap.chunks[1].metadata.source_pages == [6, 7]
    assert 5 not in res_overlap.chunks[1].metadata.source_pages


def test_9_table_blocks_still_chunked_normally_alongside_merged_text():
    service = ChunkingService(ChunkingConfig())
    extraction = {
        "source_file": "tuyen_sinh_2026.pdf",
        "blocks": [
            {"type": "heading", "content": "Bảng chỉ tiêu", "page": 10},
            {"type": "text", "content": "Dòng mô tả 1.", "page": 10},
            {"type": "text", "content": "Dòng mô tả 2.", "page": 10},
            {
                "type": "table",
                "page": 10,
                "table_id": "p10_t0",
                "content": {
                    "rows_normalized": [
                        ["Mã ngành", "Tên ngành", "Chỉ tiêu"],
                        ["7480201", "Công nghệ thông tin", "250"],
                    ],
                    "row_metadata": [
                        {"row_index": 0, "is_header": True, "source_pages": [10]},
                        {"row_index": 1, "is_header": False, "source_pages": [10]},
                    ],
                    "header_row_indices": [0],
                    "column_headers": ["Mã ngành", "Tên ngành", "Chỉ tiêu"],
                    "effective_column_headers": ["Mã ngành", "Tên ngành", "Chỉ tiêu"],
                    "header_provenance": {"status": "local", "source_chain_id": "chain_p10_t0"},
                },
            },
        ],
    }

    result = service.chunk_document(extraction, document_id="doc-tbl")

    assert result.text_chunks == 1
    assert result.table_chunks == 1
    assert result.total_chunks == 2
    assert result.chunks[0].chunk_type == "text"
    assert "Dòng mô tả 1.\nDòng mô tả 2." == result.chunks[0].content
    assert result.chunks[1].chunk_type == "table"
    assert "7480201" in result.chunks[1].content

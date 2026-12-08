from __future__ import annotations

import json
from unittest.mock import MagicMock

from app.services import conversation_service


def test_response_message_switches_between_v1_and_v2(monkeypatch):
    db = MagicMock()

    def _fake_refresh(obj):
        if getattr(obj, "id", None) is None:
            obj.id = "msg-123"

    db.refresh.side_effect = _fake_refresh

    v2_mock = MagicMock(
        return_value={
            "answer": "V2 answer",
            "citations": [{"document_id": "doc-v2", "document_title": "Doc V2", "page_number": 28}],
        }
    )
    v1_search = MagicMock(return_value=[{"content": "v1"}])
    v1_gen = MagicMock(return_value={"answer": "V1 answer", "citations": []})

    monkeypatch.setattr(conversation_service, "answer_with_v2", v2_mock)
    monkeypatch.setattr(conversation_service, "search_similar_chunks", v1_search)
    monkeypatch.setattr(conversation_service, "generate_answer", v1_gen)

    # RAG_VERSION = "v2"
    monkeypatch.setattr(conversation_service.settings, "RAG_VERSION", "v2")
    msg_v2 = conversation_service.response_message("Học phí CNTT?", "conv-1", db)
    assert msg_v2.content == "V2 answer"
    assert len(msg_v2.citations) == 1
    v2_mock.assert_called_once_with("Học phí CNTT?", db, top_k=6, chat_history=[])
    v1_search.assert_not_called()

    # RAG_VERSION = "v1"
    v2_mock.reset_mock()
    monkeypatch.setattr(conversation_service.settings, "RAG_VERSION", "v1")
    msg_v1 = conversation_service.response_message("Học phí CNTT?", "conv-1", db)
    assert msg_v1.content == "V1 answer"
    v1_search.assert_called_once()
    v1_gen.assert_called_once()
    v2_mock.assert_not_called()


def test_stream_response_message_uses_v2_and_emits_valid_sse(monkeypatch):
    fake_db = MagicMock()

    def _fake_refresh(obj):
        obj.id = "msg-stream-1"

    fake_db.refresh.side_effect = _fake_refresh
    monkeypatch.setattr(conversation_service, "SessionLocal", lambda: fake_db)

    v2_stream = MagicMock(
        return_value=(
            [{"document_id": "doc-v2", "document_title": "Doc V2", "page_number": 28}],
            iter(["Học phí ", "là 753.900 đồng."]),
        )
    )
    v1_search = MagicMock()
    monkeypatch.setattr(conversation_service, "stream_answer_with_v2", v2_stream)
    monkeypatch.setattr(conversation_service, "search_similar_chunks", v1_search)
    monkeypatch.setattr(conversation_service.settings, "RAG_VERSION", "v2")

    events = list(conversation_service.stream_response_message("Học phí CNTT?", "conv-1"))
    parsed = [json.loads(ev.removeprefix("data: ").strip()) for ev in events]

    assert [p["type"] for p in parsed] == ["citations", "token", "token", "done"]
    assert parsed[0]["data"][0]["document_id"] == "doc-v2"
    assert parsed[1]["data"] == "Học phí "
    assert parsed[2]["data"] == "là 753.900 đồng."
    assert parsed[3]["data"]["message_id"] == "msg-stream-1"
    v2_stream.assert_called_once_with("Học phí CNTT?", fake_db, top_k=6, chat_history=[])
    v1_search.assert_not_called()
    fake_db.close.assert_called_once()

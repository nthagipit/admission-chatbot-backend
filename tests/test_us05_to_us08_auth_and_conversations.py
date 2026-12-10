"""Offline unit tests for US05, US06, US07, US08 (Auth, Cookie, Conversation Ownership)."""

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import Response

from app.api.v1.endpoints import conversation as conversation_endpoints
from app.core.cookie import REFRESH_COOKIE_NAME, clear_refresh_cookie
from app.core.exception import AppException
from app.enums.user_enum import AuthProviderEnum, RoleEnum
from app.schemas.auth_schema import (
    GoogleLoginRequest,
    LoginRequestSchema,
    RegisterRequestSchema,
)
from app.schemas.conversation_schema import SendMessageSchema
from app.services import auth_service, conversation_service


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_db(query_first_results=None, query_all_results=None):
    """Build a lightweight mock SQLAlchemy Session."""
    db = MagicMock()
    query = MagicMock()
    db.query.return_value = query
    query.options.return_value = query
    query.filter.return_value = query
    query.order_by.return_value = query

    if isinstance(query_first_results, list):
        query.first.side_effect = query_first_results
    else:
        query.first.return_value = query_first_results

    if query_all_results is not None:
        query.all.return_value = query_all_results

    return db


def _make_user(
    *,
    user_id: str = "user-1",
    email: str = "student@example.com",
    password_hash: str | None = "hashed-pw",
    auth_provider: AuthProviderEnum = AuthProviderEnum.LOCAL,
    provider_id: str | None = None,
    role: RoleEnum = RoleEnum.USER,
):
    return SimpleNamespace(
        id=user_id,
        full_name="Test Student",
        email=email,
        password_hash=password_hash,
        auth_provider=auth_provider,
        provider_id=provider_id,
        role=role,
        avatar_url=None,
    )


def _make_conversation(
    *,
    conv_id: str = "conv-1",
    user_id: str = "user-1",
    title: str = "Tư vấn tuyển sinh",
    messages=None,
):
    now = datetime.now(timezone.utc)
    return SimpleNamespace(
        id=conv_id,
        user_id=user_id,
        title=title,
        created_at=now,
        updated_at=now,
        messages=list(messages) if messages is not None else [],
    )


# ---------------------------------------------------------------------------
# US07 & US08 — Auth & Cookie Tests
# ---------------------------------------------------------------------------


def test_normalize_email_strips_and_lowercases():
    assert auth_service._normalize_email("  Student.Name@Example.COM ") == "student.name@example.com"


def test_register_normalizes_email_and_hashes_password():
    db = _make_mock_db(query_first_results=None)
    response = Response()
    payload = RegisterRequestSchema(
        full_name="Nguyen Van A",
        email="  Student@Example.COM ",
        password="StrongPassword123!",
    )

    with patch.object(auth_service, "hash_password", return_value="bcrypt-hashed") as mock_hash, \
         patch.object(auth_service, "build_auth_response", return_value="ok") as mock_build:
        result = auth_service.register(payload, response, db)

    assert result == "ok"
    mock_hash.assert_called_once_with("StrongPassword123!")
    db.add.assert_called_once()
    created_user = db.add.call_args[0][0]
    assert created_user.email == "student@example.com"
    assert created_user.password_hash == "bcrypt-hashed"
    assert created_user.auth_provider == AuthProviderEnum.LOCAL
    db.commit.assert_called_once()
    mock_build.assert_called_once_with(created_user, response)


def test_register_rejects_duplicate_email_case_insensitive():
    existing = _make_user(email="student@example.com")
    db = _make_mock_db(query_first_results=existing)
    response = Response()
    payload = RegisterRequestSchema(
        full_name="Another User",
        email="STUDENT@EXAMPLE.COM",
        password="StrongPassword123!",
    )

    with pytest.raises(AppException) as exc_info:
        auth_service.register(payload, response, db)

    assert exc_info.value.status_code == 400
    assert exc_info.value.message == "Email already exists"
    db.add.assert_not_called()
    db.rollback.assert_called_once()


def test_login_succeeds_case_insensitive_email():
    user = _make_user(email="student@example.com", password_hash="hashed-pw")
    db = _make_mock_db(query_first_results=user)
    response = Response()
    payload = LoginRequestSchema(email="  STUDENT@Example.com ", password="secret")

    with patch.object(auth_service, "verify_password", return_value=True) as mock_verify, \
         patch.object(auth_service, "build_auth_response", return_value="logged-in"):
        result = auth_service.login(payload, response, db)

    assert result == "logged-in"
    mock_verify.assert_called_once_with("secret", "hashed-pw")


def test_login_rejects_oauth_only_user_without_password_hash():
    oauth_user = _make_user(
        email="google@example.com",
        password_hash=None,
        auth_provider=AuthProviderEnum.GOOGLE,
        provider_id="google-sub-1",
    )
    db = _make_mock_db(query_first_results=oauth_user)
    response = Response()
    payload = LoginRequestSchema(email="google@example.com", password="any-password")

    with pytest.raises(AppException) as exc_info:
        auth_service.login(payload, response, db)

    assert exc_info.value.status_code == 401
    assert exc_info.value.message == "Incorrect email or password"


def test_google_login_mobile_rejects_unverified_email():
    db = _make_mock_db()
    response = Response()
    body = GoogleLoginRequest(id_token="fake-token")

    with patch.object(
        auth_service.id_token,
        "verify_oauth2_token",
        return_value={"email": "u@example.com", "sub": "sub-123", "email_verified": False},
    ):
        with pytest.raises(AppException) as exc_info:
            auth_service.google_login_mobile(body, response, db)

    assert exc_info.value.status_code == 401
    assert "not been verified" in exc_info.value.message


def test_google_login_mobile_rejects_missing_provider_id():
    db = _make_mock_db()
    response = Response()
    body = GoogleLoginRequest(id_token="fake-token")

    with patch.object(
        auth_service.id_token,
        "verify_oauth2_token",
        return_value={"email": "u@example.com", "email_verified": True},
    ):
        with pytest.raises(AppException) as exc_info:
            auth_service.google_login_mobile(body, response, db)

    assert exc_info.value.status_code == 400
    assert exc_info.value.message == "Invalid Google user info"


def test_google_login_mobile_does_not_auto_link_existing_local_account():
    existing_local = _make_user(email="u@example.com", auth_provider=AuthProviderEnum.LOCAL)
    # 1st query: by (GOOGLE, provider_id) -> None; 2nd query: _check_existing_user -> existing_local
    db = _make_mock_db(query_first_results=[None, existing_local])
    response = Response()
    body = GoogleLoginRequest(id_token="fake-token")

    with patch.object(
        auth_service.id_token,
        "verify_oauth2_token",
        return_value={
            "email": "U@Example.com",
            "sub": "google-sub-999",
            "name": "User",
            "email_verified": True,
        },
    ):
        with pytest.raises(AppException) as exc_info:
            auth_service.google_login_mobile(body, response, db)

    assert exc_info.value.status_code == 400
    assert exc_info.value.message == "Email already registered with another login method"
    db.add.assert_not_called()


def test_clear_refresh_cookie_and_logout_delete_cookie_properly():
    response = Response()
    result = auth_service.logout(response)

    assert result.code == "200"
    assert result.message == "Logout successfully"
    set_cookie_headers = response.headers.getlist("set-cookie")
    assert len(set_cookie_headers) == 1
    header = set_cookie_headers[0]
    assert f"{REFRESH_COOKIE_NAME}=" in header
    assert "Max-Age=0" in header
    assert "Path=/api/v1/auth" in header


def test_clear_refresh_cookie_calls_delete_cookie():
    mock_response = MagicMock()
    clear_refresh_cookie(mock_response)
    mock_response.delete_cookie.assert_called_once()
    kwargs = mock_response.delete_cookie.call_args.kwargs
    assert kwargs["key"] == REFRESH_COOKIE_NAME
    assert kwargs["path"] == "/api/v1/auth"
    assert kwargs["httponly"] is True


# ---------------------------------------------------------------------------
# US05 & US06 — Conversation Ownership, Chronological Order & Delete Tests
# ---------------------------------------------------------------------------


def test_get_owned_conversation_returns_404_when_not_owner_or_missing():
    db = _make_mock_db(query_first_results=None)

    with pytest.raises(AppException) as exc_info:
        conversation_service._get_owned_conversation("conv-other", "user-1", db)

    assert exc_info.value.status_code == 404
    assert exc_info.value.message == "Conversation not found"


def test_get_conversation_by_id_sorts_messages_chronologically():
    m_late = SimpleNamespace(id="m2", created_at=datetime(2026, 12, 10, 10, 5, tzinfo=timezone.utc))
    m_early = SimpleNamespace(id="m1", created_at=datetime(2026, 12, 10, 10, 1, tzinfo=timezone.utc))
    m_mid = SimpleNamespace(id="m3", created_at=datetime(2026, 12, 10, 10, 3, tzinfo=timezone.utc))
    conv = _make_conversation(conv_id="conv-1", user_id="user-1", messages=[m_late, m_early, m_mid])
    db = _make_mock_db(query_first_results=conv)

    result = conversation_service.get_conversation_by_id("conv-1", "user-1", db)

    assert [m.id for m in result.messages] == ["m1", "m3", "m2"]


def test_get_conversation_by_id_blocks_other_user():
    db = _make_mock_db(query_first_results=None)

    with pytest.raises(AppException) as exc_info:
        conversation_service.get_conversation_by_id("conv-2", "user-1", db)

    assert exc_info.value.status_code == 404


def test_update_conversation_updates_title_for_owner():
    conv = _make_conversation(conv_id="conv-1", user_id="user-1", title="Old")
    db = _make_mock_db(query_first_results=conv)

    result = conversation_service.update_conversation("conv-1", "New Title", "user-1", db)

    assert result.title == "New Title"
    db.commit.assert_called_once()
    db.refresh.assert_called_once_with(conv)


def test_update_conversation_blocks_other_user():
    db = _make_mock_db(query_first_results=None)

    with pytest.raises(AppException) as exc_info:
        conversation_service.update_conversation("conv-other", "Hacked", "user-1", db)

    assert exc_info.value.status_code == 404
    db.commit.assert_not_called()


def test_delete_conversation_deletes_for_owner_and_returns_true():
    conv = _make_conversation(conv_id="conv-1", user_id="user-1")
    db = _make_mock_db(query_first_results=conv)

    result = conversation_service.delete_conversation("conv-1", "user-1", db)

    assert result is True
    db.delete.assert_called_once_with(conv)
    db.commit.assert_called_once()


def test_delete_conversation_blocks_other_user_without_deleting():
    db = _make_mock_db(query_first_results=None)

    with pytest.raises(AppException) as exc_info:
        conversation_service.delete_conversation("conv-other", "user-1", db)

    assert exc_info.value.status_code == 404
    db.delete.assert_not_called()
    db.commit.assert_not_called()


def test_response_message_rejects_empty_question():
    db = _make_mock_db()

    with pytest.raises(AppException) as exc_info:
        conversation_service.response_message("   ", "conv-1", db, user_id="user-1")

    assert exc_info.value.status_code == 400
    assert exc_info.value.message == "Question must not be empty"
    db.add.assert_not_called()


def test_response_message_checks_ownership_when_user_id_provided():
    db = _make_mock_db(query_first_results=None)

    with pytest.raises(AppException) as exc_info:
        conversation_service.response_message("Học phí CNTT?", "conv-other", db, user_id="user-1")

    assert exc_info.value.status_code == 404
    db.add.assert_not_called()


# ---------------------------------------------------------------------------
# Endpoint wiring tests (guard against swapped arguments!)
# ---------------------------------------------------------------------------


def test_endpoint_response_message_passes_args_in_correct_order():
    db = MagicMock()
    current_user = _make_user(user_id="user-42")
    fake_msg = SimpleNamespace(id="msg-1")

    with patch.object(
        conversation_endpoints.conversation_service,
        "response_message",
        return_value=fake_msg,
    ) as mock_fn:
        res = asyncio.run(
            conversation_endpoints.response_message(
                query_text="Điểm chuẩn 2026?",
                conversation_id="conv-99",
                current_user=current_user,
                db=db,
            )
        )

    mock_fn.assert_called_once_with("Điểm chuẩn 2026?", "conv-99", db, "user-42")
    assert res.data == fake_msg


def test_endpoint_stream_message_checks_ownership_with_correct_arg_order():
    db = MagicMock()
    current_user = _make_user(user_id="user-42")
    payload = SendMessageSchema(query_text="Học phí ngành CNTT?")

    async def _fake_stream(query_text: str, conversation_id: str):
        yield "data: ok\n\n"

    with patch.object(
        conversation_endpoints.conversation_service,
        "_get_owned_conversation",
        return_value=_make_conversation(conv_id="conv-99", user_id="user-42"),
    ) as mock_owned, patch.object(
        conversation_endpoints.conversation_service,
        "stream_response_message",
        side_effect=_fake_stream,
    ):
        response = asyncio.run(
            conversation_endpoints.stream_message(
                conversation_id="conv-99",
                data=payload,
                current_user=current_user,
                db=db,
            )
        )

    mock_owned.assert_called_once_with("conv-99", "user-42", db)
    assert response.media_type == "text/event-stream"


def test_endpoint_stream_message_rejects_blank_question():
    db = MagicMock()
    current_user = _make_user(user_id="user-42")
    payload = SendMessageSchema(query_text="   ")

    with pytest.raises(AppException) as exc_info:
        asyncio.run(
            conversation_endpoints.stream_message(
                conversation_id="conv-99",
                data=payload,
                current_user=current_user,
                db=db,
            )
        )

    assert exc_info.value.status_code == 400

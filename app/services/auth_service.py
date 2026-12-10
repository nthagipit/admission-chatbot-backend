
from sqlalchemy import func
from google.auth.transport import requests
import logging
from google.oauth2 import id_token
from app.core.config import settings
from fastapi import Response, Request
from app.core.security import verify_refresh_token
from app.core.cookie import set_refresh_cookie, clear_refresh_cookie, REFRESH_COOKIE_NAME
from app.core.security import create_access_token, create_refresh_token, hash_password, verify_password
from app.models.user_model import User
from sqlalchemy.orm.session import Session
from app.core.exception import AppException
from app.schemas.base_schema import DataResponse
from app.enums.user_enum import AuthProviderEnum
from app.schemas.auth_schema import AuthResponseSchema, RegisterRequestSchema
from app.schemas.auth_schema import RefreshTokenResponseSchema, LoginRequestSchema, GoogleLoginRequest


logger = logging.getLogger("app.services.auth_service")

def _normalize_email(email: str) ->str:
    return email.strip().lower()

def _check_existing_user(
    db: Session, 
    email: str
) ->User:
    normalized_email = _normalize_email(email)
    existing_user = db.query(User).filter(func.lower(User.email) == normalized_email).first()
    return existing_user

def _get_or_create_google_user(
    db: Session,
    email: str,
    provider_id: str,
    full_name: str,
    avatar_url: str | None,
) -> User:
    user = (
        db.query(User)
        .filter(
            User.auth_provider == AuthProviderEnum.GOOGLE,
            User.provider_id == provider_id,
        )
        .first()
    )

    if user:
        return user

    existing_user = _check_existing_user(db, email)
    if existing_user:
        raise AppException(
            status_code=400,
            message="Email already registered with another login method",
        )

    user = User(
        email=_normalize_email(email),
        provider_id=provider_id,
        auth_provider=AuthProviderEnum.GOOGLE,
        full_name=full_name,
        avatar_url=avatar_url,
        password_hash=None,
    )

    db.add(user)
    db.commit()
    db.refresh(user)
    return user

def login (data: LoginRequestSchema, response: Response, db: Session):
    try:
        
        user = _check_existing_user(db, data.email)

        if not user or not user.password_hash:
            raise AppException(
                status_code=401,
                message="Incorrect email or password",
            )

        if not verify_password(data.password, user.password_hash):
            raise AppException(
                status_code=401,
                message="Incorrect email or password",
            )
    except AppException:
        raise
    except Exception as e:
        logger.error("Login failed: %s", str(e), exc_info=True)
        raise AppException(
            status_code=500,
            message="Internal server error",
        )

    return build_auth_response(user, response)

def register(data: RegisterRequestSchema, response: Response, db: Session):
    try:
        user = _check_existing_user(db, data.email)

        if user:
            logger.warning(f"Failed register attempt for email: {data.email}")
            raise AppException(status_code=400, message='Email already exists')
        
        hashed_password = hash_password(data.password)

        new_user = User(
            full_name=data.full_name,
            email=_normalize_email(data.email),
            password_hash=hashed_password,
            auth_provider = AuthProviderEnum.LOCAL
        )

        db.add(new_user)
        db.commit()
        db.refresh(new_user)

        return build_auth_response(new_user, response)
    except AppException:
        db.rollback()
        raise
    
    except Exception as e:
        db.rollback()
        logger.error(f"Register failed: {str(e)}", exc_info=True)
        raise AppException(status_code=400, message='Register failed')

def build_auth_response(user: User, response: Response):
    access_token = create_access_token(user.id, user.role)
    refresh_token = create_refresh_token(user.id)

    set_refresh_cookie(response, refresh_token)

    data_response = AuthResponseSchema(
        access_token=access_token,
        expires_access_token=settings.ACCESS_TOKEN_EXPIRE,
        refresh_token=refresh_token,
        expires_refresh_token=settings.REFRESH_TOKEN_EXPIRE,
        token_type="Bearer",
    )

    return DataResponse.custom_response(
        "200",
        data=data_response,
        message="Login successfully",
    )

def google_login(user_info: dict, response: Response, db: Session):
    try:    
        if not user_info.get("email_verified"):
            raise AppException (status_code = 401, message = "Google email has not been verified")  
        
        email = user_info.get("email")
        provider_id = user_info.get("sub")
        
        if not email or not provider_id:
            raise AppException(status_code = 400, message = "Invalid Google user info")
        
        user = _get_or_create_google_user(
            db=db,
            email=email,
            provider_id=provider_id,
            full_name=user_info.get("name", ""),
            avatar_url=user_info.get("picture", "")
        )

        return build_auth_response(user, response)
    except AppException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Google login failed: {str(e)}", exc_info=True)
        raise AppException(status_code=400, message='Google login failed')

def refresh_access_token( request: Request, response: Response, db: Session):
    token = request.cookies.get(REFRESH_COOKIE_NAME)
    if not token:
        raise AppException(status_code=401, message="Refresh token not found in cookie")

    payload = verify_refresh_token(token)
    if not payload:
        clear_refresh_cookie(response)
        raise AppException(status_code=401, message="Invalid or expired refresh token")

    user_id = payload.get("sub")
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        clear_refresh_cookie(response)
        raise AppException(status_code=401, message="User not found")
    
    new_access_token = create_access_token(user.id, user.role)
    new_fresh_token = create_refresh_token(user.id)
    set_refresh_cookie(response, new_fresh_token)

    data_response = RefreshTokenResponseSchema(
        access_token=new_access_token,
        expires_access_token=settings.ACCESS_TOKEN_EXPIRE
    )

    return DataResponse.custom_response(code="200", data=data_response, message="Refresh token successfully")


def logout(response: Response):
    clear_refresh_cookie(response)
    return DataResponse.custom_response(code="200",data =None, message="Logout successfully")

def google_login_mobile(body: GoogleLoginRequest, response: Response, db: Session):
    
    try:
        id_info = id_token.verify_oauth2_token(
            body.id_token,
            requests.Request(),
            audience=[settings.GOOGLE_CLIENT_ID, settings.GOOGLE_IOS_CLIENT_ID]
        )
        if not id_info.get("email_verified"):
            raise AppException(status_code=401, message="Google email has not been verified")

        email = id_info.get("email")
        full_name = id_info.get("name", "")
        avatar_url = id_info.get("picture", None)
        provider_id = id_info.get("sub")

        if not email or not provider_id:
            raise AppException(status_code=400, message="Invalid Google user info")
        
        user = _get_or_create_google_user(
            db=db,
            email=email,
            provider_id=provider_id,
            full_name=full_name,
            avatar_url=avatar_url
        )
        
        return build_auth_response(user, response)
    except AppException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Google login failed: {str(e)}", exc_info=True)
        raise AppException(status_code=400, message='Google login failed')


import hmac
import math
from typing import Optional

from fastapi import HTTPException, status
from sqlalchemy.orm import Session
from app.models.user import User
from app.schemas.auth import UserRegisterRequest, UserLoginRequest, TokenResponse, UserResponse
from app.repositories.user_repo import user_repo
from app.core.config import settings
from app.core.login_limiter import login_limiter
from app.core.security import hash_password, verify_password, create_access_token


class AuthService:
    """Business logic for User Authentication & Registration."""

    def register_user(self, db: Session, payload: UserRegisterRequest) -> User:
        if payload.role == "lecturer":
            self._require_invite_code(payload.invite_code)

        # Check if email is already registered
        existing_user = user_repo.get_by_email(db, payload.email)
        if existing_user:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Email đã được sử dụng. Vui lòng đăng nhập hoặc chọn email khác.",
            )

        # Hash password and persist user
        pw_hash = hash_password(payload.password)
        new_user = user_repo.create(
            db=db,
            name=payload.name,
            email=payload.email,
            password_hash=pw_hash,
            role=payload.role,
        )
        return new_user

    @staticmethod
    def _require_invite_code(code: Optional[str]) -> None:
        """Lecturers can read their students' theses, so the role is not open to everyone."""
        expected = settings.LECTURER_INVITE_CODE.strip()
        if not expected:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Hệ thống chưa mở đăng ký giảng viên. Vui lòng liên hệ quản trị viên.",
            )
        if not hmac.compare_digest((code or "").strip().encode(), expected.encode()):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Mã giảng viên không đúng.",
            )

    def authenticate_user(self, db: Session, payload: UserLoginRequest) -> TokenResponse:
        email = payload.email.lower()
        wait_seconds = login_limiter.seconds_until_allowed(email)
        if wait_seconds > 0:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Đăng nhập sai quá nhiều lần. Vui lòng thử lại sau {math.ceil(wait_seconds / 60)} phút.",
                headers={"Retry-After": str(math.ceil(wait_seconds))},
            )

        user = user_repo.get_by_email(db, payload.email)
        if not user or not user.is_active:
            login_limiter.record_failure(email)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Email hoặc mật khẩu không chính xác.",
            )

        if not verify_password(payload.password, user.password_hash):
            login_limiter.record_failure(email)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Email hoặc mật khẩu không chính xác.",
            )

        login_limiter.reset(email)

        # Generate JWT access token with user claims
        token_data = {
            "sub": str(user.id),
            "email": user.email,
            "role": user.role,
        }
        access_token = create_access_token(data=token_data)

        return TokenResponse(
            access_token=access_token,
            token_type="bearer",
            user=UserResponse.model_validate(user),
        )


auth_service = AuthService()

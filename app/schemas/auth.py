from datetime import datetime
from typing import Literal, Optional
from pydantic import BaseModel, EmailStr, Field, ConfigDict, field_validator


class UserResponse(BaseModel):
    """Public user response schema."""
    id: int
    name: str
    email: EmailStr
    role: str
    is_active: bool
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class UserRegisterRequest(BaseModel):
    """Payload for user registration."""
    name: str = Field(..., min_length=2, max_length=100, description="Họ và tên người dùng")
    email: EmailStr = Field(..., description="Địa chỉ email hợp lệ")
    password: str = Field(..., min_length=8, max_length=72, description="Mật khẩu từ 8 ký tự")
    role: Literal["student", "lecturer"] = Field(
        default="student", description="Vai trò: student (mặc định) hoặc lecturer"
    )
    invite_code: Optional[str] = Field(
        default=None, max_length=200, description="Mã giảng viên, bắt buộc khi role là lecturer"
    )

    @field_validator("password")
    @classmethod
    def fit_bcrypt_limit(cls, v: str) -> str:
        # bcrypt only accepts 72 bytes, and an accented Vietnamese letter takes up to 3.
        if len(v.encode("utf-8")) > 72:
            raise ValueError("Mật khẩu quá dài. Vui lòng dùng tối đa 72 ký tự không dấu.")
        return v


class UserLoginRequest(BaseModel):
    """Payload for user login."""
    email: EmailStr = Field(..., description="Email đăng nhập")
    password: str = Field(..., min_length=1, description="Mật khẩu đăng nhập")


class TokenResponse(BaseModel):
    """JWT Token response payload."""
    access_token: str
    token_type: str = "bearer"
    user: UserResponse

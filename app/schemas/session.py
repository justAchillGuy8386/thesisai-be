from datetime import datetime, timezone
from typing import Annotated, List, Optional
from pydantic import BaseModel, Field, PlainSerializer

from app.schemas.question import QuestionResponse


def _serialize_utc_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


UtcDatetime = Annotated[datetime, PlainSerializer(_serialize_utc_iso, return_type=str, when_used="json")]


class PracticeSessionCreateRequest(BaseModel):
    mode: str = Field(
        default="question_answer",
        description="Chế độ luyện tập: question_answer (Tập trung câu hỏi) | full_presentation (Thuyết trình slide)",
    )
    target_questions: int = Field(
        default=12,
        ge=5,
        le=20,
        description="Số lượng câu hỏi cần sinh (khuyến nghị 12 câu)",
    )
    use_general_fallback: bool = Field(
        default=False,
        description="Chủ động cho phép dùng bộ câu hỏi tổng quát nếu AI local không sinh được câu hỏi cá nhân hóa.",
    )


class PracticeSessionListItemResponse(BaseModel):
    id: int
    session_number: int = 1
    project_id: int
    mode: str
    status: str
    knowledge_profile_version: int
    total_questions: int = 0
    answered_questions: int = 0
    has_lecturer_note: bool = False
    started_at: UtcDatetime
    ended_at: Optional[UtcDatetime] = None

    class Config:
        from_attributes = True


class PracticeSessionDetailResponse(BaseModel):
    id: int
    session_number: int = 1
    project_id: int
    mode: str
    status: str
    knowledge_profile_version: int
    started_at: UtcDatetime
    ended_at: Optional[UtcDatetime] = None
    questions: List[QuestionResponse] = Field(default_factory=list)

    class Config:
        from_attributes = True


class UpdateSessionStatusRequest(BaseModel):
    status: str = Field(..., description="in_progress | completed | partial_failed | cancelled")


class QuestionProgressItem(BaseModel):
    question_id: int
    order_index: int
    answer_id: Optional[int] = None
    processing_status: str = Field(
        default="unanswered",
        description="unanswered | queued | transcribing | evaluating | completed | failed",
    )
    overall_score: Optional[float] = None
    error_message: Optional[str] = None


class PracticeSessionProgressResponse(BaseModel):
    session_id: int
    session_number: int = 1
    status: str
    total_questions: int = 0
    answered_count: int = 0
    unanswered_count: int = 0
    queued_count: int = 0
    processing_count: int = 0
    completed_count: int = 0
    failed_count: int = 0
    has_pending_jobs: bool = False
    all_answered_finished: bool = True
    questions: List[QuestionProgressItem] = Field(default_factory=list)


from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field

from app.schemas.session import UtcDatetime


class LecturerProjectSummaryItem(BaseModel):
    """Concise monitoring summary of a thesis project supervised by a lecturer."""

    project_id: int
    title: str
    topic: Optional[str] = None
    status: str
    academic_year: Optional[str] = None

    student_id: int
    student_name: str
    student_email: str

    documents_count: int = 0
    active_document_filename: Optional[str] = None
    knowledge_profile_status: str = "missing"

    total_sessions: int = 0
    evaluated_sessions: int = 0
    latest_score: Optional[float] = None
    best_score: Optional[float] = None
    score_delta: Optional[float] = None
    latest_session_id: Optional[int] = None
    latest_session_number: Optional[int] = None
    latest_session_status: Optional[str] = None
    latest_session_at: Optional[UtcDatetime] = None
    noted_sessions_count: int = 0
    updated_at: UtcDatetime


class LecturerProjectsResponse(BaseModel):
    """Overview list of thesis projects assigned to the logged-in lecturer."""

    total_projects: int = 0
    total_sessions: int = 0
    evaluated_projects_count: int = 0
    average_latest_score: Optional[float] = None
    projects: List[LecturerProjectSummaryItem] = Field(default_factory=list)


class LecturerNoteUpdateRequest(BaseModel):
    """Payload for a lecturer to create, update, or clear a quick feedback note."""

    note: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="Ghi chú phản hồi ngắn của giảng viên (để trống để xóa ghi chú).",
    )


class LecturerNoteResponse(BaseModel):
    """Response after saving a lecturer quick feedback note on a practice session."""

    session_id: int
    project_id: int
    lecturer_note: Optional[str] = None
    lecturer_note_updated_at: Optional[UtcDatetime] = None
    message: str


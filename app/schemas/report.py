from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.schemas.session import UtcDatetime


class CitedSourceItem(BaseModel):
    """Provenance citation resolved from DocumentChunk + Document."""

    chunk_id: int
    document_id: int
    document_filename: Optional[str] = None
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    excerpt: str = ""


class ReportQuestionItem(BaseModel):
    """Comprehensive per-question breakdown inside a Practice Session Report."""

    question_id: int
    order_index: int
    question_text: str
    difficulty: str
    topic_competency: str
    expected_answer_outline: str
    recommended_seconds: int = 120

    # Student answer & audio playback state
    answer_id: Optional[int] = None
    processing_status: str = Field(
        default="unanswered",
        description="unanswered | queued | transcribing | evaluating | completed | failed",
    )
    audio_status: str = Field(
        default="none",
        description="none | active | purged | expired",
    )
    audio_url: Optional[str] = None
    duration_seconds: Optional[float] = None
    transcript: Optional[str] = None
    speech_metrics: Dict[str, Any] = Field(default_factory=dict)
    error_message: Optional[str] = None

    # Rubric evaluation (present when completed)
    overall_score: Optional[float] = None
    content_score: Optional[float] = None
    delivery_score: Optional[float] = None
    criterion_scores: Dict[str, Any] = Field(default_factory=dict)
    feedback: Dict[str, Any] = Field(default_factory=dict)
    model_metadata: Dict[str, Any] = Field(default_factory=dict)

    # Resolved thesis document provenance citations
    cited_sources: List[CitedSourceItem] = Field(default_factory=list)


class SessionReportResponse(BaseModel):
    """Complete evaluation report for a defense practice session (Phase 10)."""

    session_id: int
    session_number: int = 1
    project_id: int
    project_title: str
    project_topic: Optional[str] = None
    student_name: Optional[str] = None
    student_email: Optional[str] = None
    mode: str
    status: str  # in_progress | completed | partial_failed | cancelled
    knowledge_profile_version: int
    started_at: UtcDatetime
    ended_at: Optional[UtcDatetime] = None
    lecturer_note: Optional[str] = None
    lecturer_note_updated_at: Optional[UtcDatetime] = None

    # Completion & duration metrics
    total_questions: int = 0
    answered_count: int = 0
    completed_count: int = 0
    failed_count: int = 0
    pending_count: int = 0
    unanswered_count: int = 0
    completion_rate_pct: float = 0.0
    total_duration_seconds: float = 0.0
    active_audio_count: int = 0

    # Aggregated estimated scores (scale 0-10)
    avg_overall_score: Optional[float] = None
    avg_content_score: Optional[float] = None
    avg_delivery_score: Optional[float] = None

    # Readiness summary & transparency disclaimer
    readiness_level: str = Field(
        default="incomplete",
        description="ready | needs_practice | not_ready | incomplete",
    )
    readiness_label: str = "Chưa đủ dữ liệu đánh giá"
    readiness_summary: str = ""
    disclaimer: str = (
        "Điểm số và đánh giá được tạo tự động bởi AI chỉ mang tính ước tính tham khảo "
        "hỗ trợ ôn luyện, không thay thế Hội đồng chấm đồ án chính thức."
    )

    # Truthful exception reporting
    has_failed_questions: bool = False
    failed_question_orders: List[int] = Field(default_factory=list)
    pending_question_orders: List[int] = Field(default_factory=list)

    # Ordered per-question breakdown
    questions: List[ReportQuestionItem] = Field(default_factory=list)


class SessionPurgeAudioResponse(BaseModel):
    """Result of bulk Privacy-by-Design audio purge for a practice session."""

    session_id: int
    purged_count: int
    already_purged_count: int
    message: str


class ProgressCurvePoint(BaseModel):
    """Single session data point for the Learning Progress Curve."""

    session_id: int
    session_number: int
    status: str
    mode: str
    started_at: UtcDatetime
    ended_at: Optional[UtcDatetime] = None
    total_questions: int = 0
    completed_questions: int = 0
    failed_questions: int = 0
    avg_overall_score: Optional[float] = None
    avg_content_score: Optional[float] = None
    avg_delivery_score: Optional[float] = None


class ProjectProgressCurveResponse(BaseModel):
    """Cross-session score trajectory for a thesis project."""

    project_id: int
    project_title: str
    total_sessions: int = 0
    evaluated_sessions: int = 0
    best_score: Optional[float] = None
    latest_score: Optional[float] = None
    score_delta: Optional[float] = None
    points: List[ProgressCurvePoint] = Field(default_factory=list)


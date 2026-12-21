from datetime import datetime, timezone
from typing import Annotated, Any, Dict, List, Optional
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
    document_id: Optional[int] = Field(
        default=None,
        description="ID tài liệu slide (.pptx/.ppt/.pdf) dành cho chế độ full_presentation (Mode B).",
    )


class QuestionGenerationRequest(BaseModel):
    """Body of the background question generation route."""
    target_questions: int = Field(default=12, ge=5, le=20)
    use_general_fallback: bool = False


class QuestionGenerationJobResponse(BaseModel):
    """Progress of the background generation of a new Q&A session."""
    id: int
    project_id: int
    status: str = Field(..., description="queued | running | succeeded | failed")
    session_id: Optional[int] = None
    target_questions: int
    error: Optional[Dict[str, Any]] = None
    created_at: UtcDatetime
    started_at: Optional[UtcDatetime] = None
    finished_at: Optional[UtcDatetime] = None


class PresentationSlideItem(BaseModel):
    slide_index: int
    title: Optional[str] = None
    has_text: bool = True
    image_url: str


class SlideVisitItem(BaseModel):
    visit_index: int
    slide_index: int
    start_ms: int
    end_ms: int
    duration_ms: int
    duration_seconds: float


class SlideTimingSummaryItem(BaseModel):
    slide_index: int
    total_duration_ms: int
    total_duration_seconds: float
    visit_count: int
    revisit_count: int
    skipped: bool


class PresentationTimingMetrics(BaseModel):
    total_duration_ms: int = 0
    total_duration_seconds: float = 0.0
    total_slides: int = 0
    visited_slides_count: int = 0
    total_visits: int = 0
    skipped_slides: List[int] = Field(default_factory=list)
    revisited_slides: List[int] = Field(default_factory=list)
    visits: List[SlideVisitItem] = Field(default_factory=list)
    per_slide: List[SlideTimingSummaryItem] = Field(default_factory=list)


class TranscriptSegmentItem(BaseModel):
    start: float
    end: float
    text: str


class SlideVisitTranscriptItem(BaseModel):
    visit_index: int
    start_ms: int
    end_ms: int
    duration_seconds: float
    text: str = ""
    word_count: int = 0
    segments: List[TranscriptSegmentItem] = Field(default_factory=list)


class SlideTranscriptItem(BaseModel):
    slide_index: int
    total_duration_seconds: float = 0.0
    visit_count: int = 0
    revisit_count: int = 0
    skipped: bool = False
    word_count: int = 0
    full_text: str = ""
    visits: List[SlideVisitTranscriptItem] = Field(default_factory=list)


class PresentationThesisCitation(BaseModel):
    chunk_id: int
    document_filename: str
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    snippet: str = ""
    similarity: Optional[float] = None


class PresentationSlideFeedbackItem(BaseModel):
    slide_index: int
    slide_title: Optional[str] = None
    has_slide_text: bool = True
    skipped: bool = False
    duration_seconds: float = 0.0
    visit_count: int = 0
    word_count: int = 0
    audio_start_ms: Optional[int] = None
    audio_end_ms: Optional[int] = None
    evidence_status: str = "grounded"
    evidence_note: Optional[str] = None
    alignment_status: str = "aligned"
    comment: str = ""
    suggestion: str = ""
    thesis_citations: List[PresentationThesisCitation] = Field(default_factory=list)


class PresentationHolisticFeedback(BaseModel):
    overall_score: float = 0.0
    structure_feedback: str = ""
    transition_feedback: str = ""
    results_explanation_feedback: str = ""
    overall_summary: str = ""
    improvements: List[str] = Field(default_factory=list)


class PresentationEvaluationResponse(BaseModel):
    model: str = ""
    disclaimer: str = ""
    holistic: PresentationHolisticFeedback
    slide_feedback: List[PresentationSlideFeedbackItem] = Field(default_factory=list)


class PresentationInfoResponse(BaseModel):
    document_id: Optional[int] = None
    document_filename: str
    document_version: int = 1
    total_slides: int = 0
    processing_status: str = "ready_to_record"
    audio_status: str = "none"
    audio_url: Optional[str] = None
    duration_seconds: Optional[float] = None
    timing_metrics: Optional[PresentationTimingMetrics] = None
    transcript: Optional[str] = None
    slide_transcripts: Optional[List[SlideTranscriptItem]] = None
    speech_metrics: Optional[Dict[str, Any]] = None
    evaluation: Optional[PresentationEvaluationResponse] = None
    error_message: Optional[str] = None
    slides: List[PresentationSlideItem] = Field(default_factory=list)


class PresentationReportResponse(BaseModel):
    session_id: int
    session_number: int = 1
    project_id: int
    project_title: str
    status: str
    started_at: UtcDatetime
    ended_at: Optional[UtcDatetime] = None
    lecturer_note: Optional[str] = None
    lecturer_note_updated_at: Optional[UtcDatetime] = None
    presentation: PresentationInfoResponse


class PresentationRetryResponse(BaseModel):
    session_id: int
    processing_status: str
    reused_saved_transcript: bool = False
    message: str


class PresentationSubmitResponse(BaseModel):
    session_id: int
    processing_status: str
    audio_status: str
    audio_url: Optional[str] = None
    duration_seconds: float
    events_saved: int
    timing_metrics: PresentationTimingMetrics
    message: str


class PracticeSessionListItemResponse(BaseModel):
    id: int
    session_number: int = 1
    project_id: int
    mode: str
    status: str
    knowledge_profile_version: int
    total_questions: int = 0
    answered_questions: int = 0
    total_slides: int = 0
    presentation_status: Optional[str] = None
    document_filename: Optional[str] = None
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
    presentation: Optional[PresentationInfoResponse] = None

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


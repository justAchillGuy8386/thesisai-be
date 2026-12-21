from datetime import datetime
import json
import logging
import math
import os
from pathlib import Path
from typing import List, Optional
import uuid
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_db
from app.models.user import User
from app.models.presentation_run import PresentationRun
from app.models.question_generation_job import QuestionGenerationJob
from app.models.slide_event import PresentationSlideEvent
from app.api.deps import get_current_user
from app.schemas.session import (
    PracticeSessionCreateRequest,
    PracticeSessionListItemResponse,
    PracticeSessionDetailResponse,
    PresentationEvaluationResponse,
    PresentationInfoResponse,
    PresentationReportResponse,
    PresentationRetryResponse,
    PresentationSlideItem,
    PresentationSubmitResponse,
    PresentationTimingMetrics,
    SlideTranscriptItem,
    UpdateSessionStatusRequest,
    QuestionProgressItem,
    PracticeSessionProgressResponse,
    QuestionGenerationJobResponse,
    QuestionGenerationRequest,
)
from app.schemas.question import QuestionResponse
from app.schemas.report import (
    SessionReportResponse,
    SessionPurgeAudioResponse,
    ProjectProgressCurveResponse,
)
from app.repositories.project_repo import project_repo
from app.repositories.document_repo import document_repo
from app.repositories.chunk_repo import chunk_repo
from app.repositories.knowledge_profile_repo import knowledge_profile_repo
from app.repositories.session_repo import session_repo
from app.services.question_generator import (
    question_generator_service,
    QuestionGenerationError,
)
from app.services.practice_session_service import (
    NO_INDEXED_DOCUMENT_MESSAGE,
    create_question_session,
    get_active_generation_job,
    get_latest_generation_job,
    run_generation_job,
    start_generation_job,
)
from app.services.slide_render_service import slide_render_service, SlideRenderError
from app.services.presentation_timing_service import compute_slide_timing
from app.services.presentation_processing_pipeline import presentation_processing_pipeline
from app.services.session_report_service import session_report_service
from app.services.ai_worker_lock import AIBusyError, INTERACTIVE_WAIT_SECONDS, ai_slot
from app.services.audio_privacy_service import AudioInUseError, audio_privacy_service
from app.services.background_worker import background_worker

logger = logging.getLogger(__name__)

router = APIRouter(tags=["practice-sessions"])

_ALLOWED_PRESENTATION_AUDIO_MIMES = {
    "audio/webm",
    "video/webm",
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/ogg",
    "audio/mp4",
    "audio/mpeg",
}

_PRESENTATION_ACTIVE_PROCESSING_STATUSES = ("queued", "transcribing", "evaluating")


def _build_question_responses(questions) -> List[QuestionResponse]:
    """Serialize ORM Question objects including real-time Answer processing status."""
    return [
        QuestionResponse(
            id=q.id,
            session_id=q.session_id,
            order_index=q.order_index,
            question_text=q.question_text,
            difficulty=q.difficulty,
            topic_competency=q.topic_competency,
            expected_answer_outline=q.expected_answer_outline,
            source_chunk_ids=q.source_chunk_ids or [],
            recommended_seconds=q.recommended_seconds,
            is_answered=(q.answer is not None),
            answer_id=(q.answer.id if q.answer is not None else None),
            answer_processing_status=(
                q.answer.processing_status if q.answer is not None else "unanswered"
            ),
            created_at=q.created_at,
        )
        for q in questions
    ]


def _build_presentation_response(session_obj) -> Optional[PresentationInfoResponse]:
    """Serialize Mode B PresentationRun metadata and ordered 1..N slide list."""
    run = getattr(session_obj, "presentation_run", None)
    if run is None:
        return None
    slides = [
        PresentationSlideItem(
            slide_index=int(item["slide_index"]),
            title=item.get("title"),
            has_text=bool(item.get("has_text", False)),
            image_url=f"/api/practice/sessions/{session_obj.id}/slides/{int(item['slide_index'])}",
        )
        for item in sorted(
            run.slides_manifest or [],
            key=lambda x: int(x.get("slide_index", 0)),
        )
    ]
    timing_obj = (
        PresentationTimingMetrics(**run.timing_metrics)
        if isinstance(run.timing_metrics, dict) and run.timing_metrics
        else None
    )
    audio_url = (
        f"/api/practice/sessions/{session_obj.id}/presentation/audio"
        if run.audio_status == "active" and run.audio_path
        else None
    )
    slide_transcripts_obj = (
        [SlideTranscriptItem(**item) for item in run.slide_transcripts]
        if isinstance(run.slide_transcripts, list)
        else None
    )
    evaluation_obj = (
        PresentationEvaluationResponse(**run.evaluation_json)
        if isinstance(run.evaluation_json, dict) and run.evaluation_json.get("holistic")
        else None
    )
    return PresentationInfoResponse(
        document_id=run.document_id,
        document_filename=run.document_filename,
        document_version=run.document_version,
        total_slides=run.total_slides,
        processing_status=run.processing_status,
        audio_status=run.audio_status,
        audio_url=audio_url,
        duration_seconds=run.duration_seconds,
        timing_metrics=timing_obj,
        transcript=run.transcript,
        slide_transcripts=slide_transcripts_obj,
        speech_metrics=run.speech_metrics if isinstance(run.speech_metrics, dict) else None,
        evaluation=evaluation_obj,
        error_message=run.error_message,
        slides=slides,
    )


def _resolve_slide_document(db: Session, project_id: int, requested_document_id: Optional[int]):
    """Validate and resolve the active PPTX/PPT/PDF slide deck belonging to this project."""
    if requested_document_id is not None:
        doc = document_repo.get_by_id(db, requested_document_id)
        if not doc or doc.project_id != project_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Không tìm thấy tệp slide thuộc đề tài này.",
            )
        if doc.is_archived:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Tệp slide này thuộc phiên bản cũ đã lưu trữ. Vui lòng chọn tệp slide hiện hành.",
            )
        if not slide_render_service.is_supported_slide_filename(doc.original_filename):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Chế độ Thuyết trình Slide chỉ hỗ trợ tệp .pptx, .ppt hoặc .pdf.",
            )
        return doc

    active_docs = document_repo.get_by_project_id(db, project_id, include_archived=False)
    # While a new version is processing (or has failed) the previous one is still current.
    active_docs.sort(key=lambda d: d.processing_status != "ready")
    pptx_docs = [
        d for d in active_docs
        if Path(d.original_filename or "").suffix.lower() in (".pptx", ".ppt")
    ]
    if pptx_docs:
        return pptx_docs[0]
    pdf_docs = [
        d for d in active_docs
        if Path(d.original_filename or "").suffix.lower() == ".pdf"
    ]
    if pdf_docs:
        return pdf_docs[0]
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Đề tài chưa có tệp slide (.pptx hoặc .pdf) nào để mở chế độ Thuyết trình Slide.",
    )


def _require_standard_target(target_questions: int, use_general_fallback: bool) -> None:
    """Standard personalised sessions need at least 12 verified questions."""
    minimum = question_generator_service.MIN_QUESTIONS
    if not use_general_fallback and target_questions < minimum:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "target_below_minimum",
                "message": f"Phiên luyện tập tiêu chuẩn yêu cầu tối thiểu {minimum} câu hỏi.",
                "minimum": minimum,
            },
        )


@router.post(
    "/projects/{project_id}/practice/sessions",
    response_model=PracticeSessionDetailResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Khởi tạo phiên luyện tập bảo vệ mới (Mode A hỏi đáp hoặc Mode B thuyết trình slide)",
)
def create_practice_session(
    project_id: int,
    request: PracticeSessionCreateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PracticeSessionDetailResponse:
    """
    Tạo một phiên luyện tập bảo vệ (PracticeSession) mới:
    - Mode A (question_answer): Tự động gọi Question Generator sinh bộ 12-15 câu hỏi bám sát tài liệu.
    - Mode B (full_presentation): Gắn tệp slide PPTX/PDF thuộc dự án, render bộ slide (không cần Ollama).
    """
    if request.mode not in ("question_answer", "full_presentation"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Chế độ luyện tập không hợp lệ. Chỉ hỗ trợ 'question_answer' hoặc 'full_presentation'.",
        )

    project = project_repo.get_by_id(db, project_id)
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Không tìm thấy đề tài đồ án tốt nghiệp.",
        )

    # Permission check: Only project owner or admin
    is_owner = project.student_id == current_user.id
    is_admin = current_user.role == "admin"
    if not (is_owner or is_admin):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bạn không có quyền tạo phiên luyện tập cho đề tài này.",
        )

    # Retrieve knowledge profile version
    profile = knowledge_profile_repo.get_by_project_id(db, project_id)
    profile_version = profile.version if profile else 1

    # --- BRANCH: Mode B (Full Slide Presentation — does NOT require Ollama or Q&A generation) ---
    if request.mode == "full_presentation":
        slide_doc = _resolve_slide_document(db, project_id, request.document_id)
        try:
            rendered = slide_render_service.render_document_slides(db=db, document=slide_doc)
        except SlideRenderError as render_err:
            raise HTTPException(
                status_code=render_err.status_code,
                detail=render_err.message,
            ) from render_err

        try:
            session_obj = session_repo.create(
                db=db,
                project_id=project_id,
                mode="full_presentation",
                knowledge_profile_version=profile_version,
            )
            run = PresentationRun(
                session_id=session_obj.id,
                document_id=rendered.document_id,
                document_filename=rendered.document_filename,
                document_version=rendered.document_version,
                total_slides=rendered.total_slides,
                slides_manifest=rendered.slides,
                audio_status="none",
                processing_status="ready_to_record",
            )
            db.add(run)
            db.commit()
            db.refresh(run)
            db.refresh(session_obj)
        except Exception:
            db.rollback()
            raise

        session_num = session_repo.get_session_number(db, session_obj.project_id, session_obj.id)
        return PracticeSessionDetailResponse(
            id=session_obj.id,
            session_number=session_num,
            project_id=session_obj.project_id,
            mode=session_obj.mode,
            status=session_obj.status,
            knowledge_profile_version=session_obj.knowledge_profile_version,
            started_at=session_obj.started_at,
            ended_at=session_obj.ended_at,
            questions=[],
            presentation=_build_presentation_response(session_obj),
        )

    # --- BRANCH: Mode A (Question & Answer Defense) ---
    # Generation takes minutes, longer than some proxies keep a request open, so the web app uses
    # POST /projects/{project_id}/practice/question-generation instead of waiting here.
    _require_standard_target(request.target_questions, request.use_general_fallback)
    if get_active_generation_job(db, project_id) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Đề tài này đang có một lượt sinh câu hỏi chạy nền. Vui lòng đợi hoàn tất.",
        )
    try:
        with ai_slot(timeout=INTERACTIVE_WAIT_SECONDS):
            session_obj, db_questions = create_question_session(
                db=db,
                project=project,
                target_questions=request.target_questions,
                use_general_fallback=request.use_general_fallback,
            )
    except AIBusyError as busy_err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(busy_err)
        ) from busy_err
    except QuestionGenerationError as gen_err:
        raise HTTPException(
            status_code=gen_err.status_code,
            detail=gen_err.detail,
        ) from gen_err
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        ) from val_err

    question_responses = _build_question_responses(db_questions)

    session_num = session_repo.get_session_number(db, session_obj.project_id, session_obj.id)

    return PracticeSessionDetailResponse(
        id=session_obj.id,
        session_number=session_num,
        project_id=session_obj.project_id,
        mode=session_obj.mode,
        status=session_obj.status,
        knowledge_profile_version=session_obj.knowledge_profile_version,
        started_at=session_obj.started_at,
        ended_at=session_obj.ended_at,
        questions=question_responses,
        presentation=_build_presentation_response(session_obj),
    )


def _build_generation_response(job: QuestionGenerationJob) -> QuestionGenerationJobResponse:
    return QuestionGenerationJobResponse(
        id=job.id,
        project_id=job.project_id,
        status=job.status,
        session_id=job.session_id,
        target_questions=job.target_questions,
        error=job.error_detail,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )


def _require_generation_access(db: Session, current_user: User, project_id: int) -> None:
    project = project_repo.get_by_id(db, project_id)
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Không tìm thấy đề tài đồ án tốt nghiệp.",
        )
    if project.student_id != current_user.id and current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bạn không có quyền tạo phiên luyện tập cho đề tài này.",
        )


@router.post(
    "/projects/{project_id}/practice/question-generation",
    response_model=QuestionGenerationJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Sinh câu hỏi và tạo phiên vấn đáp trong nền (trả về ngay)",
)
def start_question_generation(
    project_id: int,
    request: QuestionGenerationRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> QuestionGenerationJobResponse:
    """
    Xếp hàng sinh câu hỏi rồi trả về ngay. Hỏi tiến độ bằng GET cùng đường dẫn; khi trạng thái là
    'succeeded', `session_id` là phiên vừa tạo. Nếu đề tài đang có lượt chạy, trả về lượt đó thay
    vì tạo thêm.
    """
    _require_generation_access(db, current_user, project_id)
    _require_standard_target(request.target_questions, request.use_general_fallback)
    if not chunk_repo.get_active_chunks_by_project(db, project_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=NO_INDEXED_DOCUMENT_MESSAGE
        )

    job, created = start_generation_job(
        db,
        project_id=project_id,
        target_questions=request.target_questions,
        use_general_fallback=request.use_general_fallback,
    )
    if created:
        background_tasks.add_task(background_worker.submit, run_generation_job, job.id)
    return _build_generation_response(job)


@router.get(
    "/projects/{project_id}/practice/question-generation",
    response_model=Optional[QuestionGenerationJobResponse],
    summary="Tiến độ của lượt sinh câu hỏi gần nhất (null nếu chưa có)",
)
def get_question_generation(
    project_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Optional[QuestionGenerationJobResponse]:
    _require_generation_access(db, current_user, project_id)
    job = get_latest_generation_job(db, project_id)
    return _build_generation_response(job) if job is not None else None


@router.get(
    "/projects/{project_id}/practice/sessions",
    response_model=List[PracticeSessionListItemResponse],
    summary="Lấy danh sách các phiên luyện tập của đồ án",
)
def list_project_practice_sessions(
    project_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> List[PracticeSessionListItemResponse]:
    """
    Trả về lịch sử các phiên luyện tập của đồ án, sắp xếp mới nhất lên đầu.
    """
    project = project_repo.get_by_id(db, project_id)
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Không tìm thấy đề tài đồ án tốt nghiệp.",
        )

    is_owner = project.student_id == current_user.id
    is_supervisor = project.supervisor_id == current_user.id
    is_admin = current_user.role == "admin"
    if not (is_owner or is_supervisor or is_admin):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bạn không có quyền xem các phiên luyện tập của đề tài này.",
        )

    sessions = session_repo.list_by_project_id(db, project_id)
    results = []
    for s in sessions:
        s_num = session_repo.get_session_number(db, project_id, s.id)
        total_q = len(s.questions)
        ans_q = sum(1 for q in s.questions if q.answer is not None)
        run = getattr(s, "presentation_run", None)
        results.append(
            PracticeSessionListItemResponse(
                id=s.id,
                session_number=s_num,
                project_id=s.project_id,
                mode=s.mode,
                status=s.status,
                knowledge_profile_version=s.knowledge_profile_version,
                total_questions=total_q,
                answered_questions=ans_q,
                total_slides=(run.total_slides if run is not None else 0),
                presentation_status=(run.processing_status if run is not None else None),
                document_filename=(run.document_filename if run is not None else None),
                has_lecturer_note=bool((s.lecturer_note or "").strip()),
                started_at=s.started_at,
                ended_at=s.ended_at,
            )
        )
    return results


@router.get(
    "/practice/sessions/{session_id}",
    response_model=PracticeSessionDetailResponse,
    summary="Lấy chi tiết phiên luyện tập cụ thể kèm danh sách câu hỏi",
)
def get_practice_session_detail(
    session_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PracticeSessionDetailResponse:
    """
    Lấy thông tin chi tiết của một phiên luyện tập cụ thể kèm toàn bộ câu hỏi.
    """
    session_obj = session_repo.get_by_id(db, session_id)
    if not session_obj:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Phiên luyện tập #{session_id} không tồn tại.",
        )

    project = project_repo.get_by_id(db, session_obj.project_id)
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Đề tài liên quan đến phiên luyện tập không tồn tại.",
        )

    is_owner = project.student_id == current_user.id
    is_supervisor = project.supervisor_id == current_user.id
    is_admin = current_user.role == "admin"
    if not (is_owner or is_supervisor or is_admin):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bạn không có quyền truy cập phiên luyện tập này.",
        )

    sorted_questions = sorted(session_obj.questions, key=lambda q: q.order_index)
    question_responses = _build_question_responses(sorted_questions)

    session_num = session_repo.get_session_number(db, session_obj.project_id, session_obj.id)

    return PracticeSessionDetailResponse(
        id=session_obj.id,
        session_number=session_num,
        project_id=session_obj.project_id,
        mode=session_obj.mode,
        status=session_obj.status,
        knowledge_profile_version=session_obj.knowledge_profile_version,
        started_at=session_obj.started_at,
        ended_at=session_obj.ended_at,
        questions=question_responses,
        presentation=_build_presentation_response(session_obj),
    )


@router.get(
    "/practice/sessions/{session_id}/slides/{slide_index}",
    summary="Tải ảnh trang slide cụ thể của phiên thuyết trình Mode B",
)
def get_presentation_slide_image(
    session_id: int,
    slide_index: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Phục vụ ảnh PNG của đúng trang slide (1-based) có kiểm tra quyền truy cập."""
    session_obj = session_repo.get_by_id(db, session_id)
    if not session_obj:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Phiên luyện tập #{session_id} không tồn tại.",
        )

    project = project_repo.get_by_id(db, session_obj.project_id)
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Đề tài liên quan đến phiên luyện tập không tồn tại.",
        )

    is_owner = project.student_id == current_user.id
    is_supervisor = project.supervisor_id == current_user.id
    is_admin = current_user.role == "admin"
    if not (is_owner or is_supervisor or is_admin):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bạn không có quyền truy cập slide của phiên luyện tập này.",
        )

    run = session_obj.presentation_run
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Phiên luyện tập này không có bộ slide thuyết trình.",
        )

    img_path = slide_render_service.get_slide_image_path(run.slides_manifest, slide_index)
    if not img_path or not img_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy hình ảnh cho slide số {slide_index}.",
        )

    return FileResponse(
        path=str(img_path),
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.post(
    "/practice/sessions/{session_id}/presentation/submit",
    response_model=PresentationSubmitResponse,
    status_code=status.HTTP_200_OK,
    summary="Nộp file ghi âm toàn buổi thuyết trình Mode B kèm nhật ký chuyển slide",
)
def submit_presentation_recording(
    session_id: int,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="File ghi âm liên tục toàn buổi thuyết trình"),
    events_json: str = Form(..., description="Danh sách JSON sự kiện chuyển slide [{slide_index, elapsed_ms}]"),
    duration_seconds: Optional[float] = Form(None, description="Tổng thời lượng ghi âm (giây)"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PresentationSubmitResponse:
    """
    Tiếp nhận 1 tệp âm thanh liên tục và nhật ký chuyển slide cho phiên Mode B:
    - Kiểm tra quyền sở hữu, định dạng audio và giới hạn dung lượng riêng cho Mode B.
    - Lưu tệp audio vào bộ nhớ cục bộ và lưu toàn bộ sự kiện vào presentation_slide_events.
    - Tính toán ngay timing_metrics (thời lượng từng slide, lượt quay lại, slide bỏ qua).
    """
    session_obj = session_repo.get_by_id(db, session_id)
    if not session_obj:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Phiên luyện tập #{session_id} không tồn tại.",
        )

    project = project_repo.get_by_id(db, session_obj.project_id)
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Đề tài liên quan đến phiên luyện tập không tồn tại.",
        )

    is_owner = project.student_id == current_user.id
    is_admin = current_user.role == "admin"
    if not (is_owner or is_admin):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bạn không có quyền nộp bản thu cho phiên thuyết trình này.",
        )

    run = session_obj.presentation_run
    if session_obj.mode != "full_presentation" or run is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Phiên luyện tập này không phải chế độ Thuyết trình Slide (Mode B).",
        )

    if run.processing_status in _PRESENTATION_ACTIVE_PROCESSING_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Bản thu trước đó đang được xử lý (gỡ băng/đánh giá). Vui lòng đợi hoàn tất trước khi nộp bản thu mới.",
        )

    # 1. Validate slide transition events JSON
    try:
        raw_events = json.loads(events_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Danh sách sự kiện chuyển slide không đúng định dạng JSON: {exc.msg}",
        ) from exc

    if not isinstance(raw_events, list) or len(raw_events) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cần tối thiểu 1 sự kiện slide để ghi nhận thời gian trình chiếu.",
        )

    parsed_events = []
    for ev in raw_events:
        if not isinstance(ev, dict):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Mỗi sự kiện slide phải là đối tượng JSON hợp lệ.",
            )
        try:
            slide_idx = int(ev.get("slide_index"))
            elapsed_ms = int(round(float(ev.get("elapsed_ms", 0))))
        except (TypeError, ValueError, OverflowError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Giá trị slide_index hoặc elapsed_ms không hợp lệ.",
            ) from exc

        if slide_idx < 1 or slide_idx > max(1, run.total_slides):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Chỉ số slide {slide_idx} nằm ngoài phạm vi bộ slide (1..{run.total_slides}).",
            )
        if elapsed_ms < 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Mốc thời gian elapsed_ms không được âm.",
            )

        ev_type = str(ev.get("event_type") or "slide_change").strip()[:50] or "slide_change"
        parsed_events.append(
            {
                "slide_index": slide_idx,
                "elapsed_ms": elapsed_ms,
                "event_type": ev_type,
            }
        )

    # 2. Validate audio MIME type & size (streaming write with strict Mode B ceiling)
    raw_mime = (file.content_type or "audio/webm").split(";")[0].strip().lower()
    if raw_mime not in _ALLOWED_PRESENTATION_AUDIO_MIMES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Định dạng âm thanh '{file.content_type}' không được hỗ trợ.",
        )

    ext = ".webm"
    if "wav" in raw_mime:
        ext = ".wav"
    elif "ogg" in raw_mime:
        ext = ".ogg"
    elif "mp4" in raw_mime:
        ext = ".mp4"
    elif "mpeg" in raw_mime:
        ext = ".mp3"

    max_mb = max(1, int(getattr(settings, "MAX_PRESENTATION_AUDIO_SIZE_MB", 30)))
    max_bytes = max_mb * 1024 * 1024

    target_dir = Path(settings.STORAGE_DIR) / "audio_recordings" / f"session_{session_id}"
    target_dir.mkdir(parents=True, exist_ok=True)
    filepath = target_dir / f"presentation_{uuid.uuid4().hex[:10]}{ext}"

    total_written = 0
    try:
        with open(filepath, "wb") as out_buf:
            while True:
                chunk = file.file.read(65536)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > max_bytes:
                    out_buf.close()
                    filepath.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"Dung lượng tệp ghi âm vượt quá giới hạn tối đa {max_mb}MB cho buổi thuyết trình.",
                    )
                out_buf.write(chunk)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Could not store the recording of session #%s: %s", session_id, exc)
        filepath.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Không thể lưu tệp âm thanh thuyết trình trên máy chủ.",
        ) from exc

    if total_written < 100:
        filepath.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tệp âm thanh quá ngắn hoặc không chứa dữ liệu ghi âm hợp lệ.",
        )

    # 3. Compute exact timing metrics across all visits & slides
    max_event_ms = max(ev["elapsed_ms"] for ev in parsed_events)
    if duration_seconds is not None and math.isfinite(duration_seconds) and duration_seconds > 0:
        total_duration_ms = max(int(round(duration_seconds * 1000)), max_event_ms)
    else:
        total_duration_ms = max_event_ms
    effective_duration_sec = round(total_duration_ms / 1000.0, 2)

    timing_metrics = compute_slide_timing(
        events=parsed_events,
        total_slides=run.total_slides,
        total_duration_ms=total_duration_ms,
    )

    # 4. Claim processing slot conditionally & persist events atomically (prevents concurrent overwrite)
    old_audio_path = run.audio_path
    try:
        claimed_rows = (
            db.query(PresentationRun)
            .filter(
                PresentationRun.id == run.id,
                PresentationRun.processing_status.notin_(_PRESENTATION_ACTIVE_PROCESSING_STATUSES),
            )
            .update(
                {
                    PresentationRun.audio_path: str(filepath),
                    PresentationRun.audio_mime_type: raw_mime,
                    PresentationRun.audio_status: "active",
                    PresentationRun.duration_seconds: effective_duration_sec,
                    PresentationRun.timing_metrics: timing_metrics,
                    PresentationRun.transcript: None,
                    PresentationRun.transcript_segments: None,
                    PresentationRun.slide_transcripts: None,
                    PresentationRun.speech_metrics: None,
                    PresentationRun.evaluation_json: None,
                    PresentationRun.processing_status: "queued",
                    PresentationRun.error_message: None,
                    PresentationRun.updated_at: datetime.utcnow(),
                },
                synchronize_session=False,
            )
        )
        if claimed_rows != 1:
            db.rollback()
            filepath.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Bản thu trước đó đang được xử lý (gỡ băng/đánh giá). Vui lòng đợi hoàn tất trước khi nộp bản thu mới.",
            )

        db.query(PresentationSlideEvent).filter(
            PresentationSlideEvent.session_id == session_id
        ).delete(synchronize_session=False)

        for ev in parsed_events:
            db.add(
                PresentationSlideEvent(
                    session_id=session_id,
                    slide_index=ev["slide_index"],
                    event_type=ev["event_type"],
                    elapsed_ms=ev["elapsed_ms"],
                )
            )

        db.commit()
        db.refresh(run)
    except HTTPException:
        raise
    except Exception:
        db.rollback()
        filepath.unlink(missing_ok=True)
        raise

    # Clean up previous recording file on disk if this was a re-submission
    if old_audio_path and old_audio_path != str(filepath) and os.path.exists(old_audio_path):
        try:
            Path(old_audio_path).unlink(missing_ok=True)
        except OSError:
            pass

    # Enqueue single-pass Whisper STT + slide alignment on shared AI worker lock (12.3)
    background_tasks.add_task(
        background_worker.submit,
        presentation_processing_pipeline.process_presentation,
        session_id,
    )

    return PresentationSubmitResponse(
        session_id=session_id,
        processing_status=run.processing_status,
        audio_status=run.audio_status,
        audio_url=f"/api/practice/sessions/{session_id}/presentation/audio",
        duration_seconds=effective_duration_sec,
        events_saved=len(parsed_events),
        timing_metrics=PresentationTimingMetrics(**timing_metrics),
        message="Đã lưu bản thu thuyết trình và xếp hàng gỡ băng tự động theo từng slide.",
    )


@router.post(
    "/practice/sessions/{session_id}/presentation/retry",
    response_model=PresentationRetryResponse,
    status_code=status.HTTP_200_OK,
    summary="Chạy lại xử lý nền cho phiên thuyết trình Mode B (tái sử dụng transcript nếu STT đã xong)",
)
def retry_presentation_processing(
    session_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PresentationRetryResponse:
    """
    Khởi động lại xử lý nền cho Mode B:
    - Nếu STT trước đó lỗi: dùng lại tệp audio đã lưu để gỡ băng lại.
    - Nếu STT đã xong và lưu transcript: bỏ qua Whisper, chỉ chạy lại bước đánh giá phía sau.
    """
    session_obj = session_repo.get_by_id(db, session_id)
    if not session_obj:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Phiên luyện tập #{session_id} không tồn tại.",
        )

    project = project_repo.get_by_id(db, session_obj.project_id)
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Đề tài liên quan đến phiên luyện tập không tồn tại.",
        )

    is_owner = project.student_id == current_user.id
    is_admin = current_user.role == "admin"
    if not (is_owner or is_admin):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bạn không có quyền chạy lại xử lý cho phiên thuyết trình này.",
        )

    run = session_obj.presentation_run
    if session_obj.mode != "full_presentation" or run is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Phiên luyện tập này không phải chế độ Thuyết trình Slide (Mode B).",
        )

    if run.processing_status in _PRESENTATION_ACTIVE_PROCESSING_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Phiên thuyết trình này đang trong quá trình xử lý nền. Vui lòng đợi hoàn tất trước khi chạy lại.",
        )

    has_saved_transcript = (
        run.transcript is not None
        and run.transcript_segments is not None
        and run.slide_transcripts is not None
    )
    has_active_audio = (
        run.audio_status == "active"
        and bool(run.audio_path)
        and os.path.exists(run.audio_path)
    )

    if not has_saved_transcript and not has_active_audio:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Không còn tệp âm thanh hoặc bản gỡ băng để chạy lại. Vui lòng thu âm lại.",
        )

    claimed_rows = (
        db.query(PresentationRun)
        .filter(
            PresentationRun.id == run.id,
            PresentationRun.processing_status.notin_(_PRESENTATION_ACTIVE_PROCESSING_STATUSES),
        )
        .update(
            {
                PresentationRun.processing_status: "queued",
                PresentationRun.error_message: None,
                PresentationRun.updated_at: datetime.utcnow(),
            },
            synchronize_session=False,
        )
    )
    if claimed_rows != 1:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Phiên thuyết trình này đang trong quá trình xử lý nền. Vui lòng đợi hoàn tất trước khi chạy lại.",
        )
    db.commit()

    background_tasks.add_task(
        background_worker.submit,
        presentation_processing_pipeline.process_presentation,
        session_id,
    )

    return PresentationRetryResponse(
        session_id=session_id,
        processing_status="queued",
        reused_saved_transcript=has_saved_transcript,
        message=(
            "Đã xếp hàng đánh giá lại bằng bản gỡ băng đã lưu (không cần chạy lại Whisper)."
            if has_saved_transcript
            else "Đã xếp hàng gỡ băng lại từ tệp âm thanh đã lưu."
        ),
    )


@router.get(
    "/practice/sessions/{session_id}/presentation/audio",
    summary="Phát lại tệp ghi âm toàn buổi thuyết trình Mode B",
)
def get_presentation_audio(
    session_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Phục vụ tệp âm thanh thuyết trình Mode B có kiểm tra quyền truy cập."""
    session_obj = session_repo.get_by_id(db, session_id)
    if not session_obj:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Phiên luyện tập #{session_id} không tồn tại.",
        )

    project = project_repo.get_by_id(db, session_obj.project_id)
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Đề tài liên quan đến phiên luyện tập không tồn tại.",
        )

    is_owner = project.student_id == current_user.id
    is_supervisor = project.supervisor_id == current_user.id
    is_admin = current_user.role == "admin"
    if not (is_owner or is_supervisor or is_admin):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bạn không có quyền nghe tệp âm thanh của phiên này.",
        )

    run = session_obj.presentation_run
    if run is None or run.audio_status != "active" or not run.audio_path or not os.path.exists(run.audio_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Tệp ghi âm của buổi thuyết trình không tồn tại hoặc đã được tiêu hủy.",
        )

    return FileResponse(
        path=run.audio_path,
        media_type=run.audio_mime_type or "audio/webm",
    )


@router.get(
    "/practice/sessions/{session_id}/presentation/report",
    response_model=PresentationReportResponse,
    summary="Lấy Báo cáo thuyết trình Mode B có bằng chứng (Thời gian · Nội dung theo slide · Toàn bài)",
)
def get_presentation_report(
    session_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PresentationReportResponse:
    """
    Trả về báo cáo Mode B đầy đủ theo 3 phần:
    - Thời gian (luôn hiển thị ngay cả khi Whisper/Ollama đang chạy nền).
    - Nội dung đối chiếu từng slide kèm mốc audio và trích dẫn tài liệu đồ án.
    - Nhận xét toàn bài (bố cục, chuyển ý, giải thích kết quả, 2-3 cải thiện).
    """
    session_obj = session_repo.get_by_id(db, session_id)
    if not session_obj:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Phiên luyện tập #{session_id} không tồn tại.",
        )

    project = project_repo.get_by_id(db, session_obj.project_id)
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Đề tài liên quan đến phiên luyện tập không tồn tại.",
        )

    is_owner = project.student_id == current_user.id
    is_supervisor = project.supervisor_id == current_user.id
    is_admin = current_user.role == "admin"
    if not (is_owner or is_supervisor or is_admin):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bạn không có quyền xem báo cáo thuyết trình của phiên này.",
        )

    pres_resp = _build_presentation_response(session_obj)
    if session_obj.mode != "full_presentation" or pres_resp is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Phiên luyện tập này không phải chế độ Thuyết trình Slide (Mode B).",
        )

    session_num = session_repo.get_session_number(db, session_obj.project_id, session_obj.id)
    return PresentationReportResponse(
        session_id=session_obj.id,
        session_number=session_num,
        project_id=session_obj.project_id,
        project_title=project.title,
        status=session_obj.status,
        started_at=session_obj.started_at,
        ended_at=session_obj.ended_at,
        lecturer_note=session_obj.lecturer_note,
        lecturer_note_updated_at=session_obj.lecturer_note_updated_at,
        presentation=pres_resp,
    )


@router.get(
    "/practice/sessions/{session_id}/progress",
    response_model=PracticeSessionProgressResponse,
    summary="Theo dõi trạng thái xử lý ngầm của toàn bộ câu hỏi trong phiên luyện tập",
)
def get_practice_session_progress(
    session_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PracticeSessionProgressResponse:
    """
    Trả về tóm tắt trạng thái xử lý thực tế (unanswered, queued, transcribing,
    evaluating, completed, failed) cho toàn bộ câu hỏi trong phiên để UI cập nhật
    icon tiến trình theo thời gian thực và kiểm tra job ngầm trước khi kết thúc phiên.
    """
    session_obj = session_repo.get_by_id(db, session_id)
    if not session_obj:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Phiên luyện tập #{session_id} không tồn tại.",
        )

    project = project_repo.get_by_id(db, session_obj.project_id)
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Đề tài liên quan đến phiên luyện tập không tồn tại.",
        )

    is_owner = project.student_id == current_user.id
    is_supervisor = project.supervisor_id == current_user.id
    is_admin = current_user.role == "admin"
    if not (is_owner or is_supervisor or is_admin):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bạn không có quyền truy cập tiến trình phiên luyện tập này.",
        )

    sorted_questions = sorted(session_obj.questions, key=lambda q: q.order_index)
    progress_items: List[QuestionProgressItem] = []

    unanswered_count = 0
    queued_count = 0
    processing_count = 0
    completed_count = 0
    failed_count = 0

    for q in sorted_questions:
        ans = q.answer
        if ans is None:
            unanswered_count += 1
            progress_items.append(
                QuestionProgressItem(
                    question_id=q.id,
                    order_index=q.order_index,
                    answer_id=None,
                    processing_status="unanswered",
                    overall_score=None,
                    error_message=None,
                )
            )
            continue

        st = ans.processing_status or "queued"
        if st == "queued":
            queued_count += 1
        elif st in ("transcribing", "evaluating"):
            processing_count += 1
        elif st == "completed":
            completed_count += 1
        elif st == "failed":
            failed_count += 1
        else:
            processing_count += 1

        err_msg = None
        if st == "failed" and isinstance(ans.error_fields, dict):
            err_msg = ans.error_fields.get("error")

        score = (
            ans.evaluation.overall_score
            if ans.evaluation is not None and not ans.evaluation.is_placeholder
            else None
        )

        progress_items.append(
            QuestionProgressItem(
                question_id=q.id,
                order_index=q.order_index,
                answer_id=ans.id,
                processing_status=st,
                overall_score=score,
                error_message=err_msg,
            )
        )

    total_questions = len(sorted_questions)
    answered_count = total_questions - unanswered_count
    has_pending_jobs = (queued_count + processing_count) > 0
    session_num = session_repo.get_session_number(db, session_obj.project_id, session_obj.id)

    return PracticeSessionProgressResponse(
        session_id=session_obj.id,
        session_number=session_num,
        status=session_obj.status,
        total_questions=total_questions,
        answered_count=answered_count,
        unanswered_count=unanswered_count,
        queued_count=queued_count,
        processing_count=processing_count,
        completed_count=completed_count,
        failed_count=failed_count,
        has_pending_jobs=has_pending_jobs,
        all_answered_finished=(not has_pending_jobs),
        questions=progress_items,
    )


@router.patch(
    "/practice/sessions/{session_id}/status",
    response_model=PracticeSessionDetailResponse,
    summary="Cập nhật trạng thái phiên luyện tập (hoàn thành hoặc hủy)",
)
def update_practice_session_status(
    session_id: int,
    request: UpdateSessionStatusRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PracticeSessionDetailResponse:
    """
    Cập nhật trạng thái phiên luyện tập thành 'completed', 'partial_failed' hoặc 'cancelled'.
    Nếu yêu cầu kết thúc phiên ('completed') nhưng có câu trả lời bị lỗi xử lý ('failed'),
    hệ thống tự động gán trạng thái trung thực là 'partial_failed'.
    """
    session_obj = session_repo.get_by_id(db, session_id)
    if not session_obj:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Phiên luyện tập #{session_id} không tồn tại.",
        )

    project = project_repo.get_by_id(db, session_obj.project_id)
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Đề tài không tồn tại.",
        )

    is_owner = project.student_id == current_user.id
    is_admin = current_user.role == "admin"
    if not (is_owner or is_admin):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bạn không có quyền cập nhật trạng thái phiên này.",
        )

    allowed_statuses = ["in_progress", "completed", "partial_failed", "cancelled"]
    if request.status not in allowed_statuses:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Trạng thái không hợp lệ. Phải thuộc: {', '.join(allowed_statuses)}",
        )

    target_status = request.status
    if target_status == "completed":
        has_failed_answer = any(
            q.answer is not None and q.answer.processing_status == "failed"
            for q in session_obj.questions
        )
        if has_failed_answer:
            target_status = "partial_failed"

    updated_session = session_repo.update_status(db, session_obj, status=target_status)

    sorted_questions = sorted(updated_session.questions, key=lambda q: q.order_index)
    question_responses = _build_question_responses(sorted_questions)

    session_num = session_repo.get_session_number(db, updated_session.project_id, updated_session.id)

    return PracticeSessionDetailResponse(
        id=updated_session.id,
        session_number=session_num,
        project_id=updated_session.project_id,
        mode=updated_session.mode,
        status=updated_session.status,
        knowledge_profile_version=updated_session.knowledge_profile_version,
        started_at=updated_session.started_at,
        ended_at=updated_session.ended_at,
        questions=question_responses,
        presentation=_build_presentation_response(updated_session),
    )


@router.get(
    "/practice/sessions/{session_id}/report",
    response_model=SessionReportResponse,
    summary="Lấy Báo cáo Đánh giá Tổng kết đầy đủ của phiên luyện tập (kèm trích dẫn trang/slide)",
)
def get_practice_session_report(
    session_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> SessionReportResponse:
    """
    Tổng hợp toàn bộ báo cáo phiên luyện tập (Phase 10):
    - Điểm ước tính tổng thể, nội dung, phong thái, mức độ sẵn sàng bảo vệ.
    - Chi tiết từng câu hỏi: audio player, transcript, rubric, nhận xét & trích dẫn trang tài liệu.
    - Thông báo trung thực các câu lỗi hoặc còn đang xử lý ngầm.
    """
    session_obj = session_repo.get_by_id(db, session_id)
    if not session_obj:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Phiên luyện tập #{session_id} không tồn tại.",
        )

    project = project_repo.get_by_id(db, session_obj.project_id)
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Đề tài liên quan đến phiên luyện tập không tồn tại.",
        )

    is_owner = project.student_id == current_user.id
    is_supervisor = project.supervisor_id == current_user.id
    is_admin = current_user.role == "admin"
    if not (is_owner or is_supervisor or is_admin):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bạn không có quyền xem báo cáo phiên luyện tập này.",
        )

    return session_report_service.build_session_report(
        db=db,
        session_obj=session_obj,
        project=project,
    )


@router.post(
    "/practice/sessions/{session_id}/purge-all-audio",
    response_model=SessionPurgeAudioResponse,
    summary="Tiêu hủy toàn bộ tệp âm thanh còn lưu trữ của phiên luyện tập (Privacy-by-Design)",
)
def purge_session_all_audio(
    session_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> SessionPurgeAudioResponse:
    """
    Xóa triệt để tất cả các file ghi âm giọng nói đang còn lưu trữ của một phiên,
    bảo toàn 100% bản gỡ băng (transcript) và kết quả chấm điểm.
    """
    session_obj = session_repo.get_by_id(db, session_id)
    if not session_obj:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Phiên luyện tập #{session_id} không tồn tại.",
        )

    project = project_repo.get_by_id(db, session_obj.project_id)
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Đề tài không tồn tại.",
        )

    is_owner = project.student_id == current_user.id
    is_admin = current_user.role == "admin"
    if not (is_owner or is_admin):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bạn không có quyền tiêu hủy tệp âm thanh của phiên này.",
        )

    answers = [q.answer for q in session_obj.questions if q.answer is not None]
    try:
        purged_count, already_purged_count = audio_privacy_service.purge_session_audio(
            db=db,
            answers=answers,
        )
        pres_purged, pres_already = audio_privacy_service.purge_presentation_run_audio(
            db=db,
            presentation_run=session_obj.presentation_run,
        )
    except AudioInUseError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    purged_count += pres_purged
    already_purged_count += pres_already

    if purged_count > 0:
        msg = (
            f"Đã tiêu hủy an toàn {purged_count} tệp ghi âm của phiên. "
            "Toàn bộ transcript và điểm số đánh giá vẫn được bảo lưu."
        )
    else:
        msg = "Tất cả tệp ghi âm trong phiên này đều đã được tiêu hủy trước đó."

    return SessionPurgeAudioResponse(
        session_id=session_obj.id,
        purged_count=purged_count,
        already_purged_count=already_purged_count,
        message=msg,
    )


@router.get(
    "/projects/{project_id}/practice/progress-curve",
    response_model=ProjectProgressCurveResponse,
    summary="Lấy dữ liệu Biểu đồ Tiến bộ qua nhiều phiên luyện tập của đề tài",
)
def get_project_progress_curve(
    project_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ProjectProgressCurveResponse:
    """
    Thống kê diễn biến điểm số (tổng thể, nội dung, phong thái) theo thứ tự thời gian
    qua các phiên luyện tập của đề tài (dựa trên dữ liệu DB, hoạt động ngay cả khi audio đã tiêu hủy).
    """
    project = project_repo.get_by_id(db, project_id)
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Không tìm thấy đề tài đồ án tốt nghiệp.",
        )

    is_owner = project.student_id == current_user.id
    is_supervisor = project.supervisor_id == current_user.id
    is_admin = current_user.role == "admin"
    if not (is_owner or is_supervisor or is_admin):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bạn không có quyền xem thống kê tiến bộ của đề tài này.",
        )

    return session_report_service.build_project_progress_curve(db=db, project=project)


import logging
import math
import os
import uuid
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, BackgroundTasks, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_db
from app.models.question import Question
from app.models.user import User
from app.api.deps import get_current_user, require_admin
from app.schemas.answer import AnswerSubmitResponse, AnswerDetailResponse
from app.schemas.evaluation import AnswerEvaluationResponse
from app.repositories.session_repo import session_repo
from app.repositories.question_repo import question_repo
from app.repositories.project_repo import project_repo
from app.repositories.answer_repo import AnswerBusyError, answer_repo
from app.repositories.evaluation_repo import evaluation_repo
from app.services.answer_processing_pipeline import answer_processing_pipeline
from app.services.evaluation_service import EvaluationUnavailableError, evaluation_service
from app.services.ai_worker_lock import AIBusyError, INTERACTIVE_WAIT_SECONDS, ai_slot
from app.services.audio_privacy_service import AudioInUseError, audio_privacy_service
from app.services.background_worker import background_worker

logger = logging.getLogger(__name__)

router = APIRouter(tags=["answers"])

ALLOWED_AUDIO_MIMES = {
    "audio/webm",
    "video/webm",
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/ogg",
    "audio/mp4",
    "audio/mpeg",
}


_ACTIVE_STATUSES = ("queued", "transcribing", "evaluating")
_BUSY_ANSWER_DETAIL = "Câu trả lời này đang được xử lý. Vui lòng đợi hoàn tất rồi thử lại."


def _require_open_session(db: Session, session_id: int) -> None:
    """Answers may only be added while the session is still in progress."""
    session_obj = session_repo.get_by_id(db, session_id)
    if session_obj is not None and session_obj.status != "in_progress":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Phiên luyện tập đã kết thúc nên không nhận thêm câu trả lời. Hãy mở lại phiên trước khi thu âm.",
        )


def _require_question_access(
    db: Session,
    current_user: User,
    session_id: int,
    question_id: int,
    *,
    allow_supervisor: bool,
    forbidden_detail: str,
) -> Question:
    """
    Single authorization gate for every /sessions/{session_id}/questions/{question_id}/... route.

    Checks the caller's rights on the session AND that the question belongs to that session.
    Without the second check a student could pair their own session_id with someone else's
    question_id and read, re-score or delete that student's answer.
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

    allowed = project.student_id == current_user.id or current_user.role == "admin"
    if allow_supervisor and project.supervisor_id == current_user.id:
        allowed = True
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=forbidden_detail,
        )

    question = question_repo.get_by_id(db, question_id)
    if not question or question.session_id != session_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Câu hỏi #{question_id} không thuộc phiên luyện tập #{session_id}.",
        )
    return question


@router.post(
    "/sessions/{session_id}/questions/{question_id}/answer",
    response_model=AnswerSubmitResponse,
    status_code=status.HTTP_200_OK,
    summary="Nộp file ghi âm câu trả lời của sinh viên (phản hồi ngay < 500ms)",
)
def submit_question_audio_answer(
    session_id: int,
    question_id: int,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="File audio ghi âm (WebM/WAV)"),
    duration_seconds: Optional[float] = Form(None, description="Thời lượng ghi âm thực tế (giây)"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> AnswerSubmitResponse:
    """
    Tiếp nhận file ghi âm câu trả lời của sinh viên cho một câu hỏi cụ thể,
    lưu file an toàn trên ổ đĩa cục bộ, tạo/cập nhật record Answer với trạng thái 'queued',
    và phản hồi HTTP 200 ngay lập tức mà không bắt sinh viên chờ đợi STT hay LLM.
    """
    _require_question_access(
        db,
        current_user,
        session_id,
        question_id,
        allow_supervisor=False,
        forbidden_detail="Bạn không có quyền nộp câu trả lời cho phiên luyện tập này.",
    )

    _require_open_session(db, session_id)
    existing = answer_repo.get_by_question_id(db, question_id)
    if existing is not None and existing.processing_status in ("transcribing", "evaluating"):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_BUSY_ANSWER_DETAIL)

    if duration_seconds is not None and not (
        math.isfinite(duration_seconds) and duration_seconds >= 0
    ):
        duration_seconds = None

    # 4. Validate audio file type and size
    raw_mime = (file.content_type or "audio/webm").split(";")[0].strip().lower()
    if raw_mime not in ALLOWED_AUDIO_MIMES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Định dạng âm thanh '{file.content_type}' không được hỗ trợ. Vui lòng ghi âm chuẩn WebM hoặc WAV.",
        )

    # Determine extension
    ext = ".webm"
    if "wav" in raw_mime:
        ext = ".wav"
    elif "ogg" in raw_mime:
        ext = ".ogg"
    elif "mp4" in raw_mime:
        ext = ".mp4"

    # 5. Prepare storage directory (Privacy-by-Design)
    target_dir = Path(settings.STORAGE_DIR) / "audio_recordings" / f"session_{session_id}"
    target_dir.mkdir(parents=True, exist_ok=True)

    filename = f"q_{question_id}_{uuid.uuid4().hex[:10]}{ext}"
    filepath = target_dir / filename

    max_bytes = settings.MAX_AUDIO_SIZE_MB * 1024 * 1024
    file_size = 0
    try:
        with open(filepath, "wb") as buffer:
            while block := file.file.read(65536):
                file_size += len(block)
                if file_size > max_bytes:
                    break
                buffer.write(block)
    except OSError as e:
        logger.error("Could not store the recording of question #%s: %s", question_id, e)
        filepath.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Không thể lưu trữ tệp âm thanh trên máy chủ.",
        ) from e

    if file_size > max_bytes:
        filepath.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Tệp ghi âm vượt quá giới hạn {settings.MAX_AUDIO_SIZE_MB}MB cho một câu trả lời.",
        )

    # Minimum size verification (at least 100 bytes to prevent empty audio blobs)
    if file_size < 100:
        filepath.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tệp âm thanh quá ngắn hoặc không chứa dữ liệu ghi âm hợp lệ.",
        )

    # 6. Save or update Answer record in database
    try:
        answer, replaced_audio_path = answer_repo.save_recording(
            db=db,
            question_id=question_id,
            audio_path=str(filepath),
            audio_mime_type=raw_mime,
            duration_seconds=duration_seconds,
        )
    except AnswerBusyError as e:
        filepath.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=_BUSY_ANSWER_DETAIL
        ) from e
    except Exception:
        db.rollback()
        filepath.unlink(missing_ok=True)
        raise

    # The replaced recording is no longer reachable from the app, so it must not stay on disk.
    if replaced_audio_path:
        try:
            Path(replaced_audio_path).unlink(missing_ok=True)
        except OSError as e:
            logger.warning("Could not delete the replaced recording of answer #%s: %s", answer.id, e)

    # 7. Enqueue asynchronous STT & speech analytics pipeline
    background_tasks.add_task(
        background_worker.submit, answer_processing_pipeline.process_answer, answer.id
    )

    return AnswerSubmitResponse(
        id=answer.id,
        question_id=answer.question_id,
        audio_path=answer.audio_path,
        audio_mime_type=answer.audio_mime_type,
        duration_seconds=answer.duration_seconds,
        processing_status=answer.processing_status,
        audio_status=answer.audio_status,
        created_at=answer.created_at,
        message="Đã tiếp nhận file ghi âm thành công. Tác vụ xử lý ngầm đang xếp hàng.",
    )


@router.get(
    "/sessions/{session_id}/questions/{question_id}/answer",
    response_model=AnswerDetailResponse,
    summary="Lấy chi tiết và trạng thái xử lý câu trả lời của một câu hỏi",
)
def get_question_answer_detail(
    session_id: int,
    question_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> AnswerDetailResponse:
    """
    Truy vấn trạng thái xử lý (queued, transcribing, evaluating, completed)
    và nội dung văn bản transcript của câu trả lời.
    """
    _require_question_access(
        db,
        current_user,
        session_id,
        question_id,
        allow_supervisor=True,
        forbidden_detail="Bạn không có quyền xem câu trả lời của phiên này.",
    )

    answer = answer_repo.get_by_question_id(db, question_id)
    if not answer:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Câu hỏi #{question_id} chưa có câu trả lời nào được nộp.",
        )

    audio_url = None
    if answer.audio_status == "active" and answer.audio_path and os.path.exists(answer.audio_path):
        audio_url = f"{settings.API_V1_STR}/answers/{answer.id}/audio"

    return AnswerDetailResponse(
        id=answer.id,
        question_id=answer.question_id,
        audio_mime_type=answer.audio_mime_type,
        duration_seconds=answer.duration_seconds,
        transcript=answer.transcript,
        transcript_segments=answer.transcript_segments,
        processing_status=answer.processing_status,
        audio_status=answer.audio_status,
        audio_url=audio_url,
        error_fields=answer.error_fields,
        created_at=answer.created_at,
        updated_at=answer.updated_at,
    )


@router.get(
    "/answers/{answer_id}/audio",
    summary="Phát lại tệp âm thanh ghi âm câu trả lời (Audio Streaming)",
)
def stream_answer_audio(
    answer_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Phục vụ file âm thanh để trình duyệt nghe lại (phục vụ sinh viên và giảng viên phản biện).
    """
    answer = answer_repo.get_by_id(db, answer_id)
    if not answer:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Không tìm thấy bản ghi âm câu trả lời.",
        )

    question = question_repo.get_by_id(db, answer.question_id)
    if not question:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Không tìm thấy bản ghi âm câu trả lời.",
        )
    _require_question_access(
        db,
        current_user,
        question.session_id,
        question.id,
        allow_supervisor=True,
        forbidden_detail="Bạn không có quyền nghe bản ghi âm này.",
    )

    if answer.audio_status != "active":
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="Tệp âm thanh này đã được tự động thu hồi/tiêu hủy theo chính sách bảo mật dữ liệu riêng tư (Privacy-by-Design).",
        )

    if not answer.audio_path or not os.path.exists(answer.audio_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Tệp âm thanh vật lý không tồn tại trên ổ lưu trữ máy chủ.",
        )

    return FileResponse(
        path=answer.audio_path,
        media_type=answer.audio_mime_type,
        filename=Path(answer.audio_path).name,
    )


@router.get(
    "/sessions/{session_id}/questions/{question_id}/evaluation",
    response_model=AnswerEvaluationResponse,
    summary="Lấy kết quả đánh giá LLM Rubric và nhận xét cho câu trả lời của một câu hỏi",
)
def get_question_answer_evaluation(
    session_id: int,
    question_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> AnswerEvaluationResponse:
    """
    Truy vấn điểm số đa chiều (Content 80% + Delivery 20%),
    các tiêu chí rubric thành phần, điểm mạnh, điểm yếu, và câu trả lời mẫu.
    """
    _require_question_access(
        db,
        current_user,
        session_id,
        question_id,
        allow_supervisor=True,
        forbidden_detail="Bạn không có quyền xem kết quả đánh giá của câu trả lời này.",
    )

    answer = answer_repo.get_by_question_id(db, question_id)
    if not answer:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Câu hỏi #{question_id} chưa có câu trả lời nào được nộp.",
        )

    evaluation = evaluation_repo.get_by_answer_id(db, answer.id)
    if not evaluation:
        # Check processing status
        if answer.processing_status in ("queued", "transcribing", "evaluating"):
            raise HTTPException(
                status_code=status.HTTP_202_ACCEPTED,
                detail=f"Câu trả lời đang trong tiến trình xử lý (trạng thái: {answer.processing_status}). Vui lòng thử lại sau giây lát.",
            )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chưa có kết quả đánh giá cho câu trả lời này.",
        )

    return AnswerEvaluationResponse.model_validate(evaluation)


@router.post(
    "/sessions/{session_id}/questions/{question_id}/evaluation/reevaluate",
    response_model=AnswerEvaluationResponse,
    summary="Kích hoạt chấm điểm lại câu trả lời (Re-evaluate)",
)
def reevaluate_question_answer(
    session_id: int,
    question_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> AnswerEvaluationResponse:
    """
    Cho phép sinh viên hoặc giảng viên yêu cầu chấm điểm lại dựa trên transcript đã có.
    """
    _require_question_access(
        db,
        current_user,
        session_id,
        question_id,
        allow_supervisor=True,
        forbidden_detail="Bạn không có quyền thực hiện thao tác này.",
    )

    answer = answer_repo.get_by_question_id(db, question_id)
    if not answer or not answer.transcript:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Câu trả lời chưa có transcript để thực hiện chấm điểm lại.",
        )
    if answer.processing_status in _ACTIVE_STATUSES:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_BUSY_ANSWER_DETAIL)

    try:
        with ai_slot(timeout=INTERACTIVE_WAIT_SECONDS):
            evaluation = evaluation_service.evaluate_answer(db=db, answer_id=answer.id)
    except (AIBusyError, EvaluationUnavailableError) as e:
        # The previous evaluation, if any, is left untouched.
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)) from e

    if answer.processing_status == "failed":
        error_fields = {k: v for k, v in (answer.error_fields or {}).items() if k != "error"}
        answer_repo.update_processing_status(db, answer, status="completed", error_fields=error_fields)
    return AnswerEvaluationResponse.model_validate(evaluation)


@router.post(
    "/sessions/{session_id}/questions/{question_id}/answer/retry",
    response_model=AnswerSubmitResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Xử lý lại câu trả lời bị lỗi từ bản ghi âm hoặc transcript đã lưu",
)
def retry_question_answer(
    session_id: int,
    question_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> AnswerSubmitResponse:
    """
    Đưa câu trả lời bị lỗi vào lại hàng đợi. Nếu đã có transcript thì chỉ chấm điểm lại,
    ngược lại nhận dạng giọng nói lại từ bản ghi âm còn lưu.
    """
    _require_question_access(
        db,
        current_user,
        session_id,
        question_id,
        allow_supervisor=False,
        forbidden_detail="Bạn không có quyền xử lý lại câu trả lời này.",
    )
    answer = answer_repo.get_by_question_id(db, question_id)
    if not answer:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Câu hỏi #{question_id} chưa có câu trả lời nào được nộp.",
        )
    if answer.processing_status != "failed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Chỉ xử lý lại được câu trả lời đang ở trạng thái lỗi.",
        )

    has_audio = (
        answer.audio_status == "active"
        and bool(answer.audio_path)
        and os.path.exists(answer.audio_path)
    )
    # Without speech metrics the recording is processed again while it exists; when it is gone,
    # the content can still be scored from the transcript alone.
    has_metrics = bool((answer.error_fields or {}).get("speech_metrics"))
    has_transcript = bool(answer.transcript) and (has_metrics or not has_audio)
    if not has_transcript and not has_audio:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Không còn bản ghi âm hoặc transcript để xử lý lại. Vui lòng thu âm lại.",
        )

    if not answer_repo.requeue_failed(db, answer, reuse_transcript=has_transcript):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_BUSY_ANSWER_DETAIL)
    background_tasks.add_task(
        background_worker.submit, answer_processing_pipeline.process_answer, answer.id
    )
    return AnswerSubmitResponse(
        id=answer.id,
        question_id=answer.question_id,
        audio_mime_type=answer.audio_mime_type,
        duration_seconds=answer.duration_seconds,
        processing_status=answer.processing_status,
        audio_status=answer.audio_status,
        created_at=answer.created_at,
        message=(
            "Đã xếp hàng chấm điểm lại từ transcript đã lưu."
            if has_transcript
            else "Đã xếp hàng xử lý lại từ bản ghi âm đã lưu."
        ),
    )


@router.post(
    "/sessions/{session_id}/questions/{question_id}/purge-audio",
    summary="Chủ động tiêu hủy file âm thanh ghi âm vì lý do riêng tư (Privacy-by-Design)",
)
def purge_question_audio(
    session_id: int,
    question_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Xóa vĩnh viễn tệp âm thanh giọng nói trên máy chủ ngay lập tức,
    nhưng giữ nguyên văn bản transcript và kết quả đánh giá để sinh viên ôn luyện.
    """
    _require_question_access(
        db,
        current_user,
        session_id,
        question_id,
        allow_supervisor=False,
        forbidden_detail="Chỉ chủ sở hữu câu trả lời mới có quyền yêu cầu tiêu hủy tệp âm thanh.",
    )

    answer = answer_repo.get_by_question_id(db, question_id)
    if not answer:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Câu hỏi #{question_id} chưa có câu trả lời nào.",
        )

    try:
        success = audio_privacy_service.purge_single_answer_audio(db, answer)
    except AudioInUseError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Không thể tiêu hủy tệp âm thanh trên máy chủ.",
        )

    return {
        "status": "success",
        "message": "Đã tiêu hủy tệp âm thanh thành công theo chính sách bảo mật dữ liệu riêng tư.",
        "answer_id": answer.id,
        "audio_status": answer.audio_status,
        "purged_at": answer.audio_purged_at,
    }


@router.post(
    "/privacy/purge-expired-audios",
    summary="Tiêu hủy hàng loạt các tệp ghi âm giọng nói đã hết hạn (> 24 giờ) — chỉ Admin",
)
def purge_expired_audio_recordings(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    """
    Tiến trình bảo trì định kỳ quét và xóa các tệp âm thanh đã vượt quá thời hạn lưu giữ.
    """
    purged_count = audio_privacy_service.purge_expired_audio_recordings(db)
    return {
        "status": "success",
        "purged_count": purged_count,
        "retention_hours": settings.AUDIO_RETENTION_HOURS,
        "message": f"Đã quét và tiêu hủy {purged_count} tệp ghi âm hết hạn lưu giữ.",
    }



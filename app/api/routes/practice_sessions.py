from collections import Counter
from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.user import User
from app.api.deps import get_current_user
from app.schemas.session import (
    PracticeSessionCreateRequest,
    PracticeSessionListItemResponse,
    PracticeSessionDetailResponse,
    UpdateSessionStatusRequest,
    QuestionProgressItem,
    PracticeSessionProgressResponse,
)
from app.schemas.question import QuestionResponse
from app.schemas.report import (
    SessionReportResponse,
    SessionPurgeAudioResponse,
    ProjectProgressCurveResponse,
)
from app.repositories.project_repo import project_repo
from app.repositories.chunk_repo import chunk_repo
from app.repositories.knowledge_profile_repo import knowledge_profile_repo
from app.repositories.session_repo import session_repo
from app.repositories.question_repo import question_repo
from app.services.question_generator import (
    question_generator_service,
    QuestionGenerationError,
)
from app.services.question_policy import choose12, STRICT_12
from app.services.session_report_service import session_report_service
from app.services.audio_privacy_service import audio_privacy_service

router = APIRouter(tags=["practice-sessions"])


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


@router.post(
    "/projects/{project_id}/practice/sessions",
    response_model=PracticeSessionDetailResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Khởi tạo phiên luyện tập bảo vệ mới và tự động sinh bộ câu hỏi",
)
def create_practice_session(
    project_id: int,
    request: PracticeSessionCreateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PracticeSessionDetailResponse:
    """
    Tạo một phiên luyện tập bảo vệ (PracticeSession) mới, tự động kích hoạt
    Question Generator để sinh bộ 12-15 câu hỏi bám sát tài liệu đồ án
    kèm dàn ý kỳ vọng và trích dẫn căn cứ.
    """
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

    # Verify project has indexed document chunks
    active_chunks = chunk_repo.get_active_chunks_by_project(db, project_id)
    if not active_chunks:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Đề tài chưa có tài liệu nào được xử lý hoàn tất để luyện tập.",
        )

    # Retrieve knowledge profile version
    profile = knowledge_profile_repo.get_by_project_id(db, project_id)
    profile_version = profile.version if profile else 1

    # Standard personalized practice sessions require at least 12 verified questions
    min_standard = question_generator_service.MIN_QUESTIONS
    if not request.use_general_fallback and request.target_questions < min_standard:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "target_below_minimum",
                "message": f"Phiên luyện tập tiêu chuẩn yêu cầu tối thiểu {min_standard} câu hỏi.",
                "minimum": min_standard,
            },
        )

    # 1. Generate questions (truthful error reporting — never silently replace with static templates)
    try:
        generated_set = question_generator_service.generate_questions_for_project(
            db=db,
            project_id=project_id,
            target_count=request.target_questions,
            allow_fallback=request.use_general_fallback,
            defer_draft_clear=True,
        )
    except QuestionGenerationError as gen_err:
        raise HTTPException(
            status_code=gen_err.status_code,
            detail=gen_err.detail,
        ) from gen_err
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        )

    # Guard before writing session to DB: never persist an incomplete standard session
    if not request.use_general_fallback:
        from app.schemas.question import QuestionDifficulty as _QD
        items = generated_set.questions
        actual = Counter(q.difficulty for q in items)
        expected_min = max(min_standard, request.target_questions)
        if request.target_questions == min_standard:
            counts = tuple(actual[t] for t in (_QD.EASY, _QD.MEDIUM, _QD.HARD))
            tiers_valid = len(items) == min_standard and choose12(counts, STRICT_12) == counts
        else:
            quota = question_generator_service.quota_for_size(len(items))
            tiers_valid = len(items) >= expected_min and all(
                actual[t] >= n for t, n in quota.items()
            )
        if not tiers_valid:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={
                    "code": "insufficient_verified_questions",
                    "message": f"Bộ câu hỏi chưa đạt chuẩn {'đúng 12' if request.target_questions == min_standard else f'tối thiểu {expected_min}'} câu cân bằng độ khó.",
                    "minimum": expected_min,
                    "verified": len(items),
                    "tier_counts": {
                        "easy": actual[_QD.EASY],
                        "medium": actual[_QD.MEDIUM],
                        "hard": actual[_QD.HARD],
                    },
                    "can_resume": False,
                    "stop_reason": "route_guard_rejected",
                },
            )

    # 2. Create PracticeSession record & bulk insert questions atomically (no orphan session if insert fails)
    try:
        session_obj = session_repo.create(
            db=db,
            project_id=project_id,
            mode=request.mode,
            knowledge_profile_version=profile_version,
        )

        # 3. Bulk insert questions
        db_questions = question_repo.bulk_create(
            db=db,
            session_id=session_obj.id,
            items=generated_set.questions,
        )
    except Exception:
        db.rollback()
        raise

    # Clear draft ONLY after DB persistence succeeds (Section 4.1)
    if not request.use_general_fallback:
        question_generator_service.clear_preserved_draft(
            student_id=int(project.student_id or 0),
            project_id=project_id,
            active_chunks=active_chunks,
            target_count=request.target_questions,
        )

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
    )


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

        score = ans.evaluation.overall_score if ans.evaluation is not None else None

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
    purged_count, already_purged_count = audio_privacy_service.purge_session_audio(
        db=db,
        answers=answers,
    )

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


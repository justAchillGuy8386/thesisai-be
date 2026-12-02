from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.user import User
from app.api.deps import require_lecturer
from app.schemas.lecturer import (
    LecturerProjectsResponse,
    LecturerNoteUpdateRequest,
    LecturerNoteResponse,
)
from app.services.lecturer_service import lecturer_service

router = APIRouter(tags=["lecturer"])


@router.get(
    "/lecturer/projects",
    response_model=LecturerProjectsResponse,
    summary="Lấy danh sách sinh viên và đề tài được phân công cho Giảng viên",
)
def list_lecturer_assigned_projects(
    db: Session = Depends(get_db),
    current_lecturer: User = Depends(require_lecturer),
) -> LecturerProjectsResponse:
    """
    Trả về danh sách các đề tài mà Giảng viên hiện tại đang hướng dẫn,
    kèm tóm tắt tài liệu, số phiên luyện tập và điểm số gần nhất/cao nhất.
    """
    return lecturer_service.get_assigned_projects_overview(
        db=db,
        lecturer=current_lecturer,
    )


@router.patch(
    "/practice/sessions/{session_id}/lecturer-note",
    response_model=LecturerNoteResponse,
    summary="Giảng viên hướng dẫn lưu hoặc cập nhật ghi chú ngắn cho phiên luyện tập",
)
def update_session_lecturer_note(
    session_id: int,
    payload: LecturerNoteUpdateRequest,
    db: Session = Depends(get_db),
    current_lecturer: User = Depends(require_lecturer),
) -> LecturerNoteResponse:
    """
    Cho phép Giảng viên được phân công hướng dẫn đề tài để lại ghi chú phản hồi ngắn
    trực tiếp trên báo cáo phiên luyện tập của sinh viên.
    """
    return lecturer_service.save_session_lecturer_note(
        db=db,
        session_id=session_id,
        current_user=current_lecturer,
        note=payload.note,
    )


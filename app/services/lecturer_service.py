from typing import List, Optional
from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.models.user import User
from app.repositories.project_repo import project_repo
from app.repositories.session_repo import session_repo
from app.repositories.knowledge_profile_repo import knowledge_profile_repo
from app.schemas.lecturer import (
    LecturerProjectSummaryItem,
    LecturerProjectsResponse,
    LecturerNoteResponse,
)
from app.services.session_report_service import session_report_service


class LecturerService:
    """Business logic for the lean Lecturer monitoring module (Phase 11)."""

    def get_assigned_projects_overview(
        self,
        db: Session,
        lecturer: User,
    ) -> LecturerProjectsResponse:
        """Return all thesis projects assigned to the lecturer with practice metrics."""
        projects = project_repo.get_all_by_supervisor_id(db, lecturer.id)

        items: List[LecturerProjectSummaryItem] = []
        total_sessions_all = 0
        latest_scores_pool: List[float] = []

        for proj in projects:
            docs = proj.documents or []
            active_doc = next((d for d in docs if not d.is_archived), None)

            profile = knowledge_profile_repo.get_by_project_id(db, proj.id)
            kp_status = profile.status if profile else "missing"

            curve = session_report_service.build_project_progress_curve(db, proj)
            noted_count = session_repo.count_noted_by_project_id(db, proj.id)

            latest_pt = curve.points[-1] if curve.points else None
            total_sessions_all += curve.total_sessions

            if curve.latest_score is not None:
                latest_scores_pool.append(curve.latest_score)

            items.append(
                LecturerProjectSummaryItem(
                    project_id=proj.id,
                    title=proj.title,
                    topic=proj.topic,
                    status=proj.status,
                    academic_year=proj.academic_year,
                    student_id=proj.student_id,
                    student_name=proj.student.name if proj.student else f"Sinh viên #{proj.student_id}",
                    student_email=proj.student.email if proj.student else "",
                    documents_count=len(docs),
                    active_document_filename=active_doc.original_filename if active_doc else None,
                    knowledge_profile_status=kp_status,
                    total_sessions=curve.total_sessions,
                    evaluated_sessions=curve.evaluated_sessions,
                    latest_score=curve.latest_score,
                    best_score=curve.best_score,
                    score_delta=curve.score_delta,
                    latest_session_id=latest_pt.session_id if latest_pt else None,
                    latest_session_number=latest_pt.session_number if latest_pt else None,
                    latest_session_status=latest_pt.status if latest_pt else None,
                    latest_session_at=latest_pt.started_at if latest_pt else None,
                    noted_sessions_count=noted_count,
                    updated_at=proj.updated_at,
                )
            )

        avg_latest = (
            round(sum(latest_scores_pool) / len(latest_scores_pool), 1)
            if latest_scores_pool
            else None
        )

        return LecturerProjectsResponse(
            total_projects=len(items),
            total_sessions=total_sessions_all,
            evaluated_projects_count=len(latest_scores_pool),
            average_latest_score=avg_latest,
            projects=items,
        )

    def save_session_lecturer_note(
        self,
        db: Session,
        session_id: int,
        current_user: User,
        note: Optional[str],
    ) -> LecturerNoteResponse:
        """Create, update, or clear a supervising lecturer's quick note on a practice session."""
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

        is_supervisor = project.supervisor_id == current_user.id
        is_admin = current_user.role == "admin"
        if not (is_supervisor or is_admin):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Bạn không phải giảng viên hướng dẫn của đề tài này nên không thể ghi chú.",
            )

        updated = session_repo.update_lecturer_note(db, session_obj, note)
        msg = (
            "Đã lưu ghi chú phản hồi của giảng viên thành công."
            if updated.lecturer_note
            else "Đã xóa ghi chú của giảng viên."
        )

        return LecturerNoteResponse(
            session_id=updated.id,
            project_id=updated.project_id,
            lecturer_note=updated.lecturer_note,
            lecturer_note_updated_at=updated.lecturer_note_updated_at,
            message=msg,
        )


lecturer_service = LecturerService()

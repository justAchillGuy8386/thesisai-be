"""Creation of Q&A practice sessions (Mode A), shared by the direct and the background route."""
from collections import Counter
from datetime import datetime
import logging
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db import session as db_session_module
from app.models.project import ThesisProject
from app.models.question import Question
from app.models.question_generation_job import (
    ACTIVE_GENERATION_STATUSES,
    QuestionGenerationJob,
)
from app.models.session import PracticeSession
from app.repositories.chunk_repo import chunk_repo
from app.repositories.knowledge_profile_repo import knowledge_profile_repo
from app.repositories.project_repo import project_repo
from app.repositories.question_repo import question_repo
from app.repositories.session_repo import session_repo
from app.schemas.question import QuestionDifficulty
from app.services.ai_worker_lock import ai_slot
from app.services.question_generator import (
    QuestionGenerationError,
    question_generator_service,
)
from app.services.question_policy import STRICT_12, choose12

logger = logging.getLogger(__name__)

NO_INDEXED_DOCUMENT_MESSAGE = "Đề tài chưa có tài liệu nào được xử lý hoàn tất để luyện tập."


def _require_complete_set(items, target_questions: int) -> None:
    """Refuse to store a standard session whose question set is incomplete or unbalanced."""
    min_standard = question_generator_service.MIN_QUESTIONS
    actual = Counter(q.difficulty for q in items)
    expected_min = max(min_standard, target_questions)
    if target_questions == min_standard:
        counts = (
            actual[QuestionDifficulty.EASY],
            actual[QuestionDifficulty.MEDIUM],
            actual[QuestionDifficulty.HARD],
        )
        valid = len(items) == min_standard and choose12(counts, STRICT_12) == counts
        wanted = "đúng 12"
    else:
        quota = question_generator_service.quota_for_size(len(items))
        valid = len(items) >= expected_min and all(actual[t] >= n for t, n in quota.items())
        wanted = f"tối thiểu {expected_min}"
    if valid:
        return

    raise QuestionGenerationError(
        message=f"Bộ câu hỏi chưa đạt chuẩn {wanted} câu cân bằng độ khó.",
        error_code="insufficient_verified_questions",
        status_code=422,
        minimum=expected_min,
        verified=len(items),
        tier_counts={
            "easy": actual[QuestionDifficulty.EASY],
            "medium": actual[QuestionDifficulty.MEDIUM],
            "hard": actual[QuestionDifficulty.HARD],
        },
        can_resume=False,
        stop_reason="route_guard_rejected",
    )


def create_question_session(
    db: Session,
    project: ThesisProject,
    target_questions: int,
    use_general_fallback: bool,
) -> Tuple[PracticeSession, List[Question]]:
    """
    Generate a verified question set and store it as a new session.

    Raises QuestionGenerationError when no acceptable set could be produced and ValueError when
    the project has no indexed document.
    """
    active_chunks = chunk_repo.get_active_chunks_by_project(db, project.id)
    if not active_chunks:
        raise ValueError(NO_INDEXED_DOCUMENT_MESSAGE)

    profile = knowledge_profile_repo.get_by_project_id(db, project.id)
    profile_version = profile.version if profile else 1

    generated_set = question_generator_service.generate_questions_for_project(
        db=db,
        project_id=project.id,
        target_count=target_questions,
        allow_fallback=use_general_fallback,
        defer_draft_clear=True,
    )
    if not use_general_fallback:
        _require_complete_set(generated_set.questions, target_questions)

    try:
        session_obj = session_repo.create(
            db=db,
            project_id=project.id,
            mode="question_answer",
            knowledge_profile_version=profile_version,
        )
        questions = question_repo.bulk_create(
            db=db,
            session_id=session_obj.id,
            items=generated_set.questions,
        )
    except Exception:
        db.rollback()
        raise

    # Keep the draft until the questions are safely stored.
    if not use_general_fallback:
        question_generator_service.clear_preserved_draft(
            student_id=int(project.student_id or 0),
            project_id=project.id,
            active_chunks=active_chunks,
            target_count=target_questions,
        )
    return session_obj, questions


# ----------------------------------------------------------------------
# Background generation
# ----------------------------------------------------------------------


def get_active_generation_job(db: Session, project_id: int) -> Optional[QuestionGenerationJob]:
    return (
        db.query(QuestionGenerationJob)
        .filter(
            QuestionGenerationJob.project_id == project_id,
            QuestionGenerationJob.status.in_(ACTIVE_GENERATION_STATUSES),
        )
        .first()
    )


def get_latest_generation_job(db: Session, project_id: int) -> Optional[QuestionGenerationJob]:
    return (
        db.query(QuestionGenerationJob)
        .filter(QuestionGenerationJob.project_id == project_id)
        .order_by(QuestionGenerationJob.id.desc())
        .first()
    )


def start_generation_job(
    db: Session,
    project_id: int,
    target_questions: int,
    use_general_fallback: bool,
) -> Tuple[QuestionGenerationJob, bool]:
    """Return (job, created). A project with an active job gets that job back."""
    active = get_active_generation_job(db, project_id)
    if active is not None:
        return active, False

    job = QuestionGenerationJob(
        project_id=project_id,
        target_questions=target_questions,
        use_general_fallback=use_general_fallback,
    )
    db.add(job)
    try:
        db.commit()
    except IntegrityError:
        # Another request created the active job between the check and the insert.
        db.rollback()
        active = get_active_generation_job(db, project_id)
        if active is None:
            raise
        return active, False
    db.refresh(job)
    return job, True


def _finish_job(
    db: Session,
    job_id: int,
    *,
    session_id: Optional[int] = None,
    error_detail: Optional[Dict[str, Any]] = None,
) -> None:
    job = db.get(QuestionGenerationJob, job_id)
    if job is None:
        return
    job.status = "failed" if error_detail is not None else "succeeded"
    job.session_id = session_id
    job.error_detail = error_detail
    job.finished_at = datetime.utcnow()
    db.commit()


def run_generation_job(job_id: int) -> None:
    """Background task: generate the questions and record the outcome on the job."""
    with ai_slot():
        db = db_session_module.SessionLocal()
        try:
            job = db.get(QuestionGenerationJob, job_id)
            if job is None or job.status != "queued":
                return
            job.status = "running"
            job.started_at = datetime.utcnow()
            db.commit()

            project = project_repo.get_by_id(db, job.project_id)
            if project is None:
                raise ValueError("Không tìm thấy đề tài đồ án tốt nghiệp.")
            session_obj, _ = create_question_session(
                db=db,
                project=project,
                target_questions=job.target_questions,
                use_general_fallback=job.use_general_fallback,
            )
            _finish_job(db, job_id, session_id=session_obj.id)
        except QuestionGenerationError as exc:
            db.rollback()
            _finish_job(db, job_id, error_detail=exc.detail)
        except ValueError as exc:
            db.rollback()
            _finish_job(db, job_id, error_detail={"code": "invalid_request", "message": str(exc)})
        except Exception:
            logger.exception("Question generation job #%s failed", job_id)
            db.rollback()
            _finish_job(
                db,
                job_id,
                error_detail={
                    "code": "internal_error",
                    "message": "Lỗi máy chủ khi sinh câu hỏi. Vui lòng thử lại.",
                },
            )
        finally:
            db.close()

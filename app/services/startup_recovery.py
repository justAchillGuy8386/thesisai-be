"""
Startup recovery for background work other than Mode B presentations.

Jobs wait in memory, so after a restart nothing will ever finish a row that is still marked as
being processed. Such rows are marked as failed, which lets the user retry them. Presentation runs
are handled by `recover_interrupted_presentation_runs`.
"""
from datetime import datetime
import logging
from typing import Dict, Optional

from sqlalchemy.orm import Session

from app.db import session as db_session_module
from app.models.answer import Answer
from app.models.document import Document
from app.models.job import ProcessingJob
from app.models.knowledge_profile import ProjectKnowledgeProfile
from app.models.question_generation_job import (
    ACTIVE_GENERATION_STATUSES,
    QuestionGenerationJob,
)

logger = logging.getLogger(__name__)

INTERRUPTED_ANSWER_MESSAGE = (
    "Quá trình xử lý bị gián đoạn do máy chủ khởi động lại. Bấm Thử lại để xử lý tiếp."
)
INTERRUPTED_DOCUMENT_MESSAGE = (
    "Quá trình xử lý bị gián đoạn do máy chủ khởi động lại. Bấm Xử lý lại để tiếp tục."
)
INTERRUPTED_GENERATION_MESSAGE = (
    "Việc sinh câu hỏi bị gián đoạn do máy chủ khởi động lại. Vui lòng thử lại."
)


def recover_interrupted_work(db_session: Optional[Session] = None) -> Dict[str, int]:
    """Mark everything left in progress by the previous process as failed. Safe to run twice."""
    db = db_session or db_session_module.SessionLocal()
    try:
        answers = (
            db.query(Answer)
            .filter(Answer.processing_status.in_(("queued", "transcribing", "evaluating")))
            .all()
        )
        for answer in answers:
            answer.processing_status = "failed"
            answer.error_fields = {
                **(answer.error_fields or {}),
                "error": INTERRUPTED_ANSWER_MESSAGE,
            }

        answer_ids = [a.id for a in answers]
        jobs = 0
        if answer_ids:
            jobs = (
                db.query(ProcessingJob)
                .filter(
                    ProcessingJob.answer_id.in_(answer_ids),
                    ProcessingJob.status.in_(("queued", "running", "retrying")),
                )
                .update(
                    {
                        ProcessingJob.status: "failed",
                        ProcessingJob.error_code: "worker_interrupted",
                    },
                    synchronize_session=False,
                )
            )

        documents = (
            db.query(Document)
            .filter(Document.processing_status.in_(("uploaded", "extracting", "indexing")))
            .update(
                {
                    Document.processing_status: "failed",
                    Document.error_message: INTERRUPTED_DOCUMENT_MESSAGE,
                },
                synchronize_session=False,
            )
        )
        profiles = (
            db.query(ProjectKnowledgeProfile)
            .filter(ProjectKnowledgeProfile.status == "generating")
            .update({ProjectKnowledgeProfile.status: "failed"}, synchronize_session=False)
        )
        generations = (
            db.query(QuestionGenerationJob)
            .filter(QuestionGenerationJob.status.in_(ACTIVE_GENERATION_STATUSES))
            .update(
                {
                    QuestionGenerationJob.status: "failed",
                    QuestionGenerationJob.finished_at: datetime.utcnow(),
                    QuestionGenerationJob.error_detail: {
                        "code": "worker_interrupted",
                        "message": INTERRUPTED_GENERATION_MESSAGE,
                    },
                },
                synchronize_session=False,
            )
        )
        db.commit()

        result = {
            "answers": len(answers),
            "answer_jobs": int(jobs),
            "documents": int(documents),
            "profiles": int(profiles),
            "question_generations": int(generations),
        }
        logger.info("Startup recovery of interrupted work: %s", result)
        return result
    except Exception:
        db.rollback()
        raise
    finally:
        if db_session is None:
            db.close()

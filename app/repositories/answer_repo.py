from datetime import datetime
from typing import Optional, Dict, Any, List, Tuple
from sqlalchemy.orm import Session

from app.models.answer import Answer


class AnswerBusyError(RuntimeError):
    """The answer is being transcribed or scored, so its recording cannot be replaced now."""


class AnswerRepository:
    """Repository managing Answer database records."""

    def create_or_update(
        self,
        db: Session,
        question_id: int,
        audio_path: str,
        audio_mime_type: str = "audio/webm",
        duration_seconds: Optional[float] = None,
    ) -> Answer:
        """
        Creates a new Answer record for a question or updates existing one
        if the student re-records their defense answer.
        """
        answer = db.query(Answer).filter(Answer.question_id == question_id).first()

        if answer:
            answer.audio_path = audio_path
            answer.audio_mime_type = audio_mime_type
            answer.duration_seconds = duration_seconds
            answer.processing_status = "queued"
            answer.audio_status = "active"
            answer.audio_purged_at = None
            answer.audio_recorded_at = datetime.utcnow()
            answer.transcript = None
            answer.transcript_segments = None
            answer.error_fields = None
            answer.updated_at = datetime.utcnow()
        else:
            answer = Answer(
                question_id=question_id,
                audio_path=audio_path,
                audio_mime_type=audio_mime_type,
                duration_seconds=duration_seconds,
                processing_status="queued",
                audio_status="active",
                audio_recorded_at=datetime.utcnow(),
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
            )
            db.add(answer)

        db.commit()
        db.refresh(answer)
        return answer

    def save_recording(
        self,
        db: Session,
        question_id: int,
        audio_path: str,
        audio_mime_type: str = "audio/webm",
        duration_seconds: Optional[float] = None,
    ) -> Tuple[Answer, Optional[str]]:
        """
        Store a new recording for the question. Returns the answer and the path of the recording it
        replaced, which the caller must delete.
        """
        existing = self.get_by_question_id(db, question_id)
        replaced = existing.audio_path if existing else None
        if existing is not None:
            # The database decides, so the worker cannot start on this answer in between.
            claimed = (
                db.query(Answer)
                .filter(
                    Answer.id == existing.id,
                    Answer.processing_status.notin_(("transcribing", "evaluating")),
                )
                .update({Answer.processing_status: "queued"}, synchronize_session=False)
            )
            if claimed != 1:
                db.rollback()
                raise AnswerBusyError()
        answer = self.create_or_update(
            db=db,
            question_id=question_id,
            audio_path=audio_path,
            audio_mime_type=audio_mime_type,
            duration_seconds=duration_seconds,
        )
        return answer, (replaced if replaced != audio_path else None)

    def requeue_failed(self, db: Session, answer: Answer, reuse_transcript: bool) -> bool:
        """Put a failed answer back in the queue. False when another request did it first."""
        fields = {k: v for k, v in (answer.error_fields or {}).items() if k != "error"}
        if reuse_transcript:
            fields["reuse_transcript"] = True
        claimed = (
            db.query(Answer)
            .filter(Answer.id == answer.id, Answer.processing_status == "failed")
            .update(
                {
                    Answer.processing_status: "queued",
                    Answer.error_fields: fields,
                    Answer.updated_at: datetime.utcnow(),
                },
                synchronize_session=False,
            )
        )
        db.commit()
        db.refresh(answer)
        return claimed == 1

    def get_by_id(self, db: Session, answer_id: int) -> Optional[Answer]:
        return db.query(Answer).filter(Answer.id == answer_id).first()

    def get_by_question_id(self, db: Session, question_id: int) -> Optional[Answer]:
        return db.query(Answer).filter(Answer.question_id == question_id).first()

    def update_processing_status(
        self,
        db: Session,
        answer: Answer,
        status: str,
        error_fields: Optional[Dict[str, Any]] = None,
    ) -> Answer:
        answer.processing_status = status
        if error_fields is not None:
            answer.error_fields = error_fields
        answer.updated_at = datetime.utcnow()
        db.commit()
        db.refresh(answer)
        return answer

    def update_audio_status(
        self,
        db: Session,
        answer: Answer,
        audio_status: str,
        purged_at: Optional[datetime] = None,
    ) -> Answer:
        answer.audio_status = audio_status
        if purged_at:
            answer.audio_purged_at = purged_at
        answer.updated_at = datetime.utcnow()
        db.commit()
        db.refresh(answer)
        return answer


answer_repo = AnswerRepository()


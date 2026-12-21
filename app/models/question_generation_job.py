from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, Index, Integer, String, text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base

ACTIVE_GENERATION_STATUSES = ("queued", "running")
_ACTIVE_FILTER = text("status IN ('queued', 'running')")


class QuestionGenerationJob(Base):
    """One request to generate the question set of a new Q&A session, run in the background."""

    __tablename__ = "question_generation_jobs"
    __table_args__ = (
        # The database itself refuses a second active job for the same project.
        Index(
            "uq_question_generation_jobs_active_project",
            "project_id",
            unique=True,
            postgresql_where=_ACTIVE_FILTER,
            sqlite_where=_ACTIVE_FILTER,
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("thesis_projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    # Set once the session exists
    session_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("practice_sessions.id", ondelete="SET NULL"), nullable=True
    )
    # Status: queued, running, succeeded, failed
    status: Mapped[str] = mapped_column(String(20), default="queued", nullable=False)
    target_questions: Mapped[int] = mapped_column(Integer, default=12, nullable=False)
    use_general_fallback: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    # Same shape as the error detail of QuestionGenerationError
    error_detail: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    def __repr__(self) -> str:
        return f"<QuestionGenerationJob id={self.id} project_id={self.project_id} status='{self.status}'>"

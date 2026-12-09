from datetime import datetime
from typing import Any, Dict, List, Optional
from sqlalchemy import DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.session import Base


class PresentationRun(Base):
    """
    Mode B (Full Slide Presentation) runtime state, rendered slide manifest,
    continuous audio metadata, aligned slide transcripts, and holistic evaluation.
    1-to-1 with PracticeSession (mode='full_presentation').
    """

    __tablename__ = "presentation_runs"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("practice_sessions.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    document_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("documents.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    document_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    document_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    total_slides: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    # Ordered 1..N manifest: [{slide_index, title, has_text, text_preview, image_rel_path}]
    slides_manifest: Mapped[List[Dict[str, Any]]] = mapped_column(
        JSON, default=list, nullable=False
    )

    # Continuous recording & async AI pipeline fields (12.2 - 12.4)
    audio_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    audio_mime_type: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    audio_status: Mapped[str] = mapped_column(
        String(20), default="none", nullable=False
    )  # none | active | purged
    duration_seconds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    processing_status: Mapped[str] = mapped_column(
        String(50), default="ready_to_record", nullable=False
    )  # ready_to_record | queued | transcribing | evaluating | completed | failed

    transcript: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    transcript_segments: Mapped[Optional[List[Dict[str, Any]]]] = mapped_column(
        JSON, nullable=True
    )
    slide_transcripts: Mapped[Optional[List[Dict[str, Any]]]] = mapped_column(
        JSON, nullable=True
    )
    timing_metrics: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    speech_metrics: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    evaluation_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False
    )

    session = relationship("PracticeSession", back_populates="presentation_run")
    document = relationship("Document")

    def __repr__(self) -> str:
        return (
            f"<PresentationRun id={self.id} session_id={self.session_id} "
            f"doc={self.document_id} slides={self.total_slides} status='{self.processing_status}'>"
        )


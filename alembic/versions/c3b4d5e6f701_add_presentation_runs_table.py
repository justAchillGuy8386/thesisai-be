"""add_presentation_runs_table

Revision ID: c3b4d5e6f701
Revises: a9f3c1e74b20
Create Date: 2026-12-09 10:48:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "c3b4d5e6f701"
down_revision: Union[str, Sequence[str], None] = "a9f3c1e74b20"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create presentation_runs table for Mode B (Full Slide Presentation)."""
    op.create_table(
        "presentation_runs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("session_id", sa.Integer(), nullable=False),
        sa.Column("document_id", sa.Integer(), nullable=True),
        sa.Column("document_filename", sa.String(length=255), nullable=False),
        sa.Column("document_version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("total_slides", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("slides_manifest", sa.JSON(), nullable=False),
        sa.Column("audio_path", sa.String(length=500), nullable=True),
        sa.Column("audio_mime_type", sa.String(length=100), nullable=True),
        sa.Column("audio_status", sa.String(length=20), nullable=False, server_default="none"),
        sa.Column("duration_seconds", sa.Float(), nullable=True),
        sa.Column(
            "processing_status",
            sa.String(length=50),
            nullable=False,
            server_default="ready_to_record",
        ),
        sa.Column("transcript", sa.Text(), nullable=True),
        sa.Column("transcript_segments", sa.JSON(), nullable=True),
        sa.Column("slide_transcripts", sa.JSON(), nullable=True),
        sa.Column("timing_metrics", sa.JSON(), nullable=True),
        sa.Column("speech_metrics", sa.JSON(), nullable=True),
        sa.Column("evaluation_json", sa.JSON(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["session_id"], ["practice_sessions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_presentation_runs_session_id"),
        "presentation_runs",
        ["session_id"],
        unique=True,
    )
    op.create_index(
        op.f("ix_presentation_runs_document_id"),
        "presentation_runs",
        ["document_id"],
        unique=False,
    )


def downgrade() -> None:
    """Drop presentation_runs table."""
    op.drop_index(op.f("ix_presentation_runs_document_id"), table_name="presentation_runs")
    op.drop_index(op.f("ix_presentation_runs_session_id"), table_name="presentation_runs")
    op.drop_table("presentation_runs")


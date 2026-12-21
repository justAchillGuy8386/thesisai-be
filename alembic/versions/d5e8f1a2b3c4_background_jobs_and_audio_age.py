"""add question_generation_jobs, answers.audio_recorded_at, document_chunks.embedding_model

Revision ID: d5e8f1a2b3c4
Revises: c3b4d5e6f701
Create Date: 2026-12-21 15:00:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "d5e8f1a2b3c4"
down_revision: Union[str, Sequence[str], None] = "c3b4d5e6f701"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "question_generation_jobs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("project_id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("target_questions", sa.Integer(), nullable=False),
        sa.Column("use_general_fallback", sa.Boolean(), nullable=False),
        sa.Column("error_detail", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("started_at", sa.DateTime(), nullable=True),
        sa.Column("finished_at", sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(["project_id"], ["thesis_projects.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["session_id"], ["practice_sessions.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_question_generation_jobs_project_id", "question_generation_jobs", ["project_id"]
    )
    op.create_index(
        "uq_question_generation_jobs_active_project",
        "question_generation_jobs",
        ["project_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('queued', 'running')"),
    )

    # Retention counts from the moment of recording. For existing rows updated_at is the closest
    # known time: it is never earlier than the last recording.
    op.add_column("answers", sa.Column("audio_recorded_at", sa.DateTime(), nullable=True))
    op.execute("UPDATE answers SET audio_recorded_at = updated_at WHERE audio_status = 'active'")

    # NULL means the chunk was indexed before the model was recorded.
    op.add_column(
        "document_chunks", sa.Column("embedding_model", sa.String(length=100), nullable=True)
    )


def downgrade() -> None:
    op.drop_column("document_chunks", "embedding_model")
    op.drop_column("answers", "audio_recorded_at")
    op.drop_index(
        "uq_question_generation_jobs_active_project", table_name="question_generation_jobs"
    )
    op.drop_index(
        "ix_question_generation_jobs_project_id", table_name="question_generation_jobs"
    )
    op.drop_table("question_generation_jobs")

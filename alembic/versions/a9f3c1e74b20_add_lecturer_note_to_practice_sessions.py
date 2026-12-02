"""add_lecturer_note_to_practice_sessions

Revision ID: a9f3c1e74b20
Revises: 278ed2008cbd
Create Date: 2026-12-03 00:35:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "a9f3c1e74b20"
down_revision: Union[str, Sequence[str], None] = "278ed2008cbd"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add optional lecturer quick feedback note columns to practice_sessions."""
    op.add_column(
        "practice_sessions",
        sa.Column("lecturer_note", sa.Text(), nullable=True),
    )
    op.add_column(
        "practice_sessions",
        sa.Column("lecturer_note_updated_at", sa.DateTime(), nullable=True),
    )


def downgrade() -> None:
    """Remove lecturer note columns from practice_sessions."""
    op.drop_column("practice_sessions", "lecturer_note_updated_at")
    op.drop_column("practice_sessions", "lecturer_note")


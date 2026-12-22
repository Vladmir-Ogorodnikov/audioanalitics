"""Согласие на передачу расшифровки для конспекта DeepSeek.

Revision ID: 0004_deepseek_consent
Revises: 0003_align_words
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0004_deepseek_consent"
down_revision = "0003_align_words"
branch_labels = None
depends_on = None


def upgrade() -> None:
    cols = {c["name"] for c in sa.inspect(op.get_bind()).get_columns("recordings")}
    if "summary_consent_version" not in cols:
        op.add_column("recordings", sa.Column("summary_consent_version", sa.String(64), nullable=True))
    if "summary_consent_at" not in cols:
        op.add_column("recordings", sa.Column("summary_consent_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("recordings") as batch:
        batch.drop_column("summary_consent_at")
        batch.drop_column("summary_consent_version")

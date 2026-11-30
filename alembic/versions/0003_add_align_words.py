"""Сохраняет выбор пословного выравнивания для каждой записи.

Revision ID: 0003_align_words
Revises: 0002_speed_preset
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0003_align_words"
down_revision: str | None = "0002_speed_preset"
branch_labels = None
depends_on = None


def upgrade() -> None:
    cols = {c["name"] for c in sa.inspect(op.get_bind()).get_columns("recordings")}
    if "align_words" not in cols:
        op.add_column("recordings", sa.Column("align_words", sa.Boolean(), nullable=False, server_default=sa.true()))


def downgrade() -> None:
    with op.batch_alter_table("recordings") as batch_op:
        batch_op.drop_column("align_words")

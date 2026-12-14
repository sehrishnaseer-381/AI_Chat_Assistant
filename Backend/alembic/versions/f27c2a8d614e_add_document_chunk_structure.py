"""add section and page-range metadata to document chunks

Revision ID: f27c2a8d614e
Revises: a6c42f1b9d30
Create Date: 2026-11-18

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "f27c2a8d614e"
down_revision: Union[str, Sequence[str], None] = "a6c42f1b9d30"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "document_chunks",
        sa.Column("page_start", sa.Integer(), nullable=True),
    )
    op.add_column(
        "document_chunks",
        sa.Column("page_end", sa.Integer(), nullable=True),
    )
    op.add_column(
        "document_chunks",
        sa.Column("section_title", sa.Text(), nullable=True),
    )
    op.execute(
        "UPDATE document_chunks SET page_start = page_number, "
        "page_end = page_number WHERE page_number IS NOT NULL"
    )


def downgrade() -> None:
    op.drop_column("document_chunks", "section_title")
    op.drop_column("document_chunks", "page_end")
    op.drop_column("document_chunks", "page_start")

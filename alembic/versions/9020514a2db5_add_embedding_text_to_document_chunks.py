"""add_embedding_text_to_document_chunks

Revision ID: 9020514a2db5
Revises: 9bdb1b914c5c
Create Date: 2026-12-03 00:13:29.888747

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '9020514a2db5'
down_revision: Union[str, Sequence[str], None] = '9bdb1b914c5c'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        'document_chunks',
        sa.Column('embedding_text', sa.Text(), nullable=True),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('document_chunks', 'embedding_text')

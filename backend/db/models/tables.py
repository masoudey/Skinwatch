from __future__ import annotations

from sqlalchemy import Column, DateTime, Integer, MetaData, String, Table, Text, func
from pgvector.sqlalchemy import Vector

metadata = MetaData()

GUIDELINE_EMBEDDING_DIM = 384

guideline_chunks = Table(
    "guideline_chunks",
    metadata,
    Column("id", String, primary_key=True),
    Column("title", String, nullable=False),
    Column("source", String, nullable=False),
    Column("condition", String),
    Column("severity", String),
    Column("chunk_index", Integer, nullable=False),
    Column("content", Text, nullable=False),
    Column("embedding", Vector(GUIDELINE_EMBEDDING_DIM), nullable=False),
    Column("created_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
)

__all__ = ["guideline_chunks", "GUIDELINE_EMBEDDING_DIM", "metadata"]

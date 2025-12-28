import hashlib
import uuid
from datetime import datetime

from loguru import logger
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.api.app.settings import get_settings
from backend.db.session import engine

settings = get_settings()


def build_presigned_post(filename: str, content_type: str, kind: str):
    media_id = f"m_{kind}_{uuid.uuid4().hex[:8]}"
    sha = hashlib.sha256(filename.encode()).hexdigest()
    return {
        "url": f"{settings.minio_endpoint}/upload",
        "fields": {
            "key": f"uploads/{media_id}-{filename}",
            "Content-Type": content_type,
            "x-amz-meta-checksum": sha,
        },
        "media_id": media_id,
    }


def commit_media(media_id: str, s3_uri: str, kind: str, meta: dict):
    query = text(
        """
        INSERT INTO media_blobs (id, kind, s3_uri, meta_jsonb, created_at)
        VALUES (:id, :kind, :s3_uri, :meta::jsonb, :created_at)
        ON CONFLICT (id) DO UPDATE SET s3_uri = EXCLUDED.s3_uri, meta_jsonb = EXCLUDED.meta_jsonb
        """
    )
    payload = {
        "media_id": media_id,
        "s3_uri": s3_uri,
        "kind": kind,
        "meta": meta,
    }
    try:
        with engine.begin() as conn:
            conn.execute(
                query,
                {
                    "id": media_id,
                    "kind": kind,
                    "s3_uri": s3_uri,
                    "meta": meta or {},
                    "created_at": datetime.utcnow(),
                },
            )
    except SQLAlchemyError as exc:  # pragma: no cover - external DB
        logger.warning("Media commit failed: {}", exc)
    return payload


def get_media_url(media_id: str) -> str:
    query = text("SELECT s3_uri FROM media_blobs WHERE id = :id LIMIT 1")
    try:
        with engine.begin() as conn:
            row = conn.execute(query, {"id": media_id}).scalar()
            if row:
                return row
    except SQLAlchemyError as exc:  # pragma: no cover - external DB
        logger.warning("Media fetch failed: {}", exc)
    return f"{settings.minio_endpoint}/objects/{media_id}"

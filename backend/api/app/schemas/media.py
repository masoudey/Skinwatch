from typing import Any

from pydantic import BaseModel


class MediaPresignRequest(BaseModel):
    filename: str
    content_type: str
    kind: str  # image | audio


class MediaPresignResponse(BaseModel):
    url: str
    fields: dict[str, Any]
    media_id: str


class MediaCommit(BaseModel):
    media_id: str
    s3_uri: str
    kind: str
    meta: dict[str, Any]

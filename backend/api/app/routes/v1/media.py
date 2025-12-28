import asyncio

from fastapi import APIRouter, Depends

from backend.api.app.deps import User, get_current_user

from backend.api.app.schemas.media import MediaCommit, MediaPresignRequest, MediaPresignResponse
from backend.db.repository import media as media_store

router = APIRouter(dependencies=[Depends(get_current_user)])


@router.post("/presign", response_model=MediaPresignResponse)
async def presign(request: MediaPresignRequest, _: User = Depends(get_current_user)):
    payload = media_store.build_presigned_post(request.filename, request.content_type, request.kind)
    return MediaPresignResponse(**payload)


@router.post("/commit")
async def commit(payload: MediaCommit, _: User = Depends(get_current_user)):
    return await asyncio.to_thread(media_store.commit_media, payload.media_id, payload.s3_uri, payload.kind, payload.meta)

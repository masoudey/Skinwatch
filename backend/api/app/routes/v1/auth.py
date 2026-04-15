from datetime import datetime

from fastapi import APIRouter, HTTPException, status

from backend.api.app.deps import create_access_token
from backend.api.app.schemas.auth import DeviceRegistration, LoginRequest, TokenResponse

router = APIRouter()


@router.post("/login", response_model=TokenResponse)
async def login(payload: LoginRequest) -> TokenResponse:
    # Placeholder auth: accept any non-empty credentials to keep scaffold simple.
    if not payload.username or not payload.password:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Missing credentials")
    token = create_access_token(subject=payload.username, scopes=["api"])
    return TokenResponse(access_token=token)


@router.post("/device", response_model=TokenResponse)
async def register_device(payload: DeviceRegistration) -> TokenResponse:
    token = create_access_token(
        subject=payload.device_id,
        scopes=["device"],
        expires_minutes=60 * 24 * 30,
    )
    return TokenResponse(access_token=token)


@router.get("/me")
async def me():
    return {"server_time": datetime.utcnow().isoformat() + "Z"}

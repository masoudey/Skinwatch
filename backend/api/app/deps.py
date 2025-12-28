from datetime import datetime, timedelta
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt

from backend.api.app.settings import get_settings

settings = get_settings()
bearer_scheme = HTTPBearer(auto_error=False)


class User:
    def __init__(self, sub: str, scopes: list[str] | None = None):
        self.sub = sub
        self.scopes = scopes or []


async def get_current_user(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)]):
    if credentials is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing bearer token")
    token = credentials.credentials
    try:
        payload = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
        exp = payload.get("exp")
        if exp and datetime.utcnow().timestamp() > float(exp):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired")
        user = User(sub=payload.get("sub", "anonymous"), scopes=payload.get("scopes", []))
    except JWTError as exc:  # pragma: no cover - placeholder until real auth
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token") from exc
    return user


def create_access_token(subject: str, scopes: list[str] | None = None, expires_minutes: int | None = None) -> str:
    expire_delta = timedelta(minutes=expires_minutes or settings.access_token_expire_minutes)
    expire_at = datetime.utcnow() + expire_delta
    payload = {"sub": subject, "scopes": scopes or [], "exp": expire_at.timestamp()}
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)

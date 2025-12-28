from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str = Field(description="JWT access token")
    token_type: str = "bearer"


class DeviceRegistration(BaseModel):
    device_id: str
    patient_id: str

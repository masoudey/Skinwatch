from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class FhirResource(BaseModel):
    resource_type: str
    patient_id: str
    resource: dict[str, Any]
    indexed_at: datetime | None = None


class FhirQuery(BaseModel):
    resource_type: str
    patient_id: str | None = None
    filters: dict[str, Any] = Field(default_factory=dict)

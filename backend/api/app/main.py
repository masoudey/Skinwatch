from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.app.settings import get_settings
from backend.api.app.routes.v1 import auth, chat, fhir, media, notify, patients, rag
from backend.api.app.routes.v1 import mcp as mcp_router
from backend.api.app.routes.v1 import nlu as nlu_router
from backend.api.app.routes import health

settings = get_settings()

app = FastAPI(title=settings.api_title, version=settings.api_version, debug=settings.api_debug)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(health.router)
app.include_router(auth.router, prefix="/auth", tags=["auth"])
app.include_router(media.router, prefix="/media", tags=["media"])
app.include_router(fhir.router, prefix="/fhir", tags=["fhir"])
app.include_router(chat.router, prefix="/chat", tags=["chat"])
app.include_router(patients.router)
app.include_router(rag.router)
app.include_router(notify.router)
app.include_router(mcp_router.router)
app.include_router(nlu_router.router)
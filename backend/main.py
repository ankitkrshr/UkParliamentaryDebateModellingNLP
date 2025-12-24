from fastapi import FastAPI
from backend.routers.inference_api import router as inference_router
from backend.routers.speakers_api import router as speakers_router

app = FastAPI(title="UK Parliamentary Debate Intelligence")

app.include_router(inference_router, prefix="/inference")
app.include_router(speakers_router, prefix="/speaker")

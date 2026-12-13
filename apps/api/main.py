"""FastAPI application entry point for Classical CV Sign Detection."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .core.model_service import model_service
from .routes import health, predict


@asynccontextmanager
async def lifespan(_app: FastAPI):
    model_service.load()
    yield


app = FastAPI(
    title="Classical CV Traffic Sign Recognition API",
    description=(
        "7-class traffic sign classification using an 8-stage physics-based "
        "SignCleaningPipeline, 7-view classical CV features (8,132-D), and a "
        "calibrated HGB + Logistic Regression + Digit01 ensemble."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(predict.router)


@app.get("/", tags=["System"])
def root():
    return {
        "service": "Classical CV Traffic Sign Recognition API",
        "docs": "/docs",
        "health": "/health",
    }

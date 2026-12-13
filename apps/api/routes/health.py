"""Health and model metadata routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ..core.model_service import CLASS_NAMES, model_service
from ..core.security import verify_api_key

router = APIRouter(tags=["System"])


@router.get("/health")
def health_check():
    """Public healthcheck endpoint for Render / load balancers."""
    return {
        "status": "ok" if model_service.is_loaded else "loading",
        "model_loaded": model_service.is_loaded,
        "num_classes": len(CLASS_NAMES),
    }


@router.get("/model/info", dependencies=[Depends(verify_api_key)])
def get_model_info():
    """Protected endpoint returning loaded classical CV + ML bundle metadata."""
    return model_service.info()

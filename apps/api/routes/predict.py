"""Inference routes protected by API key."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status

from ..core.model_service import model_service
from ..core.security import verify_api_key

router = APIRouter(tags=["Inference"], dependencies=[Depends(verify_api_key)])


@router.post("/predict")
async def predict_one(
    file: UploadFile = File(..., description="Traffic sign image (PNG/JPG)"),
    include_trace: bool = Query(default=False, description="Include 8-stage cleaning trigger trace"),
    include_probabilities: bool = Query(default=False, description="Include per-class probabilities"),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty file uploaded.")
    try:
        result = model_service.predict_single(
            raw,
            include_trace=include_trace,
            include_probabilities=include_probabilities,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    result["file_name"] = file.filename or "image.png"
    return result


@router.post("/predict/batch")
async def predict_many(
    files: List[UploadFile] = File(..., description="Multiple traffic sign images (PNG/JPG)"),
):
    if not files:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No files uploaded.")
    if len(files) > 64:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Batch limit exceeded (max 64 images per request).",
        )
    items = []
    for f in files:
        raw = await f.read()
        if not raw:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Empty file uploaded: {f.filename}",
            )
        items.append((f.filename or "image.png", raw))
    try:
        return model_service.predict_batch(items)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

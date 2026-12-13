"""Image processing, HOG visualization, and feature-view wrappers using real repo code."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import cv2
import joblib
import numpy as np
import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = DASHBOARD_DIR.parent.parent
for _p in (REPO_ROOT / "modules", REPO_ROOT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from features.center_robust import CenterRobustExtractor
from features.color_spatial import ColorSpatialExtractor
from features.digit01 import Digit01Extractor
from features.digit01_w2 import Digit01Wave2Extractor
from features.hog import HOGExtractor, _draw_hog
from features.hog_center import HOGCenterExtractor
from modules.pipeline import SignCleaningPipeline


@st.cache_resource(show_spinner=False)
def get_pipeline(
    target_size: int = 64,
    enable_glare: bool = True,
    enable_occlusion: bool = True,
    enable_rain: bool = True,
    enable_white_balance: bool = True,
    enable_gamma: bool = True,
    enable_contrast: bool = True,
    enable_sharpen: bool = True,
    enable_resize: bool = True,
) -> SignCleaningPipeline:
    return SignCleaningPipeline(
        target_size=target_size,
        enable_glare=enable_glare,
        enable_occlusion=enable_occlusion,
        enable_rain=enable_rain,
        enable_white_balance=enable_white_balance,
        enable_gamma=enable_gamma,
        enable_contrast=enable_contrast,
        enable_sharpen=enable_sharpen,
        enable_resize=enable_resize,
    )


@st.cache_resource(show_spinner=False)
def get_stateless_extractors() -> Dict[str, Any]:
    return {
        "hog": HOGExtractor(),
        "hog_center": HOGCenterExtractor(),
        "digit01": Digit01Extractor(),
        "color_spatial": ColorSpatialExtractor(),
        "center_robust": CenterRobustExtractor(),
        "digit01_w2": Digit01Wave2Extractor(),
    }


@st.cache_resource(show_spinner=False)
def load_bundle_rootsift() -> Any:
    """Optionally load fitted RootSIFT128 extractor from model/model_bundle.joblib if present."""
    p = REPO_ROOT / "model" / "model_bundle.joblib"
    if not p.is_file():
        return None
    bundle = joblib.load(str(p))
    for name, ext in zip(bundle.get("feature_names", []), bundle.get("extractors", [])):
        if name == "rootsift128":
            return ext
    return None


def run_pipeline_stages(
    bgr: np.ndarray,
    enable_glare: bool = True,
    enable_occlusion: bool = True,
    enable_rain: bool = True,
    enable_white_balance: bool = True,
    enable_gamma: bool = True,
    enable_contrast: bool = True,
    enable_sharpen: bool = True,
    enable_resize: bool = True,
) -> Tuple[np.ndarray, List[np.ndarray], List[str], Dict[str, Dict[str, Any]]]:
    pipe = get_pipeline(
        target_size=64,
        enable_glare=enable_glare,
        enable_occlusion=enable_occlusion,
        enable_rain=enable_rain,
        enable_white_balance=enable_white_balance,
        enable_gamma=enable_gamma,
        enable_contrast=enable_contrast,
        enable_sharpen=enable_sharpen,
        enable_resize=enable_resize,
    )
    return pipe.treat(bgr, return_stages=True, return_trace=True)


def compute_quality_metrics(bgr: np.ndarray) -> Dict[str, float]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    blur_lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    resp = cv2.filter2D(gray.astype(np.float32), -1, k)
    noise_mad = float(np.median(np.abs(resp)) * 1.4826 / 6.0)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return {
        "width": float(bgr.shape[1]),
        "height": float(bgr.shape[0]),
        "brightness_gray": round(float(gray.mean()), 2),
        "l_star_mean": round(float(lab[:, :, 0].mean() * (100.0 / 255.0)), 2),
        "contrast_std": round(float(gray.std()), 2),
        "blur_laplacian_var": round(blur_lap, 2),
        "noise_mad": round(noise_mad, 3),
        "r_mean": round(float(rgb[:, :, 0].mean()), 2),
        "g_mean": round(float(rgb[:, :, 1].mean()), 2),
        "b_mean": round(float(rgb[:, :, 2].mean()), 2),
    }


def compute_gray_world_comparison(bgr: np.ndarray) -> Dict[str, Any]:
    pipe = get_pipeline()
    needs, wb_info = pipe.white_balancer.detect(bgr)
    wb_bgr = pipe.white_balancer.treat(bgr, check_first=False)
    before = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).mean(axis=(0, 1))
    after = cv2.cvtColor(wb_bgr, cv2.COLOR_BGR2RGB).mean(axis=(0, 1))
    return {
        "wb_rgb": cv2.cvtColor(wb_bgr, cv2.COLOR_BGR2RGB),
        "before_rgb": [round(float(x), 2) for x in before],
        "after_rgb": [round(float(x), 2) for x in after],
        "needs": bool(needs),
        "info": wb_info,
    }


def compute_hog_visuals(bgr_64: np.ndarray) -> Dict[str, Any]:
    """Compute BGR->max-channel gradients, orientation map, HOG glyph canvas, and 1,764-D vector."""
    if bgr_64.shape[:2] != (64, 64):
        bgr_64 = cv2.resize(bgr_64, (64, 64), interpolation=cv2.INTER_AREA)

    # Max-gradient channel across B, G, R (matches OpenCV HOGDescriptor on 3-ch BGR)
    f = bgr_64.astype(np.float32)
    gx_c = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=1)
    gy_c = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=1)
    mag_c = np.hypot(gx_c, gy_c)
    best_ch = np.argmax(mag_c, axis=2)
    yy, xx = np.ogrid[:64, :64]
    mag = mag_c[yy, xx, best_ch]
    gx = gx_c[yy, xx, best_ch]
    gy = gy_c[yy, xx, best_ch]
    ang = (np.rad2deg(np.arctan2(gy, gx)) % 180.0).astype(np.float32)

    # Orientation HSV visualization (Hue = orientation, Value = normalized magnitude)
    hsv = np.zeros((64, 64, 3), dtype=np.uint8)
    hsv[:, :, 0] = np.clip(ang, 0, 179).astype(np.uint8)
    hsv[:, :, 1] = 220
    hsv[:, :, 2] = np.clip((mag / (mag.max() + 1e-6)) * 255.0, 0, 255).astype(np.uint8)
    orient_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    gray = cv2.cvtColor(bgr_64, cv2.COLOR_BGR2GRAY)
    hog_canvas = _draw_hog(gray, (8, 8), 9, scale=6)
    hog_canvas_u8 = np.clip(hog_canvas * 255.0, 0, 255).astype(np.uint8)

    ext = get_stateless_extractors()["hog"]
    vec = ext.transform([bgr_64])[0]

    return {
        "rgb": cv2.cvtColor(bgr_64, cv2.COLOR_BGR2RGB),
        "mag": np.clip((mag / (mag.max() + 1e-6)) * 255.0, 0, 255).astype(np.uint8),
        "orient_rgb": orient_rgb,
        "hog_canvas": hog_canvas_u8,
        "vector": vec,
    }


def compute_all_view_norms(bgr_64: np.ndarray) -> List[Dict[str, Any]]:
    if bgr_64.shape[:2] != (64, 64):
        bgr_64 = cv2.resize(bgr_64, (64, 64), interpolation=cv2.INTER_AREA)
    exts = get_stateless_extractors()
    rows = []
    for name, ext in exts.items():
        v = ext.transform([bgr_64])[0]
        rows.append({
            "view": name,
            "dims": int(v.shape[0]),
            "l2_norm": round(float(np.linalg.norm(v)), 3),
            "mean": round(float(v.mean()), 4),
            "sparsity_zero_pct": round(float(100.0 * np.mean(np.abs(v) < 1e-6)), 1),
            "vector": v,
        })
    rs = load_bundle_rootsift()
    if rs is not None:
        v = rs.transform([bgr_64])[0]
        rows.append({
            "view": "rootsift128",
            "dims": int(v.shape[0]),
            "l2_norm": round(float(np.linalg.norm(v)), 3),
            "mean": round(float(v.mean()), 4),
            "sparsity_zero_pct": round(float(100.0 * np.mean(np.abs(v) < 1e-6)), 1),
            "vector": v,
        })
    return rows

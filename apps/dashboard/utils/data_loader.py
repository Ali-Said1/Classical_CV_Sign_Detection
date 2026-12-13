"""Shared data loaders, class metadata, and recorded benchmark results."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import cv2
import numpy as np
import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = DASHBOARD_DIR.parent.parent
ASSETS_DIR = DASHBOARD_DIR / "assets"
SAMPLES_DIR = ASSETS_DIR / "samples"

for _p in (REPO_ROOT / "modules", REPO_ROOT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

CLASS_INFO: Dict[int, Dict[str, Any]] = {
    0: {"name": "Speed Limit 20", "shape": "Red Circle", "color": "#ef4444", "source_imgs": 210, "tracks": 7, "aug_copies": 32, "notes": "Rare class (10.6x smaller than Class 1); differs from 30 km/h only in left digit ('2' vs '3')."},
    1: {"name": "Speed Limit 30", "shape": "Red Circle", "color": "#f97316", "source_imgs": 2220, "tracks": 74, "aug_copies": 6, "notes": "Majority class; shares identical red ring & white face with Class 0."},
    2: {"name": "No Heavy Trucks", "shape": "Red Circle", "color": "#eab308", "source_imgs": 2010, "tracks": 67, "aug_copies": 6, "notes": "Red ring with dark truck pictogram inside."},
    3: {"name": "Priority at Intersection", "shape": "Red Triangle", "color": "#22c55e", "source_imgs": 1320, "tracks": 44, "aug_copies": 6, "notes": "White equilateral triangle with red border and black cross-arrow."},
    4: {"name": "Go Straight", "shape": "Blue Disc", "color": "#3b82f6", "source_imgs": 1200, "tracks": 40, "aug_copies": 6, "notes": "Mandatory blue circle with white upward arrow."},
    5: {"name": "Stop", "shape": "Red Octagon", "color": "#a855f7", "source_imgs": 780, "tracks": 26, "aug_copies": 10, "notes": "Added in 7-class extension; distinct octagonal silhouette + STOP lettering."},
    6: {"name": "Uneven Road", "shape": "Red/Yellow Triangle", "color": "#06b6d4", "source_imgs": 390, "tracks": 13, "aug_copies": 20, "notes": "Added in 7-class extension; triangular warning sign with double-bump symbol."},
}

CLASS_NAMES: Dict[int, str] = {k: v["name"] for k, v in CLASS_INFO.items()}

STAGE_DESCRIPTIONS: List[Dict[str, str]] = [
    {
        "key": "0. Original",
        "title": "0. Raw Input",
        "problem": "Unprocessed in-vehicle crop (25x25 to 216x203 px).",
        "concept": "Raw BGR image before any restoration.",
        "intuition": "Serves as baseline; glare/rain/shadows remain intact.",
        "limitation": "Wild scale, aspect ratio, and stacked degradations.",
    },
    {
        "key": "1. Glare",
        "title": "1. Iterative Glare Removal",
        "problem": "Specular veiling haze, achromatic lobes, and radial lens flares (15.1% of frames).",
        "concept": "Image-formation veil inversion with C1 smooth-toe + anchored iterative LAB L* gamma (1.6).",
        "intuition": "Glare is additive (u = (1-a)r + a) and hides shadow edges; removing it first prevents clipping dark digit strokes.",
        "limitation": "Only fires when dark-channel veil, lobe, or radial flare cues pass clean-sign guard.",
    },
    {
        "key": "2. Occlusion",
        "title": "2. Log-Domain Poisson Occlusion",
        "problem": "Dark translucent polygons & shadows covering 6.5%-40.5% of the sign (30.0% of frames).",
        "concept": "Log-domain sharp achromatic edge detection + Neumann FFT Poisson solver + C1 smooth shoulder unblend.",
        "intuition": "Multiplicative shadow (I_obs = tau * I_true) becomes an additive step in log space, orthogonal to painted colour edges.",
        "limitation": "Solid opaque physical blockers with zero transmission cannot be inverted.",
    },
    {
        "key": "3. Rain",
        "title": "3. Directional Rain Removal",
        "problem": "Slanted bright rain streaks (17.9% of frames) creating spurious HOG gradients.",
        "concept": "Geodesic white-plateau protection, sub-pixel tangent ridge bank, anisotropy check, Telea inpainting + physical subtraction.",
        "intuition": "Raw cross-check gate ensures rain is also visible on raw input when glare/occlusion fired, eliminating 84 false triggers.",
        "limitation": "Very dense vertical streaks near thin white digit strokes remain challenging.",
    },
    {
        "key": "4. White Balance",
        "title": "4. Bounded Gray World",
        "problem": "Warm/cool illuminant colour casts (16.0% of frames).",
        "concept": "Channel gains clipped to [0.75, 1.35] estimated ONLY from mid-luma, near-neutral pixels.",
        "intuition": "Standard Gray World shifts red/blue signs toward grey; restricting to neutral pixels preserves sign chromaticity.",
        "limitation": "Colour balance alone rarely boosts HOG-dominated accuracy and can hurt if neutral regions are absent.",
    },
    {
        "key": "5. Gamma",
        "title": "5. Analytic Luminance Gamma Lift",
        "problem": "Dark under-exposed signs (21.4% of frames).",
        "concept": "Analytic inverse gamma on CIE LAB L* targeting median lightness 0.32, exponent clipped to [0.55, 1.0].",
        "intuition": "Separating L* from a*/b* lifts dark strokes without shifting red/blue/yellow hue.",
        "limitation": "Over-lifting noisy dark images can amplify sensor grain.",
    },
    {
        "key": "6. Contrast",
        "title": "6. Global Capped CLHE",
        "problem": "Flat dynamic range and washed-out edges (18.4% of frames).",
        "concept": "Global contrast-limited histogram equalization (1x1 tile, clipLimit=2.0), |dL| <= 20, 0.65 blend.",
        "intuition": "Tiled CLAHE created blotchy halos on 32-48 px crops; global CLHE boosts stroke separation cleanly.",
        "limitation": "Cannot recover edges already clipped to 0 or 255.",
    },
    {
        "key": "7. Sharpen",
        "title": "7. Laplacian-Gated Unsharp Mask",
        "problem": "Motion blur and soft digit edges (20.4% of frames).",
        "concept": "Laplacian-variance gated unsharp mask with deadzone |d| <= 3 and delta clamp [-18, 18].",
        "intuition": "Deadzone avoids amplifying flat-region noise while sharpening genuine edge transitions.",
        "limitation": "Severe motion blur beyond kernel support cannot be deconvolved.",
    },
    {
        "key": "8. Resize",
        "title": "8. Aspect-Preserving Letterbox (64x64)",
        "problem": "Native resolutions 25x25 to 216x203 px (aspect 0.62 to 1.36).",
        "concept": "Uniform scale to 64 px (INTER_AREA down / INTER_CUBIC up) + BORDER_REPLICATE padding.",
        "intuition": "Preserves circular/triangular geometry so HOG orientation bins are never skewed into ellipses.",
        "limitation": "Assumes the sign is roughly centred in the crop.",
    },
]

# Documented 5-class benchmark results from README.md (n=1,680 unseen physical signs, track_id % 4 == 3)
BENCHMARK_5CLS = {
    "unseen_frames": 1680,
    "accuracy": 0.9964,
    "weighted_f1": 0.9964,
    "macro_f1": 0.9788,
    "class0_f1": 0.9000,
    "errors": 6,
    "latency_ms": 25.57,
    "bundle_mib": 5.80,
    "per_class": [
        {"class_id": 0, "name": "Speed Limit 20", "f1": 0.900, "recall_num": 27, "recall_den": 30},
        {"class_id": 1, "name": "Speed Limit 30", "f1": 0.995, "recall_num": 537, "recall_den": 540},
        {"class_id": 2, "name": "No Heavy Trucks", "f1": 1.000, "recall_num": 480, "recall_den": 480},
        {"class_id": 3, "name": "Priority at Intersection", "f1": 0.999, "recall_num": 330, "recall_den": 330},
        {"class_id": 4, "name": "Go Straight", "f1": 1.000, "recall_num": 300, "recall_den": 300},
    ],
    "degradation_ablation": [
        {"subset": "Clean", "v1_4views": 0.9928, "v2_7views": 0.9945, "gain": 0.0017},
        {"subset": "Occlusion", "v1_4views": 0.9880, "v2_7views": 0.9890, "gain": 0.0010},
        {"subset": "Glare", "v1_4views": 0.9647, "v2_7views": 0.9839, "gain": 0.0192},
        {"subset": "Rain", "v1_4views": 0.9578, "v2_7views": 0.9780, "gain": 0.0202},
        {"subset": "All (n=11,820)", "v1_4views": 0.9739, "v2_7views": 0.9855, "gain": 0.0116},
    ],
    "progression": [
        {"system": "SVM [hog+hsv], raw", "accuracy": 0.9768, "macro_f1": 0.8877, "class0_f1": 0.5000},
        {"system": "HGB [hog+sift], all 8 stages", "accuracy": 0.9827, "macro_f1": 0.9469, "class0_f1": 0.7843},
        {"system": "HGB with Hough crop (mixed-domain collapse)", "accuracy": 0.9095, "macro_f1": 0.8703, "class0_f1": 0.6383},
        {"system": "Production v1 ensemble (4 views)", "accuracy": 0.9905, "macro_f1": 0.9763, "class0_f1": 0.9091},
        {"system": "v2 on un-augmented training set", "accuracy": 0.9940, "macro_f1": 0.9690, "class0_f1": 0.8571},
        {"system": "v2 ensemble (7 views, clean-augment, dual-view)", "accuracy": 0.9964, "macro_f1": 0.9788, "class0_f1": 0.9000},
    ],
    "latency_breakdown": [
        {"component": "8-stage cleaning", "ms": 20.76, "share": 81.2},
        {"component": "7-view features", "ms": 3.00, "share": 11.7},
        {"component": "Dual-view (amortised)", "ms": 1.30, "share": 5.1},
        {"component": "Ensemble inference", "ms": 0.51, "share": 2.0},
    ],
}

# Measured 7-class evaluation results (un-jittered 62,820-img split, track_id % 4 == 3 held out)
BENCHMARK_7CLS = {
    "training_set_unseen": {
        "n": 1950,
        "accuracy": 0.9969,
        "weighted_f1": 0.9969,
        "macro_f1": 0.9856,
        "per_class_f1": [0.9123, 0.9963, 0.9990, 1.0000, 1.0000, 0.9972, 0.9945],
    },
    "augmented_unseen": {
        "n": 14460,
        "accuracy": 0.9799,
        "weighted_f1": 0.9793,
        "macro_f1": 0.9720,
        "per_class_f1": [0.8696, 0.9672, 0.9922, 0.9972, 0.9964, 0.9866, 0.9945],
        "by_defect": [
            {"defect": "Clean", "n": 2908, "acc": 0.9914, "wf1": 0.9912},
            {"defect": "Rain", "n": 4235, "acc": 0.9738, "wf1": 0.9728},
            {"defect": "Glare", "n": 3827, "acc": 0.9752, "wf1": 0.9745},
            {"defect": "Occlusion", "n": 3490, "acc": 0.9828, "wf1": 0.9823},
        ],
        "cm": [
            [760, 166, 2, 0, 0, 18, 14],
            [28, 3198, 10, 2, 0, 2, 0],
            [0, 1, 2879, 0, 0, 0, 0],
            [0, 1, 0, 1978, 0, 0, 1],
            [0, 7, 4, 2, 1787, 0, 0],
            [0, 0, 28, 0, 0, 1772, 0],
            [0, 0, 0, 5, 0, 0, 1795],
        ],
    },
    "extracted_classes": {
        "n": 2640,
        "errors": 19,
        "accuracy": 0.9928,
        "weighted_f1": 0.9928,
        "macro_f1": 0.9886,
        "per_class_f1": [0.9917, 0.9972, 0.9992, 0.9825, 0.9987, 0.9850, 0.9655],
        "cm": [
            [60, 0, 0, 0, 0, 0, 0],
            [1, 718, 0, 0, 1, 0, 0],
            [0, 0, 659, 1, 0, 0, 0],
            [0, 0, 0, 420, 0, 0, 0],
            [0, 0, 0, 0, 390, 0, 0],
            [0, 2, 0, 6, 0, 262, 0],
            [0, 0, 0, 8, 0, 0, 112],
        ],
    },
}


@st.cache_data(show_spinner=False)
def load_eda_summary() -> Dict[str, Any]:
    path = ASSETS_DIR / "eda_summary.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_samples_manifest() -> List[Dict[str, Any]]:
    path = ASSETS_DIR / "samples_manifest.json"
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_sample_bgr(rel_file: str) -> np.ndarray:
    path = SAMPLES_DIR / rel_file
    if not path.is_file():
        raise FileNotFoundError(f"Sample image not found: {path}")
    arr = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not decode sample image: {path}")
    return bgr

"""Thread-safe model loader and inference wrapper around predict.py & SignCleaningPipeline."""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

import cv2
import joblib
import numpy as np

from .config import REPO_ROOT, get_model_path

for _p in (REPO_ROOT / "modules", REPO_ROOT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from modules.pipeline import SignCleaningPipeline
from predict import predict_images

CLASS_NAMES: Dict[int, str] = {
    0: "Speed Limit 20",
    1: "Speed Limit 30",
    2: "No Heavy Trucks",
    3: "Priority at Intersection",
    4: "Go Straight",
    5: "Stop",
    6: "Uneven Road",
}


class ModelService:
    """Holds the loaded classical CV + ML bundle in memory."""

    def __init__(self) -> None:
        self.bundle: Optional[Dict[str, Any]] = None
        self.pipe: Optional[SignCleaningPipeline] = None
        self.model_path: Optional[Path] = None

    @property
    def is_loaded(self) -> bool:
        return self.bundle is not None

    def load(self) -> None:
        path = get_model_path()
        if not path.is_file():
            raise FileNotFoundError(f"Model bundle not found at: {path}")
        self.bundle = joblib.load(str(path))
        self.model_path = path
        target_size = int(self.bundle.get("target_size", 64))
        pipe_kw = self.bundle.get("pipeline_kwargs")
        self.pipe = (
            SignCleaningPipeline(**pipe_kw)
            if pipe_kw is not None
            else SignCleaningPipeline(target_size=target_size)
        )

    @staticmethod
    def decode_image(raw_bytes: bytes) -> np.ndarray:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Uploaded file could not be decoded as a valid image.")
        return bgr

    def info(self) -> Dict[str, Any]:
        if not self.bundle:
            raise RuntimeError("Model bundle is not loaded.")
        clf = self.bundle["classifier"]
        classes = [int(c) for c in getattr(clf, "classes_", sorted(CLASS_NAMES))]
        return {
            "model_name": self.bundle.get("model_name", "ensemble"),
            "stage_key": self.bundle.get("stage_key", "8_+Letterbox"),
            "target_size": int(self.bundle.get("target_size", 64)),
            "feature_names": list(self.bundle.get("feature_names", [])),
            "helper_classes": list(self.bundle.get("helper_classes", [0, 1])),
            "dual_view_weights": self.bundle.get("dual_view_weights"),
            "classes": classes,
            "class_names": {str(c): CLASS_NAMES.get(c, f"Class {c}") for c in classes},
            "sklearn_version": self.bundle.get("sklearn_version"),
        }

    def predict_single(
        self,
        raw_bytes: bytes,
        include_trace: bool = False,
        include_probabilities: bool = False,
    ) -> Dict[str, Any]:
        if not self.bundle or not self.pipe:
            raise RuntimeError("Model bundle is not loaded.")

        t0 = time.perf_counter()
        bgr = self.decode_image(raw_bytes)
        preds = predict_images(self.bundle, [bgr])
        cls_id = int(preds[0])

        res: Dict[str, Any] = {
            "class_id": cls_id,
            "class_name": CLASS_NAMES.get(cls_id, f"Class {cls_id}"),
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

        if include_trace:
            _, trace = self.pipe.treat(bgr, return_trace=True)
            res["stages_triggered"] = {
                name: bool(meta.get("triggered", False))
                for name, meta in trace.items()
            }

        if include_probabilities:
            clf = self.bundle["classifier"]
            extractors = self.bundle["extractors"]
            target_size = int(self.bundle.get("target_size", 64))
            cleaned = self.pipe.treat(bgr)
            if cleaned.shape[:2] != (target_size, target_size):
                cleaned = cv2.resize(cleaned, (target_size, target_size), interpolation=cv2.INTER_AREA)
            X = np.hstack([ext.transform([cleaned]) for ext in extractors])
            if hasattr(clf, "predict_proba"):
                probs = clf.predict_proba(X)[0]
                classes = [int(c) for c in getattr(clf, "classes_", range(len(probs)))]
                res["probabilities"] = {
                    CLASS_NAMES.get(c, f"Class {c}"): round(float(p), 5)
                    for c, p in zip(classes, probs)
                }

        return res

    def predict_batch(self, items: List[tuple[str, bytes]]) -> Dict[str, Any]:
        if not self.bundle:
            raise RuntimeError("Model bundle is not loaded.")
        t0 = time.perf_counter()
        bgrs = [self.decode_image(b) for _, b in items]
        preds = predict_images(self.bundle, bgrs)
        results = [
            {
                "file_name": fname,
                "class_id": int(cid),
                "class_name": CLASS_NAMES.get(int(cid), f"Class {cid}"),
            }
            for (fname, _), cid in zip(items, preds)
        ]
        return {
            "count": len(results),
            "total_inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "predictions": results,
        }


model_service = ModelService()

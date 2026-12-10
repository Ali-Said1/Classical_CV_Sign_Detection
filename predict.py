"""
predict.py  —  Grading CLI Entry Point
======================================
Loads our trained classical CV + ML model bundle and generates deterministic
class predictions for every `.png` image in `--input-dir`.

Usage:
    python predict.py --input-dir <test photos folder> --output-csv predictions.csv
"""

from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List
import zipfile

import cv2
import joblib
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
for _extra_path in (SCRIPT_DIR / "modules", SCRIPT_DIR):
    _s = str(_extra_path)
    if _s not in sys.path:
        sys.path.insert(0, _s)

MODEL_CANDIDATES = (
    SCRIPT_DIR / "model" / "model_bundle.joblib",
    SCRIPT_DIR / "model" / "model_bundle.joblib.gz",
    SCRIPT_DIR / "model" / "model_bundle.zip",
)


def _to_size(bgr: np.ndarray, size: int) -> np.ndarray:
    """Return a uniform `(size, size, 3)` BGR image."""
    if bgr.shape[:2] == (size, size):
        return bgr
    return cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)


def load_bundle() -> Dict[str, Any]:
    """Load our serialized model bundle (`.joblib`, `.joblib.gz`, or `.zip`)."""
    model_path = next((p for p in MODEL_CANDIDATES if p.is_file()), None)
    if model_path is None:
        raise FileNotFoundError(
            "Trained model bundle not found. Expected one of: "
            + ", ".join(str(p.relative_to(SCRIPT_DIR)) for p in MODEL_CANDIDATES)
        )

    name = model_path.name.lower()
    if name.endswith(".zip"):
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(model_path) as zf:
                zf.extractall(tmp)
            cands = sorted(
                p
                for p in Path(tmp).rglob("*")
                if p.is_file()
                and "__MACOSX" not in p.parts
                and not p.name.startswith("._")
                and p.name.lower().endswith((".joblib", ".joblib.gz"))
            )
            if not cands:
                raise FileNotFoundError(f"No .joblib bundle inside {model_path}")
            inner = cands[0]
            if inner.name.lower().endswith(".gz"):
                with gzip.open(inner, "rb") as f:
                    return joblib.load(f)
            return joblib.load(str(inner))

    if name.endswith(".gz"):
        with gzip.open(model_path, "rb") as f:
            return joblib.load(f)

    return joblib.load(str(model_path))


def load_png_files(input_dir: Path) -> List[Path]:
    """Return sorted regular `.png` files directly inside `input_dir`."""
    return sorted(
        (
            p
            for p in input_dir.iterdir()
            if p.is_file()
            and p.name.lower().endswith(".png")
            and not p.name.startswith("._")
        ),
        key=lambda p: p.name,
    )


def read_bgr_image(path: Path) -> np.ndarray:
    """Read an image safely into 3-channel uint8 BGR."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode PNG image: {path}")
    return img


def predict_images(bundle: Dict[str, Any], raw_imgs: List[np.ndarray]) -> List[int]:
    """Run SignCleaningPipeline -> feature extraction -> classifier."""
    if not raw_imgs:
        return []

    from modules.pipeline import SignCleaningPipeline

    clf = bundle["classifier"]
    extractors = bundle["extractors"]
    target_size = int(bundle.get("target_size", 64))
    pipe = bundle.get("pipeline")
    if pipe is None:
        pipe_kw = bundle.get("pipeline_kwargs")
        pipe = (
            SignCleaningPipeline(**pipe_kw)
            if pipe_kw is not None
            else SignCleaningPipeline(target_size=target_size)
        )

    two_stage = bundle.get("two_stage")
    s2_extractors = bundle.get("s2_extractors")
    dv_weights = bundle.get("dual_view_weights")

    if two_stage is not None and s2_extractors is not None:
        from modules.pipeline import SecondStageRefiner, make_crop_features

        refiner = SecondStageRefiner(
            pipe, inner_ratio=float(bundle.get("inner_ratio", 0.75))
        )
        pre_imgs = [pipe.treat(im, skip_resize=True) for im in raw_imgs]
        cleaned = [
            _to_size(pipe.resizer.treat(im, check_first=True), target_size)
            for im in pre_imgs
        ]
        X = np.hstack([ext.transform(cleaned) for ext in extractors])
        preds = two_stage.predict(
            X,
            make_crop_features(lambda i: refiner.crop(pre_imgs[i]), s2_extractors),
        )
        return [int(str(p).strip()) for p in preds]

    if dv_weights and hasattr(clf, "predict_proba"):
        w_glare = float(dv_weights.get("glare", 0.0))
        w_rain = float(dv_weights.get("rain", 0.0))
        cleaned = []
        weights = np.zeros(len(raw_imgs), dtype=np.float64)
        for i, im in enumerate(raw_imgs):
            out_im, trace = pipe.treat(im, return_trace=True)
            cleaned.append(_to_size(out_im, target_size))
            if trace["glare"]["triggered"]:
                weights[i] = max(weights[i], w_glare)
            if trace["rain"]["triggered"]:
                weights[i] = max(weights[i], w_rain)

        X = np.hstack([ext.transform(cleaned) for ext in extractors])
        probs = clf.predict_proba(X)

        trig_idx = np.flatnonzero(weights > 0.0)
        if len(trig_idx) > 0:
            pipe_48 = SignCleaningPipeline(
                target_size=target_size,
                enable_glare=False,
                enable_occlusion=False,
                enable_rain=False,
                enable_white_balance=pipe.enable_white_balance,
                enable_gamma=pipe.enable_gamma,
                enable_contrast=pipe.enable_contrast,
                enable_sharpen=pipe.enable_sharpen,
                enable_resize=pipe.enable_resize,
            )
            r48_imgs = [_to_size(pipe_48.treat(raw_imgs[i]), target_size) for i in trig_idx]
            X_r48 = np.hstack([ext.transform(r48_imgs) for ext in extractors])
            p_r48 = clf.predict_proba(X_r48)

            w = weights[trig_idx][:, None]
            lp = (1.0 - w) * np.log(np.clip(probs[trig_idx], 1e-12, 1.0)) + w * np.log(
                np.clip(p_r48, 1e-12, 1.0)
            )
            lp -= lp.max(axis=1, keepdims=True)
            pm = np.exp(lp)
            probs[trig_idx] = pm / pm.sum(axis=1, keepdims=True)

        classes = np.asarray(clf.s1_hgb.classes_ if hasattr(clf, "s1_hgb") else clf.classes_, dtype=np.int32)
        return [int(classes[idx]) for idx in probs.argmax(axis=1)]

    cleaned = [_to_size(pipe.treat(im), target_size) for im in raw_imgs]
    X = np.hstack([ext.transform(cleaned) for ext in extractors])
    preds = clf.predict(X)
    return [int(str(p).strip()) for p in preds]


def write_predictions_csv(
    output_csv: Path, files: List[Path], preds: List[int]
) -> None:
    """Write deterministic `file_name,class` predictions CSV."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["file_name", "class"])
        for path, pred in zip(files, preds):
            writer.writerow([path.name, pred])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict traffic-sign classes for all .png images in --input-dir."
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Folder containing test .png images to classify",
    )
    parser.add_argument(
        "--output-csv",
        required=True,
        help="Destination CSV path (columns: file_name,class)",
    )
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    if not in_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {in_dir}")

    files = load_png_files(in_dir)
    bundle = load_bundle()
    raw_imgs = [read_bgr_image(p) for p in files]
    preds = predict_images(bundle, raw_imgs)
    write_predictions_csv(Path(args.output_csv), files, preds)

    print(f"predict.py wrote predictions for {len(files)} images -> {args.output_csv}")


if __name__ == "__main__":
    main()

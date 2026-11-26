"""
train.py  —  Train and Package the Classical CV + ML Traffic-Sign Bundle
========================================================================
Cleans dataset images up to the selected cumulative pipeline stage (default:
stage 8 = 8_+Letterbox, the full 8-stage SignCleaningPipeline), extracts the
chosen classical CV features, fits the selected classifier, and saves a single
self-contained bundle artifact ready for `predict.py`.

Default configuration (best validated Stage-1 model: Acc=0.9869, MacroF1=0.9616):
    python train.py --model hgb --features hog sift --stage 8
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

import cv2
import joblib
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, f1_score

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from models.two_stage import TwoStageClassifier
from modules.pipeline import (
    FEATURES,
    MODELS,
    STAGE_KEYS,
    STAGE_NAMES,
    SecondStageRefiner,
    SignCleaningPipeline,
    _fixed,
)

STAGE_DESCRIPTIONS: Tuple[str, ...] = (
    "0: 0_Raw          (no cleaning; resize only)",
    "1: 1_+Glare       (glare removal)",
    "2: 2_+Occlusion   (1 + occlusion/shadow removal)",
    "3: 3_+Rain        (1-2 + directional rain removal)",
    "4: 4_+WhiteBalance(1-3 + white balance)",
    "5: 5_+Gamma       (1-4 + luminance gamma)",
    "6: 6_+Contrast    (1-5 + contrast enhancement)",
    "7: 7_+Sharpen     (1-6 + adaptive unsharp)",
    "8: 8_+Letterbox   (all 8 stages; full SignCleaningPipeline [default])",
)


def pipeline_kwargs_for_stage(stage: int, target_size: int) -> Dict[str, Any]:
    """Return SignCleaningPipeline kwargs enabling stages 1..`stage` inclusively."""
    if not 0 <= stage <= 8:
        raise ValueError(f"Stage must be in 0..8, got {stage}")
    return {
        "target_size": int(target_size),
        **{f"enable_{name}": (stage >= idx) for idx, name in enumerate(STAGE_NAMES, start=1)},
    }


def _load_or_clean_dataset(
    root: Path,
    stage: int,
    target_size: int,
    pipe_kwargs: Dict[str, Any],
    need_two_stage: bool,
    cache_path: Optional[Path],
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, Optional[List[Optional[np.ndarray]]]]:
    """Return `(cleaned_imgs, y, is_test, stage2_imgs)` from cache or `--root`."""
    stage_key = STAGE_KEYS[stage]

    if cache_path is not None and cache_path.is_file():
        print(f"Loading stage '{stage_key}' from cache -> {cache_path}")
        data = np.load(cache_path, allow_pickle=False)
        arr_key = f"imgs_{stage_key}"
        if arr_key not in data:
            raise KeyError(f"Cache {cache_path} does not contain '{arr_key}'.")
        imgs = list(data[arr_key])
        y = data["y"].astype(np.int32)
        is_test = data["is_test"].astype(bool)

        stage2_imgs: Optional[List[Optional[np.ndarray]]] = None
        if need_two_stage:
            s2_arr = data["stage2_imgs"]
            s2_has = data["stage2_has"]
            stage2_imgs = [
                s2_arr[i] if bool(s2_has[i]) else None for i in range(len(s2_has))
            ]
        return imgs, y, is_test, stage2_imgs

    paths = sorted(root.glob("*/*.png"))
    if not paths:
        raise FileNotFoundError(f"No dataset PNGs found under {root}")

    pipe = SignCleaningPipeline(**pipe_kwargs)
    refiner = SecondStageRefiner(pipe) if need_two_stage else None

    imgs: List[np.ndarray] = []
    stage2_imgs_list: List[Optional[np.ndarray]] = []
    y_list: List[int] = []
    is_test_list: List[bool] = []

    print(f"Cleaning {len(paths)} images from {root} at stage {stage_key}...", flush=True)
    t0 = time.perf_counter()
    for idx, p in enumerate(paths):
        raw = np.fromfile(str(p), dtype=np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        cls = int(p.parent.name)
        tr_id = int(p.stem.split("_")[1])
        is_te = (tr_id % 4) == 3

        if refiner is not None and (is_te or cls in refiner.TRIGGER_CLASSES):
            pre = pipe.treat(bgr, skip_resize=True)
            stage2_imgs_list.append(refiner.crop(pre))
            cleaned = (
                pipe.resizer.treat(pre, check_first=True)
                if pipe.enable_resize
                else pre
            )
        else:
            if refiner is not None:
                stage2_imgs_list.append(None)
            cleaned = pipe.treat(bgr)

        imgs.append(_fixed(cleaned, target_size))
        y_list.append(cls)
        is_test_list.append(is_te)

        if (idx + 1) % 2000 == 0:
            print(f"  cleaned {idx + 1}/{len(paths)}...", flush=True)

    print(f"Cleaned {len(imgs)} images in {time.perf_counter() - t0:.1f}s.")
    return (
        imgs,
        np.array(y_list, dtype=np.int32),
        np.array(is_test_list, dtype=bool),
        stage2_imgs_list if need_two_stage else None,
    )


def _fit_bundle_components(
    imgs: Sequence[np.ndarray],
    y: np.ndarray,
    model_name: str,
    feature_names: Sequence[str],
    stage2_imgs: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> Tuple[List[Any], Any, Optional[TwoStageClassifier], Optional[List[Any]]]:
    """Fit feature extractors, Stage-1 classifier, and optional Stage-2 specialist."""
    extractors = [FEATURES[n]() for n in feature_names]
    X = np.hstack([e.fit_transform(imgs) for e in extractors])
    clf = MODELS[model_name]().fit(X, y)

    if stage2_imgs is None:
        return extractors, clf, None, None

    s2_idx = [
        i
        for i, crop in enumerate(stage2_imgs)
        if (crop is not None) and (int(y[i]) in SecondStageRefiner.TRIGGER_CLASSES)
    ]
    crops = [stage2_imgs[i] for i in s2_idx]
    y_s2 = np.array([y[i] for i in s2_idx], dtype=y.dtype)

    if crops and len(np.unique(y_s2)) >= 2:
        s2_extractors = [FEATURES[n]() for n in feature_names]
        X_s2 = np.hstack([e.fit_transform(crops) for e in s2_extractors])
        specialist = MODELS[model_name]().fit(X_s2, y_s2)
        two_stage = TwoStageClassifier(clf, specialist=specialist)
        return extractors, clf, two_stage, s2_extractors

    return extractors, clf, None, None


def _run_split_eval(
    imgs: Sequence[np.ndarray],
    y: np.ndarray,
    is_test: np.ndarray,
    model_name: str,
    feature_names: Sequence[str],
    stage2_imgs: Optional[Sequence[Optional[np.ndarray]]],
) -> None:
    """Evaluate track split (train: track_id % 4 != 3, test: track_id % 4 == 3)."""
    tr_idx = np.flatnonzero(~is_test)
    te_idx = np.flatnonzero(is_test)
    if tr_idx.size == 0 or te_idx.size == 0:
        raise ValueError("Cannot run --split-eval: empty train or test split.")

    tr_imgs = [imgs[i] for i in tr_idx]
    te_imgs = [imgs[i] for i in te_idx]
    s2_tr = [stage2_imgs[i] for i in tr_idx] if stage2_imgs is not None else None

    t0 = time.perf_counter()
    exts, clf, two_stage, s2_exts = _fit_bundle_components(
        tr_imgs, y[tr_idx], model_name, feature_names, stage2_imgs=s2_tr
    )
    X_te = np.hstack([e.transform(te_imgs) for e in exts])
    pred = clf.predict(X_te)
    if two_stage is not None and s2_exts is not None and stage2_imgs is not None:
        from modules.pipeline import make_crop_features

        crops_te = [stage2_imgs[i] for i in te_idx]
        pred = two_stage.predict(X_te, make_crop_features(crops_te.__getitem__, s2_exts))

    dt = time.perf_counter() - t0
    acc = accuracy_score(y[te_idx], pred)
    wf1 = f1_score(y[te_idx], pred, average="weighted")
    mf1 = f1_score(y[te_idx], pred, average="macro")
    cf1 = [round(float(v), 4) for v in f1_score(y[te_idx], pred, average=None)]
    print(
        f"[Split Eval | train={len(tr_idx)}, test={len(te_idx)} | {dt:.1f}s] "
        f"Acc={acc:.4f} | wF1={wf1:.4f} | MacroF1={mf1:.4f} | PerClass={cf1}"
    )


def _save_bundle(bundle: Dict[str, Any], out_path: Path, compress: int) -> None:
    """Save bundle as `.joblib`, `.joblib.gz`, or `.zip`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    name = out_path.name.lower()
    if name.endswith(".zip"):
        with tempfile.TemporaryDirectory() as tmp:
            inner = Path(tmp) / "model_bundle.joblib"
            joblib.dump(bundle, inner, compress=compress)
            with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.write(inner, arcname="model_bundle.joblib")
    elif name.endswith(".gz"):
        with gzip.open(out_path, "wb") as gf:
            joblib.dump(bundle, gf, compress=compress)
    else:
        joblib.dump(bundle, out_path, compress=compress)


def build_parser() -> argparse.ArgumentParser:
    stage_help = "\n".join(f"  {line}" for line in STAGE_DESCRIPTIONS)
    epilog = (
        "Pipeline stages (--stage):\n"
        f"{stage_help}\n\n"
        "Examples:\n"
        "  python train.py --model hgb --features hog sift --stage 8\n"
        "  python train.py --model hgb --features hog sift --stage 8 --split-eval --cache cache.npz\n"
        "  python train.py --model svm --features hog hsv --stage 8 --two-stage"
    )
    parser = argparse.ArgumentParser(
        description="Train and save the classical CV + ML sign classification bundle.",
        epilog=epilog,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--model",
        default="hgb",
        choices=list(MODELS),
        help="Classifier family (default: %(default)s)",
    )
    parser.add_argument(
        "--features",
        nargs="+",
        default=["hog", "sift"],
        choices=list(FEATURES),
        help="Feature extractors to concatenate (default: hog sift)",
    )
    parser.add_argument(
        "--stage",
        type=int,
        default=8,
        choices=list(range(len(STAGE_KEYS))),
        help="Cumulative cleaning stage 0..8 to train on (default: 8 = 8_+Letterbox)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=SCRIPT_DIR / "Training Set",
        help="Dataset root directory with class subfolders 0..4 (default: %(default)s)",
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=64,
        help="Square image size used for cleaning & feature extraction (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=SCRIPT_DIR / "model" / "model_bundle.joblib",
        help="Output bundle path (.joblib, .joblib.gz, or .zip; default: %(default)s)",
    )
    parser.add_argument(
        "--compress",
        type=int,
        default=3,
        choices=list(range(10)),
        help="Joblib compression level 0..9 (default: %(default)s)",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="Optional .npz stage cache built by `python -m modules.pipeline --eval --cache ...`",
    )
    parser.add_argument(
        "--split-eval",
        action="store_true",
        help="Evaluate track split (track_id %% 4 == 3) before fitting final bundle",
    )
    parser.add_argument(
        "--train-split-only",
        action="store_true",
        help="Fit saved bundle on train split (track_id %% 4 != 3) only instead of 100%% of data",
    )
    parser.add_argument(
        "--two-stage",
        action="store_true",
        help="Also train and store a binary {0, 1} Hough-crop Stage-2 specialist",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    t_start = time.perf_counter()
    stage_key = STAGE_KEYS[args.stage]
    pipe_kwargs = pipeline_kwargs_for_stage(args.stage, args.target_size)
    feature_names = tuple(args.features)

    imgs, y, is_test, stage2_imgs = _load_or_clean_dataset(
        root=args.root,
        stage=args.stage,
        target_size=args.target_size,
        pipe_kwargs=pipe_kwargs,
        need_two_stage=args.two_stage,
        cache_path=args.cache,
    )

    if args.split_eval:
        _run_split_eval(imgs, y, is_test, args.model, feature_names, stage2_imgs)

    if args.train_split_only:
        fit_idx = np.flatnonzero(~is_test)
        fit_imgs = [imgs[i] for i in fit_idx]
        fit_y = y[fit_idx]
        fit_s2 = [stage2_imgs[i] for i in fit_idx] if stage2_imgs is not None else None
        split_desc = f"train-split ({len(fit_imgs)}/{len(imgs)} imgs)"
    else:
        fit_imgs = imgs
        fit_y = y
        fit_s2 = stage2_imgs
        split_desc = f"full dataset ({len(fit_imgs)} imgs)"

    print(
        f"Training model='{args.model}' features={list(feature_names)} "
        f"stage='{stage_key}' on {split_desc}...",
        flush=True,
    )
    t_fit = time.perf_counter()
    extractors, clf, two_stage, s2_extractors = _fit_bundle_components(
        fit_imgs, fit_y, args.model, feature_names, stage2_imgs=fit_s2
    )
    print(f"Model fitted in {time.perf_counter() - t_fit:.1f}s.")

    bundle: Dict[str, Any] = {
        "target_size": int(args.target_size),
        "stage": int(args.stage),
        "stage_key": stage_key,
        "pipeline_kwargs": pipe_kwargs,
        "model_name": args.model,
        "feature_names": list(feature_names),
        "extractors": extractors,
        "classifier": clf,
        "two_stage": two_stage,
        "s2_extractors": s2_extractors,
        "inner_ratio": 0.75,
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
    }

    _save_bundle(bundle, args.output, args.compress)
    size_mb = args.output.stat().st_size / (1024.0 * 1024.0)
    print(
        f"Saved bundle -> {args.output} ({size_mb:.2f} MB) | "
        f"python={bundle['python_version']} sklearn={bundle['sklearn_version']} | "
        f"total={time.perf_counter() - t_start:.1f}s"
    )


if __name__ == "__main__":
    main()

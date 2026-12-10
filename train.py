"""
train.py  —  Train and Package the Classical CV + ML Traffic-Sign Bundle
========================================================================
Cleans dataset images up to the selected cumulative pipeline stage (default:
stage 8 = 8_+Letterbox, the full 8-stage SignCleaningPipeline), extracts the
chosen classical CV features, fits the selected classifier, and saves a single
self-contained bundle artifact ready for `predict.py`.

Examples:
    # Train our winning Ensemble (HGB+LR + Digit01 Helper) strictly on gtsrb_augmented/:
    python train.py --root gtsrb_augmented --model ensemble --exclude-test-tracks --eval-root "Training Set"

    # Train standard HGB + HOG + SIFT:
    python train.py --model hgb --features hog sift --stage 8
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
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

from models.ensemble import DEFAULT_ENSEMBLE_FEATURES, EnsembleHelperClassifier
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


_W_PIPE = None
_W_REF = None
_W_TSIZE = 64


def _init_clean_worker(pipe_kwargs: Dict[str, Any], need_two_stage: bool, target_size: int) -> None:
    global _W_PIPE, _W_REF, _W_TSIZE
    cv2.setNumThreads(0)
    _W_TSIZE = int(target_size)
    _W_PIPE = SignCleaningPipeline(**pipe_kwargs)
    _W_REF = SecondStageRefiner(_W_PIPE) if need_two_stage else None


def _clean_path_worker(p_str: str) -> Optional[Tuple[int, bool, np.ndarray, Optional[np.ndarray]]]:
    p = Path(p_str)
    raw = np.fromfile(p_str, dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    cls = int(p.parent.name)
    parts = p.stem.split("_")
    tr_id = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else -1
    is_te = (tr_id >= 0) and ((tr_id % 4) == 3)

    if _W_REF is not None and (is_te or cls in _W_REF.TRIGGER_CLASSES):
        pre = _W_PIPE.treat(bgr, skip_resize=True)
        s2_crop = _W_REF.crop(pre)
        cleaned = (
            _W_PIPE.resizer.treat(pre, check_first=True)
            if _W_PIPE.enable_resize
            else pre
        )
    else:
        s2_crop = None
        cleaned = _W_PIPE.treat(bgr)

    return cls, is_te, _fixed(cleaned, _W_TSIZE), s2_crop


def _load_or_clean_dataset(
    root: Path,
    stage: int,
    target_size: int,
    pipe_kwargs: Dict[str, Any],
    need_two_stage: bool,
    cache_path: Optional[Path],
    workers: int = 1,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, Optional[List[Optional[np.ndarray]]]]:
    """Return `(cleaned_imgs, y, is_test, stage2_imgs)` from `.npz` cache or `--root`."""
    stage_key = STAGE_KEYS[stage]

    if cache_path is not None and cache_path.is_file():
        print(f"Loading stage '{stage_key}' from cache -> {cache_path}")
        data = np.load(cache_path, allow_pickle=False)
        if "imgs" in data and f"imgs_{stage_key}" not in data:
            if stage != 8:
                raise KeyError(f"Cache {cache_path} only holds stage 8 ('imgs'), requested stage {stage}.")
            imgs = list(data["imgs"])
            is_test = data["is_test_track"].astype(bool) if "is_test_track" in data else data["is_test"].astype(bool)
        else:
            arr_key = f"imgs_{stage_key}"
            if arr_key not in data:
                raise KeyError(f"Cache {cache_path} does not contain '{arr_key}'.")
            imgs = list(data[arr_key])
            is_test = data["is_test"].astype(bool)
        y = data["y"].astype(np.int32)

        stage2_imgs: Optional[List[Optional[np.ndarray]]] = None
        if need_two_stage and "stage2_imgs" in data:
            s2_arr = data["stage2_imgs"]
            s2_has = data["stage2_has"]
            stage2_imgs = [
                s2_arr[i] if bool(s2_has[i]) else None for i in range(len(s2_has))
            ]
        return imgs, y, is_test, stage2_imgs

    paths = sorted(root.glob("*/*.png"))
    if not paths:
        raise FileNotFoundError(f"No dataset PNGs found under {root}")

    imgs: List[np.ndarray] = []
    stage2_imgs_list: List[Optional[np.ndarray]] = []
    y_list: List[int] = []
    is_test_list: List[bool] = []

    print(f"Cleaning {len(paths):,} images from {root} at stage {stage_key} (workers={workers})...", flush=True)
    t0 = time.perf_counter()

    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_clean_worker,
            initargs=(pipe_kwargs, need_two_stage, target_size),
        ) as ex:
            for idx, res in enumerate(ex.map(_clean_path_worker, [str(p) for p in paths], chunksize=64)):
                if res is not None:
                    cls, is_te, cl_im, s2_im = res
                    y_list.append(cls)
                    is_test_list.append(is_te)
                    imgs.append(cl_im)
                    if need_two_stage:
                        stage2_imgs_list.append(s2_im)
                if (idx + 1) % 5000 == 0:
                    print(f"  cleaned {idx + 1:,}/{len(paths):,}...", flush=True)
    else:
        pipe = SignCleaningPipeline(**pipe_kwargs)
        refiner = SecondStageRefiner(pipe) if need_two_stage else None
        for idx, p in enumerate(paths):
            raw = np.fromfile(str(p), dtype=np.uint8)
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            cls = int(p.parent.name)
            parts = p.stem.split("_")
            tr_id = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else -1
            is_te = (tr_id >= 0) and ((tr_id % 4) == 3)

            if refiner is not None and (is_te or cls in refiner.TRIGGER_CLASSES):
                pre = pipe.treat(bgr, skip_resize=True)
                stage2_imgs_list.append(refiner.crop(pre))
                cleaned = pipe.resizer.treat(pre, check_first=True) if pipe.enable_resize else pre
            else:
                if refiner is not None:
                    stage2_imgs_list.append(None)
                cleaned = pipe.treat(bgr)

            imgs.append(_fixed(cleaned, target_size))
            y_list.append(cls)
            is_test_list.append(is_te)
            if (idx + 1) % 2000 == 0:
                print(f"  cleaned {idx + 1:,}/{len(paths):,}...", flush=True)

    print(f"Cleaned {len(imgs):,} images in {time.perf_counter() - t0:.1f}s.")
    return (
        imgs,
        np.array(y_list, dtype=np.int32),
        np.array(is_test_list, dtype=bool),
        stage2_imgs_list if need_two_stage else None,
    )


def _build_classifier(
    model_name: str,
    feature_names: Sequence[str],
    sample_img: np.ndarray,
    extractors: Sequence[Any],
    helper_classes: Tuple[int, ...] = (0, 1),
):
    if model_name != "ensemble":
        return MODELS[model_name]()
    view_slices = {}
    offset = 0
    for fn, ext in zip(feature_names, extractors):
        d = int(ext.transform([sample_img]).shape[1])
        view_slices[fn] = slice(offset, offset + d)
        offset += d
    return EnsembleHelperClassifier(view_slices=view_slices, helper_classes=helper_classes)


def _extract_feature_matrix(
    extractors: Sequence[Any], imgs: Sequence[np.ndarray], fit: bool = False, chunk_size: int = 2048
) -> np.ndarray:
    """Fit (if requested) and transform `imgs` in chunks to keep peak RAM low."""
    n = len(imgs)
    if n == 0:
        return np.empty((0, 0), dtype=np.float32)
    sample_dims = []
    for ext in extractors:
        if fit:
            ext.fit(imgs)
        sample_dims.append(int(ext.transform([imgs[0]]).shape[1]))
    total_dim = sum(sample_dims)
    X = np.empty((n, total_dim), dtype=np.float32)
    for start in range(0, n, chunk_size):
        batch = imgs[start : start + chunk_size]
        col = 0
        for ext, dim in zip(extractors, sample_dims):
            X[start : start + len(batch), col : col + dim] = ext.transform(batch)
            col += dim
    return X


def _fit_bundle_components(
    imgs: Sequence[np.ndarray],
    y: np.ndarray,
    model_name: str,
    feature_names: Sequence[str],
    stage2_imgs: Optional[Sequence[Optional[np.ndarray]]] = None,
    helper_classes: Tuple[int, ...] = (0, 1),
    release_imgs_ref: Optional[List[Any]] = None,
) -> Tuple[List[Any], Any, Optional[TwoStageClassifier], Optional[List[Any]]]:
    """Fit feature extractors, classifier, and optional Hough Stage-2 specialist."""
    extractors = [FEATURES[n]() for n in feature_names]
    X = _extract_feature_matrix(extractors, imgs, fit=True)
    sample_img = imgs[0]
    if release_imgs_ref is not None:
        release_imgs_ref.clear()
        gc.collect()
    clf = _build_classifier(
        model_name, feature_names, sample_img, extractors, helper_classes=helper_classes
    ).fit(X, y)
    del X
    gc.collect()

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
        specialist = _build_classifier(
            model_name, feature_names, crops[0], s2_extractors, helper_classes=helper_classes
        ).fit(X_s2, y_s2)
        two_stage = TwoStageClassifier(clf, specialist=specialist)
        return extractors, clf, two_stage, s2_extractors

    return extractors, clf, None, None


def _print_eval_metrics(tag: str, y_true: np.ndarray, pred: np.ndarray, dt: float) -> None:
    acc = accuracy_score(y_true, pred)
    wf1 = f1_score(y_true, pred, average="weighted")
    mf1 = f1_score(y_true, pred, average="macro")
    cf1 = [round(float(v), 4) for v in f1_score(y_true, pred, average=None)]
    print(f"[{tag} | n={len(y_true):,} | {dt:.1f}s] Acc={acc:.4f} | wF1={wf1:.4f} | MacroF1={mf1:.4f} | PerClass={cf1}")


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
        "  python train.py --model ensemble --root gtsrb_augmented\n"
        "  python train.py --model ensemble --root gtsrb_augmented --exclude-test-tracks --eval-root \"Training Set\"\n"
        "  python train.py --model hgb --features hog sift --stage 8"
    )
    parser = argparse.ArgumentParser(
        description="Train and save the classical CV + ML sign classification bundle.",
        epilog=epilog,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--model", default="hgb", choices=list(MODELS),
        help="Classifier family (default: %(default)s; 'ensemble' uses HGB+LR + Digit01 Helper)",
    )
    parser.add_argument(
        "--features", nargs="+", default=None, choices=list(FEATURES),
        help="Feature extractors (default: hog+sift, or hog+hog_center+sift+digit01 for --model ensemble)",
    )
    parser.add_argument(
        "--stage", type=int, default=8, choices=list(range(len(STAGE_KEYS))),
        help="Cumulative cleaning stage 0..8 to train on (default: 8 = 8_+Letterbox)",
    )
    parser.add_argument(
        "--root", type=Path, default=SCRIPT_DIR / "Training Set",
        help="Dataset root directory with class subfolders 0..4 (default: %(default)s)",
    )
    parser.add_argument(
        "--target-size", type=int, default=64,
        help="Square image size used for cleaning & feature extraction (default: %(default)s)",
    )
    parser.add_argument(
        "--output", type=Path, default=SCRIPT_DIR / "model" / "model_bundle.joblib",
        help="Output bundle path (.joblib, .joblib.gz, or .zip; default: %(default)s)",
    )
    parser.add_argument(
        "--compress", type=int, default=3, choices=list(range(10)),
        help="Joblib compression level 0..9 (default: %(default)s)",
    )
    parser.add_argument(
        "--cache", type=Path, default=None,
        help="Optional .npz stage cache built by `python -m modules.pipeline --eval --cache ...`",
    )
    parser.add_argument(
        "--workers", type=int, default=6,
        help="Parallel worker processes for image cleaning when --cache is not used (default: %(default)s)",
    )
    parser.add_argument(
        "--split-eval", action="store_true",
        help="Evaluate internal track split (track_id %% 4 == 3) before fitting final bundle",
    )
    parser.add_argument(
        "--exclude-test-tracks", "--train-split-only", dest="exclude_test_tracks",
        action="store_true",
        help="Exclude track_id %% 4 == 3 tracks from training (strict unseen-track evaluation)",
    )
    parser.add_argument(
        "--eval-root", type=Path, default=None,
        help="Optional separate dataset root to score the fitted bundle against (e.g. 'Training Set')",
    )
    parser.add_argument(
        "--eval-cache", type=Path, default=None,
        help="Optional .npz cache corresponding to --eval-root",
    )
    parser.add_argument(
        "--two-stage", action="store_true",
        help="Also train and store a binary {0, 1} Hough-crop Stage-2 specialist",
    )
    parser.add_argument(
        "--helper-classes", nargs="+", type=int, default=[0, 1],
        help=(
            "Class IDs handled by the Digit01 Stage-2 helper in --model ensemble "
            "(default: 0 1; e.g. pass `--helper-classes 0 1 5` when adding another 2-digit speed sign)"
        ),
    )
    parser.add_argument(
        "--dual-view-glare", type=float, default=0.40,
        help="Dual-view pre-inpaint fusion weight when glare triggers (default: 0.40; 0 disables)",
    )
    parser.add_argument(
        "--dual-view-rain", type=float, default=0.35,
        help="Dual-view pre-inpaint fusion weight when rain triggers (default: 0.35; 0 disables)",
    )
    parser.add_argument(
        "--no-dual-view", action="store_true",
        help="Disable selective dual-view pre-inpaint fusion in the saved bundle",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    t_start = time.perf_counter()
    stage_key = STAGE_KEYS[args.stage]
    pipe_kwargs = pipeline_kwargs_for_stage(args.stage, args.target_size)
    if args.features is not None:
        feature_names = tuple(args.features)
    elif args.model == "ensemble":
        feature_names = DEFAULT_ENSEMBLE_FEATURES
    else:
        feature_names = ("hog", "sift")

    if args.model == "ensemble" and not all(req in feature_names for req in DEFAULT_ENSEMBLE_FEATURES):
        raise ValueError(
            f"--model ensemble requires features {list(DEFAULT_ENSEMBLE_FEATURES)}, got {list(feature_names)}"
        )

    helper_classes = tuple(sorted({int(c) for c in args.helper_classes}))
    if args.model == "ensemble" and len(helper_classes) < 2:
        raise ValueError(f"--helper-classes needs at least 2 distinct class IDs, got {list(helper_classes)}")

    imgs, y, is_test, stage2_imgs = _load_or_clean_dataset(
        root=args.root,
        stage=args.stage,
        target_size=args.target_size,
        pipe_kwargs=pipe_kwargs,
        need_two_stage=args.two_stage,
        cache_path=args.cache,
        workers=args.workers,
    )

    if args.split_eval:
        tr_idx, te_idx = np.flatnonzero(~is_test), np.flatnonzero(is_test)
        t0 = time.perf_counter()
        exts_s, clf_s, ts_s, s2_exts_s = _fit_bundle_components(
            [imgs[i] for i in tr_idx], y[tr_idx], args.model, feature_names,
            stage2_imgs=([stage2_imgs[i] for i in tr_idx] if stage2_imgs is not None else None),
            helper_classes=helper_classes,
        )
        X_te = np.hstack([e.transform([imgs[i] for i in te_idx]) for e in exts_s])
        pred = clf_s.predict(X_te)
        if ts_s is not None and s2_exts_s is not None and stage2_imgs is not None:
            from modules.pipeline import make_crop_features
            crops_te = [stage2_imgs[i] for i in te_idx]
            pred = ts_s.predict(X_te, make_crop_features(crops_te.__getitem__, s2_exts_s))
        _print_eval_metrics(f"Internal Split Eval (tr={len(tr_idx):,})", y[te_idx], pred, time.perf_counter() - t0)

    if args.exclude_test_tracks:
        fit_idx = np.flatnonzero(~is_test)
        fit_imgs = [imgs[i] for i in fit_idx]
        fit_y = y[fit_idx]
        fit_s2 = [stage2_imgs[i] for i in fit_idx] if stage2_imgs is not None else None
        split_desc = f"non-test tracks ({len(fit_imgs):,}/{len(imgs):,} imgs)"
    else:
        fit_imgs = list(imgs)
        fit_y = y
        fit_s2 = stage2_imgs
        split_desc = f"full dataset ({len(fit_imgs):,} imgs)"
    del imgs
    gc.collect()

    helper_note = f" helper_classes={list(helper_classes)}" if args.model == "ensemble" else ""
    print(
        f"Training model='{args.model}' features={list(feature_names)}{helper_note} "
        f"stage='{stage_key}' on {split_desc}...",
        flush=True,
    )
    t_fit = time.perf_counter()
    extractors, clf, two_stage, s2_extractors = _fit_bundle_components(
        fit_imgs,
        fit_y,
        args.model,
        feature_names,
        stage2_imgs=fit_s2,
        helper_classes=helper_classes,
        release_imgs_ref=fit_imgs if fit_s2 is None else None,
    )
    print(f"Model fitted in {time.perf_counter() - t_fit:.1f}s.")

    dual_view_weights = None
    if (
        args.model == "ensemble"
        and args.stage == 8
        and not args.no_dual_view
        and (args.dual_view_glare > 0.0 or args.dual_view_rain > 0.0)
    ):
        dual_view_weights = {
            "glare": float(args.dual_view_glare),
            "rain": float(args.dual_view_rain),
        }

    if args.eval_root is not None:
        from predict import predict_images, read_bgr_image

        ev_paths = sorted(p for p in args.eval_root.glob("*/*.png") if not p.name.startswith("._"))
        ev_raw = [read_bgr_image(p) for p in ev_paths]
        ev_y_list = [int(p.parent.name) for p in ev_paths]
        ev_te_list = []
        for p in ev_paths:
            parts = p.stem.split("_")
            tr_id = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else -1
            ev_te_list.append((tr_id >= 0) and ((tr_id % 4) == 3))
        ev_y = np.array(ev_y_list, dtype=np.int32)
        ev_te = np.array(ev_te_list, dtype=bool)
        eval_bundle = {
            "target_size": int(args.target_size),
            "pipeline_kwargs": pipe_kwargs,
            "extractors": extractors,
            "classifier": clf,
            "two_stage": two_stage,
            "s2_extractors": s2_extractors,
            "dual_view_weights": dual_view_weights,
            "inner_ratio": 0.75,
        }
        t_ev = time.perf_counter()
        pred_ev = np.array(predict_images(eval_bundle, ev_raw), dtype=np.int32)
        dt_ev = time.perf_counter() - t_ev
        if np.any(ev_te):
            _print_eval_metrics(f"Eval {args.eval_root} [UNSEEN tracks]", ev_y[ev_te], pred_ev[ev_te], dt_ev)
        _print_eval_metrics(f"Eval {args.eval_root} [ALL]", ev_y, pred_ev, dt_ev)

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
        "helper_classes": list(helper_classes),
        "dual_view_weights": dual_view_weights,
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

"""
scripts/eval_unseen_tracks.py
=============================
Lightweight evaluation script for scoring any saved `.joblib` / `.joblib.gz` / `.zip`
model bundle strictly on the held-out `track_id % 4 == 3` images (never touched
during `train.py --exclude-test-tracks`) of an augmented or test dataset.

Example:
    python scripts/eval_unseen_tracks.py \
      --bundle /tmp/eval_jitter_bundle.joblib \
      --root gtsrb_augmented_jitter
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT / "modules", REPO_ROOT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from modules.pipeline import SecondStageRefiner, SignCleaningPipeline, _fixed, make_crop_features
from modules.reporting import format_confusion_matrix

_W_PIPE: Optional[SignCleaningPipeline] = None
_W_PIPE48: Optional[SignCleaningPipeline] = None
_W_REF: Optional[SecondStageRefiner] = None
_W_TSIZE: int = 64
_W_DV_W: Tuple[float, float] = (0.0, 0.0)


def load_bundle_from_path(model_path: Path) -> Dict[str, Any]:
    """Load a `.joblib`, `.joblib.gz`, or `.zip` bundle from disk."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Model bundle not found: {model_path}")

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


def _init_worker(
    pipe_kwargs: Dict[str, Any],
    need_two_stage: bool,
    inner_ratio: float,
    target_size: int,
    dv_weights: Optional[Dict[str, float]] = None,
) -> None:
    global _W_PIPE, _W_PIPE48, _W_REF, _W_TSIZE, _W_DV_W
    cv2.setNumThreads(0)
    _W_TSIZE = int(target_size)
    _W_PIPE = SignCleaningPipeline(**pipe_kwargs)
    _W_REF = SecondStageRefiner(_W_PIPE, inner_ratio=inner_ratio) if need_two_stage else None
    if dv_weights and not need_two_stage:
        _W_DV_W = (float(dv_weights.get("glare", 0.0)), float(dv_weights.get("rain", 0.0)))
        _W_PIPE48 = SignCleaningPipeline(
            target_size=_W_TSIZE,
            enable_glare=False,
            enable_occlusion=False,
            enable_rain=False,
            enable_white_balance=_W_PIPE.enable_white_balance,
            enable_gamma=_W_PIPE.enable_gamma,
            enable_contrast=_W_PIPE.enable_contrast,
            enable_sharpen=_W_PIPE.enable_sharpen,
            enable_resize=_W_PIPE.enable_resize,
        )
    else:
        _W_DV_W = (0.0, 0.0)
        _W_PIPE48 = None


def _clean_worker(p_str: str) -> Tuple[int, str, np.ndarray, Optional[np.ndarray], float, Optional[np.ndarray]]:
    assert _W_PIPE is not None
    p = Path(p_str)
    raw = np.fromfile(p_str, dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not decode PNG: {p}")

    cls = int(p.parent.name)
    dv_w = 0.0
    r48_img: Optional[np.ndarray] = None
    if _W_REF is not None:
        pre = _W_PIPE.treat(bgr, skip_resize=True)
        s2_crop = _W_REF.crop(pre)
        cleaned = _W_PIPE.resizer.treat(pre, check_first=True) if _W_PIPE.enable_resize else pre
    elif _W_PIPE48 is not None and (_W_DV_W[0] > 0.0 or _W_DV_W[1] > 0.0):
        s2_crop = None
        cleaned, trace = _W_PIPE.treat(bgr, return_trace=True)
        if trace["glare"]["triggered"]:
            dv_w = max(dv_w, _W_DV_W[0])
        if trace["rain"]["triggered"]:
            dv_w = max(dv_w, _W_DV_W[1])
        if dv_w > 0.0:
            r48_img = _fixed(_W_PIPE48.treat(bgr), _W_TSIZE)
    else:
        s2_crop = None
        cleaned = _W_PIPE.treat(bgr)

    return cls, p.name, _fixed(cleaned, _W_TSIZE), s2_crop, dv_w, r48_img


def _collect_paths(root: Path, limit: int, all_images: bool = False) -> List[Path]:
    """Return sorted `<root>/*/*.png` paths (either all images or `track_id % 4 == 3`)."""
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    selected: List[Path] = []
    for p in sorted(root.glob("*/*.png")):
        if p.name.startswith("._"):
            continue
        if all_images:
            selected.append(p)
        else:
            parts = p.stem.split("_")
            if len(parts) >= 2 and parts[1].isdigit() and (int(parts[1]) % 4) == 3:
                selected.append(p)

    if not selected:
        msg = "No PNGs found" if all_images else "No unseen-track (track_id % 4 == 3) PNGs found"
        raise FileNotFoundError(f"{msg} under {root}")

    if limit > 0 and limit < len(selected):
        idx = np.linspace(0, len(selected) - 1, num=limit, dtype=int)
        selected = [selected[int(i)] for i in idx]
    return selected


def _load_metadata(root: Path) -> Dict[Tuple[int, str], Tuple[str, int]]:
    """Map `(label, file_name) -> (defect_type, geom_jittered)` if `metadata.csv` exists."""
    meta_path = root / "metadata.csv"
    if not meta_path.is_file():
        return {}
    mapping: Dict[Tuple[int, str], Tuple[str, int]] = {}
    with open(meta_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lbl = int(row["label"])
            fn = row["file_name"]
            defect = row.get("defect_type", "unknown")
            geom_jit = int(row.get("geom_jittered", row.get("jittered", 0)))
            mapping[(lbl, fn)] = (defect, geom_jit)
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained bundle on held-out (track_id % 4 == 3) dataset images."
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=REPO_ROOT / "model" / "model_bundle.joblib",
        help="Path to model bundle (.joblib, .joblib.gz, or .zip)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT / "gtsrb_augmented_jitter",
        help="Dataset root with class folders 0..4 (default: gtsrb_augmented_jitter)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Parallel worker processes for pipeline cleaning (default: 6)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional evenly-spaced sample limit across unseen tracks (0 = evaluate all)",
    )
    parser.add_argument(
        "--all-images",
        action="store_true",
        help="Evaluate all <root>/*/*.png images instead of filtering by track_id % 4 == 3",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional CSV path to write file_name,true_class,pred_class",
    )
    args = parser.parse_args()

    t_all = time.perf_counter()
    bundle = load_bundle_from_path(args.bundle)
    target_size = int(bundle.get("target_size", 64))
    pipe_kwargs = bundle.get("pipeline_kwargs") or {"target_size": target_size}
    extractors = bundle["extractors"]
    clf = bundle["classifier"]
    two_stage = bundle.get("two_stage")
    s2_extractors = bundle.get("s2_extractors")
    need_two_stage = bool(two_stage is not None and s2_extractors is not None)
    inner_ratio = float(bundle.get("inner_ratio", 0.75))

    paths = _collect_paths(args.root, args.limit, all_images=args.all_images)
    meta = _load_metadata(args.root)

    helper_cls = bundle.get("helper_classes")
    if helper_cls is None and hasattr(clf, "helper_classes"):
        helper_cls = list(clf.helper_classes)
    helper_str = f" | helper_classes={helper_cls}" if helper_cls is not None else ""
    print(
        f"Bundle: {args.bundle} | model={bundle.get('model_name')} | "
        f"features={bundle.get('feature_names')}{helper_str} | py={bundle.get('python_version')} | "
        f"sklearn={bundle.get('sklearn_version')}"
    )
    scope_desc = "all" if args.all_images else "unseen-track (track_id % 4 == 3)"
    print(f"Cleaning {len(paths):,} {scope_desc} images from {args.root} (workers={args.workers})...", flush=True)

    y_list: List[int] = []
    names: List[str] = []
    cleaned_imgs: List[np.ndarray] = []
    s2_crops: List[Optional[np.ndarray]] = []
    dv_weights: List[float] = []
    r48_imgs: List[np.ndarray] = []
    r48_idx: List[int] = []
    dv_cfg = bundle.get("dual_view_weights")

    t_clean = time.perf_counter()
    if args.workers > 1:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(pipe_kwargs, need_two_stage, inner_ratio, target_size, dv_cfg),
        ) as ex:
            for idx, (cls, fname, cl_im, s2_im, dvw, r48_im) in enumerate(
                ex.map(_clean_worker, [str(p) for p in paths], chunksize=64)
            ):
                y_list.append(cls)
                names.append(fname)
                cleaned_imgs.append(cl_im)
                if need_two_stage:
                    s2_crops.append(s2_im)
                if dvw > 0.0 and r48_im is not None:
                    r48_idx.append(idx)
                    dv_weights.append(dvw)
                    r48_imgs.append(r48_im)
                if (idx + 1) % 2000 == 0:
                    print(f"  cleaned {idx + 1:,}/{len(paths):,}...", flush=True)
    else:
        _init_worker(pipe_kwargs, need_two_stage, inner_ratio, target_size, dv_cfg)
        for idx, p in enumerate(paths):
            cls, fname, cl_im, s2_im, dvw, r48_im = _clean_worker(str(p))
            y_list.append(cls)
            names.append(fname)
            cleaned_imgs.append(cl_im)
            if need_two_stage:
                s2_crops.append(s2_im)
            if dvw > 0.0 and r48_im is not None:
                r48_idx.append(idx)
                dv_weights.append(dvw)
                r48_imgs.append(r48_im)
            if (idx + 1) % 2000 == 0:
                print(f"  cleaned {idx + 1:,}/{len(paths):,}...", flush=True)

    dt_clean = time.perf_counter() - t_clean
    t_inf = time.perf_counter()
    X = np.hstack([ext.transform(cleaned_imgs) for ext in extractors])
    if need_two_stage:
        pred = two_stage.predict(X, make_crop_features(s2_crops.__getitem__, s2_extractors))
    elif dv_cfg and r48_idx and hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X)
        X_r48 = np.hstack([ext.transform(r48_imgs) for ext in extractors])
        p_r48 = clf.predict_proba(X_r48)
        w = np.array(dv_weights, dtype=np.float64)[:, None]
        idx_arr = np.array(r48_idx, dtype=np.int32)
        lp = (1.0 - w) * np.log(np.clip(probs[idx_arr], 1e-12, 1.0)) + w * np.log(
            np.clip(p_r48, 1e-12, 1.0)
        )
        lp -= lp.max(axis=1, keepdims=True)
        pm = np.exp(lp)
        probs[idx_arr] = pm / pm.sum(axis=1, keepdims=True)
        classes = np.asarray(clf.s1_hgb.classes_ if hasattr(clf, "s1_hgb") else clf.classes_, dtype=np.int32)
        pred = classes[probs.argmax(axis=1)]
    else:
        pred = clf.predict(X)
    dt_inf = time.perf_counter() - t_inf

    y_true = np.array(y_list, dtype=np.int32)
    y_pred = np.array([int(str(p).strip()) for p in pred], dtype=np.int32)

    eval_labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    acc = accuracy_score(y_true, y_pred)
    wf1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    cf1 = [
        round(float(v), 4)
        for v in f1_score(y_true, y_pred, labels=eval_labels, average=None, zero_division=0)
    ]

    scope_tag = "ALL IMAGES" if args.all_images else "UNSEEN track_id % 4 == 3"
    print(
        f"\n[{scope_tag} | n={len(y_true):,} | clean={dt_clean:.1f}s | infer={dt_inf:.1f}s | total={time.perf_counter() - t_all:.1f}s]"
    )
    print(f"Acc={acc:.4f} | wF1={wf1:.4f} | MacroF1={mf1:.4f} | PerClass {eval_labels}={cf1}")

    if meta:
        defects = [meta.get((int(y_true[i]), names[i]), ("unknown", 0))[0] for i in range(len(y_true))]
        jit_flags = np.array([meta.get((int(y_true[i]), names[i]), ("unknown", 0))[1] for i in range(len(y_true))])

        print("\nBy Defect Type:")
        for d in ("clean", "rain", "glare", "occlusion"):
            m = np.array([df == d for df in defects])
            if np.any(m):
                print(
                    f"  {d:10s}: n={int(m.sum()):5d} | Acc={accuracy_score(y_true[m], y_pred[m]):.4f} "
                    f"| wF1={f1_score(y_true[m], y_pred[m], average='weighted', zero_division=0):.4f}"
                )

        if np.any(jit_flags == 1) and np.any(jit_flags == 0):
            print("\nBy Geometric Jitter:")
            for val, tag in ((0, "un_jittered"), (1, "geom_jittered")):
                m = jit_flags == val
                print(
                    f"  {tag:13s}: n={int(m.sum()):5d} | Acc={accuracy_score(y_true[m], y_pred[m]):.4f} "
                    f"| wF1={f1_score(y_true[m], y_pred[m], average='weighted', zero_division=0):.4f}"
                )

    cm = confusion_matrix(y_true, y_pred, labels=eval_labels)
    print("\nConfusion Matrix (rows = true class, cols = predicted class):")
    print(format_confusion_matrix(cm, labels=eval_labels))

    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["file_name", "true_class", "pred_class"])
            for fn, yt, yp in zip(names, y_true.tolist(), y_pred.tolist()):
                writer.writerow([fn, yt, yp])
        print(f"\nSaved per-image results -> {args.output_csv}")


if __name__ == "__main__":
    main()

"""
scripts/generate_augmented_dataset.py
====================================
Generates a large, un-jittered classical defect-augmented dataset from `gtsrb_clean/`
matching every defect type, parameter range, clipping rate, and polygon geometry
measured across `Training Set/` (zero geometric distortion by default):

  - Clean     (20.0%) : unmodified `gtsrb_clean/` image
  - Rain      (28.8%) : 0.85 * base + alpha-blended slanted soft bright streaks -> 255
                        (both standard 5-15 streaks and sparse 2-5 streaks)
  - Glare     (26.9%) : layered concentric white halos + optional center-ray pastel-white
                        lens-flare disks (calibrated to ~37% clipped-255 rate & p50=0.54 peak alpha)
  - Occlusion (24.3%) : sharp binary polygon (50% unsorted self-intersecting bowtie + 50% sorted
                        irregular non-convex), area 6.5%-40.5%, alpha in [0.20, 0.44]

Preserves `<gtsrb5d>_<track5d>_<frame5d>` filename prefixes so track splits
(`track_id % 4 == 3`) never leak across train/validation/test boundaries.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import shutil
import time
from typing import List, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFECT_TYPES = ("clean", "rain", "glare", "occlusion")


def apply_rain(bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Darken base by 0.85 and alpha-blend slanted soft bright rain streaks toward 255."""
    h, w = bgr.shape[:2]
    s = float(max(h, w))
    base = 0.85 * bgr.astype(np.float32)

    alpha = np.zeros((h, w), dtype=np.float32)
    # Include ~12% sparse/light rain cases (2-5 streaks) alongside standard (5-15 streaks)
    n_streaks = int(rng.integers(2, 6)) if rng.random() < 0.12 else int(rng.integers(5, 16))
    base_angle = float(rng.uniform(50.0, 130.0))

    for _ in range(n_streaks):
        cx = float(rng.uniform(0.0, w))
        cy = float(rng.uniform(0.0, h))
        ang_deg = base_angle + float(rng.uniform(-14.0, 14.0))
        theta = np.deg2rad(ang_deg)
        length = float(rng.uniform(0.10, 0.36) * s)
        dx = 0.5 * length * float(np.cos(theta))
        dy = 0.5 * length * float(np.sin(theta))
        p1 = (int(round(cx - dx)), int(round(cy - dy)))
        p2 = (int(round(cx + dx)), int(round(cy + dy)))

        layer = np.zeros((h, w), dtype=np.float32)
        thick = int(rng.choice([1, 1, 2]))
        cv2.line(layer, p1, p2, 1.0, thickness=thick, lineType=cv2.LINE_AA)
        k = int(rng.choice([3, 3, 5]))
        sig = float(rng.uniform(0.65, 1.25))
        layer = cv2.GaussianBlur(layer, (k, k), sigmaX=sig, sigmaY=sig)
        mx = float(layer.max())
        if mx > 1e-6:
            layer = layer / mx
        streak_a = float(rng.uniform(0.32, 0.80))
        alpha = np.maximum(alpha, layer * streak_a)

    out = (1.0 - alpha[..., None]) * base + alpha[..., None] * 255.0
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def apply_glare(bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Alpha-blend concentric glare halos + optional pastel-white lens-flare disks."""
    h, w = bgr.shape[:2]
    s = float(max(h, w))
    out = bgr.astype(np.float32)

    cx = float(rng.uniform(-0.15, 1.15) * w)
    cy = float(rng.uniform(-0.15, 1.15) * h)
    r_max = float(rng.uniform(0.42, 1.05) * s)

    # Calibrated to Training Set glare quantiles (p10=0.23, p50=0.54, p90=0.84, max=0.97)
    u = float(rng.random())
    if u < 0.25:
        peak = float(rng.uniform(0.22, 0.42))
    elif u < 0.70:
        peak = float(rng.uniform(0.42, 0.72))
    else:
        peak = float(rng.uniform(0.72, 0.94))

    if rng.random() < 0.65:
        veil = float(rng.uniform(0.03, 0.16))
        out = (1.0 - veil) * out + veil * 255.0

    n_rings = int(rng.integers(5, 10))
    ring_radii = np.linspace(r_max, max(2.0, 0.10 * r_max), n_rings)
    per_ring_a = 1.0 - (1.0 - peak) ** (1.0 / n_rings)
    for r in ring_radii:
        mask = np.zeros((h, w), dtype=np.float32)
        cv2.circle(mask, (int(round(cx)), int(round(cy))), max(1, int(round(r))), 1.0, -1, lineType=cv2.LINE_AA)
        a = per_ring_a * mask[..., None]
        out = (1.0 - a) * out + a * 255.0

    # Secondary smaller lens-flare circles (include slight pastel-white tint like Training Set edge cases)
    if rng.random() < 0.55:
        vx = (0.5 * w) - cx
        vy = (0.5 * h) - cy
        n_blobs = int(rng.integers(1, 5))
        for _ in range(n_blobs):
            t = float(rng.uniform(0.6, 1.8))
            bx = cx + t * vx + float(rng.uniform(-0.08, 0.08) * w)
            by = cy + t * vy + float(rng.uniform(-0.08, 0.08) * h)
            br = max(2, int(round(rng.uniform(0.06, 0.22) * s)))
            ba = float(rng.uniform(0.10, 0.36))
            if rng.random() < 0.30:
                blob_color = rng.uniform(238.0, 255.0, size=(1, 1, 3)).astype(np.float32)
            else:
                blob_color = np.float32(255.0)
            mask = np.zeros((h, w), dtype=np.float32)
            cv2.circle(mask, (int(round(bx)), int(round(by))), br, 1.0, -1, lineType=cv2.LINE_AA)
            a = ba * mask[..., None]
            out = (1.0 - a) * out + a * blob_color

    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def apply_occlusion(bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Multiply a sharp random polygon mask (50% bowtie unsorted, 50% irregular star) by alpha in [0.20, 0.44]."""
    h, w = bgr.shape[:2]
    s = float(max(h, w))
    mask = np.zeros((h, w), dtype=np.uint8)
    bowtie_mode = bool(rng.random() < 0.50)

    for attempt in range(25):
        touch_edge = bool(rng.random() < 0.75)
        if touch_edge:
            side = int(rng.integers(0, 4))
            if side == 0:
                cx, cy = float(rng.uniform(0.05, 0.95) * w), float(rng.uniform(-0.10, 0.22) * h)
            elif side == 1:
                cx, cy = float(rng.uniform(0.05, 0.95) * w), float(rng.uniform(0.78, 1.10) * h)
            elif side == 2:
                cx, cy = float(rng.uniform(-0.10, 0.22) * w), float(rng.uniform(0.05, 0.95) * h)
            else:
                cx, cy = float(rng.uniform(0.78, 1.10) * w), float(rng.uniform(0.05, 0.95) * h)
        else:
            cx = float(rng.uniform(0.22, 0.78) * w)
            cy = float(rng.uniform(0.22, 0.78) * h)

        n_verts = int(rng.integers(5, 13))
        if bowtie_mode:
            # Unsorted random vertices produce self-intersecting bowtie/shard shadows seen in Training Set
            spread = float(rng.uniform(0.28, 0.65) * s) * (1.0 + 0.04 * attempt)
            xs = cx + rng.uniform(-spread, spread, size=n_verts)
            ys = cy + rng.uniform(-spread, spread, size=n_verts)
            pts = np.stack([xs, ys], axis=1)
        else:
            angles = np.sort(rng.uniform(0.0, 2.0 * np.pi, size=n_verts))
            r_base = float(rng.uniform(0.20, 0.55) * s) * (1.0 + 0.05 * attempt)
            radii = rng.uniform(0.22, 1.05, size=n_verts) * r_base
            pts = np.stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)], axis=1)

        poly = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
        cand = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(cand, [poly], 1, lineType=cv2.LINE_8)
        frac = float(cand.mean())
        if 0.065 <= frac <= 0.405:
            mask = cand
            break
    else:
        pts = np.array(
            [
                [0, int(0.45 * h)],
                [int(0.45 * w), int(0.55 * h)],
                [int(0.60 * w), h - 1],
                [0, h - 1],
            ],
            dtype=np.int32,
        ).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [pts], 1, lineType=cv2.LINE_8)

    alpha = float(rng.uniform(0.20, 0.44))
    out = bgr.astype(np.float32)
    m = mask.astype(bool)
    out[m] *= alpha
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def apply_subtle_jitter(bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Optional subtle geometric jitter (+-2px shift, +-4 deg rot, +-5% scale)."""
    h, w = bgr.shape[:2]
    angle = float(rng.uniform(-4.0, 4.0))
    scale = float(rng.uniform(0.95, 1.05))
    tx = float(rng.uniform(-2.0, 2.0))
    ty = float(rng.uniform(-2.0, 2.0))
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    return cv2.warpAffine(
        bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def _defect_probabilities(n_copies: int) -> Tuple[float, float, float, float]:
    """
    Exact Training Set defect proportions:
      20.0% clean, 28.8% rain, 26.9% glare, 24.3% occlusion
    while ensuring copy_idx == 0 is clean whenever n_copies >= 2.
    """
    if n_copies <= 1:
        return (1.0, 0.0, 0.0, 0.0)
    p_clean_extra = max(0.0, (0.20 * n_copies - 1.0) / (n_copies - 1.0))
    rem = 1.0 - p_clean_extra
    return (
        p_clean_extra,
        rem * (0.288 / 0.800),
        rem * (0.269 / 0.800),
        rem * (0.243 / 0.800),
    )


def _process_source_image(
    task: Tuple[int, int, str, str, int, int, bool, int],
) -> List[Tuple[str, int, str, int, int, str, int]]:
    cls_id, img_idx, src_path_str, dst_dir_str, n_copies, base_copies, jitter_extra, seed = task
    src_path = Path(src_path_str)
    dst_dir = Path(dst_dir_str)
    bgr = cv2.imread(src_path_str)
    if bgr is None:
        raise ValueError(f"Could not read source image: {src_path}")

    stem = src_path.stem
    parts = stem.split("_")
    tr_id = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else -1
    is_test_tr = int((tr_id % 4) == 3) if tr_id >= 0 else 0
    probs = _defect_probabilities(n_copies)

    rows: List[Tuple[str, int, str, int, int, str, int]] = []
    for k in range(n_copies):
        rng = np.random.default_rng([seed, cls_id, img_idx, k])
        defect = "clean" if k == 0 else str(rng.choice(DEFECT_TYPES, p=probs))

        jittered = 0
        work = bgr
        if jitter_extra and k >= base_copies:
            work = apply_subtle_jitter(work, rng)
            jittered = 1

        if defect == "clean":
            out = work
        elif defect == "rain":
            out = apply_rain(work, rng)
        elif defect == "glare":
            out = apply_glare(work, rng)
        elif defect == "occlusion":
            out = apply_occlusion(work, rng)
        else:
            raise ValueError(defect)

        out_name = f"{stem}__aug{k:02d}_{defect}.png"
        cv2.imwrite(str(dst_dir / out_name), out)
        rows.append((out_name, cls_id, src_path.name, tr_id, is_test_tr, defect, jittered))

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a faithful un-jittered classical defect-augmented dataset from gtsrb_clean/."
    )
    parser.add_argument(
        "--source", type=Path, default=REPO_ROOT / "gtsrb_clean",
        help="Clean extracted GTSRB folder with class subfolders 0..4",
    )
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "gtsrb_augmented",
        help="Destination folder for generated dataset",
    )
    parser.add_argument(
        "--copies", type=int, default=6,
        help="Copies per clean image for classes 1..4 (default: 6)",
    )
    parser.add_argument(
        "--class0-copies", type=int, default=32,
        help="Copies per clean image for rare class 0 (default: 32 -> 6,720 images)",
    )
    parser.add_argument(
        "--min-per-class", type=int, default=0,
        help="Optional minimum generated images per class (default: 0, disabled)",
    )
    parser.add_argument(
        "--jitter-extra", action="store_true",
        help="Apply subtle +-2px/+-4deg geometric jitter to oversampled copies (default: False)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Deterministic random seed (default: 42)",
    )
    parser.add_argument(
        "--workers", type=int, default=6,
        help="Parallel worker processes (default: 6)",
    )
    args = parser.parse_args()

    if not args.source.is_dir():
        raise FileNotFoundError(f"Source directory not found: {args.source}")

    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True, exist_ok=True)

    tasks: List[Tuple[int, int, str, str, int, int, bool, int]] = []
    class_plans = []
    for cls_dir in sorted(p for p in args.source.iterdir() if p.is_dir()):
        cls_id = int(cls_dir.name)
        src_files = sorted(cls_dir.glob("*.png"))
        n_src = len(src_files)
        base_n = args.class0_copies if cls_id == 0 else args.copies
        if args.min_per_class > 0:
            n_copies = max(base_n, int(np.ceil(args.min_per_class / max(n_src, 1))))
        else:
            n_copies = base_n
        dst_cls = args.output / cls_dir.name
        dst_cls.mkdir(parents=True, exist_ok=True)
        class_plans.append((cls_id, n_src, n_copies, n_src * n_copies))
        for img_idx, p in enumerate(src_files):
            tasks.append(
                (cls_id, img_idx, str(p), str(dst_cls), n_copies, args.copies, args.jitter_extra, args.seed)
            )

    print("Generation plan:")
    for cls_id, n_src, n_copies, total_c in class_plans:
        print(f"  class {cls_id}: {n_src:4d} clean x {n_copies:2d} copies = {total_c:6d} images")
    print(f"Total planned images: {sum(x[3] for x in class_plans):,} (jitter_extra={args.jitter_extra}, workers={args.workers})", flush=True)

    t0 = time.perf_counter()
    all_rows = []
    cls_counts = Counter()
    defect_counts = Counter()
    jitter_counts = Counter()

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for idx, rows in enumerate(ex.map(_process_source_image, tasks, chunksize=32)):
            for row in rows:
                all_rows.append(row)
                cls_counts[row[1]] += 1
                defect_counts[row[5]] += 1
                jitter_counts[row[6]] += 1
            if (idx + 1) % 2000 == 0:
                print(f"  processed {idx + 1}/{len(tasks)} source images...", flush=True)

    meta_path = args.output / "metadata.csv"
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["file_name", "label", "source_file", "track_id", "is_test_track", "defect_type", "jittered"])
        writer.writerows(all_rows)

    dt = time.perf_counter() - t0
    total = len(all_rows)
    print(f"\nGenerated {total:,} images in {dt:.1f}s -> {args.output}")
    print("Per-class totals:", dict(sorted(cls_counts.items())))
    print("Defect breakdown:")
    for d in DEFECT_TYPES:
        cnt = defect_counts[d]
        print(f"  {d:10s}: {cnt:6d} ({100.0 * cnt / total:5.2f}%)")
    print(f"Jittered copies: {jitter_counts[1]:,}/{total:,} ({100.0 * jitter_counts[1] / total:5.2f}%)")
    print(f"Saved metadata -> {meta_path}")


if __name__ == "__main__":
    main()

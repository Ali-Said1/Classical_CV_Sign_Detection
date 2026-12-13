"""
scripts/train_from_raw.py — End-to-End Clean -> Augment -> Cache -> Train Wrapper
=================================================================================
Takes a raw traffic-sign dataset directory (`<class_id>/*.png`, or an unzipped
folder containing a single root folder such as `Training Set/`), restores all base
images through the 8-stage `SignCleaningPipeline`, builds a zero-warp
restore-then-augment corpus, caches stage-8 normalized images into an `.npz`
archive, trains the calibrated Classical CV + ML `ensemble` bundle, and writes
a SHA-256 checksum plus optional Markdown release notes.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.pipeline import SignCleaningPipeline  # noqa: E402

_CLEAN_PIPE: Optional[SignCleaningPipeline] = None


def _init_clean_worker(target_size: int) -> None:
    """Initialize a thread-pinned 8-stage cleaning pipeline per worker process."""
    global _CLEAN_PIPE
    cv2.setNumThreads(1)
    _CLEAN_PIPE = SignCleaningPipeline(target_size=int(target_size))


def _clean_single_image(
    task: Tuple[str, str],
) -> Tuple[int, bool]:
    """Decode one image, run 8-stage cleaning, and write lossless PNG to `dst_path`."""
    assert _CLEAN_PIPE is not None
    src_str, dst_str = task
    image = cv2.imdecode(np.fromfile(src_str, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode PNG image: {src_str}")
    cleaned = _CLEAN_PIPE.treat(image)
    dst = Path(dst_str)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", cleaned)
    if not ok:
        raise ValueError(f"Could not encode PNG image: {dst_str}")
    encoded.tofile(str(dst))
    cls_id = int(Path(src_str).parent.name)
    return cls_id, True


def _numeric_class_dirs(root: Path) -> List[Path]:
    """Return immediate subdirectories whose names are non-negative integers."""
    if not root.is_dir():
        return []
    return sorted(
        (
            p
            for p in root.iterdir()
            if p.is_dir()
            and p.name != "__MACOSX"
            and not p.name.startswith(".")
            and p.name.isdigit()
        ),
        key=lambda p: int(p.name),
    )


def resolve_dataset_root(raw_dir: Path) -> Tuple[Path, Dict[int, int]]:
    """Locate the dataset folder containing `<class_id>/*.png` subfolders."""
    candidate = raw_dir.resolve()
    for _ in range(4):
        cls_dirs = _numeric_class_dirs(candidate)
        if cls_dirs:
            counts: Dict[int, int] = {}
            for d in cls_dirs:
                n_png = sum(1 for p in d.glob("*.png") if p.is_file() and not p.name.startswith("._"))
                if n_png > 0:
                    counts[int(d.name)] = n_png
            if counts:
                return candidate, counts
        visible_subdirs = [
            p
            for p in candidate.iterdir()
            if p.is_dir() and p.name != "__MACOSX" and not p.name.startswith(".")
        ]
        if len(visible_subdirs) == 1:
            candidate = visible_subdirs[0]
            continue
        break
    raise FileNotFoundError(
        f"Could not find numeric `<class_id>/*.png` subfolders under {raw_dir}"
    )


def clean_dataset_tree(
    src_root: Path,
    dst_root: Path,
    workers: int = 4,
    target_size: int = 64,
) -> Dict[int, int]:
    """Restore every `<class_id>/*.png` image under `src_root` into `dst_root`."""
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    tasks: List[Tuple[str, str]] = []
    for cls_dir in _numeric_class_dirs(src_root):
        for img_path in sorted(cls_dir.glob("*.png")):
            if img_path.is_file() and not img_path.name.startswith("._"):
                dst_path = dst_root / cls_dir.name / img_path.name
                tasks.append((str(img_path), str(dst_path)))

    if not tasks:
        raise FileNotFoundError(f"No PNG images found under {src_root}")

    t0 = time.perf_counter()
    counts: Counter = Counter()
    print(
        f"[1/4] Cleaning {len(tasks):,} raw images -> {dst_root} (workers={workers})...",
        flush=True,
    )
    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_clean_worker,
            initargs=(target_size,),
        ) as ex:
            for idx, (cls_id, _) in enumerate(ex.map(_clean_single_image, tasks, chunksize=32), 1):
                counts[cls_id] += 1
                if idx % 2000 == 0 or idx == len(tasks):
                    print(f"  cleaned {idx:,}/{len(tasks):,} ({time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        _init_clean_worker(target_size)
        for idx, task in enumerate(tasks, 1):
            cls_id, _ = _clean_single_image(task)
            counts[cls_id] += 1
            if idx % 2000 == 0 or idx == len(tasks):
                print(f"  cleaned {idx:,}/{len(tasks):,} ({time.perf_counter() - t0:.1f}s)", flush=True)

    return dict(sorted(counts.items()))


def run_step(cmd: Sequence[str], label: str, capture_keywords: Tuple[str, ...] = ()) -> List[str]:
    """Run a child Python command, streaming output live and capturing matching summary lines."""
    print(f"\n{label}\n  $ {' '.join(cmd)}", flush=True)
    captured: List[str] = []
    proc = subprocess.Popen(
        list(cmd),
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        if capture_keywords and any(k in line for k in capture_keywords):
            captured.append(line.rstrip())
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, list(cmd))
    return captured


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest for `path`."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="End-to-end wrapper: Clean raw dataset -> Zero-warp augment -> Cache -> Train bundle."
    )
    parser.add_argument(
        "--raw-dir", type=Path, required=True,
        help="Raw dataset directory (or unzipped folder containing `<class_id>/*.png`)",
    )
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "model" / "model_bundle.joblib",
        help="Destination path for trained `.joblib` bundle (default: %(default)s)",
    )
    parser.add_argument(
        "--work-dir", type=Path, default=Path("/tmp/classical_cv_train_work"),
        help="Scratch directory for cleaned/, augmented/, and stage8_cache.npz",
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="Parallel worker count across clean, augment, cache, and train (default: %(default)s)",
    )
    parser.add_argument("--copies", type=int, default=6, help="Copies per clean image for classes 1+ (default: 6)")
    parser.add_argument("--class0-copies", type=int, default=64, help="Copies per clean image for minority Class 0 (default: 64)")
    parser.add_argument("--min-per-class", type=int, default=10000, help="Minimum augmented frames per class (default: 10000)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic augmentation seed (default: 42)")
    parser.add_argument("--helper-classes", nargs="+", type=int, default=[0, 1], help="Digit01 specialist classes (default: 0 1)")
    parser.add_argument("--dual-view-glare", type=float, default=0.40, help="Dual-View glare weight (default: 0.40)")
    parser.add_argument("--dual-view-rain", type=float, default=0.35, help="Dual-View rain weight (default: 0.35)")
    parser.add_argument("--exclude-test-tracks", action="store_true", help="Hold out track_id %% 4 == 3 and print unseen-track eval")
    parser.add_argument("--skip-augment", action="store_true", help="Skip augmentation and train directly from cleaned images")
    parser.add_argument("--cleanup-intermediate", action="store_true", help="Remove intermediate folders/cache after each stage")
    parser.add_argument("--summary-out", type=Path, default=None, help="Optional Markdown file path for release notes")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.workers < 1:
        raise ValueError(f"--workers must be >= 1, got {args.workers}")

    t_all = time.perf_counter()
    raw_root, raw_counts = resolve_dataset_root(args.raw_dir)
    n_raw = sum(raw_counts.values())
    print(f"Resolved raw dataset root: {raw_root} ({n_raw:,} images across {len(raw_counts)} classes: {raw_counts})", flush=True)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    cleaned_dir = args.work_dir / "cleaned"
    aug_dir = args.work_dir / "augmented"
    cache_path = args.work_dir / "stage8_cache.npz"

    # Step 1: Clean raw images with 8-stage SignCleaningPipeline
    clean_dataset_tree(raw_root, cleaned_dir, workers=args.workers, target_size=64)

    # Step 2: Zero-warp physics-matched augmentation (or direct pass if --skip-augment)
    if args.skip_augment:
        print("\n[2/4] Skipping augmentation (--skip-augment set).", flush=True)
        cache_source = cleaned_dir
    else:
        aug_cmd = [
            sys.executable,
            "scripts/generate_augmented_dataset.py",
            "--source", str(cleaned_dir),
            "--output", str(aug_dir),
            "--copies", str(args.copies),
            "--class0-copies", str(args.class0_copies),
            "--min-per-class", str(args.min_per_class),
            "--seed", str(args.seed),
            "--workers", str(args.workers),
        ]
        run_step(aug_cmd, "[2/4] Generating zero-warp restore-then-augment corpus...")
        cache_source = aug_dir
        if args.cleanup_intermediate and cleaned_dir.exists():
            shutil.rmtree(cleaned_dir)

    # Step 3: Build stage-8 .npz cache
    cache_cmd = [
        sys.executable,
        "scripts/build_stage8_cache.py",
        "--root", str(cache_source),
        "--output", str(cache_path),
        "--workers", str(args.workers),
        "--overwrite",
    ]
    run_step(cache_cmd, "[3/4] Caching stage-8 restored dataset (.npz)...")
    if args.cleanup_intermediate:
        for d in (cleaned_dir, aug_dir):
            if d.exists():
                shutil.rmtree(d)

    # Step 4: Fit ensemble model via train.py
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    train_cmd = [
        sys.executable,
        "train.py",
        "--root", str(raw_root),
        "--cache", str(cache_path),
        "--model", "ensemble",
        "--stage", "8",
        "--workers", str(args.workers),
        "--helper-classes", *[str(c) for c in args.helper_classes],
        "--dual-view-glare", str(args.dual_view_glare),
        "--dual-view-rain", str(args.dual_view_rain),
        "--output", str(output_path),
    ]
    if args.exclude_test_tracks:
        train_cmd.extend(["--exclude-test-tracks", "--eval-root", str(raw_root)])

    eval_lines = run_step(
        train_cmd,
        "[4/4] Training EnsembleHelperClassifier bundle...",
        capture_keywords=("Eval ", "Acc=", "Model fitted in", "Saved bundle ->"),
    )
    if args.cleanup_intermediate and cache_path.exists():
        cache_path.unlink()

    # Step 5: Checksum & optional release summary
    digest = sha256_file(output_path)
    sha_path = Path(f"{output_path}.sha256")
    sha_path.write_text(f"{digest}  {output_path.name}\n", encoding="utf-8")

    size_mib = output_path.stat().st_size / (1024.0 * 1024.0)
    elapsed_s = time.perf_counter() - t_all
    print(
        f"\nDone in {elapsed_s:.1f}s -> {output_path} ({size_mib:.2f} MiB)\n"
        f"SHA-256: {digest} ({sha_path})",
        flush=True,
    )

    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        aug_desc = (
            "skipped (`--skip-augment`)"
            if args.skip_augment
            else f"`copies={args.copies}`, `class0_copies={args.class0_copies}`, `min_per_class={args.min_per_class}`, zero geometric warp"
        )
        lines = [
            f"## Trained Model Release (`{output_path.name}`)",
            "",
            f"- **Model asset:** `{output_path.name}` (`{size_mib:.2f} MiB`)",
            f"- **SHA-256:** `{digest}`",
            f"- **Source corpus:** `{n_raw:,}` images across `{len(raw_counts)}` classes (`{raw_counts}`)",
            f"- **Restore-then-augment:** {aug_desc}",
            f"- **Ensemble config:** `EnsembleHelperClassifier`, `helper_classes={args.helper_classes}`, Dual-View (`glare={args.dual_view_glare}`, `rain={args.dual_view_rain}`)",
            f"- **Track holdout (`track_id % 4 == 3`):** `exclude_test_tracks={args.exclude_test_tracks}`",
            f"- **Total pipeline runtime:** `{elapsed_s / 60.0:.1f} min` (`{elapsed_s:.1f}s`)",
            "",
            "### Usage",
            "```bash",
            f"cp {output_path.name} model/model_bundle.joblib",
            "python predict.py --input-dir <test_images_dir> --output-csv predictions.csv",
            "```",
        ]
        if eval_lines:
            lines.extend(["", "### Training & Evaluation Log", "```text", *eval_lines, "```"])
        args.summary_out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

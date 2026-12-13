"""Build a stage-8 cleaned `.npz` cache compatible with `train.py --cache`."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.pipeline import SignCleaningPipeline, _fixed  # noqa: E402

_WORKER_PIPE: Optional[SignCleaningPipeline] = None
_WORKER_SIZE: int = 64


def _init_worker(target_size: int) -> None:
    """Initialize a thread-pinned cleaning pipeline per worker process."""
    global _WORKER_PIPE, _WORKER_SIZE
    cv2.setNumThreads(1)
    _WORKER_SIZE = int(target_size)
    _WORKER_PIPE = SignCleaningPipeline(target_size=_WORKER_SIZE)


def _clean_with_pipe(
    path_str: str, pipe: SignCleaningPipeline, target_size: int
) -> Optional[Tuple[int, bool, np.ndarray]]:
    """Decode one PNG, extract `(class_id, is_test_track)`, and run stage-8 cleaning."""
    path = Path(path_str)
    bgr = cv2.imdecode(np.fromfile(path_str, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    cls_id = int(path.parent.name)
    parts = path.stem.split("_")
    tr_id = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else -1
    is_test = (tr_id >= 0) and ((tr_id % 4) == 3)
    cleaned = _fixed(pipe.treat(bgr), target_size)
    return cls_id, is_test, cleaned


def _clean_worker(path_str: str) -> Optional[Tuple[int, bool, np.ndarray]]:
    assert _WORKER_PIPE is not None
    return _clean_with_pipe(path_str, _WORKER_PIPE, _WORKER_SIZE)


def build_cache(
    root: Path,
    output: Path,
    workers: int = 4,
    target_size: int = 64,
    compressed: bool = False,
    overwrite: bool = False,
) -> Path:
    """Clean all PNGs under `root/<class>/*.png` and write an `.npz` stage-8 cache."""
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    if workers < 1:
        raise ValueError(f"--workers must be >= 1, got {workers}")
    if output.suffix.lower() != ".npz":
        output = output.with_suffix(".npz")
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"{output} already exists; pass --overwrite or choose a new output path"
        )

    paths = sorted(p for p in root.glob("*/*.png") if not p.name.startswith("._"))
    if not paths:
        raise FileNotFoundError(f"No PNG images found under {root}")

    n_total = len(paths)
    imgs = np.empty((n_total, target_size, target_size, 3), dtype=np.uint8)
    y = np.empty(n_total, dtype=np.int32)
    is_test = np.empty(n_total, dtype=bool)
    str_paths = [str(p) for p in paths]

    print(
        f"Cleaning {n_total:,} images from {root} -> {output} "
        f"(size={target_size}, workers={workers})...",
        flush=True,
    )
    t0 = time.perf_counter()
    kept = 0
    cls_counts: Counter = Counter()

    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(target_size,),
        ) as ex:
            results = ex.map(_clean_worker, str_paths, chunksize=64)
            for idx, res in enumerate(results, 1):
                if res is not None:
                    y[kept], is_test[kept], imgs[kept] = res
                    cls_counts[int(y[kept])] += 1
                    kept += 1
                if idx % 5000 == 0 or idx == n_total:
                    print(
                        f"  cleaned {idx:,}/{n_total:,} ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
    else:
        cv2.setNumThreads(1)
        pipe = SignCleaningPipeline(target_size=target_size)
        for idx, p_str in enumerate(str_paths, 1):
            res = _clean_with_pipe(p_str, pipe, target_size)
            if res is not None:
                y[kept], is_test[kept], imgs[kept] = res
                cls_counts[int(y[kept])] += 1
                kept += 1
            if idx % 2000 == 0 or idx == n_total:
                print(
                    f"  cleaned {idx:,}/{n_total:,} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    output.parent.mkdir(parents=True, exist_ok=True)
    saver = np.savez_compressed if compressed else np.savez
    saver(output, imgs=imgs[:kept], y=y[:kept], is_test=is_test[:kept])
    size_mb = output.stat().st_size / (1024.0 * 1024.0)
    print(
        f"Saved {kept:,} images -> {output} ({size_mb:.1f} MiB) in {time.perf_counter() - t0:.1f}s"
    )
    print("Per-class counts:", dict(sorted(cls_counts.items())))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a stage-8 cleaned .npz cache for `train.py --cache`."
    )
    parser.add_argument(
        "--root", required=True, type=Path,
        help="Input dataset folder containing integer class subfolders (0/, 1/, ...)",
    )
    parser.add_argument(
        "--output", required=True, type=Path,
        help="Output .npz cache file path (e.g. cached_phase2.npz)",
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="Parallel worker processes (default: 4; lower uses less RAM)",
    )
    parser.add_argument(
        "--target-size", type=int, default=64,
        help="Cleaned square image size (default: 64)",
    )
    parser.add_argument(
        "--compressed", action="store_true",
        help="Use np.savez_compressed (smaller file, slower save/load)",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite output file if it already exists",
    )
    args = parser.parse_args()
    build_cache(
        root=args.root,
        output=args.output,
        workers=args.workers,
        target_size=args.target_size,
        compressed=args.compressed,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()

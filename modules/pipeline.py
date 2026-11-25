"""
pipeline.py
===========
Master Classical CV traffic-sign restoration pipeline orchestrating all eight
detection and treatment modules in their physically and empirically optimal order:

  1. IterativeGammaGlareRemover  : localized specular glare / whiteout removal
  2. LogPoissonOcclusionRemover  : sharp dark polygon & soft shadow removal
  3. DirectionalRainRemover      : directional bright rain streak unblending
                                   (cross-checked on raw input when occlusion ran)
  4. WhiteBalancer               : bounded multiplicative RGB color-cast removal
  5. LuminanceGammaCorrector     : gentle LAB-L* analytical underexposure lift
  6. ContrastEnhancer            : LAB-L* Capped Global CLHE dynamic range expansion
  7. AdaptiveUnsharpEnhancer     : gated edge-thresholded LAB-L* sharpening
  8. LetterboxResizer            : aspect-ratio-preserving replicate-border letterbox
"""

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import matplotlib
import numpy as np

if (
    "--save" in sys.argv
    or "--save-grid" in sys.argv
    or "--eval" in sys.argv
    or (not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"))
):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

from contrast import ContrastEnhancer, LuminanceGammaCorrector
from glare_remover import IterativeGammaGlareRemover
from grey_world import WhiteBalancer
from occlusion_remover import LogPoissonOcclusionRemover
from rain_remover import DirectionalRainRemover
from resizing import LetterboxResizer
from sharpen import AdaptiveUnsharpEnhancer


SHOWCASE_SAMPLES: Tuple[Tuple[str, Path], ...] = (
    ("Glare (Class 1)", Path("Training Set/1/00001_00004_00018.png")),
    ("Dark Occlusion (Class 0)", Path("Training Set/0/00000_00000_00024.png")),
    ("Soft Shadow (Class 2)", Path("Training Set/2/00010_00000_00025.png")),
    ("Rain Streaks (Class 1)", Path("Training Set/1/00001_00002_00000.png")),
    ("Rain Streaks (Class 2)", Path("Training Set/2/00010_00005_00005.png")),
    ("Dark Underexposed (Class 3)", Path("Training Set/3/00011_00001_00002.png")),
    ("Clean Control (Class 4)", Path("Training Set/4/00035_00001_00010.png")),
)

STAGE_NAMES: Tuple[str, ...] = (
    "glare",
    "occlusion",
    "rain",
    "white_balance",
    "gamma",
    "contrast",
    "sharpen",
    "resize",
)


class SignCleaningPipeline:
    """
    Unified 8-stage gated Classical CV detection and treatment pipeline.

    Every stage runs its own detector before conditionally executing its
    restoration step, preserving clean regions and maintaining pickle safety.
    """

    def __init__(
        self,
        target_size: int = 64,
        enable_glare: bool = True,
        enable_occlusion: bool = True,
        enable_rain: bool = True,
        enable_white_balance: bool = True,
        enable_gamma: bool = True,
        enable_contrast: bool = True,
        enable_sharpen: bool = True,
        enable_resize: bool = True,
    ) -> None:
        self.target_size = int(target_size)
        self.enable_glare = bool(enable_glare)
        self.enable_occlusion = bool(enable_occlusion)
        self.enable_rain = bool(enable_rain)
        self.enable_white_balance = bool(enable_white_balance)
        self.enable_gamma = bool(enable_gamma)
        self.enable_contrast = bool(enable_contrast)
        self.enable_sharpen = bool(enable_sharpen)
        self.enable_resize = bool(enable_resize)

        self.glare_remover = IterativeGammaGlareRemover()
        self.occlusion_remover = LogPoissonOcclusionRemover()
        self.rain_remover = DirectionalRainRemover()
        self.white_balancer = WhiteBalancer()
        self.gamma_corrector = LuminanceGammaCorrector()
        self.contrast_enhancer = ContrastEnhancer()
        self.sharpener = AdaptiveUnsharpEnhancer()
        self.resizer = LetterboxResizer(target_size=self.target_size)

    @staticmethod
    def _validate_bgr(bgr: np.ndarray) -> None:
        if bgr is None or not isinstance(bgr, np.ndarray):
            raise ValueError("Input must be a valid numpy.ndarray.")
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(
                f"Expected 3-channel BGR image (H, W, 3), got shape {bgr.shape}."
            )

    def detect_all(self, bgr: np.ndarray) -> Dict[str, Tuple[bool, Dict[str, Any]]]:
        """Run every module's detector independently on `bgr` and return diagnostics."""
        self._validate_bgr(bgr)
        return {
            "glare": self.glare_remover.detect_glare(bgr),
            "occlusion": self.occlusion_remover.detect_occlusion(bgr),
            "rain": self.rain_remover.detect_rain(bgr),
            "white_balance": self.white_balancer.detect(bgr),
            "gamma": self.gamma_corrector.detect(bgr),
            "contrast": self.contrast_enhancer.detect(bgr),
            "sharpen": self.sharpener.detect(bgr),
            "resize": self.resizer.detect(bgr),
        }

    def treat(
        self,
        bgr: np.ndarray,
        return_trace: bool = False,
        return_stages: bool = False,
    ) -> Union[
        np.ndarray,
        Tuple[np.ndarray, Dict[str, Dict[str, Any]]],
        Tuple[np.ndarray, List[np.ndarray], List[str], Dict[str, Dict[str, Any]]],
    ]:
        """
        Execute all enabled detection + treatment stages sequentially in logical order.

        Returns `final_bgr` by default, `(final_bgr, trace)` if `return_trace=True`,
        or `(final_bgr, stages_rgb, titles, trace)` if `return_stages=True`.
        """
        self._validate_bgr(bgr)
        cur = bgr.copy()
        trace: Dict[str, Dict[str, Any]] = {}
        stages: Optional[List[np.ndarray]] = (
            [cv2.cvtColor(cur, cv2.COLOR_BGR2RGB)] if return_stages else None
        )
        titles: Optional[List[str]] = ["0. Original"] if return_stages else None

        def _record_disabled(name: str, label: str) -> None:
            trace[name] = {
                "enabled": False,
                "triggered": False,
                "info": {},
                "elapsed_ms": 0.0,
            }
            if stages is not None and titles is not None:
                stages.append(cv2.cvtColor(cur, cv2.COLOR_BGR2RGB))
                titles.append(f"{label} (OFF)")

        def _record_done(
            name: str, label: str, triggered: bool, info: Dict[str, Any], dt_ms: float
        ) -> None:
            trace[name] = {
                "enabled": True,
                "triggered": bool(triggered),
                "info": info,
                "elapsed_ms": float(dt_ms),
            }
            if stages is not None and titles is not None:
                stages.append(cv2.cvtColor(cur, cv2.COLOR_BGR2RGB))
                titles.append(f"{label} ({'ON' if triggered else 'skip'})")

        # 1. Glare
        if not self.enable_glare:
            _record_disabled("glare", "1. Glare")
        else:
            t0 = time.perf_counter()
            trig, info = self.glare_remover.detect_glare(cur)
            if trig:
                cur = self.glare_remover.remove_glare(
                    cur, check_first=True, detection_info=info
                )
            _record_done(
                "glare", "1. Glare", trig, info, (time.perf_counter() - t0) * 1000.0
            )

        # 2. Occlusion & Soft Shadow
        occ_triggered = False
        if not self.enable_occlusion:
            _record_disabled("occlusion", "2. Occlusion")
        else:
            t0 = time.perf_counter()
            trig, info = self.occlusion_remover.detect_occlusion(cur)
            occ_triggered = bool(trig)
            if trig:
                cur = self.occlusion_remover.remove_occlusion(
                    cur, check_first=True, detection_info=info
                )
            _record_done(
                "occlusion",
                "2. Occlusion",
                trig,
                info,
                (time.perf_counter() - t0) * 1000.0,
            )

        # 3. Rain (cross-check against raw input when occlusion ran to block seam false triggers)
        if not self.enable_rain:
            _record_disabled("rain", "3. Rain")
        else:
            t0 = time.perf_counter()
            trig, info = self.rain_remover.detect_rain(cur)
            if trig and occ_triggered:
                raw_has_rain, _ = self.rain_remover.detect_rain(bgr)
                if not raw_has_rain:
                    trig = False
                    info["cue"] = "skip_post_occ_seam"
                    info["has_rain"] = False
            if trig:
                cur = self.rain_remover.remove_rain(
                    cur, check_first=False, detection_info=info
                )
            _record_done(
                "rain", "3. Rain", trig, info, (time.perf_counter() - t0) * 1000.0
            )

        # 4-8. White Balance -> Soft Gamma -> Contrast -> Sharpen -> Letterbox Resize
        tail_steps = (
            (
                "white_balance",
                "4. WhiteBal",
                self.enable_white_balance,
                self.white_balancer.detect,
                lambda img: self.white_balancer.treat(img, check_first=False),
            ),
            (
                "gamma",
                "5. Gamma",
                self.enable_gamma,
                self.gamma_corrector.detect,
                lambda img: self.gamma_corrector.treat(img, check_first=False),
            ),
            (
                "contrast",
                "6. Contrast",
                self.enable_contrast,
                self.contrast_enhancer.detect,
                lambda img: self.contrast_enhancer.treat(img, check_first=False),
            ),
            (
                "sharpen",
                "7. Sharpen",
                self.enable_sharpen,
                self.sharpener.detect,
                lambda img: self.sharpener.treat(img, check_first=False),
            ),
            (
                "resize",
                "8. Letterbox",
                self.enable_resize,
                self.resizer.detect,
                lambda img: self.resizer.treat(img, check_first=False),
            ),
        )
        for name, label, enabled, detect_fn, apply_fn in tail_steps:
            if not enabled:
                _record_disabled(name, label)
                continue
            t0 = time.perf_counter()
            trig, info = detect_fn(cur)
            if trig:
                cur = apply_fn(cur)
            _record_done(name, label, trig, info, (time.perf_counter() - t0) * 1000.0)

        if return_stages:
            return cur, stages, titles, trace
        if return_trace:
            return cur, trace
        return cur

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        """Callable alias for `treat(bgr)`."""
        return self.treat(bgr)


def _extract_hog_hsv(
    bgr: np.ndarray,
    hog: cv2.HOGDescriptor,
    valid_box: Optional[Tuple[int, int, int, int]] = None,
    target_size: int = 64,
) -> np.ndarray:
    """
    Extract 48x48 HOG + normalized 16x8x8 HSV histogram.
    When `valid_box` is provided from LetterboxResizer, masks HSV to the valid box.
    """
    rz = (
        bgr
        if bgr.shape[:2] == (48, 48)
        else cv2.resize(bgr, (48, 48), interpolation=cv2.INTER_AREA)
    )
    gray = cv2.cvtColor(rz, cv2.COLOR_BGR2GRAY)
    hog_feat = hog.compute(gray).ravel()
    hsv = cv2.cvtColor(rz, cv2.COLOR_BGR2HSV)

    mask: Optional[np.ndarray] = None
    if valid_box is not None:
        y0, y1, x0, x1 = valid_box
        scale = 48.0 / float(max(target_size, 1))
        sy0 = int(np.clip(round(y0 * scale), 0, 47))
        sy1 = int(np.clip(round(y1 * scale), sy0 + 1, 48))
        sx0 = int(np.clip(round(x0 * scale), 0, 47))
        sx1 = int(np.clip(round(x1 * scale), sx0 + 1, 48))
        mask = np.zeros((48, 48), dtype=np.uint8)
        mask[sy0:sy1, sx0:sx1] = 255

    hist = cv2.calcHist(
        [hsv], [0, 1, 2], mask, [16, 8, 8], [0, 180, 0, 256, 0, 256]
    ).ravel()
    hist /= np.linalg.norm(hist) + 1e-6
    return np.concatenate([hog_feat, hist * 2.0]).astype(np.float32)


def run_evaluation(root: Path, target_size: int = 64) -> None:
    """
    Evaluate progressive cumulative pipeline stages across the full dataset
    using track-split 5-class LinearSVC (track_id % 4 == 3 test split).
    """
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.svm import LinearSVC

    paths = sorted(root.glob("*/*.png"))
    if not paths:
        raise FileNotFoundError(f"No dataset PNGs found under {root}")

    pipe = SignCleaningPipeline(target_size=target_size)
    hog = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)

    stage_keys = [
        "0_Raw",
        "1_+Glare",
        "2_+Occlusion",
        "3_+Rain",
        "4_+WhiteBalance",
        "5_+Gamma",
        "6_+Contrast",
        "7_+Sharpen",
        "8_+Letterbox",
    ]
    feats: Dict[str, List[np.ndarray]] = {k: [] for k in stage_keys}
    trig_counts: Dict[str, int] = {k: 0 for k in STAGE_NAMES}
    time_ms: Dict[str, float] = {k: 0.0 for k in STAGE_NAMES}
    y_list: List[int] = []
    is_test_list: List[bool] = []

    print(f"Evaluating {len(paths)} images from {root} (target_size={target_size})...")
    t_all = time.perf_counter()

    for idx, p in enumerate(paths):
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        cls = int(p.parent.name)
        tr_id = int(p.stem.split("_")[1])
        y_list.append(cls)
        is_test_list.append((tr_id % 4) == 3)

        cur = bgr
        feats["0_Raw"].append(_extract_hog_hsv(cur, hog))

        # 1. Glare
        t0 = time.perf_counter()
        trig, info = pipe.glare_remover.detect_glare(cur)
        if trig:
            cur = pipe.glare_remover.remove_glare(
                cur, check_first=True, detection_info=info
            )
            trig_counts["glare"] += 1
        time_ms["glare"] += (time.perf_counter() - t0) * 1000.0
        feats["1_+Glare"].append(_extract_hog_hsv(cur, hog))

        # 2. Occlusion
        t0 = time.perf_counter()
        occ_trig, info = pipe.occlusion_remover.detect_occlusion(cur)
        if occ_trig:
            cur = pipe.occlusion_remover.remove_occlusion(
                cur, check_first=True, detection_info=info
            )
            trig_counts["occlusion"] += 1
        time_ms["occlusion"] += (time.perf_counter() - t0) * 1000.0
        feats["2_+Occlusion"].append(_extract_hog_hsv(cur, hog))

        # 3. Rain (raw-gated when occlusion triggered)
        t0 = time.perf_counter()
        r_trig, info = pipe.rain_remover.detect_rain(cur)
        if r_trig and occ_trig:
            r_trig = pipe.rain_remover.detect_rain(bgr)[0]
        if r_trig:
            cur = pipe.rain_remover.remove_rain(
                cur, check_first=False, detection_info=info
            )
            trig_counts["rain"] += 1
        time_ms["rain"] += (time.perf_counter() - t0) * 1000.0
        feats["3_+Rain"].append(_extract_hog_hsv(cur, hog))

        # 4-7. White Balance -> Gamma -> Contrast -> Sharpen
        tail = (
            ("white_balance", "4_+WhiteBalance", pipe.white_balancer),
            ("gamma", "5_+Gamma", pipe.gamma_corrector),
            ("contrast", "6_+Contrast", pipe.contrast_enhancer),
            ("sharpen", "7_+Sharpen", pipe.sharpener),
        )
        for st_name, feat_key, mod in tail:
            t0 = time.perf_counter()
            if mod.detect(cur)[0]:
                cur = mod.treat(cur, check_first=False)
                trig_counts[st_name] += 1
            time_ms[st_name] += (time.perf_counter() - t0) * 1000.0
            feats[feat_key].append(_extract_hog_hsv(cur, hog))

        # 8. Letterbox Resize + Box-Masked HSV
        t0 = time.perf_counter()
        cur, box = pipe.resizer.treat(cur, check_first=True, return_box=True)
        if box != (0, target_size, 0, target_size):
            trig_counts["resize"] += 1
        elif bgr.shape[:2] != (target_size, target_size):
            trig_counts["resize"] += 1
        time_ms["resize"] += (time.perf_counter() - t0) * 1000.0
        feats["8_+Letterbox"].append(
            _extract_hog_hsv(cur, hog, valid_box=box, target_size=target_size)
        )

        if (idx + 1) % 2000 == 0:
            print(f"  processed {idx + 1}/{len(paths)}...", flush=True)

    total_s = time.perf_counter() - t_all
    n_imgs = len(y_list)
    y = np.array(y_list)
    is_test = np.array(is_test_list)
    tr, te = ~is_test, is_test

    print(
        f"\nCompleted {n_imgs} images (train={int(tr.sum())}, test={int(te.sum())}) "
        f"in {total_s:.1f}s."
    )
    print("\nPer-Stage Trigger Rates & Latency:")
    sum_ms = 0.0
    for st_name in STAGE_NAMES:
        cnt = trig_counts[st_name]
        avg_ms = time_ms[st_name] / max(n_imgs, 1)
        sum_ms += avg_ms
        print(
            f"  {st_name:14s}: triggered={cnt:4d}/{n_imgs} ({100.0 * cnt / n_imgs:5.1f}%) | "
            f"{avg_ms:6.2f} ms/img"
        )
    print(f"  {'TOTAL':14s}: {sum_ms:6.2f} ms/img")

    print("\nLinearSVC (C=0.1, track-split) Cumulative Scores:")
    print(
        f"{'Stage':18s} | {'Acc':>7s} | {'wF1':>7s} | {'MacroF1':>7s} | "
        f"Per-Class F1 [0, 1, 2, 3, 4]"
    )
    print("-" * 82)
    for key in stage_keys:
        X = np.stack(feats[key])
        clf = LinearSVC(C=0.1, dual=False, max_iter=3000, random_state=42)
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        acc = accuracy_score(y[te], pred)
        wf1 = f1_score(y[te], pred, average="weighted")
        mf1 = f1_score(y[te], pred, average="macro")
        cf1 = [round(float(v), 4) for v in f1_score(y[te], pred, average=None)]
        print(f"{key:18s} | {acc:7.4f} | {wf1:7.4f} | {mf1:7.4f} | {cf1}")


def save_showcase_grid(out_path: Path, target_size: int = 64) -> None:
    """Render a multi-row stage-by-stage progression grid across showcase samples."""
    pipe = SignCleaningPipeline(target_size=target_size)
    rows: List[Tuple[str, List[np.ndarray], List[str]]] = []
    for label, p in SHOWCASE_SAMPLES:
        if not p.exists():
            continue
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        _, stages, titles, _ = pipe.treat(bgr, return_stages=True)
        rows.append((f"{label}\n{p.parent.name}/{p.stem[-11:]}", stages, titles))

    if not rows:
        print("No showcase images found.")
        return

    n_cols = len(rows[0][1])
    fig, axes = plt.subplots(
        len(rows), n_cols, figsize=(2.05 * n_cols, 2.2 * len(rows))
    )
    axes = np.atleast_2d(axes)
    for r, (row_lbl, stages, titles) in enumerate(rows):
        for c, (img, ttl) in enumerate(zip(stages, titles)):
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_title(row_lbl if c == 0 else ttl, fontsize=7.5)
            ax.axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=115)
    plt.close(fig)
    print(f"Saved {len(rows)}-row pipeline grid -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run, visualize, or benchmark the full 8-stage SignCleaningPipeline."
    )
    parser.add_argument(
        "--root", type=Path, default=Path("Training Set"), help="Dataset root directory"
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=64,
        help="LetterboxResizer square output size",
    )
    parser.add_argument(
        "--image", type=Path, default=None, help="Run pipeline on a single BGR image"
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Save single-image progression PNG (requires --image)",
    )
    parser.add_argument(
        "--save-grid",
        type=Path,
        default=None,
        help="Save multi-row showcase progression PNG",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run full-dataset progressive LinearSVC benchmark",
    )
    args = parser.parse_args()

    if args.save_grid is not None:
        save_showcase_grid(args.save_grid, target_size=args.target_size)
        return

    if args.image is not None:
        bgr = cv2.imread(str(args.image))
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        pipe = SignCleaningPipeline(target_size=args.target_size)
        out, stages, titles, trace = pipe.treat(bgr, return_stages=True)
        print(f"Image: {args.image} ({bgr.shape} -> {out.shape})")
        total_ms = 0.0
        for name in STAGE_NAMES:
            tr_info = trace[name]
            total_ms += tr_info["elapsed_ms"]
            print(
                f"  {name:14s}: triggered={str(tr_info['triggered']):5s} | "
                f"{tr_info['elapsed_ms']:6.2f} ms | {tr_info['info']}"
            )
        print(f"  Total time    : {total_ms:.2f} ms")
        if args.save is not None:
            fig, axes = plt.subplots(1, len(stages), figsize=(2.1 * len(stages), 2.5))
            for ax, st, ttl in zip(axes, stages, titles):
                ax.imshow(st)
                ax.set_title(ttl, fontsize=8.0)
                ax.axis("off")
            args.save.parent.mkdir(parents=True, exist_ok=True)
            plt.tight_layout()
            plt.savefig(args.save, dpi=120)
            plt.close(fig)
            print(f"Saved progression -> {args.save}")
        return

    if args.eval:
        run_evaluation(args.root, target_size=args.target_size)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
